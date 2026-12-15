"""The motion director: Stable Diffusion 1.5 in the instruct-pix2pix layout, predicting the
motion image (the HSV flow of the observation between t and t + k, pixel_motion/) as
image-conditioned latent diffusion.

  * UNet input: [noisy motion latent | observation latent], 8 channels. A plain SD1.5 UNet
    gets 4 more input channels, started at zero; instruct-pix2pix already has them.
  * Cross-attention: the CLIP-L text tokens [77, 768], then the observation's DINO tokens
    through `image_proj`. Training drops all of them for a sample with `cfg_dropout`: the
    unconditional branch of classifier-free guidance.
  * Objective (`objective`), on SD1.5's DDPM schedule (scaled-linear betas 0.00085..0.012,
    1000 steps); sampling is DDIM (deterministic: the policy's noise is seeded):
      v_zsnr  (default) betas rescaled to zero terminal SNR, v-prediction, DDIM from t = 999
              ("trailing"): Lin et al. 2024. SD1.5's own schedule leaves ~7% of the signal at
              t = 999; the flow image is mostly flat white, so a model trained on it reads the
              level from that leak and, sampled from pure noise, invents a tinted background.
      eps     SD1.5's epsilon prediction, DDIM "leading" (exports older than the option)
  * A frozen 4-channel VAE (4 x H/8 x W/8): SDXL's (fp16-fix, fp16; default: it reconstructs
    the flow image about twice as well) or SD1.5's own (fp32). The motion latent is scaled by
    its scaling factor, the observation latent is not (instruct-pix2pix's convention).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

SD15 = "timbrooks/instruct-pix2pix"
# vae option -> (hub id or None: the pipeline's own `vae/`, dtype)
VAES = {"sdxl": ("madebyollin/sdxl-vae-fp16-fix", torch.float16), "sd15": (None, torch.float32)}
VAE_CHUNK = 32          # images per VAE call (activations at 256 x 512 are large)
SCHEDULE = dict(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                beta_schedule="scaled_linear")
# objective -> (training schedule extras, DDIM extras)
OBJECTIVES = {
    "v_zsnr": (dict(prediction_type="v_prediction", rescale_betas_zero_snr=True),
               dict(timestep_spacing="trailing", set_alpha_to_one=True)),
    "eps": (dict(prediction_type="epsilon"), dict(steps_offset=1, set_alpha_to_one=False)),
}


def widen_conv_in(unet):
    """4 -> 8 input channels; the new ones start at zero, so the UNet starts as pretrained."""
    conv = unet.conv_in
    if conv.in_channels == 8:
        return
    wide = nn.Conv2d(conv.in_channels * 2, conv.out_channels, conv.kernel_size, conv.stride,
                     conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        wide.weight.zero_()
        wide.weight[:, :conv.in_channels].copy_(conv.weight)
        if conv.bias is not None:
            wide.bias.copy_(conv.bias)
    unet.conv_in = wide
    unet.register_to_config(in_channels=conv.in_channels * 2)


class SD15Director(nn.Module):
    latent_channels, downsample = 4, 8

    def __init__(self, unet, vae, image_token_dim=768, cfg_dropout=0.1, gradient_checkpointing=True,
                 objective="v_zsnr"):
        super().__init__()
        from diffusers import DDIMScheduler, DDPMScheduler

        if objective not in OBJECTIVES:
            raise ValueError(f"objective in {sorted(OBJECTIVES)}, got {objective!r}")
        self.objective = objective
        schedule, sampling = OBJECTIVES[objective]
        widen_conv_in(unet)
        self.unet = unet
        if gradient_checkpointing:
            self.unet.enable_gradient_checkpointing()
        self.vae = vae.requires_grad_(False).eval()
        self.image_proj = nn.Linear(image_token_dim, unet.config.cross_attention_dim)
        self.text_dim = int(unet.config.cross_attention_dim)
        self.cfg_dropout = float(cfg_dropout)
        self.schedule = DDPMScheduler(**SCHEDULE, **schedule)
        self.sampler = DDIMScheduler(**SCHEDULE, **schedule, **sampling, clip_sample=False)

    @classmethod
    def from_pretrained(cls, path=SD15, vae="sdxl", **kwargs):
        """`path`: an SD1.5 diffusers folder or hub id (unet/, vae/); `vae`: sdxl | sd15."""
        from diffusers import AutoencoderKL, UNet2DConditionModel

        if vae not in VAES:
            raise ValueError(f"vae in {sorted(VAES)}, got {vae!r}")
        unet = UNet2DConditionModel.from_pretrained(path, subfolder="unet", torch_dtype=torch.float32)
        source, dtype = VAES[vae]
        autoencoder = (AutoencoderKL.from_pretrained(path, subfolder="vae", torch_dtype=dtype)
                       if source is None else AutoencoderKL.from_pretrained(source, torch_dtype=dtype))
        return cls(unet, autoencoder, **kwargs)

    def _apply(self, fn, *args, **kwargs):
        """`.to(dtype)` / `.float()` leave the VAE in its own dtype (fp16 for SDXL's)."""
        dtype = self.vae.dtype
        result = super()._apply(fn, *args, **kwargs)
        if self.vae.dtype != dtype:
            self.vae.to(dtype)
        return result

    def trainable(self):
        """The UNet and the image-token projection (the VAE stays frozen)."""
        return [self.unet, self.image_proj]

    # ------------------------------------------------------------------ latents
    @torch.no_grad()
    def encode(self, images, scale=True):
        """[B, 3, H, W] in [-1, 1] -> latents [B, 4, H/8, W/8] (the posterior mode), fp32."""
        weight = self.vae.encoder.conv_in.weight
        with torch.autocast(device_type=weight.device.type, enabled=False):
            latent = torch.cat([self.vae.encode(chunk.float().to(weight.dtype)).latent_dist.mode().float()
                                for chunk in images.split(VAE_CHUNK)])
        return latent * self.vae.config.scaling_factor if scale else latent

    @torch.no_grad()
    def decode(self, latent):
        """Motion latents [B, 4, h, w] -> images [B, 3, 8h, 8w] in [-1, 1]."""
        weight = self.vae.decoder.conv_in.weight
        latent = latent.float() / self.vae.config.scaling_factor
        with torch.autocast(device_type=weight.device.type, enabled=False):
            image = torch.cat([self.vae.decode(chunk.to(weight.dtype)).sample.float()
                               for chunk in latent.split(VAE_CHUNK)])
        return image.clamp(-1, 1)

    def condition(self, text, image_tokens):
        """CLIP text [B, 77, 768] + DINO tokens [B, N, D] -> cross-attention tokens."""
        dtype = self.image_proj.weight.dtype
        return torch.cat([text.to(dtype), self.image_proj(image_tokens.to(dtype))], dim=1)

    def predict_noise(self, latent, observation_latent, timestep, tokens):
        """The UNet's output: the noise (eps) or the velocity (v_zsnr)."""
        return self.unet(torch.cat([latent, observation_latent], dim=1), timestep,
                         encoder_hidden_states=tokens).sample

    # ------------------------------------------------------------------ training
    def loss(self, motion, observation, text, image_tokens):
        """MSE to the noise (eps) or to the velocity (v_zsnr). motion, observation
        [B, 3, H, W] in [-1, 1]."""
        target = self.encode(motion)
        observation_latent = self.encode(observation, scale=False)
        batch = target.shape[0]
        timestep = torch.randint(0, self.schedule.config.num_train_timesteps, (batch,),
                                 device=target.device)
        noise = torch.randn_like(target)
        noisy = self.schedule.add_noise(target, noise, timestep)
        tokens = self.condition(text, image_tokens)
        if self.cfg_dropout > 0:
            keep = (torch.rand(batch, device=tokens.device) >= self.cfg_dropout).to(tokens.dtype)
            tokens = tokens * keep[:, None, None]
        predicted = self.predict_noise(noisy, observation_latent, timestep, tokens)
        goal = noise if self.objective == "eps" else self.schedule.get_velocity(target, noise, timestep)
        return F.mse_loss(predicted.float(), goal.float())

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, observation, text, image_tokens, noise, *, steps=10, guidance=1.0, decode=True,
               observation_latent=None):
        """`steps` DDIM steps from noise [B, 4, H/8, W/8] -> the motion image [B, 3, H, W] in
        [-1, 1] (`decode=False`: its scaled latent). guidance != 1: classifier-free guidance
        against all-zero tokens. `observation_latent`: the observation's unscaled latent if
        already at hand (skips the VAE)."""
        if observation_latent is None:
            observation_latent = self.encode(observation, scale=False)
        tokens = self.condition(text, image_tokens)
        guided = guidance != 1.0
        if guided:
            tokens = torch.cat([tokens, torch.zeros_like(tokens)])
            observation_latent = torch.cat([observation_latent, observation_latent])
        latent = noise.float()
        velocity = self.sampler.config.prediction_type == "v_prediction"
        for timestep, sqrt_a, sqrt_b, sqrt_a_prev, sqrt_b_prev in self.ddim_table(steps, noise.device):
            model_input = torch.cat([latent, latent]) if guided else latent
            out = self.predict_noise(model_input.to(tokens.dtype), observation_latent.to(tokens.dtype),
                                     timestep, tokens).float()
            if guided:
                cond, uncond = out.chunk(2)
                out = uncond + guidance * (cond - uncond)
            # DDIMScheduler.step, eta = 0, no clipping: the same arithmetic on precomputed
            # device scalars (no host copies: CUDA-graph safe)
            if velocity:
                original = sqrt_a * latent - sqrt_b * out
                epsilon = sqrt_a * out + sqrt_b * latent
            else:
                original = (latent - sqrt_b * out) / sqrt_a
                epsilon = out
            latent = sqrt_a_prev * original + sqrt_b_prev * epsilon
        return self.decode(latent) if decode else latent

    def ddim_table(self, steps, device):
        """Per DDIM step of `steps` (the sampler's own timesteps and alphas): (timestep,
        sqrt(abar_t), sqrt(1 - abar_t), sqrt(abar_prev), sqrt(1 - abar_prev)) as tensors on
        `device`, computed once on the CPU (as DDIMScheduler.step does) and cached."""
        cache = self.__dict__.setdefault("_ddim_tables", {})
        key = (int(steps), str(device))
        if key not in cache:
            sampler = self.sampler
            sampler.set_timesteps(int(steps), device="cpu")
            stride = sampler.config.num_train_timesteps // sampler.num_inference_steps
            rows = []
            for timestep in sampler.timesteps:
                previous = int(timestep) - stride
                abar = sampler.alphas_cumprod[timestep]
                abar_prev = sampler.alphas_cumprod[previous] if previous >= 0 else sampler.final_alpha_cumprod
                rows.append(tuple(x.to(device) for x in (
                    timestep, abar ** 0.5, (1 - abar) ** 0.5, abar_prev ** 0.5, (1 - abar_prev) ** 0.5)))
            cache[key] = rows
        return cache[key]
