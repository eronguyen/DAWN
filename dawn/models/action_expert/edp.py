"""The action expert: EnhancedDiffusionPolicy (EDP), an EDM diffusion policy that reads the
motion the director predicts.

    encoder   [text | observation | motion | proprio] tokens -> context (bidirectional
              self-attention; every group has a type embedding)
                text         the CLIP tokens of the instruction
                observation  the DINO tokens of the observation
                motion       by `motion_input`:
                    dino         DINO tokens of the motion image (the observation's positions)
                    latent       the VAE latents [observation | motion] (8 channels,
                                 pixel-aligned) in 2 x 2 patches with their own positions; the
                                 director's latent is read directly, never decoded
                    observation  no motion (ablation): the observation's latent alone (4
                                 channels), patched like latent; the director is never run
                proprio      one token
    decoder   the noisy action chunk (learned step positions): self-attention, cross-attention
              to the context, MLP; every block is modulated by the noise level (AdaLN)

Two zero-initialised embeddings on the motion tokens (latent input) tell the expert how much
to trust them; an expert without them loads into one with them and acts the same:

    motion_levels   the motion latent may be noised along the director's schedule (t = 0
                    clean ... 999 pure noise = no motion); the expert reads t
    motion_sources  where the motion comes from: 0 the oracle (RAFT), 1 the director (needs
                    motion_levels)

Training draws one motion per sample (arch/dawn.py `sample_levels`): no motion (t = 999) for
`level_null`, the clean oracle motion (t = 0) for `level_clean`, the director's motion
sampled online (t = 0, source 1) for `predicted_frac` (motion_sources), the rest the oracle
motion partly noised, t = 1000 u^level_power. `motion_input: observation` reads no motion,
so levels and sources do not apply to it.

Objective (`objective`), scored over the real (not padded) steps:
    edm   (default) Karras et al. 2022: D(x; sigma) = c_skip x + c_out F(c_in x, sigma) with
          sigma_data 0.5; training sigma ~ log-logistic(log sigma_data, 0.5) truncated to
          [sigma_min, sigma_max]; sampling DPM-Solver-1 over exponentially spaced sigmas
    flow  flow matching on the straight path x = (1 - s) a + s noise,
          the network predicts the velocity noise - a; training timesteps shifted by
          `flow_shift` (5) with that shift's weight (common/flow_matching.py); the output
          layer starts at zero; sampling Euler from s = 1 at `flow_shift`

The decoder's H tokens are the H action steps. `SmileActionExpert` (smile.py) subclasses this
to denoise B-spline coefficients of the chunk instead: it overrides `loss` and `sample`.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from dawn.models.common.flow_matching import FlowMatching, euler_sigmas

TEXT, OBSERVATION, MOTION, PROPRIO = range(4)
MOTION_INPUTS = ("dino", "latent", "observation")
OBJECTIVES = ("edm", "flow")


def sinusoidal(x, dim):
    half = dim // 2
    frequencies = torch.exp(torch.arange(half, device=x.device) * -(math.log(10000) / (half - 1)))
    angles = x.float()[:, None] * frequencies[None]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class Attention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.query, self.key, self.value = (nn.Linear(dim, dim) for _ in range(3))
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, context=None):
        context = x if context is None else context
        batch, length, dim = x.shape

        def split(t):
            return t.view(batch, -1, self.heads, dim // self.heads).transpose(1, 2)

        y = F.scaled_dot_product_attention(split(self.query(x)), split(self.key(context)),
                                           split(self.value(context)),
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(batch, length, dim))


class Block(nn.Module):
    """Pre-norm block: self-attention, (cross-attention), MLP; with `modulated`, the
    self-attention and MLP branches are shifted, scaled and gated by the noise embedding."""

    def __init__(self, dim, heads, attn_dropout, resid_dropout, mlp_dropout, cross=False,
                 modulated=False):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, bias=False), nn.LayerNorm(dim, bias=False)
        self.attention = Attention(dim, heads, attn_dropout)
        self.cross = Attention(dim, heads, attn_dropout) if cross else None
        self.norm_cross = nn.LayerNorm(dim) if cross else None
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim, bias=False), nn.GELU(),
                                 nn.Linear(4 * dim, dim, bias=False), nn.Dropout(mlp_dropout))
        self.drop = nn.Dropout(resid_dropout)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim)) if modulated else None

    def forward(self, x, context=None, condition=None):
        if self.modulation is None:
            shift_a = scale_a = shift_m = scale_m = 0.0
            gate_a = gate_m = 1.0
        else:
            shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = \
                self.modulation(condition).chunk(6, dim=-1)
        x = x + gate_a * self.drop(self.attention(self.norm1(x) * (1 + scale_a) + shift_a))
        if self.cross is not None:
            x = x + self.drop(self.cross(self.norm_cross(x), context))
        return x + gate_m * self.mlp(self.norm2(x) * (1 + scale_m) + shift_m)


class EnhancedDiffusionPolicy(nn.Module):
    def __init__(self, action_dim=7, horizon=10, proprio_dim=8, text_dim=768, token_dim=768,
                 num_image_tokens=50, dim=768, heads=8, encoder_layers=4, decoder_layers=4,
                 attn_dropout=0.3, resid_dropout=0.1, mlp_dropout=0.05, sigma_data=0.5,
                 sigma_min=1e-3, sigma_max=80.0, motion_input="dino", latent_channels=8,
                 latent_grid=(32, 64), patch=2, motion_levels=False, level_null=0.15,
                 level_clean=0.35, level_power=2.0, motion_sources=False, predicted_frac=0.0,
                 objective="edm", flow_shift=5.0):
        super().__init__()
        if motion_input not in MOTION_INPUTS:
            raise ValueError(f"motion_input in {MOTION_INPUTS}, got {motion_input!r}")
        if objective not in OBJECTIVES:
            raise ValueError(f"objective in {OBJECTIVES}, got {objective!r}")
        self.objective, self.flow_shift = objective, float(flow_shift)
        self.schedule = FlowMatching(flow_shift) if objective == "flow" else None
        if motion_input == "observation":      # no motion: nothing to level or tag
            motion_levels = motion_sources = False
        if motion_levels and motion_input != "latent":
            raise ValueError("motion_levels needs motion_input latent")
        if motion_sources and not motion_levels:
            raise ValueError("motion_sources needs motion_levels")
        self.motion_input = motion_input
        self.motion_levels, self.motion_sources = bool(motion_levels), bool(motion_sources)
        self.level_null, self.level_clean = float(level_null), float(level_clean)
        self.level_power, self.predicted_frac = float(level_power), float(predicted_frac)
        shares = self.level_null + self.level_clean + (self.predicted_frac if self.motion_sources else 0.0)
        if self.motion_levels and shares > 1.0 + 1e-6:
            raise ValueError(f"level_null + level_clean + predicted_frac = {shares} > 1")
        self.action_dim, self.horizon, self.dim = int(action_dim), int(horizon), dim
        self.sigma_data, self.sigma_min, self.sigma_max = float(sigma_data), float(sigma_min), float(sigma_max)

        self.text_in = nn.Sequential(nn.Linear(text_dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.observation_in = nn.Linear(token_dim, dim)
        if motion_input == "dino":
            self.motion_in = nn.Linear(token_dim, dim)
        else:
            height, width = (int(s) for s in latent_grid)
            if height % patch or width % patch:
                raise ValueError(f"latent grid {latent_grid} not divisible by patch {patch}")
            self.motion_in = nn.Conv2d(latent_channels, dim, patch, patch)
            self.motion_position = nn.Parameter(torch.zeros((height // patch) * (width // patch), dim))
        self.proprio_in = nn.Sequential(nn.Linear(proprio_dim, 2 * dim), nn.Mish(), nn.Linear(2 * dim, dim))
        if self.motion_levels:
            self.level_embed = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        if self.motion_sources:
            self.source_embed = nn.Embedding(2, dim)
        self.token_type = nn.Parameter(torch.zeros(4, dim))
        self.image_position = nn.Parameter(torch.zeros(num_image_tokens, dim))
        layer = dict(heads=heads, attn_dropout=attn_dropout, resid_dropout=resid_dropout,
                     mlp_dropout=mlp_dropout)
        self.encoder = nn.ModuleList(Block(dim, **layer) for _ in range(encoder_layers))
        self.encoder_norm = nn.LayerNorm(dim, bias=False)
        self.sigma_embed = nn.Sequential(nn.Linear(dim, 2 * dim), nn.Mish(), nn.Linear(2 * dim, dim))
        self.action_in = nn.Linear(action_dim, dim)
        self.action_position = nn.Parameter(torch.zeros(horizon, dim))
        self.decoder = nn.ModuleList(Block(dim, cross=True, modulated=True, **layer)
                                     for _ in range(decoder_layers))
        self.decoder_norm = nn.LayerNorm(dim, bias=False)
        self.action_out = nn.Linear(dim, action_dim)

        self.apply(self._init)
        for table in (self.token_type, self.image_position, self.action_position,
                      getattr(self, "motion_position", None)):
            if table is not None:
                nn.init.normal_(table, std=0.02)
        if self.motion_levels:             # starts as the expert without levels
            nn.init.zeros_(self.level_embed[-1].weight)
            nn.init.zeros_(self.level_embed[-1].bias)
        if self.motion_sources:            # starts as the expert without sources
            nn.init.zeros_(self.source_embed.weight)
        if objective == "flow":            # the velocity starts at zero
            nn.init.zeros_(self.action_out.weight)
            nn.init.zeros_(self.action_out.bias)

    @staticmethod
    def _init(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------ network
    def encode(self, text, observation_tokens, motion, proprio, level=None, source=None):
        """text [B, L, text_dim], observation tokens [B, N, token_dim] (DINO), motion: DINO
        tokens [B, N, token_dim] (dino) or latents [B, C, h, w], proprio [B, proprio_dim];
        level: the motion's noise timestep [B] (motion_levels; None: 0, clean); source [B]:
        0 oracle, 1 director (motion_sources; None: 0) -> context [B, L + N + M + 1, dim]."""
        dtype = self.action_in.weight.dtype
        if self.motion_input == "dino":
            motion = self.motion_in(motion.to(dtype)) + self.image_position
        else:
            motion = self.motion_in(motion.to(dtype)).flatten(2).transpose(1, 2) + self.motion_position
        if self.motion_levels:
            if level is None:
                level = torch.zeros(motion.shape[0], device=motion.device)
            motion = motion + self.level_embed(sinusoidal(level, self.dim).to(dtype))[:, None]
        if self.motion_sources:
            if source is None:
                source = torch.zeros(motion.shape[0], dtype=torch.long, device=motion.device)
            motion = motion + self.source_embed(source.long()).to(dtype)[:, None]
        x = torch.cat([
            self.text_in(text.to(dtype)) + self.token_type[TEXT],
            self.observation_in(observation_tokens.to(dtype)) + self.image_position + self.token_type[OBSERVATION],
            motion + self.token_type[MOTION],
            self.proprio_in(proprio.to(dtype))[:, None] + self.token_type[PROPRIO],
        ], dim=1)
        for block in self.encoder:
            x = block(x)
        return self.encoder_norm(x)

    def network(self, context, action, sigma):
        """edm: F(c_in x, sigma), `action` already scaled by c_in, sigma [B]; flow: the
        velocity at noise level sigma [B] in [0, 1]."""
        level = sigma.log() / 4 if self.objective == "edm" else sigma * 1000.0
        condition = self.sigma_embed(sinusoidal(level, self.dim).to(context.dtype))[:, None]
        x = self.action_in(action.to(context.dtype)) + self.action_position[: action.shape[1]]
        for block in self.decoder:
            x = block(x, context, condition)
        return self.action_out(self.decoder_norm(x))

    def scalings(self, sigma):
        """(c_skip, c_out, c_in), each [B, 1, 1]."""
        sigma = sigma.float()[:, None, None]
        total = sigma**2 + self.sigma_data**2
        return self.sigma_data**2 / total, sigma * self.sigma_data / total.sqrt(), 1 / total.sqrt()

    def denoise(self, context, action, sigma):
        """D(x; sigma): the denoised chunk."""
        c_skip, c_out, c_in = self.scalings(sigma)
        return c_skip * action + c_out * self.network(context, action * c_in, sigma).float()

    # ------------------------------------------------------------------ training
    def sample_sigma(self, batch, device):
        """Log-logistic(loc log sigma_data, scale 0.5), truncated to [sigma_min, sigma_max]."""
        loc, scale = math.log(self.sigma_data), 0.5
        low, high = (torch.tensor(math.log(v) - loc, device=device, dtype=torch.float64).div(scale).sigmoid()
                     for v in (self.sigma_min, self.sigma_max))
        u = torch.rand(batch, device=device, dtype=torch.float64) * (high - low) + low
        return u.logit().mul(scale).add(loc).exp().float()

    def loss(self, context, action, is_pad):
        """The objective's loss of the clean chunk [B, H, A]; is_pad bool [B, H] (padded steps
        are not scored)."""
        action = action.float()
        if self.objective == "flow":
            return self._flow_loss(context, action, is_pad)
        sigma = self.sample_sigma(action.shape[0], action.device)
        c_skip, c_out, c_in = self.scalings(sigma)
        noisy = action + torch.randn_like(action) * sigma[:, None, None]
        target = (action - c_skip * noisy) / c_out
        per_step = (self.network(context, noisy * c_in, sigma).float() - target).pow(2).mean(2)
        valid = (~is_pad).to(per_step.dtype)
        return ((per_step * valid).sum(1) / valid.sum(1).clamp(min=1.0)).mean()

    def _flow_loss(self, context, action, is_pad):
        """The flow-matching loss: velocity MSE per step over the real steps, schedule-weighted."""
        noise = torch.randn_like(action)
        timestep = self.schedule.sample_training_t(action.shape[0], action.device)
        noisy = self.schedule.add_noise(action, noise, timestep)
        predicted = self.network(context, noisy, timestep / 1000.0).float()
        per_step = (predicted - (noise - action)).pow(2).mean(2)
        valid = (~is_pad).to(per_step.dtype)
        per_sample = (per_step * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        weight = self.schedule.training_weight(timestep).to(per_sample.device, per_sample.dtype)
        return (per_sample * weight).mean()

    # ------------------------------------------------------------------ sampling
    def sigmas(self, steps, device):
        """Exponentially spaced sigma_max -> sigma_min, then 0: `steps + 1` values."""
        sigmas = torch.linspace(math.log(self.sigma_max), math.log(self.sigma_min), steps,
                                device=device).exp()
        return torch.cat([sigmas, sigmas.new_zeros(1)])

    @torch.no_grad()
    def sample(self, context, noise, steps=10, uncond_context=None, guidance=1.0):
        """DPM-Solver-1 from noise [B, H, A] (unit variance; scaled to sigma_max here) -> the
        action chunk [B, H, A]. With `uncond_context` (the no-motion context) and guidance w:
        D = D_uncond + w (D_cond - D_uncond) at every step. flow: Euler at `flow_shift` from
        the unscaled noise, guidance on the velocity."""
        guided = uncond_context is not None and guidance != 1.0
        if self.objective == "flow":
            x = noise.float()
            ones = x.new_ones(x.shape[0])
            sigmas = euler_sigmas(steps, self.flow_shift, noise.device)
            for now, later in zip(sigmas[:-1], sigmas[1:]):
                velocity = self.network(context, x, now * ones).float()
                if guided:
                    base = self.network(uncond_context, x, now * ones).float()
                    velocity = base + guidance * (velocity - base)
                x = x + velocity * (later - now)
            return x
        sigmas = self.sigmas(steps, noise.device)
        x = noise.float() * self.sigma_max
        ones = x.new_ones(x.shape[0])
        last = len(sigmas) - 2              # the step to sigma 0 (by index: no host sync, so
        for i, (now, later) in enumerate(zip(sigmas[:-1], sigmas[1:])):   # CUDA-graph safe)
            denoised = self.denoise(context, x, now * ones)
            if guided:
                base = self.denoise(uncond_context, x, now * ones)
                denoised = base + guidance * (denoised - base)
            x = denoised if i == last else (later / now) * x + (1 - later / now) * denoised
        return x
