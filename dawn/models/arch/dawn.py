"""DAWN: motion first, then action. One module, `Dawn`: the motion director, the action
expert and the frozen DINO encoder; how they meet (`sample`, what the policy runs), and how
they train (`training_loss`), validate (`validation_sample`) and are saved (`policy_state`).


    observation ──DINO──► observation tokens
         │                       │
         ▼                       ▼
    motion director (SD1.5 UNet): observation + text ──► motion latent
                                                              │
                 expert motion_input = dino:    decode ─► motion image ─► DINO tokens
                                       latent:  [observation latent | motion latent]
                                       observation: the observation latent alone (ablation:
                                                    no motion, the director is never run)
                                                              ▼
    action expert (EDP): [text | observation tokens | motion | proprio] ──► action chunk

The two modules meet only through the motion, and the director never sees the action, so
they train separately: the director on the RAFT flow, the expert on the RAFT
flow ("estimated") or on the director's own prediction ("predicted": what the policy feeds
it). "The motion" below is what the expert reads: the motion image (dino) or the scaled
motion latent (latent).

Motion levels (expert motion_levels): the motion latent may be noised along the director's
schedule, z_t = sqrt(abar_t) z + sqrt(1 - abar_t) eps (zero terminal SNR: t = 999 is pure
noise, i.e. no motion). `sample(motion_level=t)`: t = 0 the motion as is; 0 < t < 999 the
motion re-noised to t (trusted less); t >= 999 pure noise, the director is not run.
`motion_guidance` w != 1: classifier-free guidance of the action against the no-motion
context.

Training. One run trains one of the two modules (`configure`; presets in configs):

    train   director   the motion director: its diffusion loss on the observation's flow
                       (RAFT on the dataset's frame pair, as the HSV image of pixel_motion/)
            expert     the action expert (the director frozen): EDM loss of the action chunk
    motion  estimated  the expert reads the RAFT flow (stage 2; stage 3 with motion_sources:
                       a share of the samples get the director's motion, sampled online)
            predicted  the expert reads the director's prediction for every sample

The observation is the main and the wrist view, side by side (data.layout pair, 256 x 512:
SD1.5 latents 32 x 64, DINO at 224 x 448) or one above the other (stack, 512 x 256).
The text is the CLIP cache; proprio enters the expert as one token.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch import nn

from dawn.models.encoder.dino import DINO, DinoEncoder
from dawn.models.common.images import fit_image
from dawn.models.motion_director.sd15 import SD15

NULL_LEVEL = 999        # the motion level that is pure noise: no motion
TRAIN = ("director", "expert")
MOTION = ("estimated", "predicted")


ACTION_DIM, PROPRIO_DIM = 7, 8
FORMAT = "dawn_state_dict"      # config.json `format` of an export

# The inference contract of an export (dawn/policy.py); `export_config` adds the run's keys:
# the sampler's settings and the director's and the expert's configs (`_target_` + options).
EXPORT = {
    "benchmark": "calvin", "action_dim": ACTION_DIM, "proprio_dim": PROPRIO_DIM,
    "proprio_indices": list(range(6, 14)), "replan_steps": 10, "ep_len": 360,
    "num_sequences": 1000, "sequence_length": 5, "flow_mag_norm": 64.0,
    "image_view": "center_crop_0.95_resize",
    "action_noise_rng": "numpy.default_rng(PCG64).standard_normal(shape).astype(float32)",
    "normalization": "minmax", "state_clip": [-5, 5], "binarize_gripper": True,
    "dtype": "bfloat16", "online_text_encoding": True,
    "format": FORMAT, "target": "flow",
    "text_len": 77,
}
SETTINGS = ("train", "motion", "director_steps", "guidance", "cfg_dropout", "motion_level",
            "motion_guidance")          # Dawn.configure


def observation_size(image_size=256, layout="pair"):
    """(height, width) of the observation: `image_size` is the side of a view; the pair puts
    the two side by side, the stack one above the other."""
    from dawn.data.common.layout import observation_shape

    return observation_shape(image_size, layout)


def image_shape(size):
    """A side or (height, width) -> (height, width)."""
    if isinstance(size, int):
        return (size, size)
    height, width = size
    return (int(height), int(width))


def dino_size(image_size):
    """DINO's input: 224 high, the observation's aspect."""
    height, width = image_shape(image_size)
    return (224, round(224 * width / height))


DIRECTOR = {"_target_": "dawn.models.motion_director.sd15.SD15Director.from_pretrained", "path": SD15}
EXPERT = {"_target_": "dawn.models.action_expert.edp.EnhancedDiffusionPolicy"}


def build_expert(action_dim, action_horizon, proprio_dim, image_size, image_encoder, director,
                 expert=None):
    """The action expert of a run config or of an export (`expert`: `_target_` + its options,
    configs/model/expert), instantiated by Hydra with what follows from the image size, the
    image encoder and the director (text width, latent shape)."""
    from hydra.utils import instantiate

    height, width = image_shape(image_size)
    scale = director.downsample
    options = dict(EXPERT, **(expert or {}))
    # latent: [observation | motion] latents; observation (the no-motion ablation): one group
    groups = 1 if options.get("motion_input") == "observation" else 2
    return instantiate(
        options, action_dim, action_horizon, proprio_dim, text_dim=director.text_dim,
        token_dim=image_encoder.dim, num_image_tokens=image_encoder.num_tokens,
        latent_grid=(height // scale, width // scale),
        latent_channels=groups * director.latent_channels, _convert_="all")


def check_proprio_width(expert_state, expert):
    """An export's expert reads as many proprio columns as the run's (`data.proprio`): its
    `proprio_in` input width, else a clear error (not a size mismatch inside load_state_dict)."""
    key = "proprio_in.0.weight"
    if key not in expert_state or not hasattr(expert, "proprio_in"):
        return
    stored, wanted = int(expert_state[key].shape[1]), int(expert.proprio_in[0].in_features)
    if stored != wanted:
        hint = "data.proprio=null (the 8 stored columns)" if stored == 8 else \
            f"data.proprio=[...] with the export's {stored} columns (its config.json proprio_indices)"
        raise ValueError(f"the export's expert reads {stored} proprio columns, this run's "
                         f"{wanted} (data.proprio); pass {hint}")


def proprio_contract(data):
    """proprio_indices / proprio_dim of an export: the data's `proprio` columns, if set."""
    columns = data.get("proprio")
    if columns is None:
        return {}
    return {"proprio_indices": [int(i) for i in columns], "proprio_dim": len(columns)}


def export_config(cfg):
    """config.json of an export, from the run config (model, data, val sections)."""
    from omegaconf import OmegaConf

    model, data = cfg.model, cfg.data
    return dict(
        EXPORT, image_size=int(data.image_size),
        num_inference_steps=int(cfg.val.num_inference_steps),
        action_horizon=int(data.action_horizon), action_offset=int(data.action_offset),
        layout=str(data.layout), flow_k=int(data.k), **proprio_contract(data),
        text_encoder=str(model.clip), dino=str(model.dino),
        director=OmegaConf.to_container(model.director, resolve=True),
        director_steps=int(model.director_steps), guidance=float(model.guidance),
        motion_level=int(model.motion_level), motion_guidance=float(model.motion_guidance),
        expert=OmegaConf.to_container(model.expert, resolve=True))


class Dawn(nn.Module):
    def __init__(self, director, expert, image_encoder, *, image_size=256, device=None, **settings):
        """`settings`: `configure`'s (training and validation; the policy needs none).
        `device`: where to move the model, if given."""
        super().__init__()
        self.director = director            # motion_director/sd15.py
        self.expert = expert                # action_expert/edp.py (or smile.py)
        self.image_encoder = image_encoder  # encoder/dino.py, frozen
        if expert.motion_levels:
            # on the device (no host copy per call: CUDA-graph safe); not in any state dict
            self.register_buffer("alphas_cumprod", director.schedule.alphas_cumprod.float().clone(),
                                 persistent=False)
        self.image_size = image_shape(image_size)
        self._val_cache = {}    # validation: RAFT's truth and the frozen director's motion, per batch
        self.configure(**settings)
        if device is not None:
            self.to(torch.device(device))

    @property
    def device(self):
        return next(self.parameters()).device

    @classmethod
    def from_pretrained(cls, director=None, *, dino=DINO, clip=None, proprio_dim=PROPRIO_DIM,
                        action_dim=ACTION_DIM, action_horizon=10, image_size=256, layout="pair",
                        expert=None, proprio=None, **kwargs):
        """The `_target_` of configs/model/dawn.yaml. `director`, `expert`: their configs
        (`_target_` + options), instantiated by Hydra here, as the expert's shape follows from
        the director and the image encoder. `image_size`, `layout`: the data's (the side of a
        view and how the views are arranged, `observation_size`). `clip` names the text encoder of the cache (for
        the export; text enters as cached states). kwargs: device and `configure`'s settings.
        `proprio`: the data's proprio columns (then proprio_dim = their number)."""
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        def plain(config):
            return OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else config

        if proprio is not None:
            proprio_dim = len(proprio)
        image_size = observation_size(image_size, layout)
        image_encoder = DinoEncoder.from_pretrained(dino, size=dino_size(image_size))
        director = instantiate(dict(plain(director) or DIRECTOR), image_token_dim=image_encoder.dim)
        action_expert = build_expert(action_dim, action_horizon, proprio_dim, image_size,
                                     image_encoder, director, plain(expert))
        return cls(director, action_expert, image_encoder, image_size=image_size, **kwargs)

    def compile_parts(self, mode=None):
        """torch.compile (train.compile, train.compile_mode) in place, so the state-dict keys
        stay: the module this run trains, and the frozen VAE encoder and RAFT that make the
        expert's motion."""
        options = {} if mode in (None, "", "default") else {"mode": str(mode)}
        self.__dict__["_compile"] = options
        if self.train_part == "director":
            self.director.compile(**options)
            return ["director"]
        self.expert.compile(**options)
        parts = ["expert"]
        if self.uses_motion and self.motion == "estimated":
            self.director.vae.encoder.compile(**options)     # the flow image's latent
            parts += ["vae encoder", "raft"]        # RAFT when first built (estimator.py)
        return parts

    def configure(self, train="director", motion="estimated", director_steps=10, guidance=1.0,
                  cfg_dropout=0.1, motion_level=0, motion_guidance=1.0):
        """train / motion: see the module docstring. director_steps, guidance: DDIM steps and
        CFG of the director's motion wherever it is sampled. motion_level, motion_guidance:
        validation's sampling with motion levels (`sample`)."""
        if train not in TRAIN or motion not in MOTION:
            raise ValueError(f"train in {TRAIN}, motion in {MOTION}")
        self.train_part, self.motion = train, motion
        self.director_steps, self.guidance = int(director_steps), float(guidance)
        self.motion_level, self.motion_guidance = int(motion_level), float(motion_guidance)
        self.director.cfg_dropout = float(cfg_dropout)
        return self

    @property
    def network(self):
        """The module whose train / eval modes validation saves and restores."""
        return self

    @property
    def panel_labels(self):
        """Names of the validation panels (dawn/validation.py `sample_panels`)."""
        return {"input": "observation", "target": "true flow (RAFT)",
                "target_prediction": f"director's flow (DDIM {self.director_steps} steps)"}

    def trained_modules(self):
        return self.director.trainable() if self.train_part == "director" else [self.expert]

    def trainable_parameters(self):
        """Training mode for the part being trained, everything else frozen and in eval."""
        self.eval().requires_grad_(False)
        if self.train_part == "expert" and self.expert.motion_sources:
            # the frozen director samples online under bf16 autocast: hold its weights in
            # bf16 so autocast does not re-cast them at every DDIM step
            self.director.unet.to(torch.bfloat16)
            self.director.image_proj.to(torch.bfloat16)
        modules = self.trained_modules()
        for module in modules:
            module.train().requires_grad_(True)
        return [p for module in modules for p in module.parameters()]

    # ------------------------------------------------------------------ inference
    @property
    def motion_levels(self):
        return self.expert.motion_levels

    @property
    def reads_latent(self):
        """The expert reads VAE latents (latent, or observation: the observation's alone)."""
        return self.expert.motion_input in ("latent", "observation")

    @property
    def uses_motion(self):
        """False for motion_input observation: the director is never run nor read."""
        return self.expert.motion_input != "observation"

    def observe(self, images):
        """Images [B, 3, H, W] in [-1, 1] -> DINO tokens [B, N, D]."""
        return self.image_encoder(images)

    def motion_from_image(self, image):
        """A motion image (e.g. the RAFT flow) [B, 3, H, W] in [-1, 1] -> the motion."""
        return self.director.encode(image) if self.reads_latent else image

    def motion_image(self, motion):
        """The motion -> its image [B, 3, H, W] in [-1, 1] (panels, the policy's videos)."""
        return self.director.decode(motion) if self.reads_latent else motion

    def corrupt(self, motion, level, noise):
        """The motion latent [B, C, h, w] noised to timestep `level` [B] (long) with `noise`."""
        abar = self.alphas_cumprod[level.long()].to(motion.dtype)[:, None, None, None]
        return abar.sqrt() * motion + (1 - abar).sqrt() * noise.to(motion.dtype)

    def predict_motion(self, observation, text, observation_tokens, noise, *, steps=10, guidance=1.0,
                       observation_latent=None):
        """The director's motion from latent noise [B, 4, H/8, W/8]; `observation_latent`:
        the observation's unscaled latent, if at hand."""
        return self.director.sample(observation, text, observation_tokens, noise, steps=steps,
                                    guidance=guidance, decode=not self.reads_latent,
                                    observation_latent=observation_latent)

    def context(self, text, observation_tokens, motion, proprio, observation,
                observation_latent=None, level=None, source=None):
        """What the action expert reads. `observation_latent`: scaled, if precomputed (latent
        input); `level` / `source` [B]: the motion's noise timestep and origin (action_expert/edp.py)."""
        if self.reads_latent:
            if observation_latent is None:
                observation_latent = self.director.encode(observation)
            parts = [observation_latent.float()] + ([motion.float()] if self.uses_motion else [])
            motion = torch.cat(parts, dim=1)
        else:
            motion = self.observe(motion)
        return self.expert.encode(text, observation_tokens, motion, proprio, level=level,
                                  source=source)

    @torch.no_grad()
    def sample(self, observation, text, proprio, action_noise, *, motion=None, motion_noise=None,
               steps=10, director_steps=10, guidance=1.0, return_image=True, motion_level=0,
               motion_guidance=1.0, level_noise=None, motion_latent=None):
        """The policy's sampler. observation [B, 3, H, W] in [-1, 1], text [B, 77, 768] (CLIP),
        proprio [B, P], action_noise [B, T, A]. The motion, in this order: none (motion_input
        observation); pure noise (motion_level >= 999); `motion_latent`, the director's motion
        already sampled; the director's, from motion_noise [B, 4, H/8, W/8]; or a given
        `motion` image (the oracle's). motion_level / motion_guidance / level_noise (the noise
        of the re-noising and of the no-motion context; default motion_noise): see the module
        docstring. Returns (action chunk [B, T, A], motion image or None)."""
        tokens = self.observe(observation)
        batch, levels = observation.shape[0], self.motion_levels
        motion_level = int(motion_level) if levels else 0
        if levels and level_noise is None:
            level_noise = motion_noise
        from_director = False
        if not self.uses_motion:
            motion = None
        elif motion_level >= NULL_LEVEL:
            motion = level_noise.float()
        elif motion_latent is not None and self.reads_latent:
            motion, from_director = motion_latent, True
        elif motion is None:
            motion = self.predict_motion(observation, text, tokens, motion_noise,
                                         steps=director_steps, guidance=guidance)
            from_director = True
        else:
            motion = self.motion_from_image(motion)
        level = observation_latent = uncond = None
        if levels:
            level = torch.full((batch,), min(motion_level, NULL_LEVEL), device=observation.device,
                               dtype=torch.long)
            if 0 < motion_level < NULL_LEVEL:
                motion = self.corrupt(motion.float(), level, level_noise)
            observation_latent = self.director.encode(observation)   # once, for both contexts
        source = torch.full((batch,), int(from_director), device=observation.device, dtype=torch.long)
        context = self.context(text, tokens, motion, proprio, observation,
                               observation_latent=observation_latent, level=level, source=source)
        if levels and float(motion_guidance) != 1.0:
            uncond = self.context(text, tokens, level_noise.float(), proprio, observation,
                                  observation_latent=observation_latent,
                                  level=torch.full_like(level, NULL_LEVEL))
        action = self.expert.sample(context, action_noise, steps=steps, uncond_context=uncond,
                                    guidance=float(motion_guidance))
        image = self.motion_image(motion) if return_image and motion is not None else None
        return action, image

    # ------------------------------------------------------------------ the trainer's hooks
    def initialize(self, cfg):
        """A run's start (a resumed run's too: its checkpoint holds only what it trains, and
        is loaded after this): `init` (an export: director and expert), `init_director` (the
        director of an export, the expert starts new), then `init_expert` (the expert of
        another export: the two train in separate runs). A module that `init_director` /
        `init_expert` supplies is not read from `init` (its expert may not even fit: a stage-1
        export's expert is the default one). Returns log lines."""
        messages = []
        whole = tuple(part for part, own in (("director", cfg.get("init_director")),
                                             ("expert", cfg.get("init_expert"))) if not own)
        for path, parts in ((cfg.get("init"), whole),
                            (cfg.get("init_director"), ("director",)),
                            (cfg.get("init_expert"), ("expert",))):
            if path and parts:
                self.load_export(torch.load(Path(path) / "model.pth", map_location="cpu",
                                            weights_only=True), parts=parts)
                messages.append(f"{' + '.join(parts)} initialized from {path}")
        return messages

    @torch.no_grad()
    def evaluate(self, dataset, val, extra=(), images=False):
        """Validation on held-out windows: the training loss, the sampler's action error, the
        director's flow metrics and (`images`) observation | true flow | predicted flow panels.
        `val`: the config's section; `extra`: [(name, dataset)], logged as eval_<name>/*."""
        from dawn.validation import validate

        common = dict(count=int(val.samples), steps=int(val.num_inference_steps),
                      metric_count=int(val.metric_samples) or None,
                      batch_size=int(val.batch_size), balance=str(val.balance))
        payload = validate(self, dataset, images=images, **common)
        for name, other in extra:
            result = validate(self, other, images=images, **common)
            payload.update({key.replace("eval/", f"eval_{name}/", 1): value
                            for key, value in result.items()})
        if self.motion_levels:
            # motion levels: the same samples and seeds with no motion (t = 999, no director)
            # and with the director's predicted motion (t = 0); the sampler's metrics only
            saved = (self.motion, self.motion_level)
            try:
                for name, motion, level in (("none", "estimated", 999), ("pred", "predicted", 0)):
                    self.motion, self.motion_level = motion, level
                    result = validate(self, dataset, images=False, losses=False, **common)
                    for key, value in result.items():
                        if key not in ("eval/samples", "eval/tasks"):
                            payload[f"{key}_{name}"] = value
            finally:
                self.motion, self.motion_level = saved
        return payload

    def export(self, directory, cfg, ema=None):
        """The policy (dawn/policy.py): model.pth (`policy_state`) and config.json (the
        inference contract, `export_config`)."""
        directory = Path(directory)
        temporary = directory / "model.pth.partial"
        torch.save(self.policy_state(ema), temporary)
        os.replace(temporary, directory / "model.pth")
        (directory / "config.json").write_text(json.dumps(export_config(cfg), indent=2) + "\n")

    # ------------------------------------------------------------------ checkpoints
    def _groups(self):
        """Saved groups: the director without its (pretrained, frozen) VAE, the expert."""
        director = {k: v for k, v in self.director.state_dict().items() if not k.startswith("vae.")}
        return {"director": director, "expert": self.expert.state_dict()}

    def save_checkpoint(self, path, step=None):
        """A training checkpoint's weights: the group this run trains (fp32). The frozen one
        is not saved: a resumed run gets it as a fresh run does (pretrained, `initialize`)."""
        temporary = Path(f"{path}.partial")
        torch.save({self.train_part: self._groups()[self.train_part], "step": step}, temporary)
        os.replace(temporary, path)

    def load_checkpoint(self, path):
        """The trained group of `save_checkpoint`, exactly (no key may be missing)."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        if self.train_part not in state:
            raise ValueError(f"{path} holds {sorted(set(state) - {'step'})}, this run trains "
                             f"the {self.train_part}")
        result = getattr(self, self.train_part).load_state_dict(state[self.train_part], strict=False)
        if result.unexpected_keys or any(not k.startswith("vae.") for k in result.missing_keys):
            raise ValueError(f"checkpoint {path} does not match the {self.train_part}: {result}")

    def policy_state(self, ema=None):
        """The export (dawn/policy.py): bf16 weights of both groups, taken from `ema` (name ->
        tensor, names of this module's parameters) where it has them. The SMILE codec's statistics (expert
        `smile.*` buffers) keep their own dtype."""
        ema = ema or {}
        result, names = {}, set()
        for group, state in self._groups().items():
            result[group] = {}
            for key, value in state.items():
                value = ema.get(f"{group}.{key}", value)
                dtype = value.dtype if key.startswith("smile.") else torch.bfloat16
                result[group][key] = value.detach().to("cpu", dtype).contiguous()
            names |= {f"{group}.{key}" for key in state}
        missing = set(ema) - names
        if missing:
            raise ValueError(f"EMA keys without a module parameter: {sorted(missing)[:8]}")
        return result

    def load_export(self, state, parts=("director", "expert")):
        """Start from an export (`init=`; `init_expert=` takes the expert of another): the
        groups in `parts`; the VAE stays pretrained. An expert without motion levels / sources
        / SMILE initialises one with them: their embeddings stay at their zero init, the
        codec's coefficient statistics start fresh."""
        if "director" in parts:
            result = self.director.load_state_dict(state["director"], strict=False)
            if result.unexpected_keys or any(not k.startswith("vae.") for k in result.missing_keys):
                raise ValueError(f"director export mismatch: {result}")
        if "expert" in parts:
            check_proprio_width(state["expert"], self.expert)
            result = self.expert.load_state_dict(state["expert"], strict=False)
            optional = ("level_embed.", "source_embed.", "smile.")
            if result.unexpected_keys or any(not k.startswith(optional) for k in result.missing_keys):
                raise ValueError(f"expert export mismatch: {result}")

    # ------------------------------------------------------------------ inputs
    def observation(self, sample):
        """The observation (sample["video"] [B, 3, 1, H, W]) at `image_size`, in [-1, 1]."""
        video = sample["video"][:, :, 0]
        height, width = video.shape[-2:]
        if abs(width / height - self.image_size[1] / self.image_size[0]) > 0.05:
            raise ValueError(f"observation {height}x{width} vs image_size {self.image_size}: "
                             "data.image_size / data.layout differ from the model's")
        return fit_image(video.float(), self.image_size)

    def target_image(self, sample):
        """The observation's true flow image [B, 3, H, W] in [-1, 1] at `image_size`: RAFT on
        the batch's frame pair (pixel_motion/estimator.py; the estimator is cached there)."""
        from dawn.models.pixel_motion.estimator import flow_target

        return fit_image(flow_target(self, sample).float(), self.image_size)

    def motion_noise(self, batch, generator=None):
        height, width = self.image_size
        director = self.director
        scale = director.downsample
        return torch.randn((batch, director.latent_channels, height // scale, width // scale),
                           device=self.device, generator=generator)

    def director_motion(self, observation, text, tokens, noise, observation_latent=None):
        """The frozen director's motion with this model's director_steps / guidance."""
        with torch.no_grad():
            return self.predict_motion(observation, text, tokens, noise,
                                           steps=self.director_steps, guidance=self.guidance,
                                           observation_latent=observation_latent)

    def sample_levels(self, batch):
        """The training motion of each sample, one exclusive draw: (level [B] long, predicted
        [B] bool). level_null: no motion (t = 999); level_clean: the clean oracle motion
        (t = 0); predicted_frac (motion_sources): the director's motion, clean (t = 0); the
        rest: the oracle motion at t = 1000 v^level_power (v uniform: power > 1 leans clean)."""
        expert = self.expert
        predicted_frac = expert.predicted_frac if expert.motion_sources else 0.0
        u = torch.rand(batch, device=self.device)
        v = torch.rand(batch, device=self.device).pow(expert.level_power)
        level = (v * 1000).long().clamp(0, NULL_LEVEL)
        clean = expert.level_null + expert.level_clean
        level = torch.where(u < clean + predicted_frac, 0, level)
        level = torch.where(u < expert.level_null, NULL_LEVEL, level)
        predicted = (u >= clean) & (u < clean + predicted_frac)
        return level, predicted

    # ------------------------------------------------------------------ loss
    def forward(self, sample, **_):
        if torch.is_autocast_enabled():
            return self.training_loss(sample)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return self.training_loss(sample)

    def training_loss(self, sample, **_):
        observation = self.observation(sample)
        text = sample["text_hidden_states"]
        tokens = self.observe(observation)
        if self.train_part == "director":
            loss = self.director.loss(self.target_image(sample), observation, text, tokens)
            return loss, {"loss_motion": loss.detach()}      # a tensor: no host sync per step
        level = predicted = None
        if self.uses_motion and self.motion_levels and self.motion == "estimated":
            level, predicted = self.sample_levels(observation.shape[0])
        motion, observation_latent, source = self.expert_motion(sample, observation, text, tokens,
                                                                predicted)
        if level is not None:
            motion = self.corrupt(motion.float(), level, torch.randn_like(motion.float()))
        context = self.context(text, tokens, motion, sample["proprio"], observation,
                                   observation_latent=observation_latent, level=level, source=source)
        loss = self.expert.loss(context, sample["action"], sample["action_is_pad"])
        return loss, {"loss_action": loss.detach()}

    def expert_motion(self, sample, observation, text, tokens, predicted=None):
        """What the expert trains on: (motion, observation latent or None, source or None).

        The oracle motion is the cache's (data.latent_cache: the batch carries
        `observation_latent` / `motion_latent`, no VAE and no RAFT) or computed here: RAFT's
        flow (motion estimated), or instead the director's motion for every sample (motion
        predicted). With motion_sources (motion estimated), cached or not, the director
        samples the motion of the `predicted` samples [B] bool online (source 1,
        `sample_levels`); the rest keep the oracle's (source 0)."""
        net, expert = self, self.expert
        motion = sample.get("motion_latent")
        if motion is None:
            if not net.uses_motion:
                return None, None, None
            if self.motion != "estimated":
                noise = self.motion_noise(observation.shape[0])
                motion = self.director_motion(observation, text, tokens, noise)
                source = (torch.ones(motion.shape[0], dtype=torch.long, device=motion.device)
                          if expert.motion_sources else None)       # all the director's (1)
                return motion, None, source
            motion = net.motion_from_image(self.target_image(sample))
            if not expert.motion_sources:
                return motion, None, None
            # the observation's latent, once: the director reads it and so does the context
            observation_latent = net.director.encode(observation)
        else:
            if not (net.reads_latent and (self.motion == "estimated" or not net.uses_motion)):
                raise ValueError("data.latent_cache is for the expert with motion_input latent, "
                                 "motion estimated (or motion_input observation)")
            observation_latent = sample["observation_latent"]
        source = None
        if expert.motion_sources:
            take = (torch.zeros(motion.shape[0], dtype=torch.bool, device=motion.device)
                    if predicted is None else predicted.to(motion.device))
            index = take.nonzero().squeeze(1)
            if index.numel():
                scaling = net.director.vae.config.scaling_factor
                predicted = self.director_motion(
                    observation[index], text[index], tokens[index], self.motion_noise(index.numel()),
                    observation_latent=observation_latent[index].float() / scaling)
                motion = motion.clone()
                motion[index] = predicted.to(motion.dtype)
            source = take.long()
        return motion, observation_latent, source

    # ------------------------------------------------------------------ validation
    @torch.no_grad()
    def validation_sample(self, sample, *, steps=10, seed=0, **_):
        """The policy's sampler on a batch: the observation ("input"), the true flow image
        ("target"), the director's ("target_prediction") and the action chunk. Images are
        [B, 3, *image_size] in [-1, 1]. Training the expert on the estimated motion (or
        without motion), the director is not sampled: the action comes from the true flow."""
        net = self
        generator = torch.Generator(device=self.device).manual_seed(seed)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            observation = self.observation(sample)
            text, proprio = sample["text_hidden_states"], sample["proprio"]
            # validation batches and seeds repeat, and RAFT and a frozen director are
            # deterministic: their outputs are computed once per batch (key: seed + checksums)
            key = (int(seed), tuple(observation.shape), round(float(observation.float().sum()), 2),
                   round(float(proprio.float().sum()), 4))
            cached = self._val_cache.setdefault(key, {})
            if "truth" not in cached:
                cached["truth"] = self.target_image(sample)
            truth = cached["truth"]
            motion_noise = self.motion_noise(observation.shape[0], generator)
            action_noise = torch.randn(sample["action"].shape, device=self.device, generator=generator)
            settings = dict(steps=steps, motion_noise=motion_noise, motion_level=self.motion_level,
                            motion_guidance=self.motion_guidance,
                            level_noise=self.motion_noise(observation.shape[0], generator))
            if self.train_part == "expert" and (self.motion == "estimated" or not net.uses_motion):
                action, _ = net.sample(observation, text, proprio, action_noise, motion=truth,
                                       return_image=False, **settings)
                return {"input": observation, "target": truth, "action": action.float()}
            if (self.train_part == "expert" and net.reads_latent
                    and not (net.motion_levels and self.motion_level >= NULL_LEVEL)):
                # the expert trains: the frozen director's motion is fixed per batch
                name = ("predicted", self.director_steps, self.guidance)
                if name not in cached:
                    cached[name] = self.director_motion(observation, text, net.observe(observation),
                                                        motion_noise)
                settings["motion_latent"] = cached[name]
            action, motion = net.sample(observation, text, proprio, action_noise,
                                        director_steps=self.director_steps, guidance=self.guidance,
                                        **settings)
        return {"input": observation, "target": truth, "target_prediction": motion,
                "action": action.float()}
