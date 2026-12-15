"""The CALVIN policy of a training export (`exports/step_N`: model.pth, config.json,
dataset_stats.json):

    policy = load_policy(export, device="cuda:0")
    actions = policy.predict(static, gripper, robot_obs, instruction, seed)   # [H, 7]

`predict` takes the simulator frames (200 px static, 84 px gripper) and builds the same
observation as un-augmented training data. Per call: the observation -> the director's motion
(`director_steps` DDIM steps) -> the action expert's chunk (`num_inference_steps` DPM-Solver
steps). Details of the last call are in `policy.last`.

The pretrained parts (VAE, DINO, CLIP) load from the hub ids in config.json; model.pth holds
the trained ones. The sampler (`Dawn.sample`: DINO, VAE, director, expert) runs under bf16
autocast as one CUDA-graph replay (`SamplerGraph`, the same arithmetic; config "cuda_graph":
false, or the evaluation's --eager, runs it eagerly).
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from PIL import Image

from dawn.data.common.sample import IMAGE_SIZE, observation_image, wrap_angles
from dawn.models.arch.dawn import FORMAT, Dawn, build_expert, dino_size, observation_size
from dawn.models.encoder.dino import DinoEncoder
from dawn.models.common.images import fit_image, unfit_image
from dawn.models.encoder.clip import ClipEncoder


def observation_view(config, static, gripper):
    """Simulator frames -> the uint8 observation, exactly as un-augmented training data:
    static resized to the stored 224 px, central 95% crops, letterboxed into the layout
    (pair: main | wrist; stack: main above wrist)."""
    static = np.asarray(static, dtype=np.uint8)
    if static.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        static = np.asarray(Image.fromarray(static).resize((IMAGE_SIZE, IMAGE_SIZE),
                                                           Image.Resampling.BILINEAR), np.uint8)
    return observation_image(static, np.asarray(gripper, dtype=np.uint8),
                             size=int(config["image_size"]), layout=config["layout"])


def to_uint8(image):
    """[3, H, W] in [-1, 1] -> uint8 [H, W, 3] (numpy)."""
    return ((image.permute(1, 2, 0) + 1) * 127.5).round().byte().cpu().numpy()


def hold_matmul_weights(module, dtype, skip=()):
    """Linear / Conv weights (and biases) stored in `dtype`: under autocast to `dtype` they
    are cast to it anyway, on every call; held there, the arithmetic is the same and the
    per-call casts (a whole UNet's weights per DDIM step) are gone. Norms and other layers
    keep their dtype (autocast runs them in fp32); `skip` subtrees (the VAE, run in its own
    dtype outside autocast) are left alone."""
    skipped = {id(m) for root in skip for m in root.modules()}
    for child in module.modules():
        if id(child) not in skipped and isinstance(
                child, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
            child.to(dtype)


class SamplerGraph:
    """`Dawn.sample` at batch 1 as one CUDA-graph replay. Its many small kernels (DINO, the
    VAE encoder, the expert's encoder and DPM steps, the director's DDIM steps) are mostly
    launch overhead eagerly. Same arithmetic as the eager call: bf16 autocast, with the weight
    casts redone inside the graph (autocast's cache would not outlive the capture). A new
    input shape or new sampler settings capture again."""

    def __init__(self, net, device):
        self.net, self.device = net, torch.device(device)
        self.graph, self.key = None, None

    def _run(self, inputs, settings):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
            return self.net.sample(**inputs, **settings)

    def __call__(self, inputs, settings):
        key = (tuple((name, tuple(t.shape), t.dtype) for name, t in sorted(inputs.items())),
               tuple(sorted(settings.items())))
        if key != self.key:
            self._capture(inputs, settings)
            self.key = key
        for name, value in inputs.items():
            self.inputs[name].copy_(value)
        with torch.cuda.device(self.device):
            self.graph.replay()
        action, motion = self.outputs
        return action.clone(), None if motion is None else motion.clone()

    def _capture(self, inputs, settings):
        with torch.cuda.device(self.device):
            self.inputs = {name: value.clone() for name, value in inputs.items()}
            stream = torch.cuda.Stream(self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._run(self.inputs, settings)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.outputs = self._run(self.inputs, settings)


class DawnPolicy:
    """`overrides`: config.json keys to replace (sampler settings, "cuda_graph", ...)."""

    def __init__(self, checkpoint, *, device="cuda", overrides=None):
        self.root = Path(checkpoint)
        self.config = cfg = json.loads((self.root / "config.json").read_text())
        cfg.update(overrides or {})
        if cfg.get("benchmark") != "calvin" or cfg.get("format") != FORMAT:
            raise ValueError(f"{self.root}: not a DAWN CALVIN export")
        self.stats = json.loads((self.root / "dataset_stats.json").read_text())
        self.device, self.dtype = torch.device(device), torch.bfloat16
        self._text, self.last = {}, {}

        self.image_size = size = observation_size(cfg["image_size"], cfg["layout"])
        image_encoder = DinoEncoder.from_pretrained(cfg["dino"], size=dino_size(size))
        # the director and the expert: their classes and options are the export's
        director = instantiate(cfg["director"], image_token_dim=image_encoder.dim,
                               gradient_checkpointing=False)
        expert = build_expert(cfg["action_dim"], cfg["action_horizon"], cfg["proprio_dim"],
                              size, image_encoder, director, cfg.get("expert", {}))
        state = torch.load(self.root / "model.pth", map_location="cpu", weights_only=True)
        result = director.load_state_dict(state["director"], strict=False)
        if result.unexpected_keys or any(not k.startswith("vae.") for k in result.missing_keys):
            raise ValueError(f"director weights mismatch: {result}")
        expert.load_state_dict(state["expert"], strict=True)
        self.net = Dawn(director, expert, image_encoder, image_size=size,
                        device=self.device).eval()
        cuda = self.device.type == "cuda"
        if cfg.get("bf16_weights", True) and cuda:
            hold_matmul_weights(self.net, self.dtype, skip=(self.net.director.vae,))
        self.text_encoder = ClipEncoder(cfg["text_encoder"], self.device)
        self.sampler_graph = SamplerGraph(self.net, self.device) \
            if cfg.get("cuda_graph", True) and cuda else None

    # ------------------------------------------------------------------ inputs / outputs
    def minmax(self, section):
        """(scale, offset) of the min-max normalisation to [-1, 1] of "proprio" / "actions"."""
        low = torch.tensor(self.stats[section]["min"], dtype=torch.float32)
        extent = torch.tensor(self.stats[section]["max"], dtype=torch.float32) - low
        ignored = extent < 1e-4
        extent[ignored] = 2.0
        scale = 2.0 / extent
        offset = -1.0 - scale * low
        offset[ignored] = -low[ignored]
        return scale, offset

    def normalize_state(self, state):
        state = np.asarray(state, np.float32)
        if state.shape == (15,):            # the euler columns wrapped as in training
            state = wrap_angles(state, self.stats)
        state = torch.as_tensor(state.copy(), dtype=torch.float32)
        if state.shape == (15,):
            state = state[self.config["proprio_indices"]]
        if state.shape != (self.config["proprio_dim"],) or not torch.isfinite(state).all():
            raise ValueError("Invalid proprioception")
        scale, offset = self.minmax("proprio")
        return (state * scale + offset).clamp(*self.config["state_clip"])

    def noise(self, seed, shape, stream=0):
        values = np.random.default_rng([int(seed), stream]).standard_normal(shape)
        return torch.from_numpy(values.astype(np.float32)).to(self.device)

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    # ------------------------------------------------------------------ predict
    @torch.inference_mode()
    def predict(self, static, gripper, state, instruction, seed, *, visualize=False):
        """-> the robot's action chunk [H, 7] (numpy). `visualize`: also decode the motion
        image into `last["target_image"]`."""
        cfg = self.config
        started = time.perf_counter()
        pixels = observation_view(cfg, static, gripper)
        image = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float().div(127.5).sub(1)
        height, width = self.image_size
        if instruction not in self._text:
            self._text[instruction] = self.text_encoder(instruction)
        latent = (1, 4, height // 8, width // 8)
        inputs = dict(
            observation=fit_image(image[None].to(self.device), (height, width)),
            text=self._text[instruction][0][None],
            proprio=self.normalize_state(state)[None].to(self.device),
            action_noise=self.noise(seed, (1, cfg["action_horizon"], cfg["action_dim"])),
            motion_noise=self.noise(seed, latent, stream=1),
            level_noise=self.noise(seed, latent, stream=2))
        settings = dict(steps=cfg["num_inference_steps"], director_steps=cfg["director_steps"],
                        guidance=float(cfg.get("guidance", 1.0)), return_image=visualize,
                        motion_level=int(cfg.get("motion_level", 0)),
                        motion_guidance=float(cfg.get("motion_guidance", 1.0)))
        encoded = self.synchronize()
        if self.sampler_graph is not None:
            try:
                normalized, motion = self.sampler_graph(inputs, settings)
            except RuntimeError as error:          # not capturable: stay eager from now on
                warnings.warn(f"sampler CUDA graph off ({error}); running eagerly")
                self.sampler_graph = None
                torch.cuda.synchronize(self.device)
        if self.sampler_graph is None:
            with torch.autocast(device_type=self.device.type, dtype=self.dtype):
                normalized, motion = self.net.sample(**inputs, **settings)
        action = normalized[0].float().cpu()
        finished = self.synchronize()
        scale, offset = self.minmax("actions")
        action = ((action - offset) / scale).clamp(-1.0, 1.0)
        if cfg["binarize_gripper"]:
            action[:, -1] = torch.where(action[:, -1] > 0, 1.0, -1.0)
        if not torch.isfinite(action).all():
            raise ValueError("Non-finite predicted action")
        self.last = {"encode_seconds": encoded - started, "forward_seconds": finished - encoded,
                     "latency_seconds": finished - started, "input": pixels}
        if visualize and motion is not None:       # motion_input observation: no motion image
            self.last["target_image"] = to_uint8(unfit_image(motion.float(), pixels.shape[:2])[0])
        return action.numpy()


def load_policy(checkpoint, *, device="cuda", overrides=None):
    return DawnPolicy(checkpoint, device=device, overrides=overrides)
