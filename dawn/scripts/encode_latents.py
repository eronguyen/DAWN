"""Precompute the expert's inputs on the packed play data: per frame t, the VAE latents of
the observation and of its motion (the RAFT flow t -> min(t + k, session end) as an HSV
image), so expert training (`data.latent_cache`, motion_input latent, motion estimated)
needs neither the VAE nor RAFT.

    python -m dawn.scripts.encode_latents --data data/calvin_play_abcd_v2 \
        --out data/calvin_play_abcd_v2/latents_sdxl_pair256_k10 --rank 0 --world 8   # one per GPU

Layout and view are training's, un-augmented (`--layout`, `--image-size` per view),
central 95% crops, no colour jitter. Per session `<start>`:

    <start>.observation.npy   uint8 [T, 4, h, w]    latents already times scaling_factor,
    <start>.motion.npy        uint8 [T, 4, h, w]    quantized per block of 64 frames x channel:
    <start>.scales.npz        {observation,motion}_{lo,scale} float32 [T / 64, 4]
                              z[t] = q[t] * scale[t // 64, :, None, None] + lo[t // 64, :, None, None]

and manifest.json (written by the shard that finds every session done). Finished sessions
are skipped on a re-run.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from dawn.data.common.sample import observation_image
from dawn.data.common.packed import open_session
from dawn.data.episode import LATENT_BLOCK as BLOCK
from dawn.models.pixel_motion.estimator import PixelMotionEstimator, observation_flow
from dawn.models.motion_director.sd15 import SD15, VAES, SD15Director



def quantize(latent):
    """float [T, C, h, w] -> (uint8 q, lo [T/B, C], scale [T/B, C]) per block x channel."""
    frames, channels = latent.shape[:2]
    blocks = -(-frames // BLOCK)
    q = np.empty(latent.shape, np.uint8)
    lo = np.empty((blocks, channels), np.float32)
    scale = np.empty((blocks, channels), np.float32)
    for b in range(blocks):
        part = latent[b * BLOCK:(b + 1) * BLOCK]
        low = part.min(axis=(0, 2, 3))
        step = np.maximum(part.max(axis=(0, 2, 3)) - low, 1e-8) / 255.0
        q[b * BLOCK:(b + 1) * BLOCK] = np.clip(
            np.round((part - low[None, :, None, None]) / step[None, :, None, None]), 0, 255)
        lo[b], scale[b] = low, step
    return q, lo, scale


def dequantize(q, lo, scale, frames):
    """uint8 latents of `frames` (indices into the session) -> float32."""
    block = np.asarray(frames) // BLOCK
    return (q[frames].astype(np.float32) * scale[block][..., None, None]
            + lo[block][..., None, None])


class Views(torch.utils.data.Dataset):
    """Un-augmented pair views of one session's frames (decoded in the loader workers)."""

    def __init__(self, root, record, size, layout):
        self.root, self.record, self.size, self.layout = root, record, size, layout
        self.frames = None

    def __len__(self):
        return int(self.record["frames"])

    def __getitem__(self, index):
        if self.frames is None:
            self.frames = open_session(self.root, self.record)[0]
        view = observation_image(self.frames["static"][index], self.frames["gripper"][index],
                                 size=self.size, layout=self.layout)
        return torch.from_numpy(np.ascontiguousarray(view))


def encode_session(root, record, out, director, raft, size, layout, k, batch, workers, device):
    loader = torch.utils.data.DataLoader(Views(root, record, size, layout), batch_size=256,
                                         num_workers=workers)
    views = torch.cat(list(loader))                                   # uint8 [T, H, W, 3]
    total = len(views)
    observation, motion = [], []
    for start in range(0, total, batch):
        index = torch.arange(start, min(start + batch, total))
        later = torch.clamp(index + k, max=total - 1)
        now = views[index].to(device, non_blocking=True)
        pair = torch.stack([now, views[later].to(device, non_blocking=True)], dim=1)
        with torch.no_grad():
            image = now.permute(0, 3, 1, 2).float().div(127.5).sub(1)
            observation.append(director.encode(image).cpu())
            with torch.autocast(device_type="cuda", enabled=False):
                flow = observation_flow(raft, pair)
            motion.append(director.encode(flow).cpu())
    arrays = {}
    for name, latents in (("observation", observation), ("motion", motion)):
        q, lo, scale = quantize(torch.cat(latents).numpy())
        tmp = out / f".{Path(record['file']).name}.{name}.npy"
        np.save(tmp, q)
        arrays[name] = tmp
        arrays[f"{name}_lo"], arrays[f"{name}_scale"] = lo, scale
    stem = Path(record["file"]).name
    np.savez(out / f".{stem}.scales.npz", **{k: v for k, v in arrays.items()
                                            if k.endswith(("_lo", "_scale"))})
    for name in ("observation", "motion"):
        os.replace(arrays[name], out / f"{stem}.{name}.npy")
    os.replace(out / f".{stem}.scales.npz", out / f"{stem}.scales.npz")   # last: marks done


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="a play folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vae", default="sdxl", choices=sorted(VAES))
    parser.add_argument("--sd15", default=SD15)
    parser.add_argument("--image-size", type=int, default=256, help="side of each view (data.image_size)")
    parser.add_argument("--layout", default="pair", choices=["pair", "stack"], help="data.layout")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    manifest = json.loads((args.data / "manifest.json").read_text())
    sessions = manifest["sessions"]
    args.out.mkdir(parents=True, exist_ok=True)
    director = SD15Director.from_pretrained(args.sd15, vae=args.vae,
                                            gradient_checkpointing=False).to(args.device).eval()
    raft = PixelMotionEstimator().to(args.device)
    mine = [s for i, s in enumerate(sessions) if i % args.world == args.rank]
    for number, record in enumerate(mine):
        stem = Path(record["file"]).name
        if (args.out / f"{stem}.scales.npz").exists():
            continue
        encode_session(args.data, record, args.out, director, raft, args.image_size, args.layout, args.k,
                       args.batch, args.workers, args.device)
        print(f"rank {args.rank}: {number + 1}/{len(mine)} {stem} ({record['frames']} frames)",
              flush=True)
    done = all((args.out / f"{Path(s['file']).name}.scales.npz").exists() for s in sessions)
    if done and not (args.out / "manifest.json").exists():
        (args.out / "manifest.json").write_text(json.dumps({
            "source": str(args.data), "frames": int(manifest["frames"]),
            "view": f"layout {args.layout}, {args.image_size} per view, central 95% crop, no colour jitter",
            "vae": f"{args.vae} {VAES[args.vae][0] or args.sd15 + '/vae'} (posterior mode, x scaling_factor)",
            "motion": f"RAFT (PixelMotionEstimator) t -> min(t + {args.k}, session end), HSV image, then the VAE",
            "k": args.k, "image_size": args.image_size, "layout": args.layout, "vae_name": args.vae,
            "quantization": f"uint8 per block of {BLOCK} frames x channel (see the script)",
            "block": BLOCK, "sessions": [{"file": Path(s["file"]).name, "start": s["start"],
                                          "frames": s["frames"]} for s in sessions],
        }, indent=1))
        print("manifest written", flush=True)


if __name__ == "__main__":
    main()
