"""What every sample is made of, whatever the dataset: normalization, the action chunk, the
augmentation and the observation image (the main and wrist views arranged by layout.py)."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance

from .layout import SIDE, compose

# The proprio inputs, columns of the 15 stored (CALVIN's robot_obs: [0:3] tcp position, [3:6]
# tcp euler, [6] gripper width, [7:14] arm joints, [14] the last gripper command;
# dawn/data/droid/prepare.py stores DROID in the same order, [14] its gripper position again).
# PROPRIO = [6:14] (gripper width + joints, the paper's input) is what a folder's global_stats
# hold; `data.proprio` picks the columns (configs default: all 15).
PROPRIO_SLICE = slice(6, 14)
PROPRIO = list(range(6, 14))
PROPRIO_ALL = list(range(15))
PROPRIO_CACHE = "proprio_stats.json"     # all 15 columns over every training frame of a folder
ANGLES = [3, 4, 5]                       # the tcp euler angles: wrapped around their circular
                                         #   mean (CALVIN's roll sits at +-pi and flips sign)


def wrap_angles(proprio, stats):
    """proprio [..., 15] with the euler columns stats["angles"] wrapped into centre +- pi (no-op
    when the stats have none: the stored [6:14] statistics)."""
    angles = stats.get("angles")
    if not angles:
        return proprio
    proprio = np.array(proprio, np.float64 if np.asarray(proprio).dtype == np.float64 else np.float32)
    columns, centre = angles["columns"], np.asarray(angles["centre"], proprio.dtype)
    proprio[..., columns] = centre + np.mod(proprio[..., columns] - centre + np.pi, 2 * np.pi) - np.pi
    return proprio
IMAGE_SIZE = 224        # the stored static frames (CALVIN renders 200 px)
CROP = 0.95
CENTER = ((1.0 - CROP) / 2, (1.0 - CROP) / 2)
TARGETS = ("none", "flow", "future_rgb")


# ----------------------------------------------------------------------------- normalisation
def minmax_scale(stats):
    """min/max normalisation to [-1, 1]; constant dimensions are only shifted."""
    low = np.asarray(stats["min"], dtype=np.float32)
    high = np.asarray(stats["max"], dtype=np.float32)
    extent = high - low
    ignored = extent < 1e-4
    extent = np.where(ignored, 2.0, extent)
    scale = (2.0 / extent).astype(np.float32)
    offset = np.where(ignored, -low, -1.0 - scale * low).astype(np.float32)
    return scale, offset


def proprio_stats(root, indices=None):
    """A data folder's global_stats.json, its proprio section for the columns `indices`
    (default: the stored ones, PROPRIO). Other columns: the statistics of every training
    frame, computed once and cached in <root>/proprio_stats.json (all 15 columns)."""
    root = Path(root)
    stats = json.loads((root / "global_stats.json").read_text())
    stored = list(stats.get("proprio_indices", PROPRIO))
    indices = stored if indices is None else [int(i) for i in indices]
    if indices == stored:
        return dict(stats, proprio_indices=stored)
    cache = root / PROPRIO_CACHE
    if not cache.exists():
        manifest = json.loads((root / "manifest.json").read_text())
        values = []
        for record in manifest["sessions"]:
            with np.load(root / f"{record['file']}.npz", allow_pickle=False) as meta:
                values.append(meta["proprio"].astype(np.float64))
        values = np.concatenate(values)
        centre = np.arctan2(np.sin(values[:, ANGLES]).mean(0), np.cos(values[:, ANGLES]).mean(0))
        angles = {"columns": ANGLES, "centre": centre.tolist()}
        values = wrap_angles(values, {"angles": angles})
        summary = {"angles": angles, "mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
                   "min": values.min(0).tolist(), "max": values.max(0).tolist(),
                   "frames": int(len(values))}
        temporary = cache.with_suffix(f".{os.getpid()}.tmp")    # ranks may race: atomic
        temporary.write_text(json.dumps(summary, indent=1))
        os.replace(temporary, cache)
    every = json.loads(cache.read_text())
    proprio = {key: [every[key][i] for i in indices] for key in ("mean", "std", "min", "max")}
    return dict(stats, proprio=proprio, proprio_indices=indices, angles=every["angles"])


def normalize(proprio, actions, stats):
    """Proprio [..., 15] (the columns stats["proprio_indices"]) and actions to [-1, 1]."""
    proprio_scale, proprio_offset = minmax_scale(stats["proprio"])
    action_scale, action_offset = minmax_scale(stats["actions"])
    columns = stats.get("proprio_indices", PROPRIO)
    proprio = wrap_angles(np.asarray(proprio, np.float32), stats)[..., columns]
    proprio = proprio * proprio_scale + proprio_offset
    actions = np.asarray(actions, np.float32) * action_scale + action_offset
    return np.clip(proprio, -5, 5), np.clip(actions, -5, 5)


def action_chunk(actions, frame, horizon, offset=0):
    """Actions [frame+offset, frame+offset+horizon); the tail repeats the last action, masked."""
    length = len(actions)
    start = frame + offset
    indices = np.minimum(np.arange(start, start + horizon), length - 1)
    chunk = actions[indices].astype(np.float32).copy()
    padding = np.arange(start, start + horizon) > length - 1
    return chunk, padding


# ----------------------------------------------------------------------------- augmentation
# colour jitter ranges (uniform) per operation; hue is a fraction of the colour wheel
COLOUR_JITTER = {"brightness": (.7, 1.3), "contrast": (.6, 1.4), "saturation": (.5, 1.5),
                 "hue": (-.08, .08)}


def sample_augmentation(rng, jitter=None):
    """One 95% crop per camera and one colour jitter shared by all views of a sample.
    `jitter`: ranges overriding COLOUR_JITTER per operation (same draws, same order)."""
    ranges = dict(COLOUR_JITTER, **(jitter or {}))

    def crop():
        return float(rng.uniform(0.0, 1.0 - CROP)), float(rng.uniform(0.0, 1.0 - CROP))

    operations = [(name, float(rng.uniform(*ranges[name])))
                  for name in ("brightness", "contrast", "saturation", "hue")]
    rng.shuffle(operations)
    return {"static_crop": crop(), "gripper_crop": crop(), "colour": operations}


def crop_box(height, width, crop):
    """(top, left, crop_h, crop_w) of a 95% crop at fractional offset `crop`."""
    crop_h, crop_w = int(height * CROP), int(width * CROP)
    top = min(int(round(crop[0] * height)), height - crop_h)
    left = min(int(round(crop[1] * width)), width - crop_w)
    return top, left, crop_h, crop_w


def apply_augmentation(frame, crop, colour, recolour=None, main=False):
    """Crop (kept at its own size: the layout letterboxes it), then a dataset's `recolour`
    (region, crop box, main camera?) -> region (e.g. CALVIN's desk, calvin/desk.py), then the
    colour jitter (`colour=None`: none)."""
    top, left, crop_h, crop_w = crop_box(*frame.shape[:2], crop)
    region = frame[top:top + crop_h, left:left + crop_w]
    if recolour is not None:
        region = recolour(region, (top, left, crop_h, crop_w), main)
    image = Image.fromarray(np.ascontiguousarray(region))
    for name, value in colour or ():
        if value == (0.0 if name == "hue" else 1.0):
            continue                     # neutral (e.g. hue jitter off): no lossy round trip
        if name == "brightness":
            image = ImageEnhance.Brightness(image).enhance(value)
        elif name == "contrast":
            image = ImageEnhance.Contrast(image).enhance(value)
        elif name == "saturation":
            image = ImageEnhance.Color(image).enhance(value)
        else:
            hsv = np.asarray(image.convert("HSV")).copy()
            hsv[..., 0] = (hsv[..., 0].astype(np.int16) + int(value * 255)) % 256
            image = Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def observation_image(static, gripper, parameters=None, drop_wrist=False, size=SIDE, layout="pair"):
    """The observation (layout.py) of a frame's two views: the views are cropped (95%;
    central, or as `parameters` say) and colour-jittered first, then letterboxed into their
    `size` x `size` slots, so the bars stay black. `drop_wrist` blanks the wrist slot."""
    crops = (CENTER, CENTER) if parameters is None else (
        parameters["static_crop"], parameters["gripper_crop"])
    colour = None if parameters is None else parameters["colour"]
    recolour = None if parameters is None else parameters.get("recolour")
    main = apply_augmentation(static, crops[0], colour, recolour, main=True)
    wrist = None if drop_wrist else apply_augmentation(gripper, crops[1], colour, recolour)
    return compose(main, wrist, side=size, layout=layout)


def to_model_range(image):
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div(127.5).sub(1)
