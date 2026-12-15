"""Desk recolouring, a CALVIN augmentation (`CalvinFrameDataset(desk_recolour=p)`, data config
`data.dataset.desk_recolour`). The CALVIN scenes differ in the desk's wood (tone and grain);
the robot, floor, blocks, handles and lights look the same. With probability p a training
sample gets a random wood: tone, contrast, and a grain on the main camera. The wood is found by
colour, so the blocks keep theirs. One wood per sample for both cameras and the future frame;
RAFT's flow pair stays plain. No effect with data.latent_cache (its views are not augmented)."""

import colorsys

import numpy as np
from PIL import Image, ImageFilter

from dawn.data.common.sample import IMAGE_SIZE

DESK_HUE, DESK_SATURATION, DESK_VALUE = (0.02, 0.125), (0.22, 0.86), 0.12   # HSV in [0, 1]
DESK_TARGET = {"hue": (0.03, 0.13), "saturation": (0.15, 0.75), "value": (0.30, 0.92)}
DESK_CONTRAST, DESK_GRAIN = (0.6, 1.25), 0.12
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _neighbourhood(mask, combine):
    """`combine` (np.logical_or: dilate, np.logical_and: erode) over 3 x 3 neighbourhoods."""
    padded = np.pad(mask, 1, mode="edge")
    height, width = mask.shape
    out = padded[:height, :width].copy()
    for i in range(3):
        for j in range(3):
            combine(out, padded[i:i + height, j:j + width], out=out)
    return out


def desk_mask(image):
    """Soft mask float32 [H,W] of the desk's wood in a uint8 RGB frame of either camera.
    Closed by one pixel (JPEG chroma bleeds around the blocks) and feathered."""
    hsv = np.asarray(Image.fromarray(np.ascontiguousarray(image)).convert("HSV"))
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    low, high = (np.array(bounds) * 255 for bounds in (DESK_HUE, DESK_SATURATION))
    mask = ((hue >= low[0]) & (hue <= high[0]) & (saturation >= low[1])
            & (saturation <= high[1]) & (value >= DESK_VALUE * 255))
    mask = _neighbourhood(_neighbourhood(mask, np.logical_or), np.logical_and)
    mask = Image.fromarray(mask.view(np.uint8) * 255).filter(ImageFilter.BoxBlur(1))
    mask = np.asarray(mask, np.float32) / 255
    # never the blocks or the lights, not even their edge pixels: vivid, or coloured off-wood
    vivid = (saturation > high[1]) | ((saturation > 127) & ((hue > high[0] + 4) | (hue < 1)))
    mask[vivid] = 0.0
    return mask


def wood_grain(rng, size=IMAGE_SIZE):
    """Random streaks float32 [size,size], zero mean and unit deviation, at a random angle."""
    noise = rng.standard_normal((int(rng.integers(40, 120)), int(rng.integers(3, 9))))
    side = int(size * 1.5)
    image = Image.fromarray(noise.astype(np.float32), "F").resize((side, side), Image.Resampling.BICUBIC)
    image = image.rotate(float(rng.uniform(0, 180)), Image.Resampling.BILINEAR)
    edge = (side - size) // 2
    grain = np.asarray(image, np.float32)[edge:edge + size, edge:edge + size]
    return (grain - grain.mean()) / (grain.std() + 1e-6)


def sample_desk(rng, static):
    """A new wood for the desk of one sample, from its main-camera frame (uint8 [S,S,3]):
    the frame's mean wood brightness, a random target colour, a contrast exponent for the
    wood's own pattern and shading, and a grain for the main camera. None if little wood is
    seen."""
    mask = desk_mask(static) > 0.5
    if mask.mean() < 0.05:
        return None
    source = max(float((static.astype(np.float32) @ LUMA)[mask].mean()), 1.0)
    target = 255 * np.array(colorsys.hsv_to_rgb(*(rng.uniform(*DESK_TARGET[key]) for key in
                                                  ("hue", "saturation", "value"))), np.float32)
    return {"source": source, "target": target, "contrast": float(rng.uniform(*DESK_CONTRAST)),
            "grain": float(rng.uniform(0, DESK_GRAIN)) * wood_grain(rng, static.shape[0])}


def recolour_desk(image, desk, grain=None):
    """Maps the wood of `image` (uint8 [H,W,3]) to `desk` (sample_desk): each wood pixel takes
    the new colour at its old brightness relative to the wood's mean (shading, shadows,
    pattern), raised to the contrast exponent. Brightness only: a per-channel ratio would
    blow up the JPEG chroma noise of a dark wood. `grain` [H,W] modulates it (main camera
    only: it is fixed in the image, which a moving camera's texture is not). Pixels outside
    the mask are untouched."""
    mask = desk_mask(image)[..., None]
    pixels = image.astype(np.float32)
    shade = (np.maximum(pixels @ LUMA, 1.0) / desk["source"]) ** desk["contrast"]
    if grain is not None:
        shade = shade * (1.0 + grain)
    wood = shade[..., None] * desk["target"]
    return np.clip(pixels + mask * (wood - pixels), 0, 255).round().astype(np.uint8)


class DeskRecolour:
    """The `recolour` of a sample's augmentation parameters (common/sample.py): one wood,
    applied to a view's crop `box` (top, left, h, w); the grain on the main camera only."""

    def __init__(self, desk):
        self.desk = desk

    def __call__(self, region, box, main):
        top, left, height, width = box
        grain = self.desk["grain"][top:top + height, left:left + width] if main else None
        return recolour_desk(region, self.desk, grain)
