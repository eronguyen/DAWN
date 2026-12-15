"""Bringing observations to a backbone's input size and back. Sizes are a side (square) or
(height, width)."""

import torch
from torch.nn import functional as F


def _shape(size):
    return (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))


@torch.no_grad()
def fit_image(image, size):
    """[..., H, W] in [-1, 1] -> [..., h, w] of `size`. An image less than one latent cell
    (32 px) short of `size` gets a centred black border
    and keeps its pixels; anything else is resized."""
    height, width = image.shape[-2:]
    target_h, target_w = _shape(size)
    if height == target_h and width == target_w:
        return image
    if 0 <= target_h - height < 32 and 0 <= target_w - width < 32:
        top, left = (target_h - height) // 2, (target_w - width) // 2
        return F.pad(image, (left, target_w - width - left, top, target_h - height - top),
                     value=-1.0)
    return F.interpolate(image.float(), size=(target_h, target_w), mode="bilinear",
                         align_corners=False)


def unfit_image(image, size):
    """Inverse of `fit_image` for an image of `size`: crop the border or resize."""
    target_h, target_w = _shape(size)
    extra_h, extra_w = image.shape[-2] - target_h, image.shape[-1] - target_w
    if extra_h == 0 and extra_w == 0:
        return image
    if 0 <= extra_h < 32 and 0 <= extra_w < 32:
        top, left = extra_h // 2, extra_w // 2
        return image[..., top:top + target_h, left:left + target_w]
    return F.interpolate(image.float(), size=(target_h, target_w), mode="bilinear",
                         align_corners=False)
