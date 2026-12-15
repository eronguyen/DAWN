"""The motion image and what is measured and drawn on it. The pixel motion (optical flow
between frame t and t + k) is coded as an HSV image (the paper's `flow_rgb_mode = hsv`): hue =
direction, saturation = |flow| / mag_norm (clipped at 1), value = 1, so zero motion is white.

    flow_to_hsv_rgb, hsv_rgb_to_flow   the coding and its inverse
    flow_metrics                       errors of a predicted flow field (validation)
    flow_arrows                        arrows over an image (validation panels)
"""

import math

import numpy as np
import torch

MAG_NORM = 64.0


def flow_to_hsv_rgb(flow, mag_norm=MAG_NORM):
    """[B,2,H,W] flow in pixels -> [B,3,H,W] RGB in [0,1]."""
    fx, fy = flow[:, 0], flow[:, 1]
    saturation = (torch.sqrt(fx**2 + fy**2) / mag_norm).clamp(0.0, 1.0)
    hue = (torch.atan2(fy, fx) + math.pi) / (2 * math.pi)  # [0, 1]
    h6 = (hue * 6.0) % 6.0
    sector = torch.floor(h6)
    fraction = h6 - sector
    value = torch.ones_like(saturation)
    p = value * (1.0 - saturation)
    q = value * (1.0 - saturation * fraction)
    t = value * (1.0 - saturation * (1.0 - fraction))
    sector = sector.long() % 6
    choices = ((value, t, p), (q, value, p), (p, value, t), (p, q, value), (t, p, value),
               (value, p, q))
    rgb = torch.zeros_like(flow[:, :1]).repeat(1, 3, 1, 1)
    for index, channels in enumerate(choices):
        selected = sector == index
        for channel, source in enumerate(channels):
            rgb[:, channel] = torch.where(selected, source, rgb[:, channel])
    return rgb.clamp(0.0, 1.0)


def hsv_rgb_to_flow(rgb, mag_norm=MAG_NORM):
    """Inverse of `flow_to_hsv_rgb`: [B,3,H,W] RGB in [0,1] -> [B,2,H,W] flow in pixels."""
    rgb = rgb.clamp(0.0, 1.0)
    maximum, argmax = rgb.max(dim=1)
    delta = maximum - rgb.min(dim=1).values
    safe = delta.clamp(min=1e-8)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    hue = torch.where(
        argmax == 0, ((g - b) / safe) % 6.0,
        torch.where(argmax == 1, (b - r) / safe + 2.0, (r - g) / safe + 4.0),
    )
    hue = torch.where(delta > 1e-8, hue, torch.zeros_like(hue)) / 6.0
    saturation = torch.where(maximum > 1e-8, delta / maximum.clamp(min=1e-8), torch.zeros_like(delta))
    angle = hue * 2 * math.pi - math.pi
    magnitude = saturation * mag_norm
    return torch.stack([magnitude * torch.cos(angle), magnitude * torch.sin(angle)], dim=1)


def flow_arrows(image, flow, step=16, moving=1.0, colour=(255, 0, 0)):
    """Motion arrows over an image: uint8 [H, W, 3] and flow [2, H, W] in pixels (x, y).
    One arrow per `step` px cell that moves more than `moving` px on average, from the cell
    centre to where it lands: the true displacement, not rescaled."""
    from PIL import Image, ImageDraw

    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    cells = torch.nn.functional.avg_pool2d(flow.float()[None], step)[0].cpu().numpy()
    for row in range(cells.shape[1]):
        for column in range(cells.shape[2]):
            dx, dy = float(cells[0, row, column]), float(cells[1, row, column])
            length = math.hypot(dx, dy)
            if length <= moving:
                continue
            x, y = (column + 0.5) * step, (row + 0.5) * step
            tip = (x + dx, y + dy)
            head, angle = min(4.0, 0.5 * length), math.atan2(dy, dx)
            wings = [(tip[0] - head * math.cos(angle + turn), tip[1] - head * math.sin(angle + turn))
                     for turn in (0.5, -0.5)]
            draw.line([(x, y), tip], fill=colour, width=1)
            draw.line([wings[0], tip, wings[1]], fill=colour, width=1)
    return np.asarray(canvas)


def flow_metrics(predicted, truth, moving=1.0):
    """Flow fields [B, 2, H, W] in pixels. The plain end-point error is dominated by the
    still background, where a blank prediction is right; these split it up.

    epe         all pixels
    epe_moving  where the true flow moves (> `moving` px): low only if motion is predicted
    epe_static  where it does not: motion invented on the background
    motion_iou  overlap of the predicted and the true moving region
    cosine      direction agreement where both move (0 if they never do)"""
    error = (predicted - truth).norm(dim=1)
    true_speed, speed = truth.norm(dim=1), predicted.norm(dim=1)
    true_moving, is_moving = true_speed > moving, speed > moving
    both = true_moving & is_moving

    def mean(values, mask):
        return float(values[mask].mean()) if mask.any() else 0.0

    cosine = (predicted * truth).sum(dim=1) / (speed * true_speed).clamp(min=1e-6)
    return {"epe": float(error.mean()), "epe_moving": mean(error, true_moving),
            "epe_static": mean(error, ~true_moving),
            "motion_iou": float(both.sum() / (true_moving | is_moving).sum().clamp(min=1)),
            "cosine": mean(cosine, both)}
