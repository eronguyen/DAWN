"""The pixel-motion estimator: RAFT on the observation at t and t + k, giving the motion image
that the director learns to predict and the expert reads (the "estimated" motion).

    PixelMotionEstimator   RAFT-large: frame pairs -> flow in pixels
    observation_flow       observation pairs -> the HSV motion image, masked to the cameras
    flow_target            the motion image of a training batch (the estimator cached on its owner)
"""

import torch

from dawn.models.pixel_motion.utils import MAG_NORM, flow_to_hsv_rgb


class PixelMotionEstimator(torch.nn.Module):
    """RAFT-large, 6 flow updates (as the paper's estimator): frame pairs -> flow in pixels."""

    def __init__(self, mag_norm=MAG_NORM, num_flow_updates=6):
        super().__init__()
        from torchvision.models import optical_flow

        weights = optical_flow.Raft_Large_Weights.DEFAULT
        self.model = optical_flow.raft_large(weights=weights, progress=False).eval()
        self.model.requires_grad_(False)
        self.mag_norm = float(mag_norm)
        self.num_flow_updates = int(num_flow_updates)

    @torch.inference_mode()
    def flow(self, start, end, chunk=32):
        """uint8 [B,H,W,3] pairs -> flow [B,2,H,W] in pixels of the given resolution. Runs
        `chunk` pairs at a time (per-sample, so the same result): RAFT's correlation lookup
        batches B x H/8 x W/8 rows, past what cuDNN's grid_sample takes at large batches."""
        start = start.permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
        end = end.permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
        return torch.cat([self.model(a, b, num_flow_updates=self.num_flow_updates)[-1]
                          for a, b in zip(start.split(chunk), end.split(chunk))])


def flow_target(owner, sample):
    """The true flow image [B, 3, H, W] in [-1, 1] of a batch: RAFT on its frame pair
    (`flow_pair`, uint8 [B, 2, H, W, 3]), or `target_image` if the batch brings one. RAFT is
    cached on `owner` outside its module tree (frozen, fp32, not in checkpoints)."""
    if "target_image" in sample:
        return sample["target_image"]
    if "flow_pair" not in sample:
        raise ValueError("the flow target needs `flow_pair` in the batch (dataset target='flow')")
    estimator = owner.__dict__.get("_flow_estimator")
    if estimator is None:
        estimator = owner.__dict__["_flow_estimator"] = PixelMotionEstimator().to(sample["flow_pair"].device)
        options = owner.__dict__.get("_compile")
        if options is not None:                     # train.compile (Dawn.compile_parts)
            estimator.model.compile(**options)
    with torch.autocast(device_type="cuda", enabled=False):
        return observation_flow(estimator, sample["flow_pair"], sample.get("view_aspect"))


def observation_flow(estimator, pair, aspect=None):
    """Flow of the whole observation, every camera of it: uint8 observation pairs [B,2,H,W,3]
    (now, k steps later; a pair or a stack) -> HSV flow image [B,3,H,W] in
    [-1,1]. RAFT runs on the whole observation, so
    the main view and the wrist view each get their own motion; flow outside the camera
    content (letterbox bars, an empty or dropped wrist slot) is set to zero, which
    is white in the HSV coding. `aspect` [B]: width / height of each sample's views (None:
    square, CALVIN), so the letterbox bars of wider views (DROID 16:9) are masked too."""
    from dawn.data.common.layout import view_boxes

    start, end = pair[:, 0], pair[:, 1]
    flow = estimator.flow(start, end).float()
    mask = torch.zeros_like(flow[:, :1])
    aspects = torch.ones(len(pair)) if aspect is None else aspect.detach().float().cpu()
    for value in torch.unique(aspects).tolist():
        rows = (aspects == value).nonzero().flatten().to(mask.device)
        (top, left, height, width), wrist_box = view_boxes(
            int(start.shape[1]), int(start.shape[2]), aspect=value)
        mask[rows, :, top:top + height, left:left + width] = 1.0
        top, left, height, width = wrist_box
        wrist = start[rows, top:top + height, left:left + width].flatten(1).any(dim=1)
        mask[rows, :, top:top + height, left:left + width] = wrist.float()[:, None, None, None]
    return flow_to_hsv_rgb(flow * mask, estimator.mag_norm).mul(2.0).sub(1.0).clone()
