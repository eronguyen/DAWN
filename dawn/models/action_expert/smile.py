"""SMILE (VPP-SMILE, the HiVA codec): the action chunk as B-spline coefficients.

    SmileCodec          action chunk [B, H, 7] <-> normalized coefficients [B, k, 7]
    SmileActionExpert   EnhancedDiffusionPolicy (edp.py) denoising those coefficients

Ported from VPP-SMILE `policy_models/hiva_coeff.py`. The action expert denoises `k` B-spline
control points per channel instead of the H raw steps:

    translation  3 channels, fit on the cumulative trajectory (cumsum of the deltas)
    rotation     3 channels, cumulative: "flat" per-channel cumsum, or "so3" composition
    gripper      1 channel, fit on the command itself

`encode` [B, H, 7] -> normalized coefficients [B, k, 7] (training targets); `decode` is its
inverse [B, k, 7] -> [B, H, 7] (sampling). The fit is a fixed linear map theta = M y with
M = pinv(phi) (or the ridge solve), phi the clamped B-spline basis [H, k] at integer steps.

Here the chunk is the dataset's normalized action (min-max to [-1, 1] per channel); the codec is
linear apart from the gripper clamp (and so3), so it works on it unchanged: decode returns the
same normalized space the policy un-normalizes.

Coefficient normalization (`stats_mode`): running (EMA of the batch mean / variance, averaged
over the ranks so every rank keeps the same buffers), off. The stats are persistent buffers:
they travel in checkpoints and exports (kept in fp32 there, arch/dawn.py `policy_state`).
All codec arithmetic runs in fp32 outside autocast.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from dawn.models.action_expert.edp import EnhancedDiffusionPolicy


def clamped_bspline_basis(steps: int, *, n_ctrl: int, degree: int) -> torch.Tensor:
    """Open-uniform clamped B-spline basis at the integer steps 0 .. steps-1 -> [steps, n_ctrl]."""
    if steps < 2:
        raise ValueError(f"horizon must be >= 2 for a B-spline basis, got {steps}")
    if n_ctrl < degree + 1:
        raise ValueError(f"k={n_ctrl} must be at least degree + 1 = {degree + 1}")
    internal = n_ctrl - degree + 1
    inner = [0.0] if internal <= 1 else [(steps - 1) * i / (internal - 1) for i in range(internal)]
    knots = [0.0] * degree + inner + [float(steps - 1)] * degree

    def basis(i, p, x):
        if p == 0:
            left, right = knots[i], knots[i + 1]
            return 1.0 if (left <= x < right) or (x == knots[-1] and left <= x <= right) else 0.0
        value = 0.0
        if knots[i + p] > knots[i]:
            value += (x - knots[i]) / (knots[i + p] - knots[i]) * basis(i, p - 1, x)
        if knots[i + p + 1] > knots[i + 1]:
            value += (knots[i + p + 1] - x) / (knots[i + p + 1] - knots[i + 1]) * basis(i + 1, p - 1, x)
        return value

    return torch.tensor([[basis(i, degree, float(x)) for i in range(n_ctrl)] for x in range(steps)],
                        dtype=torch.float32)


# ---------------------------------------------------------------------- SO(3) (rot_mode so3)
def _skew(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack([torch.stack([zero, -z, y], -1), torch.stack([z, zero, -x], -1),
                        torch.stack([-y, x, zero], -1)], -2)


def rotvec_to_matrix(rotvec):
    theta = torch.linalg.norm(rotvec, dim=-1, keepdim=True)
    theta2, small, safe = theta * theta, theta < 1e-4, theta.clamp_min(1e-6)
    a = torch.where(small, 1 - theta2 / 6 + theta2 * theta2 / 120, torch.sin(theta) / safe)
    b = torch.where(small, 0.5 - theta2 / 24 + theta2 * theta2 / 720, (1 - torch.cos(theta)) / safe**2)
    k = _skew(rotvec)
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device).expand(*rotvec.shape[:-1], 3, 3)
    return eye + a.unsqueeze(-1) * k + b.unsqueeze(-1) * (k @ k)


def matrix_to_rotvec(matrix):
    trace = matrix[..., 0, 0] + matrix[..., 1, 1] + matrix[..., 2, 2]
    omega = torch.stack([matrix[..., 2, 1] - matrix[..., 1, 2], matrix[..., 0, 2] - matrix[..., 2, 0],
                         matrix[..., 1, 0] - matrix[..., 0, 1]], -1)
    cos = ((trace - 1) * 0.5).clamp(-1 + 1e-7, 1 - 1e-7)
    sin = 0.5 * torch.linalg.norm(omega, dim=-1)
    theta = torch.atan2(sin, cos)
    theta2 = theta * theta
    scale = torch.where(theta < 1e-4, 0.5 + theta2 / 12 + 7 * theta2 * theta2 / 720,
                        theta / (2 * sin.clamp_min(1e-7)))
    return scale.unsqueeze(-1) * omega


STATS_MODES = ("running", "off")
ROT_MODES = ("flat", "so3")


class SmileCodec(nn.Module):
    """Action chunk [B, H, 7] <-> normalized B-spline coefficients [B, k, 7].

    horizon     H, the chunk the spline is fit over (the expert's horizon)
    k           control points per channel (<= H: the expert keeps H tokens, the last H - k
                are trained to zero and ignored by decode, as in VPP-SMILE)
    degree      spline degree (3: cubic)
    rot_mode    flat | so3 (so3: R_t = R_{t-1} Exp(rot_eta a_t))
    ridge       ridge of the least-squares fit (0: pseudo-inverse)
    grip_min/max  decode clamps the gripper channel to this range
    stats_mode  running | off; running_momentum: the EMA's
    """

    def __init__(self, action_dim=7, horizon=10, k=8, degree=3, rot_mode="flat", rot_eta=1.0,
                 ridge=0.0, grip_min=-1.0, grip_max=1.0, stats_mode="running",
                 running_momentum=0.01, eps=1e-6):
        super().__init__()
        if action_dim != 7:
            raise ValueError(f"SMILE assumes 7-dim [xyz, rot3, gripper] actions, got {action_dim}")
        if rot_mode not in ROT_MODES or stats_mode not in STATS_MODES:
            raise ValueError(f"rot_mode in {ROT_MODES}, stats_mode in {STATS_MODES}")
        if int(k) > int(horizon):
            raise ValueError(f"k={k} cannot exceed the expert's horizon {horizon}")
        self.horizon, self.k, self.degree = int(horizon), int(k), int(degree)
        self.rot_mode, self.rot_eta, self.ridge = rot_mode, float(rot_eta), float(ridge)
        self.grip_min, self.grip_max = float(grip_min), float(grip_max)
        self.stats_mode, self.momentum, self.eps = stats_mode, float(running_momentum), float(eps)
        phi = clamped_bspline_basis(self.horizon, n_ctrl=self.k, degree=self.degree)   # [H, k]
        if self.ridge > 0:
            fit = torch.linalg.solve(phi.T @ phi + self.ridge * torch.eye(self.k), phi.T)
        else:
            fit = torch.linalg.pinv(phi)
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("fit", fit, persistent=False)                              # [k, H]
        self.register_buffer("mean", torch.zeros(1, 1, action_dim))
        self.register_buffer("var", torch.ones(1, 1, action_dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    # ------------------------------------------------------------------ stats
    @torch.no_grad()
    def _update(self, coeff):
        moments = torch.stack([coeff.mean((0, 1)), coeff.pow(2).mean((0, 1))])    # [2, 7]
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(moments)
            moments /= dist.get_world_size()
        mean, var = moments[0], (moments[1] - moments[0] ** 2).clamp_min(0)
        first = self.count == 0                       # first batch: take it as is (no host sync)
        m = torch.where(first, 1.0, self.momentum)
        self.mean.lerp_(mean.view_as(self.mean), m)
        self.var.lerp_(var.view_as(self.var), m)
        self.count += 1

    def _stats(self):
        return self.mean.float(), self.var.float().sqrt().clamp_min(self.eps)

    def normalize(self, coeff):
        if self.stats_mode == "off":
            return coeff
        mean, std = self._stats()
        return (coeff - mean) / std

    def unnormalize(self, coeff):
        if self.stats_mode == "off":
            return coeff
        mean, std = self._stats()
        return coeff * std + mean

    # ------------------------------------------------------------------ rotation
    def _cumulative_so3(self, rot):
        batch, steps, _ = rot.shape
        deltas = rotvec_to_matrix((self.rot_eta * rot).reshape(-1, 3)).reshape(batch, steps, 3, 3)
        current = torch.eye(3, dtype=rot.dtype, device=rot.device).expand(batch, 3, 3)
        out = []
        for t in range(steps):
            current = current @ deltas[:, t]
            out.append(matrix_to_rotvec(current))
        return torch.stack(out, 1)

    def _deltas_so3(self, cumulative):
        batch, steps, _ = cumulative.shape
        matrices = rotvec_to_matrix(cumulative.reshape(-1, 3)).reshape(batch, steps, 3, 3)
        eye = torch.eye(3, dtype=cumulative.dtype, device=cumulative.device).expand(batch, 1, 3, 3)
        previous = torch.cat([eye, matrices[:, :-1]], 1)
        delta = previous.transpose(-1, -2) @ matrices
        return matrix_to_rotvec(delta.reshape(-1, 3, 3)).reshape(batch, steps, 3) / self.rot_eta

    # ------------------------------------------------------------------ codec
    @torch.no_grad()
    def encode(self, action, update_stats=False):
        """Chunk [B, H, 7] -> normalized coefficients [B, k, 7] (fp32)."""
        if action.shape[1] != self.horizon:
            raise ValueError(f"chunk of {action.shape[1]} steps, codec fit over {self.horizon}")
        with torch.autocast(device_type=action.device.type, enabled=False):
            a = action.float()
            rot = self._cumulative_so3(a[..., 3:6]) if self.rot_mode == "so3" else a[..., 3:6].cumsum(1)
            y = torch.cat([a[..., 0:3].cumsum(1), rot, a[..., 6:7]], -1)
            coeff = torch.einsum("kh,bhc->bkc", self.fit.float(), y)
            if update_stats and self.stats_mode == "running":
                self._update(coeff)
            return self.normalize(coeff)

    def decode(self, coeff):
        """Normalized coefficients [B, >=k, 7] (the first k are read) -> chunk [B, H, 7] (fp32)."""
        with torch.autocast(device_type=coeff.device.type, enabled=False):
            theta = self.unnormalize(coeff[:, : self.k].float())
            y = torch.einsum("hk,bkc->bhc", self.phi.float(), theta)
            zero = y.new_zeros(y.shape[0], 1, 3)
            translation = torch.diff(torch.cat([zero, y[..., 0:3]], 1), dim=1)
            if self.rot_mode == "so3":
                rotation = self._deltas_so3(y[..., 3:6])
            else:
                rotation = torch.diff(torch.cat([zero, y[..., 3:6]], 1), dim=1)
            gripper = y[..., 6:7].clamp(self.grip_min, self.grip_max)
            return torch.cat([translation, rotation, gripper], -1)

    def to_tokens(self, coeff, tokens):
        """k coefficients -> the denoiser's `tokens` slots (zeros after the k-th)."""
        return F.pad(coeff, (0, 0, 0, tokens - coeff.shape[1]))


class SmileActionExpert(EnhancedDiffusionPolicy):
    """EDP in SMILE's action space: the decoder's H tokens are `k` B-spline coefficients per
    channel (the remaining H - k tokens are trained to zero) instead of the H action steps.
    Only the action's representation changes: `loss` encodes the chunk before EDP's loss,
    `sample` decodes EDP's sample, so everything outside sees action steps [B, H, 7] either
    way. The codec has no parameters (its statistics are buffers, `smile.*`): the weights of
    a plain EDP load as they are.

    `smile`: SmileCodec options (k, degree, rot_mode, stats_mode, running_momentum, ...);
    the other arguments are EnhancedDiffusionPolicy's."""

    def __init__(self, action_dim=7, horizon=10, *args, smile=None, **kwargs):
        super().__init__(action_dim, horizon, *args, **kwargs)
        self.smile = SmileCodec(action_dim, horizon, **dict(smile or {}))

    def loss(self, context, action, is_pad):
        """EDP's loss of the chunk's coefficients. Every token is scored: the chunk's padded
        tail repeats its last action (as the dataset pads it), which the spline fits. The
        statistics follow the training passes: grad on, on every rank alike (the update
        all-reduces); validation (rank 0, no_grad) leaves them as they are."""
        coefficients = self.smile.encode(action.float(), update_stats=torch.is_grad_enabled())
        tokens = self.smile.to_tokens(coefficients, action.shape[1])
        return super().loss(context, tokens, torch.zeros_like(is_pad, dtype=torch.bool))

    @torch.no_grad()
    def sample(self, context, noise, steps=10, uncond_context=None, guidance=1.0):
        """EDP's sample in coefficient space, decoded to the action chunk [B, H, A]."""
        return self.smile.decode(super().sample(context, noise, steps, uncond_context, guidance))
