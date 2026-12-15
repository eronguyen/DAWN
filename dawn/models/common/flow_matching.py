"""Flow matching with shifted noise levels sigma = shift * u / (1 + (shift - 1) u): the action
expert's `flow` objective (action_expert/edp.py).

    FlowMatching   training: u ~ U(0, 1) as timesteps in [0, 1000], noising, the velocity
                   target and the (shift-dependent) loss weight of upstream NowWAM / Wan
    euler_sigmas   sampling: the `steps + 1` sigmas of an Euler run from 1 to 0
"""

import torch


def euler_sigmas(steps, shift, device):
    u = torch.linspace(1, 0, steps + 1, device=device, dtype=torch.float32)
    return shift * u / (1 + (shift - 1) * u)


class FlowMatching:
    def __init__(self, shift=5.0, num_train_timesteps=1000, eps=1e-10):
        if shift <= 0:
            raise ValueError(f"shift must be positive, got {shift}")
        self.shift, self.num_train_timesteps, self.eps = float(shift), int(num_train_timesteps), eps
        # the weight is a Gaussian bump in t, shifted to 0 at its minimum over the grid and
        # normalised to mean 1 over it
        steps = self.num_train_timesteps
        u = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)[:-1]
        bump = torch.exp(-2.0 * ((self._phi(u) * steps - steps / 2.0) / steps) ** 2)
        self._low = float(bump.min())
        self._norm = float((bump - self._low).mean())

    def _phi(self, u):
        return self.shift * u / (1.0 + (self.shift - 1.0) * u)

    def sample_training_t(self, batch_size, device, dtype=torch.float32):
        u = torch.rand((batch_size,), device=device, dtype=torch.float32)
        return (self._phi(u) * float(self.num_train_timesteps)).to(dtype)

    def training_weight(self, timestep):
        steps = float(self.num_train_timesteps)
        bump = torch.exp(-2.0 * ((timestep.float() - steps / 2.0) / steps) ** 2)
        weight = (bump - self._low) / (self._norm + self.eps)
        return weight.reshape(()) if weight.numel() == 1 else weight

    def add_noise(self, clean, noise, timestep):
        sigma = (timestep / float(self.num_train_timesteps)).to(clean.device, clean.dtype)
        sigma = sigma.view(-1, *[1] * (clean.ndim - 1)) if sigma.ndim else sigma
        return (1 - sigma) * clean + sigma * noise

    @staticmethod
    def training_target(clean, noise, timestep=None):
        return noise - clean
