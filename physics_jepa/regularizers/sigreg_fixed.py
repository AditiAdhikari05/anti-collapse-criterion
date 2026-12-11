"""Corrected SIGReg loss (opt-in: ++model.loss=gaussian_matching_fixed).

The original `vicreg_loss_bcs` builds a new BCS module on every call, so its step counter is
always 0 and the random projections used by the Epps-Pulley test are identical at every
training step. Here ONE BCS module persists across calls, so `step` increments and the
projection directions are resampled each step (seeded by the step, hence the same on all
DDP ranks). The original code in physics_jepa/model.py is untouched.
"""
import torch.nn.functional as F
from einops import rearrange

from physics_jepa.model import BCS


class FixedSIGRegLoss:
    def __init__(self, sim_coeff, bcs_coeff, num_slices=1024):
        self.sim_coeff, self.bcs_coeff = sim_coeff, bcs_coeff
        self.bcs = BCS(num_slices=num_slices)  # persistent -> step counter increments

    def __call__(self, x, y):
        x = rearrange(x, 'b c t h w -> b (t h w c)')
        y = rearrange(y, 'b c t h w -> b (t h w c)')
        sim_loss = F.mse_loss(x, y)
        bcs_loss = self.bcs(x, y)
        return {
            'loss': self.sim_coeff * sim_loss + self.bcs_coeff * bcs_loss,
            'sim_loss': sim_loss,
            'bcs_loss': bcs_loss,
        }
