"""TrajReg: trajectory-level anti-collapse term applied on top of patch-level VICReg.

Inputs are the raw encoder outputs for the context window f(x) and the target window f(y),
shape (B, C, ...) with any number of trailing axes. They are mean-pooled over every axis
after the channel axis (same pooling as scripts/evaluate.py::pooled_embedding), and the
first k channels are kept (default k=8, the proposal's value for batch 8; use k=16 for batch >= 32,
via ++train.trajreg_k): c, t in R^{B x k}.

    L_A   = mean_i ||c_i - t_i||^2 / (mean_i ||row_i||^2 of the column-centred stack [c; t] + eps)
    L_var = mean_j relu(gamma - sqrt(var_j + eps))        over columns j of the stacked [c; t]
    L_cov = sum_{i != j} cov_ij^2 / k                     covariance of the stacked [c; t]
    R     = beta * (w_A L_A + w_var L_var + w_cov L_cov)

Everything is computed in fp32. Note the interface differs from the generic
`reg(z) -> (loss, logs)` because the alignment term needs both views: `forward(ctx, tgt)`.
"""
import torch
import torch.nn as nn


def pool_channels(z: torch.Tensor) -> torch.Tensor:
    """(B, C, *spatial) -> (B, C) by averaging all axes after channels."""
    return z.flatten(2).mean(dim=2) if z.dim() > 2 else z


class TrajReg(nn.Module):
    def __init__(self, k=8, gamma=1.0, beta=1.0, w_A=1.0, w_var=1.0, w_cov=0.04, eps=1e-4):
        super().__init__()
        self.k, self.gamma, self.beta = int(k), float(gamma), float(beta)
        self.w_A, self.w_var, self.w_cov, self.eps = float(w_A), float(w_var), float(w_cov), float(eps)

    @classmethod
    def from_cfg(cls, train_cfg):
        g = train_cfg.get
        return cls(k=g("trajreg_k", 8), gamma=g("trajreg_gamma", 1.0), beta=g("trajreg_beta", 1.0),
                   w_A=g("trajreg_w_A", 1.0), w_var=g("trajreg_w_var", 1.0), w_cov=g("trajreg_w_cov", 0.04))

    def forward(self, ctx_embed, tgt_embed):
        with torch.autocast(device_type="cuda", enabled=False):
            c = pool_channels(ctx_embed.float())[:, : self.k]
            t = pool_channels(tgt_embed.float())[:, : self.k]
            k = c.shape[1]

            z = torch.cat([c, t], dim=0)                 # (2B, k)
            zc = z - z.mean(dim=0, keepdim=True)
            n = z.shape[0]

            # alignment, normalised by the spread of the stacked embeddings
            align = (c - t).pow(2).sum(dim=1).mean()
            spread = zc.pow(2).sum(dim=1).mean()
            L_A = align / (spread + self.eps)

            var = zc.pow(2).sum(dim=0) / max(n - 1, 1)
            L_var = torch.relu(self.gamma - torch.sqrt(var + self.eps)).mean()

            cov = (zc.T @ zc) / max(n - 1, 1)
            off = cov - torch.diag(torch.diag(cov))
            L_cov = off.pow(2).sum() / k

            total = self.beta * (self.w_A * L_A + self.w_var * L_var + self.w_cov * L_cov)

        logs = {"trajreg": total, "traj_A": L_A, "traj_var": L_var, "traj_cov": L_cov}
        return total, logs
