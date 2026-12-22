"""
TrajReg: reference implementation (matches TrajReg_Proposal.pdf, Dec 7 version).

Added ON TOP of the baseline's existing patch-level VICReg term. Operates on clip-level
(spatially/temporally mean-pooled) embeddings of the context (past) and target (future)
windows of the same clips. Uses no labels.

    L_total = L_pred + L_vicreg_patch (unchanged) + beta * (w_A*L_A + w_var*L_var + w_cov*L_cov)

Only the first k channels ("fingerprint") of the pooled 128-d vector are regularized.
"""

import torch
import torch.nn.functional as F


def pool(z_map: torch.Tensor) -> torch.Tensor:
    """(B, C, *spatial/temporal) -> (B, C) by mean over every dim after channels."""
    return z_map.flatten(2).mean(-1) if z_map.dim() > 2 else z_map


def _offdiag(m: torch.Tensor) -> torch.Tensor:
    n = m.shape[0]
    return m.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def trajreg_loss(z_ctx, z_tgt, k=8, gamma=1.0, w_A=1.0, w_var=1.0, w_cov=0.04, eps=1e-4):
    """
    z_ctx: encoder output for the context (past) window,  shape (B, C, ...) or (B, C)
    z_tgt: encoder output for the target (future) window,  same shape, same clips, same order
    Returns (loss, dict of the three terms for logging).
    """
    c = pool(z_ctx).float()[:, :k]              # (B, k) fingerprint of past
    t = pool(z_tgt).float()[:, :k]              # (B, k) fingerprint of future
    S = torch.cat([c, t], dim=0)                # (2B, k)
    S_c = S - S.mean(0, keepdim=True)

    # Rule A: same clip -> same fingerprint, normalized by total spread (scale-invariant)
    total_var = (S_c ** 2).sum(1).mean()
    L_A = ((c - t) ** 2).sum(1).mean() / (total_var + eps)

    # Rule B (variance): every fingerprint channel must vary across clips, std >= gamma
    std = torch.sqrt(S.var(dim=0) + eps)
    L_var = F.relu(gamma - std).mean()

    # Rule B (covariance): fingerprint channels must not be redundant
    cov = (S_c.T @ S_c) / (S.shape[0] - 1)
    L_cov = (_offdiag(cov) ** 2).sum() / k

    loss = w_A * L_A + w_var * L_var + w_cov * L_cov
    return loss, {"trajreg/A": L_A.detach(), "trajreg/var": L_var.detach(), "trajreg/cov": L_cov.detach()}


# ---------------------------------------------------------------------------------------------
# Diagnostics for evaluation (pooled clip embeddings X of shape (N, 128))
# ---------------------------------------------------------------------------------------------
def rankme(X, eps=1e-7):
    s = torch.linalg.svdvals(X - X.mean(0))
    p = s / (s.sum() + eps) + eps
    return torch.exp(-(p * p.log()).sum()).item()


def top_eig_share(X):
    Xc = X - X.mean(0)
    ev = torch.linalg.eigvalsh(Xc.T @ Xc / (X.shape[0] - 1))
    return (ev[-1] / ev.sum()).item()


# ---------------------------------------------------------------------------------------------
# Sanity tests: run `python trajreg.py`
# ---------------------------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    B, C, k = 8, 128, 8
    shape = (B, C, 2, 14, 14)

    def show(name, zc, zt):
        L, p = trajreg_loss(zc, zt, k=k)
        print(f"{name:34s} total={L.item():7.3f}  A={p['trajreg/A']:.3f}  var={p['trajreg/var']:.3f}  cov={p['trajreg/cov']:.3f}")

    # healthy: each clip has its own fingerprint, shared by past and future; dynamic noise elsewhere
    fp = torch.randn(B, k, 1, 1, 1) * 1.5
    zc = torch.randn(shape); zt = torch.randn(shape)
    zc[:, :k] += fp; zt[:, :k] += fp
    show("healthy (shared fingerprint)", zc, zt)
    show("collapsed (all ~0)", 1e-4 * torch.randn(shape), 1e-4 * torch.randn(shape))
    show("varied but past != future", torch.randn(B, C) * 1.5, torch.randn(B, C) * 1.5)
    r = torch.randn(B, 1); show("one direction only (rank 1)", r * torch.ones(B, C), r * torch.ones(B, C))

    # gradient check: minimizing TrajReg alone pushes a collapsed batch apart
    zc = (1e-3 * torch.randn(B, C)).requires_grad_(True)
    zt = (zc.detach() + 1e-4 * torch.randn(B, C)).requires_grad_(True)
    opt = torch.optim.Adam([zc, zt], lr=0.05)
    for _ in range(300):
        opt.zero_grad(); trajreg_loss(zc, zt, k=k)[0].backward(); opt.step()
    print(f"\nafter 300 Adam steps from collapse: fingerprint std = {zc.detach()[:, :k].std(0).mean():.2f} "
          f"(target >= 1), past/future gap = {(zc - zt).detach()[:, :k].pow(2).sum(1).mean():.3f}")
