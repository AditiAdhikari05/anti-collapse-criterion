"""Opt-in end-of-epoch collapse diagnostics on a FIXED set of validation clips (++train.collapse_diag=true).

A clip is one trajectory (file, obj_id) of the val split, identified from the dataset index only;
no alpha/zeta labels are read. For each clip we embed `windows` evenly spaced context windows,
mean-pool the encoder output over all axes after channels (as scripts/evaluate.py), and report on the
resulting (N, C) matrix: per-channel std, RankMe, top-eigenvalue share, and the between-clip share
of variance  sum_c n_c ||mu_c - mu||^2 / sum_i ||z_i - mu||^2  (how much of the embedding variance
is explained by which clip a window came from, vs. variation within a clip) -> between_traj_share.
Also between_clip_share_patch = tr Var(pooled window vectors) / tr Var(all patch tokens), tokens being every
(t,h,w) position of every embedded window (population variance, summed over channels).
Logging only: nothing here touches the loss or the weights.
"""
import numpy as np
import torch


def select_fixed_windows(dataset, n_clips=16, windows=8):
    """Deterministic list of (dataset position, clip id), evenly spaced over clips and over windows."""
    sub = getattr(dataset, "subset_indices", None)
    clips = {}
    for pos in range(len(dataset)):
        file_id, obj_id, _ = dataset.index[sub[pos] if sub is not None else pos]
        clips.setdefault((file_id, obj_id), []).append(pos)
    keys = list(clips)
    pick = np.unique(np.linspace(0, len(keys) - 1, min(n_clips, len(keys))).round().astype(int))
    out = []
    for ci, k in enumerate(pick):
        poss = clips[keys[k]]
        wi = np.unique(np.linspace(0, len(poss) - 1, min(windows, len(poss))).round().astype(int))
        out += [(poss[w], ci) for w in wi]
    return out


def rankme(z, eps=1e-7):
    s = np.linalg.svd(z.astype(np.float64), compute_uv=False)
    p = s / s.sum() + eps
    return float(np.exp(-(p * np.log(p)).sum()))


def collapse_diagnostics(z, clip_ids, token_var=None):
    """z: (N, C) pooled embeddings; clip_ids: (N,) ints; token_var: optional tr Var of all patch tokens.
    Returns a dict of floats."""
    z = np.asarray(z, dtype=np.float64)
    clip_ids = np.asarray(clip_ids)
    mu = z.mean(0)
    zc = z - mu
    std = z.std(0)
    eig = np.sort(np.linalg.eigvalsh(zc.T @ zc / max(len(z) - 1, 1)))[::-1].clip(min=0)
    total = (zc ** 2).sum()
    between = 0.0
    for c in np.unique(clip_ids):
        m = clip_ids == c
        between += m.sum() * ((z[m].mean(0) - mu) ** 2).sum()
    out = {
        "std_mean": float(std.mean()), "std_min": float(std.min()), "std_max": float(std.max()),
        "dims_std_below_0.01": int((std < 0.01).sum()),
        "rankme": rankme(z),
        "top_eig_share": float(eig[0] / eig.sum()) if eig.sum() > 0 else 1.0,
        "between_traj_share": float(between / total) if total > 0 else float("nan"),
    }
    if token_var is not None:
        out["between_clip_share_patch"] = float(z.var(0).sum() / token_var) if token_var > 0 else float("nan")
    return out


@torch.no_grad()
def embed_windows(encoder, dataset, windows, device, chunk=16):
    was_training = encoder.training
    encoder.eval()
    zs = []
    n_tok, tok_sum, tok_sq = 0, 0.0, 0.0   # float64 running stats over every (t,h,w) token
    for s in range(0, len(windows), chunk):
        x = torch.stack([dataset[pos]["context"] for pos, _ in windows[s:s + chunk]]).to(device)
        if x.shape[2] < 4:
            x = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 4 - x.shape[2]))
        h = encoder(x).float().flatten(2)                      # (B, C, T*H*W)
        zs.append(h.mean(2).cpu())
        tok = h.double().transpose(1, 2).reshape(-1, h.shape[1])  # (B*T*H*W, C)
        n_tok += tok.shape[0]; tok_sum = tok_sum + tok.sum(0); tok_sq = tok_sq + (tok ** 2).sum(0)
    encoder.train(was_training)
    mu = tok_sum / n_tok
    token_var = float((tok_sq / n_tok - mu ** 2).clamp(min=0).sum())
    return torch.cat(zs).numpy(), np.array([c for _, c in windows]), token_var
