import torch
from physics_jepa.regularizers.trajreg import TrajReg
from physics_jepa.regularizers.sigreg_fixed import FixedSIGRegLoss

torch.manual_seed(0)
B, C = 32, 16


def good_batch():
    # pooled embeddings ~ N(0, I): constant over (t, h, w) so pooling keeps unit variance
    c = torch.randn(B, C, 1, 1, 1).expand(B, C, 2, 4, 4).contiguous()
    return c, c + 0.01 * torch.randn_like(c)


def test_fixture_pooled_std_is_near_one():
    from physics_jepa.regularizers.trajreg import pool_channels
    c, t = good_batch()
    for z in (c, t):
        std = pool_channels(z).std(dim=0)
        assert 0.7 < std.mean() < 1.3, std.mean()


def test_collapsed_gives_high_var():
    reg = TrajReg()
    c, t = good_batch()
    _, ok = reg(c, t)
    z = torch.zeros(B, C, 2, 4, 4) + 0.3
    _, bad = reg(z, z.clone())
    assert bad["traj_var"] > 0.9 and bad["traj_var"] > 10 * ok["traj_var"]


def test_rank1_gives_high_cov():
    reg = TrajReg()
    c, t = good_batch()
    _, ok = reg(c, t)
    u = torch.randn(B, 1, 1, 1, 1)
    r1 = u.expand(B, C, 2, 4, 4).contiguous()      # every channel identical -> rank 1
    _, bad = reg(r1, r1 + 0.01 * torch.randn_like(r1))
    assert bad["traj_cov"] > 10 * ok["traj_cov"] and bad["traj_cov"] > 1.0


def test_mismatched_gives_high_A():
    reg = TrajReg()
    c, t = good_batch()
    _, ok = reg(c, t)
    _, bad = reg(c, torch.randn(B, C, 1, 1, 1).expand_as(c).contiguous())
    assert ok["traj_A"] < 0.01 and bad["traj_A"] > 0.5


def test_grads_flow_to_both_inputs():
    reg = TrajReg()
    c, t = good_batch()
    c.requires_grad_(); t.requires_grad_()
    loss, _ = reg(c, t + torch.randn_like(t))
    loss.backward()
    assert c.grad is not None and t.grad is not None
    assert c.grad.abs().sum() > 0 and t.grad.abs().sum() > 0


def test_only_first_k_channels_and_fp32():
    reg = TrajReg(k=6)
    c, t = good_batch()
    c = c.requires_grad_()
    loss, _ = reg(c.half() if False else c, t)
    loss.backward()
    assert c.grad[:, 6:].abs().sum() == 0 and c.grad[:, :6].abs().sum() > 0
    l16, _ = reg(c.detach().bfloat16(), t.bfloat16())
    assert l16.dtype == torch.float32


def test_fixed_sigreg_resamples_projections():
    f = FixedSIGRegLoss(2, 1, num_slices=64)
    x = torch.randn(8, 4, 2, 2, 2); y = torch.randn(8, 4, 2, 2, 2)
    a = f(x, y)["bcs_loss"]; b = f(x, y)["bcs_loss"]
    assert f.bcs.step == 2 and a != b          # different projections each step


def test_default_k_is_8_and_overridable():
    from omegaconf import OmegaConf
    assert TrajReg().k == 8
    assert TrajReg.from_cfg(OmegaConf.create({})).k == 8
    assert TrajReg.from_cfg(OmegaConf.create({"trajreg_k": 16})).k == 16
    c, t = good_batch()
    c.requires_grad_()
    TrajReg()(c, t)[0].backward()
    assert c.grad[:, 8:].abs().sum() == 0 and c.grad[:, :8].abs().sum() > 0


# ---- warm-up option -------------------------------------------------------
def test_warmup_fix_off_by_default_and_linear_when_on():
    import numpy as np
    from omegaconf import OmegaConf
    from physics_jepa.utils.warmup_fix import warmup_fix_steps
    from physics_jepa.utils.model_utils import cosine_schedule_array
    assert warmup_fix_steps(OmegaConf.create({}), 100, 4, 0) == 0
    assert warmup_fix_steps(OmegaConf.create({"warmup_fix_epochs": 0}), 100, 4, 7) == 7   # unchanged
    n = warmup_fix_steps(OmegaConf.create({"warmup_fix_epochs": 2}), 100, 4, 0)
    assert n == 200
    sched = cosine_schedule_array(base_value=1e-3, final_value=1e-6, steps=1000, warmup_steps=n // 4,
                                  start_warmup_value=1e-6)
    w = sched[: n // 4]
    assert np.all(np.diff(w) > 0) and abs(w[0] - 1e-6) < 1e-9 and abs(w[-1] - 1e-3) < 1e-9
    assert np.allclose(np.diff(w), np.diff(w)[0], rtol=1e-3)                              # linear


# ---- collapse diagnostics -------------------------------------------------
def test_diagnostics_detect_collapse_and_clip_structure():
    import numpy as np
    from physics_jepa.diagnostics import collapse_diagnostics
    rng = np.random.default_rng(0)
    N, Cc, n_clips = 400, 16, 20
    ids = np.repeat(np.arange(n_clips), N // n_clips)
    iso = collapse_diagnostics(rng.standard_normal((N, Cc)), ids)
    assert iso["rankme"] > 0.8 * Cc and iso["top_eig_share"] < 0.2 and iso["between_traj_share"] < 0.2
    rank1 = collapse_diagnostics(rng.standard_normal((N, 1)) @ rng.standard_normal((1, Cc)), ids)
    assert rank1["rankme"] < 1.5 and rank1["top_eig_share"] > 0.99
    const = collapse_diagnostics(np.full((N, Cc), 0.5), ids)
    assert const["std_max"] < 1e-9 and const["dims_std_below_0.01"] == Cc
    per_clip = rng.standard_normal((n_clips, Cc))[ids]                      # all variance between clips
    assert collapse_diagnostics(per_clip + 1e-3 * rng.standard_normal((N, Cc)), ids)["between_traj_share"] > 0.99


def test_fixed_window_selection_is_deterministic_and_label_free():
    from physics_jepa.diagnostics import select_fixed_windows
    class Fake:
        subset_indices = None
        index = [(f"f{f}.h5", o, t) for f in range(2) for o in range(5) for t in range(0, 40, 4)]
        def __len__(self): return len(self.index)
    a, b = select_fixed_windows(Fake(), 4, 3), select_fixed_windows(Fake(), 4, 3)
    assert a == b and len(a) == 12 and len({c for _, c in a}) == 4


def test_between_clip_share_patch():
    import numpy as np
    from physics_jepa.diagnostics import collapse_diagnostics
    rng = np.random.default_rng(0)
    N, C, P = 40, 6, 50                       # windows, channels, tokens per window
    ids = np.repeat(np.arange(4), 10)
    base = rng.standard_normal((N, C))
    tok = base[:, None, :] + 0.5 * rng.standard_normal((N, P, C))   # tokens = window mean + patch noise
    z = tok.mean(1)
    tv = float(tok.reshape(-1, C).var(0).sum())
    share = collapse_diagnostics(z, ids, tv)["between_clip_share_patch"]
    assert abs(share - z.var(0).sum() / tv) < 1e-12 and 0.6 < share < 1.0
    assert "between_clip_share_patch" not in collapse_diagnostics(z, ids)
