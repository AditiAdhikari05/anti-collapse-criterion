"""Evaluate frozen JEPA encoders: linear probe, kNN regression, RankMe, spectrum, per-dim std.

Give it one or more checkpoints. For each one it:
  1. loads the encoder (frozen, eval mode) with the config saved next to it,
  2. embeds every (context) window of each split and mean-pools the encoder's
     128 x H x W output map to one 128-dim vector,
  3. z-scores alpha and zeta with the TRAIN mean/std,
  4. linear probe: one linear layer (128 -> 1 per target), fit on train by least
     squares (MSE); ridge strength picked on val,
  5. kNN regression: average label of the k nearest train embeddings (Euclidean);
     k picked on val,
  6. collapse diagnostics on train embeddings: RankMe, eigenvalues of the
     embedding covariance, std of every dimension.

Results for every run go into one output folder. Running the script again with a
new checkpoint (for example our own criterion) adds it to the same table and plots:
  <out>/summary.md, <out>/summary.csv, <out>/spectrum.png, <out>/per_dim_std.png
  <out>/<name>/metrics.json and cached embeddings_<split>.npz

Splits: train is only used to fit the probe / build the kNN set, val only to pick
the ridge strength and k. The test split is skipped unless you pass --test: per
the brief, test is for the final evaluation only.

Usage (inside the container, from the repo root):
  python scripts/evaluate.py RUN [RUN ...] [--names A B ...] [--out DIR] [--test]
  RUN = a run folder (uses its newest ConvEncoder_<epoch>.pth), a ConvEncoder_*.pth
        file, or a last.pt file.
  python scripts/evaluate.py --plots-only --out DIR   # redraw table + plots, no GPU
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

DEFAULT_CONFIG = REPO / "configs" / "train_activematter_fall26.yaml"
RIDGE_GRID = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
K_GRID = [1, 3, 5, 10, 20, 50, 100]
RANKME_MAX_SAMPLES = 25600  # as in the RankMe paper
SEED = 0


# ----------------------------------------------------------------------------
# Loading checkpoints
# ----------------------------------------------------------------------------

def find_encoder_file(run: Path) -> Path:
    """Run folder -> newest ConvEncoder_<epoch>.pth (or last.pt). Files are returned as is."""
    if run.is_file():
        return run
    if not run.is_dir():
        raise FileNotFoundError(f"{run} does not exist")
    epochs = {}
    for f in run.glob("ConvEncoder_*.pth"):
        m = re.fullmatch(r"ConvEncoder_(\d+)\.pth", f.name)  # skips ConvEncoder_step<i>.pth
        if m:
            epochs[int(m.group(1))] = f
    if epochs:
        return epochs[max(epochs)]
    if (run / "last.pt").exists():
        return run / "last.pt"
    raise FileNotFoundError(f"no ConvEncoder_<epoch>.pth or last.pt in {run}")


def load_config(encoder_file: Path):
    from omegaconf import OmegaConf
    cfg_file = encoder_file.parent / "config.yaml"
    if cfg_file.exists():
        return OmegaConf.load(cfg_file), cfg_file
    from physics_jepa.utils.hydra import compose
    print(f"WARNING: no config.yaml next to {encoder_file}, using {DEFAULT_CONFIG}")
    return compose(str(DEFAULT_CONFIG)), DEFAULT_CONFIG


def build_encoder(cfg):
    """Same constructor training uses, so a changed encoder config is picked up automatically."""
    from physics_jepa.model import get_model_and_loss_cnn
    encoder, _, _ = get_model_and_loss_cnn(
        cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames,
        in_chans=cfg.dataset.num_chans,
    )
    return encoder


def load_encoder(encoder_file: Path, cfg, device):
    encoder = build_encoder(cfg)
    state = torch.load(encoder_file, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_components" in state:  # last.pt from resume support
        state = state["model_components"][0]
    state = {k.replace("module.", ""): v for k, v in state.items()}
    encoder.load_state_dict(state)
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


def default_name(encoder_file: Path) -> str:
    # files like checkpoints/baselines/vicreg_ConvEncoder_29.pth -> "vicreg"
    m = re.fullmatch(r"(.+?)_ConvEncoder_\d+\.pth", encoder_file.name)
    if m:
        return m.group(1)
    # run folders like active_matter-4frames-cnn-jepa-vicreg/ConvEncoder_29.pth -> "vicreg"
    run_dir = encoder_file.parent.name
    return re.sub(r"^.*-jepa-", "", run_dir) or run_dir


# ----------------------------------------------------------------------------
# Embeddings
# ----------------------------------------------------------------------------

def pooled_embedding(encoder, x):
    """Encoder output (B, C, H, W) or (B, C, T, H, W) -> mean over all spatial/time axes -> (B, C)."""
    if x.shape[2] < 4:  # same padding as Trainer.step
        x = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 4 - x.shape[2]))
    out = encoder(x)
    return out.flatten(2).mean(dim=2)


def label_names(split_dir: Path):
    """alpha/zeta order exactly as the dataset returns them (h5 'scalars' keys without L)."""
    import h5py
    first = sorted(split_dir.glob("*.hdf5"))[0]
    with h5py.File(first, "r") as f:
        return [k for k in f["scalars"].keys() if k != "L"]


def embed_split(encoder, cfg, split, device, batch_size, num_workers, limit=None):
    from physics_jepa.data import get_dataset
    ds = get_dataset(
        cfg.dataset.name, cfg.dataset.num_frames, split=split,
        resolution=cfg.dataset.get("resolution", None),
        offset=cfg.dataset.get("offset", None),
        noise_std=0.0,  # no input noise at evaluation
    )
    if limit is not None:
        ds = torch.utils.data.Subset(ds, list(range(min(limit, len(ds)))))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers, pin_memory=device.type == "cuda")
    embs, labels = [], []
    t0 = time.time()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            embs.append(pooled_embedding(encoder, batch["context"].to(device)).float().cpu())
            labels.append(batch["physical_params"].float())
            if i % 50 == 0:
                print(f"  {split}: batch {i}/{len(loader)} ({time.time() - t0:.0f}s)", flush=True)
    return torch.cat(embs).numpy(), torch.cat(labels).numpy()


# ----------------------------------------------------------------------------
# Metrics (pure numpy / torch, no GPU needed)
# ----------------------------------------------------------------------------

def zscore_stats(a):
    mu = a.mean(0)
    sd = a.std(0)
    return mu, np.where(sd > 0, sd, 1.0)


def fit_ridge(x, y, lam):
    """Least-squares linear layer y ~ x W + b (MSE), with ridge penalty lam * N * ||W||^2."""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    if lam == 0:
        w = np.linalg.lstsq(xc, yc, rcond=None)[0]
    else:
        a = xc.T @ xc + lam * len(x) * np.eye(x.shape[1])
        w = np.linalg.solve(a, xc.T @ yc)
    return w, ym - xm @ w


def linear_probe(xtr, ytr, xva, yva, extra=None):
    """Per target: pick ridge strength on val. Returns val MSE (+ MSE on `extra` splits)."""
    mu, sd = zscore_stats(xtr)  # feature scaling only helps the solver; it is folded into the layer
    f = lambda x: (x - mu) / sd
    out = {}
    for j in range(ytr.shape[1]):
        best = None
        for lam in RIDGE_GRID:
            w, b = fit_ridge(f(xtr), ytr[:, j:j + 1], lam)
            mse = float(np.mean((f(xva) @ w + b - yva[:, j:j + 1]) ** 2))
            if best is None or mse < best[0]:
                best = (mse, lam, w, b)
        mse, lam, w, b = best
        res = {"val_mse": mse, "ridge_lambda": lam,
               "train_mse": float(np.mean((f(xtr) @ w + b - ytr[:, j:j + 1]) ** 2))}
        for name, (x, y) in (extra or {}).items():
            res[f"{name}_mse"] = float(np.mean((f(x) @ w + b - y[:, j:j + 1]) ** 2))
        out[j] = res
    return out


def knn_predict(xtr, ytr, xq, ks, chunk=2048):
    """Mean label of the k nearest train points (Euclidean), for every k in ks."""
    xtr_t = torch.from_numpy(xtr).double()
    ytr_t = torch.from_numpy(ytr).double()
    kmax = min(max(ks), len(xtr))
    preds = {k: [] for k in ks}
    for s in range(0, len(xq), chunk):
        d = torch.cdist(torch.from_numpy(xq[s:s + chunk]).double(), xtr_t)
        idx = d.topk(kmax, largest=False).indices
        nb = ytr_t[idx]  # (q, kmax, targets)
        for k in ks:
            preds[k].append(nb[:, :min(k, kmax)].mean(1))
    return {k: torch.cat(v).numpy() for k, v in preds.items()}


def knn_regression(xtr, ytr, xva, yva, extra=None):
    pv = knn_predict(xtr, ytr, xva, K_GRID)
    pe = {name: knn_predict(xtr, ytr, x, K_GRID) for name, (x, _) in (extra or {}).items()}
    out = {}
    for j in range(ytr.shape[1]):
        mses = {k: float(np.mean((pv[k][:, j] - yva[:, j]) ** 2)) for k in K_GRID}
        k = min(mses, key=mses.get)
        res = {"val_mse": mses[k], "k": k}
        for name, (_, y) in (extra or {}).items():
            res[f"{name}_mse"] = float(np.mean((pe[name][k][:, j] - y[:, j]) ** 2))
        out[j] = res
    return out


def rankme(z, eps=1e-7):
    """RankMe (Garrido et al. 2023): exp of the entropy of the normalised singular values."""
    s = np.linalg.svd(z.astype(np.float64), compute_uv=False)
    p = s / s.sum() + eps
    return float(np.exp(-(p * np.log(p)).sum()))


def subsample(z, n, seed=SEED):
    if len(z) <= n:
        return z
    return z[np.random.default_rng(seed).permutation(len(z))[:n]]


def collapse_stats(z):
    zc = z.astype(np.float64) - z.mean(0)
    eig = np.sort(np.linalg.eigvalsh(zc.T @ zc / (len(z) - 1)))[::-1].clip(min=0)
    std = z.std(0)
    return {
        "rankme": rankme(subsample(z, RANKME_MAX_SAMPLES)),
        "embedding_dim": int(z.shape[1]),
        "eigenvalues": eig.tolist(),
        "per_dim_std": std.tolist(),
        "mean_dim_std": float(std.mean()),
        "dims_std_below_0.01": int((std < 0.01).sum()),
        "top1_eig_fraction": float(eig[0] / eig.sum()) if eig.sum() > 0 else 1.0,
    }


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------

def evaluate_run(run: Path, name: str | None, out: Path, args, device):
    encoder_file = find_encoder_file(run).resolve()
    name = name or default_name(encoder_file)
    run_out = out / name
    run_out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name}: {encoder_file}", flush=True)
    cfg, cfg_file = load_config(encoder_file)

    splits = ["train", "val"] + (["test"] if args.test else [])
    encoder = None
    data = {}
    for split in splits:
        cache = run_out / f"embeddings_{split}.npz"
        key = f"{encoder_file}:{encoder_file.stat().st_mtime_ns}:limit={args.limit}"
        if cache.exists():
            c = np.load(cache, allow_pickle=False)
            if str(c["key"]) == key:
                print(f"  {split}: using cached embeddings {cache}")
                data[split] = (c["emb"], c["labels"])
                continue
        if encoder is None:
            encoder = load_encoder(encoder_file, cfg, device)
        emb, labels = embed_split(encoder, cfg, split, device, args.batch_size, args.num_workers, args.limit)
        np.savez(cache, emb=emb, labels=labels, key=np.array(key))
        data[split] = (emb, labels)
        print(f"  {split}: {emb.shape[0]} windows, embedding dim {emb.shape[1]}")

    names = label_names(Path(os.environ["THE_WELL_DATA_DIR"]) / cfg.dataset.name / "data" / "train")

    (xtr, ltr), (xva, lva) = data["train"], data["val"]
    lmu, lsd = zscore_stats(ltr)  # z-score labels with TRAIN statistics
    z = lambda l: (l - lmu) / lsd
    ytr, yva = z(ltr), z(lva)
    extra = {"test": (data["test"][0], z(data["test"][1]))} if args.test else None

    lin = linear_probe(xtr, ytr, xva, yva, extra)
    knn = knn_regression(xtr, ytr, xva, yva, extra)

    metrics = {
        "name": name,
        "encoder_file": str(encoder_file),
        "config_file": str(cfg_file),
        "label_names": names,
        "label_train_mean": lmu.tolist(),
        "label_train_std": lsd.tolist(),
        "n_windows": {s: int(len(d[0])) for s, d in data.items()},
        "limit": args.limit,
        "seed": SEED,
        # MSE of always predicting the train mean: the "no information" reference
        "val_mse_predict_mean": {n: float(np.mean(yva[:, j] ** 2)) for j, n in enumerate(names)},
        "linear": {n: lin[j] for j, n in enumerate(names)},
        "knn": {n: knn[j] for j, n in enumerate(names)},
        "train_embeddings": collapse_stats(xtr),
        "val_rankme": rankme(subsample(xva, RANKME_MAX_SAMPLES)),
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (run_out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"  saved {run_out / 'metrics.json'}")
    return metrics


# ----------------------------------------------------------------------------
# Summary table and plots over every run in the output folder
# ----------------------------------------------------------------------------

def load_all_metrics(out: Path):
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("*/metrics.json"))]
    order = {"noreg": 0, "vicreg": 1, "sigreg": 2}
    return sorted(runs, key=lambda m: (order.get(m["name"], 9), m["name"]))


def write_summary(out: Path, runs):
    if not runs:
        print(f"no metrics.json files in {out}")
        return
    targets = runs[0]["label_names"]
    has_test = any("test_mse" in r["linear"][targets[0]] for r in runs)
    cols = ["run"]
    for probe in ("linear", "knn"):
        for n in targets:
            cols.append(f"{probe} {n} val")
            if has_test:
                cols.append(f"{probe} {n} test")
    cols += ["RankMe (train)", "RankMe (val)", "dims std<0.01", "mean dim std", "top eig share"]
    rows = []
    for r in runs:
        row = [r["name"] + (f" (limit {r['limit']})" if r.get("limit") else "")]
        for probe in ("linear", "knn"):
            for n in targets:
                row.append(f"{r[probe][n]['val_mse']:.4f}")
                if has_test:
                    t = r[probe][n].get("test_mse")
                    row.append(f"{t:.4f}" if t is not None else "-")
        e = r["train_embeddings"]
        row += [f"{e['rankme']:.1f} / {e['embedding_dim']}", f"{r['val_rankme']:.1f}",
                str(e["dims_std_below_0.01"]), f"{e['mean_dim_std']:.3g}", f"{e['top1_eig_fraction']:.2f}"]
        rows.append(row)

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    ref = runs[0]["val_mse_predict_mean"]
    md = ["# Frozen-encoder evaluation", "",
          "MSE on z-scored labels (lower is better). Predicting the train mean gives val MSE "
          + ", ".join(f"{k} {v:.3f}" for k, v in ref.items()) + ".", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", "Chosen hyperparameters (picked on val):", ""]
    for r in runs:
        md.append(f"- {r['name']}: ridge lambda "
                  + ", ".join(f"{n}={r['linear'][n]['ridge_lambda']:g}" for n in r["label_names"])
                  + "; k " + ", ".join(f"{n}={r['knn'][n]['k']}" for n in r["label_names"])
                  + f"; checkpoint `{r['encoder_file']}`")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md))


def make_plots(out: Path, runs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: skipped plots (numbers are in metrics.json; "
              "rerun with --plots-only where matplotlib exists)")
        return
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in runs:
        eig = np.array(r["train_embeddings"]["eigenvalues"])
        ax.semilogy(np.arange(1, len(eig) + 1), np.maximum(eig, 1e-12),
                    label=f"{r['name']} (RankMe {r['train_embeddings']['rankme']:.1f})")
    ax.set_xlabel("eigenvalue index (sorted)")
    ax.set_ylabel("eigenvalue of embedding covariance (log)")
    ax.set_title("Embedding covariance spectrum (train, mean-pooled)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "spectrum.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for r in runs:
        std = np.sort(np.array(r["train_embeddings"]["per_dim_std"]))[::-1]
        ax.semilogy(np.arange(1, len(std) + 1), np.maximum(std, 1e-12), label=r["name"])
    ax.set_xlabel("embedding dimension (sorted by std)")
    ax.set_ylabel("std over train windows (log)")
    ax.set_title("Per-dimension standard deviation")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "per_dim_std.png", dpi=150)
    plt.close(fig)
    print(f"plots: {out / 'spectrum.png'}, {out / 'per_dim_std.png'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", type=Path, help="run folders, ConvEncoder_*.pth or last.pt files")
    p.add_argument("--names", nargs="*", help="names for the runs (default: from the run folder)")
    p.add_argument("--out", type=Path, default=Path(f"/scratch/{os.environ.get('USER', 'me')}/eval_results"))
    p.add_argument("--test", action="store_true", help="also report the test split (final evaluation only)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--limit", type=int, default=None, help="only the first N windows per split (quick test)")
    p.add_argument("--plots-only", action="store_true", help="only redraw table and plots from saved metrics")
    args = p.parse_args()

    if args.names and len(args.names) != len(args.runs):
        p.error("--names needs one name per run")
    args.out.mkdir(parents=True, exist_ok=True)

    if not args.plots_only:
        if not args.runs:
            p.error("give at least one run (or --plots-only)")
        if not os.environ.get("THE_WELL_DATA_DIR"):
            p.error("THE_WELL_DATA_DIR is not set (source scripts/cluster_env.sh)")
        import multiprocessing as mp
        mp.set_start_method("fork", force=True)  # same as train_jepa.py, for the dataloader workers
        torch.manual_seed(SEED)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"device: {device}")
        for i, run in enumerate(args.runs):
            evaluate_run(run, args.names[i] if args.names else None, args.out, args, device)

    runs = load_all_metrics(args.out)
    write_summary(args.out, runs)
    make_plots(args.out, runs)


if __name__ == "__main__":
    main()
