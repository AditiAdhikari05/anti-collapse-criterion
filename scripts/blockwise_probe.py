"""Block-wise probe: how much alpha/zeta information sits in channels 0-7 vs 8-127?

For each run: embed train + val (mean-pooled 128-dim encoder output), then fit the
linear probe and kNN regression (z-scored alpha, zeta; train stats) on three feature
sets: channels 0-7, channels 8-127, and all 128. Embedding, ridge and kNN code is
imported from scripts/evaluate.py (unchanged), so numbers are directly comparable
with the round-1 tables. Val only; the test split is never touched.

Embeddings are reused from an earlier evaluate.py cache when the cache key matches
(same encoder file + mtime, no --limit); otherwise they are computed and cached.

Usage (inside the container, from the repo root):
  python scripts/blockwise_probe.py [--num-workers 2] [--out results/blockwise]
  python scripts/blockwise_probe.py --limit 64 --out /tmp/bw_debug     # tiny CPU test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # import evaluate.py as a sibling
import evaluate as ev  # noqa: E402  (also puts the repo root on sys.path)

CKPT = Path(f"/scratch/{os.environ.get('USER', 'me')}/checkpoints/active_matter-4frames-cnn-jepa")
# (name, encoder file). vicreg-b16-e8 is the control.
RUNS = [
    ("trajreg-b16-e8", CKPT.parent / (CKPT.name + "-trajreg-b16-e8") / "ConvEncoder_7.pth"),
    ("trajreg-wA0-b16-e8", CKPT.parent / (CKPT.name + "-trajreg-wA0-b16-e8") / "ConvEncoder_7.pth"),
    ("vicreg-b16-e8", CKPT.parent / (CKPT.name + "-vicreg-b16") / "ConvEncoder_7.pth"),
]
FEATURE_SETS = {"ch0-7": slice(0, 8), "ch8-127": slice(8, 128), "all128": slice(0, 128)}
# evaluate.py caches (<dir>/<name>/embeddings_<split>.npz) that we may reuse read-only
REUSE_DIRS = [Path(f"/scratch/{os.environ.get('USER', 'me')}/eval_results_cpu"),
              Path(f"/scratch/{os.environ.get('USER', 'me')}/eval_results")]


def get_embeddings(name, encoder_file, args, device):
    """{split: (emb, labels)} for train and val, from cache if the key matches."""
    key = f"{encoder_file}:{encoder_file.stat().st_mtime_ns}:limit={args.limit}"
    own = args.cache / name
    own.mkdir(parents=True, exist_ok=True)
    cfg = encoder = None
    data = {}
    for split in ("train", "val"):
        for d in [own] + [r / name for r in REUSE_DIRS]:
            f = d / f"embeddings_{split}.npz"
            if f.exists():
                c = np.load(f, allow_pickle=False)
                if str(c["key"]) == key:
                    print(f"  {split}: cached embeddings {f}", flush=True)
                    data[split] = (c["emb"], c["labels"])
                    break
        else:
            if encoder is None:
                cfg, _ = ev.load_config(encoder_file)
                encoder = ev.load_encoder(encoder_file, cfg, device)
            emb, labels = ev.embed_split(encoder, cfg, split, device, args.batch_size,
                                         args.num_workers, args.limit)
            np.savez(own / f"embeddings_{split}.npz", emb=emb, labels=labels, key=np.array(key))
            data[split] = (emb, labels)
    return data


def probe_block(xtr, ytr, xva, yva, names):
    lin = ev.linear_probe(xtr, ytr, xva, yva)
    knn = ev.knn_regression(xtr, ytr, xva, yva)
    return {"linear": {n: lin[j] for j, n in enumerate(names)},
            "knn": {n: knn[j] for j, n in enumerate(names)}}


def run_one(name, encoder_file, args, device):
    print(f"\n=== {name}: {encoder_file}", flush=True)
    data = get_embeddings(name, encoder_file, args, device)
    (xtr, ltr), (xva, lva) = data["train"], data["val"]
    assert xtr.shape[1] == 128, f"expected 128-dim embeddings, got {xtr.shape[1]}"
    cfg, _ = ev.load_config(encoder_file)
    names = ev.label_names(Path(os.environ["THE_WELL_DATA_DIR"]) / cfg.dataset.name / "data" / "train")
    lmu, lsd = ev.zscore_stats(ltr)  # TRAIN statistics only
    ytr, yva = (ltr - lmu) / lsd, (lva - lmu) / lsd

    res = {"name": name, "encoder_file": str(encoder_file), "label_names": names,
           "n_windows": {"train": int(len(xtr)), "val": int(len(xva))}, "limit": args.limit,
           "val_mse_predict_mean": {n: float(np.mean(yva[:, j] ** 2)) for j, n in enumerate(names)},
           "features": {}, "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for fs, sl in FEATURE_SETS.items():
        print(f"  probing {fs}", flush=True)
        res["features"][fs] = {"n_channels": int(sl.stop - sl.start),
                               **probe_block(xtr[:, sl], ytr, xva[:, sl], yva, names)}
        for kind in ("linear", "knn"):
            print("    " + kind + ": " + "  ".join(
                f"{n}={res['features'][fs][kind][n]['val_mse']:.4f}" for n in names), flush=True)
    (args.out / f"{name}.json").write_text(json.dumps(res, indent=1))
    return res


def write_summary(out: Path, results):
    names = results[0]["label_names"]
    lines = ["# Block-wise probe (val MSE on z-scored targets, lower is better)", "",
             "Pooled 128-dim embeddings; feature sets = channels 0-7, 8-127, all 128. "
             "Linear = ridge picked on val; kNN = k picked on val (Euclidean, raw features). "
             "Predict-the-mean reference is ~1.0.", ""]
    for kind, title in (("linear", "Linear probe"), ("knn", "kNN regression")):
        lines += [f"## {title}", "",
                  "| run | features | " + " | ".join(names) + " | mean |",
                  "|---|---|" + "---|" * (len(names) + 1)]
        for r in results:
            for fs in FEATURE_SETS:
                v = [r["features"][fs][kind][n]["val_mse"] for n in names]
                lines.append(f"| {r['name']} | {fs} | " + " | ".join(f"{x:.4f}" for x in v)
                             + f" | {np.mean(v):.4f} |")
        lines.append("")
    lim = results[0]["limit"]
    if lim is not None:
        lines.append(f"**DEBUG run: only the first {lim} windows per split. Not real results.**")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"saved {out / 'summary.md'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ev.REPO / "results" / "blockwise")
    p.add_argument("--cache", type=Path, default=Path(f"/scratch/{os.environ.get('USER', 'me')}/blockwise_cache"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--limit", type=int, default=None, help="only the first N windows per split (quick test)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = [run_one(n, f, args, device) for n, f in RUNS]
    write_summary(args.out, results)


if __name__ == "__main__":
    main()
