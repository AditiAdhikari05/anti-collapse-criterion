"""Export frozen JEPA encoder embeddings in the exact format score.py wants.

One pass over the data serves several checkpoints at once (the slow part is
reading the HDF5 files, not the encoder), and it writes several pooling
variants per checkpoint so you can compare them on VAL with score.py.

Run from the repo root (so `physics_jepa` imports), e.g.:

    python scripts/export_embeddings.py \
        --data /scratch/ae2417/data \
        --ckpt vicreg=/scratch/ae2417/checkpoints/vicreg/ConvEncoder_29.pth \
        --ckpt trajreg=/scratch/fa2788/.../ConvEncoder_29.pth \
        --out /scratch/fa2788/embeddings

Output: <out>/<name>_<variant>.npz, each holding
    X_train, X_val, X_test       float32, N x d (d <= 1024)
    y_train, y_val, y_test       raw (alpha, zeta), read from the HDF5 scalars
    ids_train, ids_val, ids_test "file:object:t0" strings, from ds.index
    num_frames                   int

Pooling variants (all parameter-free, encoder frozen, no labels used):
    mean        last stage, spatial mean                      128 dims (what the team probe used)
    meanstd     last stage, spatial mean + std                256
    ms_mean     every stage, spatial mean, concatenated       368
    ms_meanstd  every stage, spatial mean + std               736
    ms_meanlogstd, *_cs (coarse-scale std), *_gram0 (stage-1 channel covariance): see pooled()
"""

import argparse
import os
import resource
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import sys
sys.path[:0] = [os.getcwd(), str(Path(__file__).resolve().parents[1])]  # repo root, if run from it or from scripts/
from physics_jepa.data import WellDatasetForJEPA

try:
    from physics_jepa.utils.model_utils import ConvEncoder
except ImportError:  # in case the team moved it
    from physics_jepa.model import ConvEncoder

SPLITS = {"train": "train", "val": "valid", "test": "test"}  # score.py name -> loader/folder name


def load_encoder(path, dims, blocks, num_frames, device):
    enc = ConvEncoder(in_chans=11, dims=list(dims), num_res_blocks=list(blocks), num_frames=num_frames)
    state = torch.load(path, map_location="cpu")
    for key in ("encoder", "model", "state_dict", "encoder_state_dict"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
            break
    for prefix in ("module.", "_orig_mod.", "encoder."):
        if all(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: v for k, v in state.items()}
    missing, unexpected = enc.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"{path}: {len(missing)} encoder weights missing, e.g. {missing[:3]}. "
                           f"Wrong checkpoint or wrong --dims/--blocks?")
    if unexpected:
        print(f"  note: {len(unexpected)} extra keys ignored in {path}")
    return enc.eval().to(device)


@torch.no_grad()
def stage_outputs(enc, x):
    """The encoder's own forward, keeping each stage's output (B, C, H, W)."""
    outs, h = [], x
    for i in range(len(enc.dims)):
        h = enc.downsample_layers[i](h)
        h = h.squeeze(2)
        h = enc.res_blocks[i](h)
        outs.append(h)
    return outs


def pooled(outs, want=None):
    """Pooling variants. Every one is parameter-free, uses only this window's own encoder
    activations, and stays <= 1024 dims. Only the variants in `want` are computed."""
    f = lambda t: t.flatten(2)  # B, C, H*W
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = PARTS[name]()
        return cache[name]

    def gram(t, k=None, corr=False):
        """Channel covariance (or correlation, off-diagonal only) over spatial positions."""
        x = f(t)[:, :k] if k else f(t)
        x = x - x.mean(-1, keepdim=True)
        c = torch.bmm(x, x.transpose(1, 2)) / x.shape[-1]
        del x
        if corr:
            d = torch.sqrt(torch.diagonal(c, dim1=1, dim2=2).clamp_min(1e-12))
            c = c / d[:, :, None] / d[:, None, :]
        i = torch.triu_indices(c.shape[1], c.shape[1], offset=1 if corr else 0)
        return c[:, i[0], i[1]].clone()

    ssqrt = lambda t: torch.sign(t) * torch.sqrt(t.abs())
    PARTS = {
        "means": lambda: [f(o).mean(-1) for o in outs],                       # 368
        "stds": lambda: [f(o).std(-1) for o in outs],                         # 368
        "logstds": lambda: [torch.log(v + 1e-6) for v in get("stds")],
        # spread after 2x2 average pooling, stages 4-5 (256): how far patterns stay correlated
        "coarse": lambda: [f(F.avg_pool2d(o, 2)).std(-1, unbiased=False) for o in outs[3:]],
        "logcoarse": lambda: [torch.log(v + 1e-6) for v in get("coarse")],
        "gram0": lambda: gram(outs[0]),                                       # 136
        "gram1": lambda: gram(outs[1]),                                       # 528
        "corrL24": lambda: gram(outs[-1], k=24, corr=True),                   # 276 (last, most trained stage)
        "corrL16": lambda: gram(outs[-1], k=16, corr=True),                   # 120
    }
    cat = lambda parts: torch.cat(parts, 1)
    last = lambda: f(outs[-1])
    VARIANTS = {
        "mean": lambda: last().mean(-1),
        "meanstd": lambda: cat([last().mean(-1), last().std(-1)]),
        "ms_mean": lambda: cat(get("means")),
        "ms_meanstd": lambda: cat(get("means") + get("stds")),                        # 736: first submission
        "ms_meanlogstd": lambda: cat(get("means") + get("logstds")),                  # 736
        "ms_meanstd_cs": lambda: cat(get("means") + get("stds") + get("coarse")),     # 992
        "ms_meanlogstd_cs": lambda: cat(get("means") + get("logstds") + get("logcoarse")),
        "ms_meanstd_gram0": lambda: cat(get("means") + get("stds") + [get("gram0")]),         # 872
        "ms_meanlogstd_gram0": lambda: cat(get("means") + get("logstds") + [get("gram0")]),   # 872
        "ms_mean_gram01": lambda: cat(get("means")[1:] + [get("gram0"), get("gram1")]),       # 1016
        "ms_mean_gram01_ssqrt": lambda: cat(get("means")[1:] + [ssqrt(get("gram0")), ssqrt(get("gram1"))]),
        "ms_meanlogstd_corrL24": lambda: cat(get("means") + get("logstds") + [get("corrL24")]),            # 1012
        "ms_meanlogstd_gram0_corrL16": lambda: cat(get("means") + get("logstds") + [get("gram0"), get("corrL16")]),  # 992
    }
    return {v: fn() for v, fn in VARIANTS.items() if not want or v in want}


def make_dataset(args, folder):
    """The loader's data_dir convention varies; try the likely roots until one finds windows."""
    root = Path(args.data)
    tries = [root, root / "data", root / "active_matter", root / "active_matter" / "data", root.parent]
    for d in tries:
        try:
            ds = WellDatasetForJEPA(data_dir=str(d), num_frames=args.num_frames, split=folder,
                                    resolution=(args.resolution, args.resolution), stride=1, noise_std=0.0)
        except (IndexError, FileNotFoundError, ValueError):
            continue
        if len(ds) > 0:
            print(f"  loader data_dir = {d}", flush=True)
            return ds
    raise SystemExit(f"no {folder} windows found under any of {[str(t) for t in tries]}")


def labels_of(path, cache={}):
    if path not in cache:
        with h5py.File(path, "r") as f:
            cache[path] = (float(f["scalars"]["alpha"][()]), float(f["scalars"]["zeta"][()]))
    return cache[path]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder that holds data/train, data/valid, data/test")
    ap.add_argument("--ckpt", action="append", required=True, help="name=path/to/ConvEncoder_XX.pth (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-frames", type=int, default=4)
    ap.add_argument("--resolution", type=int, default=224)
    ap.add_argument("--dims", type=int, nargs="+", default=[16, 32, 64, 128, 128])
    ap.add_argument("--blocks", type=int, nargs="+", default=[3, 3, 3, 9, 3])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--variants", nargs="+", default=None, help="only write these pooling variants")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(8, len(os.sched_getaffinity(0)) - args.workers)))  # CPUs Slurm gave us
    print("device:", device, flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    encs = {}
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        encs[name] = load_encoder(path, args.dims, args.blocks, args.num_frames, device)
        print(f"loaded {name}: {path}", flush=True)

    feats = {n: {} for n in encs}          # name -> variant -> split -> array
    ys, ids = {}, {}
    for split, folder in SPLITS.items():
        ds = make_dataset(args, folder)
        print(f"[{split}] {len(ds)} windows", flush=True)
        ids[split] = [f"{Path(fn).name}:{int(o)}:{int(t)}" for fn, o, t in ds.index]
        files = {p.name: str(p) for p in Path(args.data).rglob("*.h*5") if folder in p.parts}
        ys[split] = np.array([labels_of(files[Path(fn).name]) for fn, _, _ in ds.index], dtype=np.float64)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                            pin_memory=device.type == "cuda", drop_last=False,
                            prefetch_factor=2 if args.workers > 0 else None)  # each sample is ~18 MB: keep RAM small
        acc = {n: {} for n in encs}
        seen = 0
        for bi, batch in enumerate(loader):
            x = batch["context"].to(device, non_blocking=True).float()
            for n, enc in encs.items():
                outs = stage_outputs(enc, x)
                if bi == 0:  # sanity check: our stage walk equals the encoder's forward
                    ref = enc(x)
                    assert torch.allclose(ref.reshape(outs[-1].shape), outs[-1], atol=1e-4), "forward mismatch"
                for v, t in pooled(outs, args.variants).items():
                    acc[n].setdefault(v, []).append(t.float().cpu().numpy().copy())
                del outs
            seen += len(x)
            del x, batch
            if bi % 50 == 0:
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
                kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
                print(f"  {split} {seen}/{len(ds)}  peak RAM main {rss:.1f} GB, worker {kids:.1f} GB", flush=True)
        for n in encs:
            for v, chunks in acc[n].items():
                feats[n].setdefault(v, {})[split] = np.concatenate(chunks)

    for n in encs:
        for v, by_split in feats[n].items():
            path = out / f"{n}_{v}.npz"
            payload = {"num_frames": np.int64(args.num_frames)}
            for s in SPLITS:
                X = by_split[s].astype(np.float32)
                assert np.isfinite(X).all() and X.shape[1] <= 1024
                payload[f"X_{s}"] = X
                payload[f"y_{s}"] = ys[s]
                payload[f"ids_{s}"] = np.array(ids[s], dtype=str)
            np.savez(path, **payload)
            print(f"wrote {path}  d={by_split['train'].shape[1]}", flush=True)


if __name__ == "__main__":
    main()
