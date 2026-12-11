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
    ms_meanstd_pca64 / _pca128   top PCs of ms_meanstd, PCA fit on train only
"""

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import torch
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


def pooled(outs):
    f = lambda t: t.flatten(2)  # B, C, H*W
    last = f(outs[-1])
    return {
        "mean": last.mean(-1),
        "meanstd": torch.cat([last.mean(-1), last.std(-1)], 1),
        "ms_mean": torch.cat([f(o).mean(-1) for o in outs], 1),
        "ms_meanstd": torch.cat([f(o).mean(-1) for o in outs] + [f(o).std(-1) for o in outs], 1),
    }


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
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - args.workers))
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
        ds = WellDatasetForJEPA(data_dir=args.data, num_frames=args.num_frames, split=folder,
                                resolution=(args.resolution, args.resolution), stride=1, noise_std=0.0)
        print(f"[{split}] {len(ds)} windows", flush=True)
        ids[split] = [f"{Path(fn).name}:{int(o)}:{int(t)}" for fn, o, t in ds.index]
        files = {p.name: str(p) for p in (Path(args.data) / "data" / folder).rglob("*.h*5")}
        ys[split] = np.array([labels_of(files[Path(fn).name]) for fn, _, _ in ds.index], dtype=np.float64)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                            pin_memory=device.type == "cuda", drop_last=False)
        acc = {n: {} for n in encs}
        seen = 0
        for bi, batch in enumerate(loader):
            x = batch["context"].to(device, non_blocking=True).float()
            for n, enc in encs.items():
                outs = stage_outputs(enc, x)
                if bi == 0:  # sanity check: our stage walk equals the encoder's forward
                    ref = enc(x)
                    assert torch.allclose(ref.reshape(outs[-1].shape), outs[-1], atol=1e-4), "forward mismatch"
                for v, t in pooled(outs).items():
                    acc[n].setdefault(v, []).append(t.float().cpu().numpy())
            seen += len(x)
            if bi % 50 == 0:
                print(f"  {split} {seen}/{len(ds)}", flush=True)
        for n in encs:
            for v, chunks in acc[n].items():
                feats[n].setdefault(v, {})[split] = np.concatenate(chunks)

    for n in encs:
        # PCA variants of ms_meanstd, fit on train only
        base = feats[n]["ms_meanstd"]
        mu = base["train"].mean(0)
        sd = base["train"].std(0) + 1e-8
        _, _, vt = np.linalg.svd((base["train"] - mu) / sd, full_matrices=False)
        for k in (64, 128):
            feats[n][f"ms_meanstd_pca{k}"] = {s: ((base[s] - mu) / sd) @ vt[:k].T for s in SPLITS}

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
