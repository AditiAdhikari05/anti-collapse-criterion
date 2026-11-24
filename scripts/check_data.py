"""Check that the active_matter data is where the code expects it and that it loads.

Run inside the container from the repo root (download_data.slurm does this for you):
    python scripts/check_data.py

It checks the folder layout, opens every split with the same dataset class that
training uses, loads a few samples, and checks their shapes and values.
Exits with an error message if something is wrong.
"""
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physics_jepa.data import get_dataset  # noqa: E402

NUM_FRAMES = 4     # train_activematter_fall26.yaml: dataset.num_frames
RESOLUTION = 224   # configs/dataset/active_matter.yaml
NUM_CHANS = 11
EXPECTED_FILES = {"train": 45, "valid": 16, "test": 21}  # from the HuggingFace repo


def fail(msg):
    print(f"FAILED: {msg}")
    sys.exit(1)


def main():
    well_dir = os.environ.get("THE_WELL_DATA_DIR")
    if not well_dir:
        fail("THE_WELL_DATA_DIR is not set (source scripts/cluster_env.sh)")
    root = Path(well_dir) / "active_matter" / "data"
    print(f"data root: {root}")
    if not root.is_dir():
        fail(f"{root} does not exist. Did the download go to $THE_WELL_DATA_DIR/active_matter?")

    for split, n_expected in EXPECTED_FILES.items():
        files = sorted((root / split).glob("*.hdf5"))
        size_gb = sum(f.stat().st_size for f in files) / 1e9
        print(f"[{split}] {len(files)} files, {size_gb:.1f} GB")
        if len(files) != n_expected:
            fail(f"{split}: expected {n_expected} .hdf5 files, found {len(files)} (download incomplete?)")

        t0 = time.time()
        ds = get_dataset("active_matter", NUM_FRAMES, split=split, resolution=RESOLUTION, offset=1)
        print(f"[{split}] {len(ds)} (context, target) windows, index built in {time.time() - t0:.1f}s")

        for idx in (0, len(ds) // 2, len(ds) - 1):
            t0 = time.time()
            sample = ds[idx]
            ctx, tgt, params = sample["context"], sample["target"], sample["physical_params"]
            expected = (NUM_CHANS, NUM_FRAMES, RESOLUTION, RESOLUTION)
            if tuple(ctx.shape) != expected or tuple(tgt.shape) != expected:
                fail(f"{split}[{idx}]: context {tuple(ctx.shape)}, target {tuple(tgt.shape)}, expected {expected}")
            if not (torch.isfinite(ctx).all() and torch.isfinite(tgt).all()):
                fail(f"{split}[{idx}]: contains NaN or inf")
            print(f"[{split}][{idx}] ok: shape {tuple(ctx.shape)}, mean {ctx.float().mean():.3f}, "
                  f"std {ctx.float().std():.3f}, physical params {params.tolist()}, "
                  f"loaded in {time.time() - t0:.2f}s")

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
