"""Checkpoint / resume helpers for preemptible (spot) GPU jobs.

The cloud-bursting GPUs are spot instances that can be shut down at any time.
Slurm then requeues the job (#SBATCH --requeue) and runs the same command
again. To continue instead of starting over, training writes a full
checkpoint (`last.pt`) to a fixed run directory at the end of every epoch,
and loads it on start if it exists.
"""
import os
import random
import uuid
from pathlib import Path

import numpy as np
import torch

LAST_CKPT = "last.pt"
WANDB_ID_FILE = "wandb_run_id.txt"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_last_checkpoint(run_dir, model_components, optimizer, lr_scheduler, epoch):
    """Write <run_dir>/last.pt atomically, so a preemption mid-write cannot corrupt it."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,  # last epoch that finished
        "model_components": [c.state_dict() for c in model_components],
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict() if lr_scheduler is not None else None,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp = run_dir / (LAST_CKPT + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, run_dir / LAST_CKPT)


def load_last_checkpoint(run_dir, model_components, optimizer, lr_scheduler, map_location):
    """Load <run_dir>/last.pt if it exists. Returns the epoch to start from (0 if none)."""
    path = Path(run_dir) / LAST_CKPT
    if not path.exists():
        return 0
    state = torch.load(path, map_location=map_location, weights_only=False)
    for component, sd in zip(model_components, state["model_components"]):
        component.load_state_dict(sd)
    optimizer.load_state_dict(state["optimizer"])
    if lr_scheduler is not None and state["lr_scheduler"] is not None:
        lr_scheduler.load_state_dict(state["lr_scheduler"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if state.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
    return state["epoch"] + 1


def get_or_create_wandb_id(run_dir):
    """Keep one wandb run id per run dir, so a requeued job continues the same wandb curve."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    id_file = run_dir / WANDB_ID_FILE
    if id_file.exists():
        return id_file.read_text().strip()
    run_id = uuid.uuid4().hex[:12]
    id_file.write_text(run_id)
    return run_id
