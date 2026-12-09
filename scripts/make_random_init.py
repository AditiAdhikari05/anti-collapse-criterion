"""Save an untrained (randomly initialised) ConvEncoder as an eval baseline.

Builds the encoder exactly as evaluate.py does (get_model_and_loss_cnn on
configs/train_activematter_fall26.yaml), seeds with 0, saves the state dict and the
composed config next to it so evaluate.py reads the same architecture.
No data, no labels, no training. Usage: python scripts/make_random_init.py [--seed 0]
"""
import argparse
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from physics_jepa.model import get_model_and_loss_cnn
from physics_jepa.utils.checkpoint import seed_everything
from physics_jepa.utils.hydra import compose

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", type=Path, default=Path("/scratch/ae2417/checkpoints/random-init"))
args = p.parse_args()

cfg = compose(str(REPO / "configs" / "train_activematter_fall26.yaml"))
seed_everything(args.seed)
encoder, _, _ = get_model_and_loss_cnn(
    cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames,
    in_chans=cfg.dataset.num_chans,
)
args.out.mkdir(parents=True, exist_ok=True)
torch.save(encoder.state_dict(), args.out / "ConvEncoder_0.pth")
OmegaConf.save(cfg, args.out / "config.yaml")
n = sum(p.numel() for p in encoder.parameters())
print(f"saved {args.out/'ConvEncoder_0.pth'} ({n/1e6:.2f}M encoder params, seed {args.seed})")
