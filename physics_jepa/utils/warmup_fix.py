"""Opt-in linear LR warm-up for the corrected-SIGReg runs (++train.warmup_fix_epochs, 0 = off)."""
import math


def warmup_fix_steps(train_cfg, steps_per_epoch, grad_accum_steps, current_warmup_steps=0):
    """Return the warm-up length in *forward* steps, or `current_warmup_steps` unchanged if off.

    steps_per_epoch: train.steps if set, else len(train_loader) (same rule as Trainer.training_loop).
    The result feeds the existing cosine scheduler, whose warm-up is linear from min_lr to lr.
    """
    epochs = float(train_cfg.get("warmup_fix_epochs", 0) or 0)
    if epochs <= 0:
        return current_warmup_steps
    return max(current_warmup_steps, int(math.ceil(epochs * steps_per_epoch)))
