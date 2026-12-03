#!/bin/bash
#SBATCH --job-name=eval
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out
#
# Frozen-encoder evaluation: linear probe + kNN (alpha, zeta), RankMe,
# covariance spectrum, per-dimension std. See scripts/evaluate.py.
#
# Usage (from the repo root), with any number of checkpoints:
#   sbatch scripts/eval.slurm RUN [RUN ...] [--names A B ...] [--out DIR] [--test]
# Example (the three baselines):
#   C=/scratch/<owner-netid>/checkpoints/active_matter-4frames-cnn-jepa
#   sbatch scripts/eval.slurm $C-noreg $C-vicreg $C-sigreg
#
# Embeddings are cached per run, so a requeued job does not start over.

set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"
echo "job $SLURM_JOB_ID on $(hostname), $(date)"
echo "args: $*"

run_in_env python scripts/evaluate.py "$@"
echo "finished $(date)"
