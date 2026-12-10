#!/bin/bash
#SBATCH --job-name=blockwise-probe
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=22G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out
#
# CPU block-wise probe (channels 0-7 / 8-127 / all) for trajreg, trajreg-wA0 and the
# vicreg control. Val only. Reuses cached embeddings from eval_results_cpu when valid.
# Usage: sbatch scripts/blockwise_probe.slurm

set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"
echo "job $SLURM_JOB_ID on $(hostname), $(date)"

run_in_env python scripts/blockwise_probe.py \
  --num-workers 2 \
  --out "$REPO_DIR/results/blockwise"
echo "finished $(date)"
