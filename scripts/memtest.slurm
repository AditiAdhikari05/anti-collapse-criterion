#!/bin/bash
#SBATCH --job-name=memtest
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/logs/%x-%j.out
# Peak GPU memory + seconds/step for one fwd+bwd at micro-batch 8, 16, 32, 64.
# Usage (repo root): sbatch scripts/memtest.slurm
set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"
echo "job $SLURM_JOB_ID on $(hostname), $(date)"
run_in_env python scripts/memtest.py --batches 8 16 32 64
