#!/bin/bash
#SBATCH --job-name=eval-cpu-extra
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=22G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out
#
# CPU eval (val only, no --test) of the final sigreg-fixed-b16-e8 encoder and a
# randomly initialised encoder (seed 0). Writes to eval_results_cpu.
# Usage: sbatch scripts/eval_cpu_extra.slurm

set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"
echo "job $SLURM_JOB_ID on $(hostname), $(date)"

C=/scratch/ae2417/checkpoints
run_in_env python scripts/make_random_init.py --seed 0
run_in_env python scripts/evaluate.py \
  $C/active_matter-4frames-cnn-jepa-sigreg-fixed-b16-e8/ConvEncoder_7.pth \
  $C/random-init/ConvEncoder_0.pth \
  --names sigreg-fixed-b16-e8 random-init \
  --num-workers 2 \
  --out /scratch/ae2417/eval_results_cpu
echo "finished $(date)"
