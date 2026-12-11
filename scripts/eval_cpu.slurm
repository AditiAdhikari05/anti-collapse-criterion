#!/bin/bash
#SBATCH --job-name=eval-cpu
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=22G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out
#
# CPU-only variant of scripts/eval.slurm (evaluate.py falls back to CPU when no GPU).
# Writes to eval_results_cpu so it never overwrites the GPU results in eval_results.
# Val only (no --test). Usage: sbatch scripts/eval_cpu.slurm

set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"
echo "job $SLURM_JOB_ID on $(hostname), $(date)"

C=/scratch/ae2417/checkpoints/active_matter-4frames-cnn-jepa
run_in_env python scripts/evaluate.py \
  $C-vicreg-b16/ConvEncoder_7.pth \
  $C-noreg-b16/ConvEncoder_7.pth \
  $C-sigreg-b16/ConvEncoder_7.pth \
  $C-sigreg-b16/ConvEncoder_29.pth \
  --names vicreg-b16-e8 noreg-b16-e8 sigreg-b16-e8 sigreg-b16-final \
  --num-workers 2 \
  --out /scratch/ae2417/eval_results_cpu
echo "finished $(date)"
