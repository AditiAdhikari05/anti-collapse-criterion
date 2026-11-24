#!/bin/bash
#SBATCH --job-name=jepa
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH --output=/scratch/%u/logs/%x-%j.out
#
# Train the JEPA on active_matter with the course config.
#
# Usage (always from the repo root):
#   sbatch --job-name=<RUN_NAME> scripts/train.slurm <RUN_NAME> [hydra overrides...]
# Examples:
#   sbatch --job-name=vicreg scripts/train.slurm vicreg
#   sbatch --job-name=noreg  scripts/train.slurm noreg train.std_coeff=0 train.cov_coeff=0
#
# Preemption: the GPUs are spot instances. If the node is taken away, Slurm
# requeues this job (--requeue) and it runs this script again with the same
# arguments. Training then loads <CKPT_DIR>/<full run name>/last.pt and continues
# from the last finished epoch. Reusing a RUN_NAME therefore RESUMES that run;
# pick a new name for a new experiment.
#
# Time limit: 5 minutes before --time runs out, Slurm sends USR1 and we requeue
# ourselves, so long runs also continue past the time limit.

set -euo pipefail

RUN_NAME=${1:?"usage: sbatch scripts/train.slurm RUN_NAME [hydra overrides...]"}
shift
SEED=${SEED:-0}

source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"

echo "job $SLURM_JOB_ID on $(hostname), restart count ${SLURM_RESTART_COUNT:-0}, $(date)"
echo "run=$RUN_NAME seed=$SEED overrides: $*"

requeue_before_timeout() {
    echo "time limit close: requeueing job $SLURM_JOB_ID ($(date))"
    scontrol requeue "$SLURM_JOB_ID"
}
trap requeue_before_timeout USR1

# Run in the background and `wait`, so bash can handle the USR1 signal.
run_in_env python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
    out_path="$CKPT_DIR" \
    train.run_name="$RUN_NAME" \
    ++train.resume=true \
    ++train.seed="$SEED" \
    "$@" &
wait $!
echo "finished $(date)"
