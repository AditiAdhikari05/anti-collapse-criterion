#!/bin/bash
#SBATCH --job-name=pair-noreg-vicreg-b16
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=150G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH --output=/scratch/%u/logs/%x-%j.out
#
# Resume noreg-b16 (GPU 0) and vicreg-b16 (GPU 1) side by side on one 2x A100 node.
# Same run names, seed and overrides as the original scripts/train.slurm submissions,
# so each run resumes from its own <CKPT_DIR>/<run>/last.pt.
#
# Usage (from the repo root):
#   sbatch scripts/train_pair.slurm
#
# Each run writes its own log: /scratch/$USER/logs/<run>-<jobid>.out
# CPUs are split in half between the two runs (taskset); each run keeps the
# dataloader default of 4 workers (hardcoded in physics_jepa/data.py).
# Preemption / time limit: the job is requeued as a whole and both runs resume.

set -euo pipefail

SEED=${SEED:-0}
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"

echo "job $SLURM_JOB_ID on $(hostname), restart count ${SLURM_RESTART_COUNT:-0}, $(date)"
echo "CUDA_VISIBLE_DEVICES (slurm) = ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi -L || true

# ---- split the allocated CPUs into two halves -------------------------------
expand_cpus() {  # "0-3,8,10-11" -> "0 1 2 3 8 10 11"
    local part
    for part in ${1//,/ }; do
        if [[ $part == *-* ]]; then seq "${part%-*}" "${part#*-}"; else echo "$part"; fi
    done
}
mapfile -t CPUS < <(expand_cpus "$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)")
HALF=$(( ${#CPUS[@]} / 2 ))
join() { local IFS=,; echo "$*"; }
CPUS_A=$(join "${CPUS[@]:0:HALF}")
CPUS_B=$(join "${CPUS[@]:HALF}")
echo "${#CPUS[@]} CPUs: run A -> $CPUS_A ; run B -> $CPUS_B"

requeue_before_timeout() {
    echo "time limit close: requeueing job $SLURM_JOB_ID ($(date))"
    scontrol requeue "$SLURM_JOB_ID"
}
trap requeue_before_timeout USR1

# launch RUN_NAME GPU CPU_LIST [hydra overrides...]  (runs in the background)
launch() {
    local run=$1 gpu=$2 cpus=$3
    shift 3
    (
        taskset -pc "$cpus" "$BASHPID" > /dev/null   # children inherit this affinity
        export CUDA_VISIBLE_DEVICES=$gpu
        echo "run=$run gpu=$gpu cpus=$cpus seed=$SEED overrides: $*"
        run_in_env python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
            out_path="$CKPT_DIR" \
            train.run_name="$run" \
            ++train.resume=true \
            ++train.seed="$SEED" \
            "$@"
    ) >> "$LOG_DIR/$run-$SLURM_JOB_ID.out" 2>&1 &
}

COMMON=(train.batch_size=16 ++train.collapse_diag=true ++train.warmup_fix_epochs=2)

launch noreg-b16  0 "$CPUS_A" "${COMMON[@]}" train.std_coeff=0 train.cov_coeff=0
PID_A=$!
launch vicreg-b16 1 "$CPUS_B" "${COMMON[@]}"
PID_B=$!

rc_a=0; rc_b=0
wait "$PID_A" || rc_a=$?
echo "noreg-b16 exited rc=$rc_a ($(date))"
wait "$PID_B" || rc_b=$?
echo "vicreg-b16 exited rc=$rc_b ($(date))"
echo "finished $(date)"
exit $(( rc_a != 0 || rc_b != 0 ))
