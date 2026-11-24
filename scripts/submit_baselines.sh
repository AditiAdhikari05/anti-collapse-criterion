#!/bin/bash
# Submit the three baselines the brief asks for (Section 4, step 1):
#   noreg  - prediction loss only, no anti-collapse term (std_coeff = cov_coeff = 0)
#   vicreg - the default loss in physics_jepa/model.py (sim 2, std 40, cov 2)
#   sigreg - SIGReg / BCS from LeJEPA (sim 2, bcs 1, 1024 slices)
# All other settings come from configs/train_activematter_fall26.yaml.
#
# Usage (from the repo root):
#   bash scripts/submit_baselines.sh          # full 30-epoch runs
#   bash scripts/submit_baselines.sh smoke    # 2 tiny epochs each, to test everything first
#
# Running the same command again resumes the runs from their last.pt.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p "/scratch/$USER/logs"  # Slurm needs the log folder to exist before the job starts

PREFIX=""
EXTRA=()
SBATCH_ARGS=()
if [ "${1:-}" = "smoke" ]; then
    PREFIX="smoke-"
    EXTRA=(train.num_epochs=2 ++train.steps=20 ++train.val_steps=5 train.save_every=1)
    SBATCH_ARGS=(--time=00:30:00)
fi

submit() {
    local name="$PREFIX$1"
    shift
    sbatch ${SBATCH_ARGS[@]+"${SBATCH_ARGS[@]}"} --job-name="$name" \
        scripts/train.slurm "$name" "$@" ${EXTRA[@]+"${EXTRA[@]}"}
}

submit noreg  train.std_coeff=0 train.cov_coeff=0
submit vicreg
submit sigreg ++model.loss=gaussian_matching

echo "submitted. Watch with: squeue -u \$USER   and   tail -f /scratch/\$USER/logs/${PREFIX}vicreg-<jobid>.out"
