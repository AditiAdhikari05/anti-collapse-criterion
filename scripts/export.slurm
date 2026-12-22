#!/bin/bash
#SBATCH --job-name=export-emb
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out
#
# Export frozen-encoder embeddings in score.py's format, then score every file on VAL.
# CPU job on purpose: no idle-GPU kill, no GPU boot failures, no GPU quota.
#
# Usage (from the repo root, with score.py copied into the repo root):
#   sbatch scripts/export.slurm name1=/path/ConvEncoder_7.pth name2=/path/ConvEncoder_29.pth ...

set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"   # same environment as train.slurm (run_in_env)
export MALLOC_ARENA_MAX=2   # stops glibc from fragmenting RAM across many threads
cd "$SLURM_SUBMIT_DIR"

OUT=/scratch/$USER/embeddings
DATA=/scratch/ae2417/data/active_matter
CKPTS=()
for c in "$@"; do CKPTS+=(--ckpt "$c"); done

echo "export job $SLURM_JOB_ID on $(hostname), $(date)"
run_in_env python scripts/export_embeddings.py --data "$DATA" --out "$OUT" \
    --workers 2 --batch-size 8 --num-frames "${NUM_FRAMES:-4}" ${VARIANTS:+--variants $VARIANTS} "${CKPTS[@]}"

echo "=== VAL scores (lower is better) ==="
files=()
for c in "$@"; do
    if [ -n "${VARIANTS:-}" ]; then for v in $VARIANTS; do files+=("$OUT/${c%%=*}_$v.npz"); done
    else files+=("$OUT/${c%%=*}"_*.npz); fi
done
run_in_env python score.py --data "$DATA" "${files[@]}"
echo "finished $(date)"
