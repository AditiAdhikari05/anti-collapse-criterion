#!/bin/bash
#SBATCH --job-name=download-data
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/logs/%x-%j.out
#
# Download active_matter (~56 GB) on a CPU node, then check that it loads.
# Usage (from the repo root):  sbatch scripts/download_data.slurm
#
# Safe to rerun: files that are already complete are skipped, so a requeued
# or failed download continues where it stopped.

set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cluster_env.sh"

DEST="$THE_WELL_DATA_DIR/active_matter"
mkdir -p "$DEST"
echo "downloading to $DEST ($(date))"
df -h "$DEST"

# The brief's command uses --local-dir /scratch/$NETID/data, but the code expects
# $THE_WELL_DATA_DIR/active_matter/data/train, so we download into .../active_matter.
# We skip the gif/ previews and the notebook; we keep data/ and the yaml files.
run_in_env "HF=\$(command -v hf || command -v huggingface-cli) && \
    \$HF download polymathic-ai/active_matter --repo-type dataset \
    --local-dir $DEST --include 'data/*' --include '*.yaml' --max-workers 8"

echo "download finished ($(date))"
du -sh "$DEST"/data/*

run_in_env python scripts/check_data.py
