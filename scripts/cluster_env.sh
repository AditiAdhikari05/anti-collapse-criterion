#!/bin/bash
# Shared settings for all of our Slurm scripts. Sourced, never run directly.
# Everything is derived from your NetID ($USER on the cluster), so most people
# need to edit nothing. Check SIF_IMAGE once (see SETUP.md step 3).

export NETID=${NETID:-$USER}

export REPO_DIR=/scratch/$NETID/anti-collapse-criterion
export OVERLAY=/scratch/$NETID/overlay-jepa.ext3
# OS image for the container. Pick one with `ls /share/apps/images` (CUDA 12.x, Ubuntu 22.04).
export SIF_IMAGE=${SIF_IMAGE:-/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}

# The code reads $THE_WELL_DATA_DIR/active_matter/data/{train,valid,test}/*.hdf5
export THE_WELL_DATA_DIR=${THE_WELL_DATA_DIR:-/scratch/$NETID/data}
export CKPT_DIR=/scratch/$NETID/checkpoints
export LOG_DIR=/scratch/$NETID/logs

# Keep caches off the small home directory.
export WANDB_DIR=/scratch/$NETID/wandb
export HF_HOME=/scratch/$NETID/.cache/huggingface
export PIP_CACHE_DIR=/scratch/$NETID/.cache/pip
export PYTHONUNBUFFERED=1  # print logs to the Slurm .out file immediately
# Log every run into the shared team project on wandb (set this once you create the team):
# export WANDB_ENTITY=<our-wandb-team>

mkdir -p "$CKPT_DIR" "$LOG_DIR" "$WANDB_DIR"

for f in "$OVERLAY" "$SIF_IMAGE"; do
    if [ ! -e "$f" ]; then
        echo "ERROR: $f not found. See SETUP.md step 3." >&2
        exit 1
    fi
done

# Run a command inside the container with our conda env active.
# The overlay is mounted read-only so several jobs can use it at the same time.
run_in_env() {
    local runner
    runner=$(command -v apptainer || command -v singularity)
    "$runner" exec --nv --overlay "$OVERLAY:ro" "$SIF_IMAGE" \
        /bin/bash -c "source /ext3/env.sh && cd $REPO_DIR && $*"
}
