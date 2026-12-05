# SETUP: from zero to a running training job

This guide takes you from nothing to a training job on the NYU cloud-bursting GPUs.
Do the steps in order. Steps 1 to 5 are one-time setup (about 45 minutes).
After that, starting a run takes one command (step 7).

Throughout, `$USER` is your NetID. On the cluster the shell fills it in for you.

**What you need first:**
- Your NYU NetID and password, plus NYU VPN if you are off campus.
- Access to this GitHub repo (ask Aditi to add you as a collaborator).
- A free [wandb.ai](https://wandb.ai) account, joined to our team (ask Aditi for the invite).

---

## 1. Log in and open a terminal

1. Turn on the NYU VPN if you are off campus.
2. Open Open OnDemand (OOD): <https://ood.burst.hpc.nyu.edu/> and log in with your NetID. If the login page fails, try a private/incognito window.
3. Open a terminal **inside a Jupyter session**. The course gives cluster access only this way: **Clusters → Shell access** just says "Your connection to the remote server has been terminated."
   - **Interactive Apps → Jupyter**: account `ds_ga_1008_002-2026fa`, partition `n2c48m24` (CPU, enough for everything except training and eval), a few hours. Click **Launch**, wait for **Running**, then **Connect to Jupyter**.
   - In Jupyter: **File → New → Terminal**.
   - Do not hold a GPU partition for setup: GPU nodes with low use for 20 minutes are shut down automatically.

Every command below goes into that terminal. You can also run `sbatch` from it.

## 2. Clone the repo into scratch

Code, data and checkpoints all live in `/scratch/$USER`. Your home directory is too small for them.

The repo is private, so the cluster needs an SSH key that GitHub knows:

```bash
ssh-keygen -t ed25519 -C "$USER-nyu-burst"   # press Enter at every prompt
cat ~/.ssh/id_ed25519.pub                    # copy this whole line
```

On GitHub, go to **Settings → SSH and GPG keys → New SSH key**, paste the line and save. Then clone:

```bash
cd /scratch/$USER
git clone git@github.com:AditiAdhikari05/anti-collapse-criterion.git
cd anti-collapse-criterion
mkdir -p /scratch/$USER/logs     # Slurm writes job logs here
```

The folder **must** be `/scratch/$USER/anti-collapse-criterion`, because the scripts look for it there.

## 3. Build the Python environment (Apptainer + conda overlay)

We run Python inside a container (Apptainer). Our conda environment is stored in an "overlay" file, which acts as a writable disk for the container.

Your Jupyter terminal from step 1 already runs on a CPU node, so you can install here directly. (If you are ever on a login node instead, start a CPU session first with `srun --account=ds_ga_1008_002-2026fa --partition=n2c48m24 --cpus-per-task=4 --mem=16G --time=02:00:00 --pty /bin/bash`.)

**3a. Make the overlay file:**

```bash
cd /scratch/$USER
ls /share/apps/overlay-fs-ext3                          # look for overlay-50G-10M.ext3.gz
cp /share/apps/overlay-fs-ext3/overlay-50G-10M.ext3.gz .
gunzip overlay-50G-10M.ext3.gz
mv overlay-50G-10M.ext3 overlay-jepa.ext3
```

**3b. Choose the OS image:**

```bash
ls /share/apps/images
```

Pick a CUDA 12 Ubuntu 22.04 image, for example `cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif`. If its name differs from the `SIF_IMAGE` line in [scripts/cluster_env.sh](scripts/cluster_env.sh), change that line (and tell the team in Slack).

**3c. Install conda and the packages inside the overlay.** Replace `<image>.sif` with the file you picked:

```bash
singularity exec --overlay /scratch/$USER/overlay-jepa.ext3:rw /share/apps/images/<image>.sif /bin/bash
```

You are now inside the container, and the prompt changes to `Apptainer>`. Run:

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p /ext3/miniconda3
rm Miniconda3-latest-Linux-x86_64.sh

cat > /ext3/env.sh <<'EOF'
#!/bin/bash
unset -f which
source /ext3/miniconda3/etc/profile.d/conda.sh
export PATH=/ext3/miniconda3/bin:$PATH
EOF

source /ext3/env.sh
cd /scratch/$USER/anti-collapse-criterion
pip install torch                  # Linux wheel already includes CUDA 12
pip install -r requirements.txt
python -c "import torch, the_well, hydra, wandb; print('ok', torch.__version__)"
```

**3d. Log in to wandb** (still inside the container). Get your key from <https://wandb.ai/authorize>:

```bash
wandb login
exit      # leave the container (only if you used srun: run exit once more to leave that session)
```

The key is saved in `~/.netrc`, so every job you submit is logged in too. To log runs into our shared team project, uncomment the `WANDB_ENTITY` line in [scripts/cluster_env.sh](scripts/cluster_env.sh).

## 4. Get the data (about 56 GB)

**First, check for a shared copy.** If the TA or a teammate already has the data, do not download it again. Point the scripts at that copy by adding this line to `~/.bashrc`, then log out and back in:

```bash
export THE_WELL_DATA_DIR=/scratch/<owner-netid>/data
```

Otherwise, download it with a CPU job (this takes 30 to 90 minutes):

```bash
cd /scratch/$USER/anti-collapse-criterion
sbatch scripts/download_data.slurm
```

The job downloads into `/scratch/$USER/data/active_matter/` and then runs [scripts/check_data.py](scripts/check_data.py). That script opens every split with the same dataset class training uses and checks the shapes (11 × 4 × 224 × 224) and values. The log should end with `ALL CHECKS PASSED`:

```bash
tail /scratch/$USER/logs/download-data-<jobid>.out
```

> **Note.** The brief's command uses `--local-dir /scratch/$NETID/data`. That puts the files one folder too high, because the code reads `$THE_WELL_DATA_DIR/active_matter/data/train/`. Our script downloads to the right place.

**To share your copy with a teammate**, run this as the owner, once per teammate:

```bash
setfacl -m u:<teammate-netid>:x /scratch/$USER
setfacl -R -m u:<teammate-netid>:rX /scratch/$USER/data
```

## 5. Smoke test (about 10 minutes)

This runs all three baselines for 2 tiny epochs. It checks the GPU, the data, wandb, checkpoint saving, and SIGReg/VICReg/no-reg before we spend hours on real runs.

```bash
cd /scratch/$USER/anti-collapse-criterion
bash scripts/submit_baselines.sh smoke
squeue -u $USER                                         # PD = waiting, R = running
tail -f /scratch/$USER/logs/smoke-vicreg-<jobid>.out    # Ctrl-C stops watching, not the job
```

It worked if:
- The log shows `num encoder parameters` (about 2.1M) and `step 0` losses that are not `nan`.
- `/scratch/$USER/checkpoints/active_matter-4frames-cnn-jepa-smoke-vicreg/` contains `last.pt` and `ConvEncoder_1.pth`.
- The runs appear on wandb.

**Test resume.** Run `bash scripts/submit_baselines.sh smoke` again. Each log should now say `resume: ... starting at epoch 2`, and the job should end almost immediately because there is nothing left to train. That is what happens when a spot GPU is taken away and Slurm requeues the job.

## 6. Train the three baselines

```bash
bash scripts/submit_baselines.sh
```

This submits 3 GPU jobs, each with 30 epochs of [configs/train_activematter_fall26.yaml](configs/train_activematter_fall26.yaml):

| Run | What changes from the config | Checkpoint folder in `/scratch/$USER/checkpoints/` |
|---|---|---|
| `noreg` | `train.std_coeff=0 train.cov_coeff=0` (prediction loss only) | `active_matter-4frames-cnn-jepa-noreg/` |
| `vicreg` | nothing (VICReg is the default) | `active_matter-4frames-cnn-jepa-vicreg/` |
| `sigreg` | `++model.loss=gaussian_matching` (SIGReg/BCS) | `active_matter-4frames-cnn-jepa-sigreg/` |

Each folder contains:
- `config.yaml`, the exact config used.
- `ConvEncoder_<epoch>.pth` and `ConvPredictor_<epoch>.pth`, saved every 2 epochs. Evaluation loads the encoder from these files.
- `last.pt`, the full state used to resume (weights, optimizer, LR schedule, random state).
- `wandb_run_id.txt`, which keeps a resumed run on the same wandb curve.

## 7. Running your own experiments

```bash
sbatch --job-name=<name> scripts/train.slurm <name> [config overrides...]
# examples
sbatch --job-name=vicreg-std20 scripts/train.slurm vicreg-std20 train.std_coeff=20
SEED=1 sbatch --job-name=vicreg-s1 scripts/train.slurm vicreg-s1
```

- **A new name starts a new run. Reusing a name resumes that run.**
- Overrides use Hydra syntax: `key=value` for keys already in the config, and `++key=value` to add new ones.
- The job automatically: uses 1 A100 on `c12m85-a100-1`; requeues itself if the spot instance is preempted (`--requeue`); requeues itself 5 minutes before the 12-hour limit; and continues from `last.pt` each time.
- A preemption loses at most the epoch that was in progress.

**Useful commands:**

| Command | What it does |
|---|---|
| `squeue -u $USER` | Show my jobs |
| `scancel <jobid>` | Stop a job |
| `sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS` | Show a finished job (use for compute accounting) |
| `scontrol requeue <jobid>` | Requeue by hand (tests resume) |
| `ls /scratch/$USER/logs/` | All job logs |

## 8. Evaluating checkpoints (linear probe, kNN, collapse metrics)

[scripts/evaluate.py](scripts/evaluate.py) takes any trained encoder and measures how good its representation is. It also checks the representation for collapse. For each run it:
- Freezes the encoder and embeds every window of train and val. The encoder's 128 × 14 × 14 output map is mean-pooled to one 128-number vector.
- Z-scores α and ζ with the **train** mean and std.
- Fits a **linear probe** (one linear layer, MSE, solved exactly) and **kNN regression** for α and ζ separately. Both are fit on train, and their settings are picked on val.
- Computes **RankMe**, the **eigenvalue spectrum** of the embedding covariance (log plot), and the **std of each dimension**.

**One-time step:** the plots need `matplotlib`. Install it into the overlay when none of your jobs are running:

```bash
singularity exec --overlay /scratch/$USER/overlay-jepa.ext3:rw /share/apps/images/<image>.sif \
    /bin/bash -c "source /ext3/env.sh && pip install 'matplotlib>=3.5'"
```

**Run it on the three baselines.** Use the folder of whoever trained them:

```bash
C=/scratch/<owner-netid>/checkpoints/active_matter-4frames-cnn-jepa
sbatch scripts/eval.slurm $C-noreg $C-vicreg $C-sigreg
```

If the checkpoints are in a teammate's scratch, the owner gives you read access once:

```bash
setfacl -m u:<your-netid>:x /scratch/$USER /scratch/$USER/checkpoints
setfacl -R -m u:<your-netid>:rX /scratch/$USER/checkpoints
```

**Results** go to `/scratch/$USER/eval_results/`:
- `summary.md` / `summary.csv`: one table with all runs.
- `spectrum.png`: eigenvalue spectrum, one line per run.
- `per_dim_std.png`: per-dimension std, one line per run.
- `<run>/metrics.json`: every number, including the ridge λ and k that were picked.

**Adding a new method later** (for example our own criterion) adds it to the same table and plots:

```bash
sbatch scripts/eval.slurm /scratch/<netid>/checkpoints/<run-folder> --names mymethod
```

Other options:
- `--test` also reports the test split. Use it **only for the final evaluation** (brief, rule 5).
- `--limit 200` is a quick 2-minute check.
- `--plots-only` redraws the table and plots without a GPU.
- A run can be a folder (its newest `ConvEncoder_<epoch>.pth` is used), a specific `ConvEncoder_<epoch>.pth`, or a `last.pt` file.

## 9. Git workflow

```bash
git checkout main && git pull
git checkout -b <yourname>/<topic>     # e.g. aditi/infra
# ...work, then commit from the terminal (not the GitHub website)...
git push -u origin <yourname>/<topic>
```

Then open a pull request on GitHub and ask a teammate to review it. **Do not merge your own PR.**
The tag `upstream-baseline` marks the original baseline code. `git diff upstream-baseline` shows everything we changed (the brief asks for this diff).

## Troubleshooting

| Problem | Fix |
|---|---|
| `ERROR: ... .sif not found` | Your image name differs. Run `ls /share/apps/images` and fix `SIF_IMAGE` in `scripts/cluster_env.sh`. |
| `ERROR: ... overlay-jepa.ext3 not found` | Redo step 3a. The file must be at `/scratch/$USER/overlay-jepa.ext3`. |
| `failed to open overlay ... in use` | A shell still has the overlay open with `:rw`. Exit it. Jobs use `:ro`, so they can share it. |
| `THE_WELL_DATA_DIR ... does not exist` / `No valid windows found` | The data is in the wrong folder. It must be `.../active_matter/data/train/*.hdf5`. |
| `Could not override 'train.xyz'` | That key is not in the config yet. Use `++train.xyz=...`. |
| `wandb: ERROR api_key not configured` | Redo step 3d. |
| Job stuck in `PD` | The GPUs are busy or the quota is used up. Check the reason with `squeue -u $USER`. |
| Job ends at once and there is no log file | The log folder is missing. Run `mkdir -p /scratch/$USER/logs`. |
