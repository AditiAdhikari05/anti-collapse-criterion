# NoCollapse: TrajReg final project (DS-GA 1008, Fall 2026)

Team: Aditi Adhikari, Aayan Ebrahim, Fahad Abdul Rauf.

TrajReg is a clip-level anti-collapse term added on top of the codebase's patch-level VICReg.
It mean-pools the context and target feature maps of each clip and regularizes the first
k = 8 pooled channels with a variance hinge, a covariance penalty and (optionally) a
past/future agreement term. Our best model is TrajReg without the agreement term ("wA0").

| Path | What it is |
|---|---|
| `physics_jepa/` (branch `aayan/trajreg`) | TrajReg integrated into the training loss (`++model.trajreg=true`) |
| `scripts/trajreg_reference.py` | standalone reference implementation + sanity tests (`python scripts/trajreg_reference.py`) |
| `scripts/export_embeddings.py`, `scripts/export.slurm` | export frozen-encoder embeddings in `score.py` format, with parameter-free pooling variants |
| `score.py` | official course scorer (unchanged) |
| `results/final/val_scores.md` | every validation/test number used in the report |
| `results/final/test_receipt.txt` | receipt of the submitted file |
| `report/` | LaTeX source (ICML 2026 style), figures, PDF; `scripts/make_report_figures.py` regenerates the figures |
| `docs/` | method proposal and presentation slides |

## 1. Train (Burst, one A100)
```bash
cd /scratch/$USER/anti-collapse-criterion
# TrajReg-wA0, batch 16, 8 epochs (final model). About 3 GPU-hours.
SEED=0 sbatch --job-name=wA0-b16-e8 scripts/train.slurm wA0-b16-e8 train.batch_size=16 \
  train.num_epochs=8 ++train.warmup_fix_epochs=1 ++train.collapse_diag=true \
  ++model.trajreg=true ++train.trajreg_w_A=0
# Full TrajReg: same command with ++train.trajreg_w_A=1
# Baselines at batch 16: the codebase's VICReg / SIGReg / no-regularizer configs with train.batch_size=16
```
Seeds: `SEED` env var (0 for main runs; 1, 2, 3, 11-13 for replicates).

## 2. Export embeddings and score on validation
```bash
VARIANTS="ms_meanlogstd_gram0" sbatch -p c12m85-a100-1 --gres=gpu:1 --mem=64G --cpus-per-task=8 \
  scripts/export.slurm wA0=/scratch/ae2417/checkpoints/active_matter-4frames-cnn-jepa-trajreg-wA0-b16-e8/ConvEncoder_7.pth
# scores print at the end of /scratch/$USER/logs/export-emb-<jobid>.out
```
The CPU partition (n2c48m24) caps at about 23.5 GB RAM, so heavy pooling variants run on a GPU node.

## 3. Test (run twice: the backup file and the final file; all selection on validation)
```bash
python score.py --test --data /scratch/ae2417/data/active_matter NoCollapse.npz
```

## 4. Compute accounting
```bash
sacct -u $USER -S 2026-11-25 -E 2026-12-21 -X --format=JobID,JobName%30,Partition,Elapsed,AllocTRES%40,State \
  | grep -i gpu > results/final/sacct_gpu_jobs.txt
# GPU-hours actually used (sum of Elapsed for GPU jobs that ran):
sacct -u $USER -S 2026-11-25 -E 2026-12-21 -X -n -P --format=ElapsedRaw,AllocTRES \
  | awk -F'|' '$2 ~ /gpu/ {s+=$1} END {printf "%.1f GPU-hours\n", s/3600}'
```
Each teammate should run this on their own account and add the totals to the report appendix.
