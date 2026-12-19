# Validation and test scores (NoCollapse)

All numbers are copied from `score.py` logs (`/scratch/fa2788/logs/export-emb-*.out`) unless marked
"team eval". MSE on z-scored labels, mean over alpha and zeta, lower is better.
Predicting the training mean gives 0.77 (alpha) / 0.86 (zeta).

## Final submission
| File | Split | Linear | kNN | Notes |
|---|---|---|---|---|
| NoCollapse.npz (TrajReg-wA0, b16, 8 ep, 872-d `ms_meanlogstd_gram0`) | val | 0.0504 (a .0022, z .0986) | 0.138 | final pick |
| same | **test** | **0.0587** | **0.1843** | receipt in `test_receipt.txt` |
| backup (same model, 736-d `ms_meanstd`) | val | 0.069 (a .007, z .130) | 0.132 | |
| backup | test | 0.0806 (a .0148, z .1464) | 0.1820 | |

## Encoder comparison, 872-d summary (`ms_meanlogstd_gram0`), val
| Encoder | Linear | kNN |
|---|---|---|
| TrajReg-wA0, b16, 8 ep | 0.0504 | 0.138 |
| Random (untrained) encoder | 0.0503 | 0.147 |
| SIGReg fixed (resampled directions), b16 | 0.0593 | not exported |
| No regularization, b16 | 0.0627 | 0.211 |
| SIGReg, b16 | 0.0628 | 0.238 |
| VICReg, b16 | 0.0632 | 0.144 |
| TrajReg-wA0 seed 3, epoch-7 ckpt of 30-ep schedule | 0.0514 | |
| TrajReg-wA0 seed 1, epoch-7 ckpt of 30-ep schedule | 0.0519 | |

## Encoder comparison, 736-d summary (`ms_meanstd`), val
| Encoder | Linear | kNN |
|---|---|---|
| TrajReg-wA0, b16, 8 ep | 0.069 | 0.132 |
| TrajReg full (w_A=1), b16, 8 ep | 0.077 | 0.139 |
| Random (untrained) encoder | 0.079 | 0.146 |
| VICReg, b16, epoch 21 | 0.093 | 0.158 |
| VICReg, b8, 30 ep | 0.097 | 0.195 |

## Training length (736-d, val linear). Checkpoint ConvEncoder_N = after N+1 epochs
| Run | ep 6 | ep 8 | ep 14 | ep 22 | ep 30 |
|---|---|---|---|---|---|
| TrajReg-wA0, 30-ep schedule, seed 0 | 0.073 | 0.074 | 0.086 | 0.089 | 0.087 |
| TrajReg-wA0, 30-ep schedule, seed 3 | | | | | 0.082 |
| TrajReg full, 30-ep schedule | | | 0.086 | | 0.085 |
| TrajReg-wA0, 8-ep schedule | | 0.069 | | | |

## Pooling (val linear; kNN in brackets)
| Summary | dims | TrajReg-wA0 | Random | VICReg b16 |
|---|---|---|---|---|
| last-stage mean (`mean`) | 128 | 0.225 (0.207) | - | 0.264 (0.318) |
| all-stage mean+std (`ms_meanstd`) | 736 | 0.069 (0.132) | 0.079 (0.146) | 0.093 (0.158) |
| `ms_meanstd_gram0` | 872 | 0.0541 | | |
| `ms_meanlogstd_gram0` (final) | 872 | 0.0504 (0.138) | 0.0503 (0.147) | 0.0632 (0.144) |
| `ms_meanlogstd_gram0_corrL16` | 992 | 0.0498 (0.142) | 0.0476 | |
| `ms_mean_gram01` | 1016 | 0.0537 | | |
| `ms_meanlogstd_corrL24` | 1012 | 0.0746 | | |

## Round 1 (8 ep, b16, plain mean pooling, val linear / kNN)
TrajReg-wA0 0.225 / 0.230 · VICReg 0.223 / 0.254 · TrajReg full 0.233 / 0.256. Batch 8 for 30 ep: about 0.31.

## Baselines (team eval, mean pooling, 128-d)
30 ep, batch 8 (linear a/z, kNN a/z, RankMe, dead dims, top-eig share):
no reg 0.21/0.49, 0.22/0.41, 1.0, 128, 0.26 · SIGReg 0.23/0.68, 0.19/0.62, 3.0, 128, 0.41 · VICReg 0.14/0.48, 0.12/0.50, 4.7, 2, 0.94.
VICReg pooled per-channel std 0.045; about 0.2% of variance is between clips.

30 ep, batch 16 (val a / z, RankMe): no reg 0.62/0.85 (~1) · SIGReg 0.75/0.84 (~1) · SIGReg fixed 0.49/0.85 (~1.5; RankMe 28 at 8 ep).

## Collapse diagnostics, epoch 30, 16 fixed val trajectories
| Run | between-traj share | RankMe | top-eig | dead dims | probe (736, lin) |
|---|---|---|---|---|---|
| w_A=1 seed 0 | 0.77 | 12.0 | 0.36 | 0 | 0.085 |
| w_A=1 seed 2 | 0.76 | 13.2 | 0.36 | 0 | - |
| w_A=0 seed 0 | 0.37 | 20.6 | 0.37 | 0 | 0.087 |
