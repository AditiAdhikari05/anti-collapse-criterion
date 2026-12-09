# Round 1 — frozen-encoder evaluation (validation split only)

MSE on z-scored (alpha, zeta), z-score stats from TRAIN; lower is better. Predicting the train mean gives val MSE alpha 0.772, zeta 0.859. No test-split numbers.

Run names are as given to `scripts/evaluate.py`; `-gpu` / `-cpu` marks the results directory (`eval_results` vs `eval_results_cpu`) where the same run was evaluated in both. All e8 rows use `ConvEncoder_7.pth` (8 epochs); `sigreg-b16-final` is `ConvEncoder_29.pth` (30 epochs).

| run | linear α | linear ζ | kNN α | kNN ζ | RankMe (train, /128) | top eig share |
|---|---|---|---|---|---|---|
| noreg-b16-e8-cpu | 0.1477 | 0.4763 | 0.1948 | 0.5430 | 1.0 | 0.41 |
| noreg-b16-e8-gpu | 0.0891 | 0.7274 | 0.1125 | 0.5390 | 1.0 | 0.27 |
| sigreg-b16-e8-cpu | 0.1493 | 0.6386 | 0.4968 | 0.6308 | 1.1 | 0.57 |
| sigreg-b16-e8-gpu | 0.0982 | 0.7015 | 0.1813 | 0.5587 | 1.1 | 0.50 |
| sigreg-b16-final | 0.7478 | 0.8382 | 0.6457 | 0.7996 | 1.3 | 0.84 |
| trajreg-b16-e8 | 0.0315 | 0.4350 | 0.0300 | 0.4822 | 22.3 | 0.76 |
| trajreg-wA0-b16-e8 | 0.0594 | 0.3901 | 0.0479 | 0.4126 | 23.4 | 0.46 |
| vicreg-b16-e8-cpu | 0.0589 | 0.3863 | 0.0531 | 0.4541 | 16.9 | 0.67 |
| vicreg-b16-e8-gpu | 0.0589 | 0.3863 | 0.0531 | 0.4542 | 16.9 | 0.67 |

Notes:
- noreg and sigreg (RankMe ≈ 1, all 128 dims std < 0.01) are fully collapsed; their GPU and CPU probe numbers disagree substantially, so treat those rows as noise. VICReg agrees across both.
- `sigreg-fixed-b16-e8` and `random-init` are not in this table: their CPU eval (job 69843) had not finished when this file was written. Their encoder `sigreg-fixed-b16-e8_ConvEncoder_7.pth` is in `checkpoints/round1/`.
- Top eig share = largest eigenvalue / sum of eigenvalues of the train-embedding covariance.
