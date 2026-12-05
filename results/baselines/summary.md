# Frozen-encoder evaluation

MSE on z-scored labels (lower is better). Predicting the train mean gives val MSE alpha 0.772, zeta 0.859.

| run | linear alpha val | linear zeta val | knn alpha val | knn zeta val | RankMe (train) | RankMe (val) | dims std<0.01 | mean dim std | top eig share |
|---|---|---|---|---|---|---|---|---|---|
| noreg | 0.2102 | 0.4926 | 0.2179 | 0.4104 | 1.0 / 128 | 1.0 | 128 | 1.14e-06 | 0.26 |
| vicreg | 0.1362 | 0.4787 | 0.1177 | 0.5035 | 4.7 / 128 | 4.4 | 2 | 0.0538 | 0.94 |
| sigreg | 0.2251 | 0.6841 | 0.1887 | 0.6180 | 3.0 / 128 | 3.0 | 128 | 1.68e-06 | 0.41 |

Chosen hyperparameters (picked on val):

- noreg: ridge lambda alpha=0.01, zeta=0.01; k alpha=20, zeta=10; checkpoint `/scratch/aa11972/anti-collapse-criterion/checkpoints/baselines/noreg_ConvEncoder_29.pth`
- vicreg: ridge lambda alpha=0.0001, zeta=0.0001; k alpha=10, zeta=10; checkpoint `/scratch/aa11972/anti-collapse-criterion/checkpoints/baselines/vicreg_ConvEncoder_29.pth`
- sigreg: ridge lambda alpha=0.01, zeta=0.01; k alpha=20, zeta=10; checkpoint `/scratch/aa11972/anti-collapse-criterion/checkpoints/baselines/sigreg_ConvEncoder_29.pth`
