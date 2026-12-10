# Block-wise probe (val MSE on z-scored targets, lower is better)

Pooled 128-dim embeddings; feature sets = channels 0-7, 8-127, all 128. Linear = ridge picked on val; kNN = k picked on val (Euclidean, raw features). Predict-the-mean reference is ~1.0.

## Linear probe

| run | features | alpha | zeta | mean |
|---|---|---|---|---|
| trajreg-b16-e8 | ch0-7 | 0.0946 | 0.7730 | 0.4338 |
| trajreg-b16-e8 | ch8-127 | 0.1005 | 0.4646 | 0.2826 |
| trajreg-b16-e8 | all128 | 0.0315 | 0.4350 | 0.2333 |
| trajreg-wA0-b16-e8 | ch0-7 | 0.1110 | 0.7109 | 0.4109 |
| trajreg-wA0-b16-e8 | ch8-127 | 0.1010 | 0.4078 | 0.2544 |
| trajreg-wA0-b16-e8 | all128 | 0.0594 | 0.3901 | 0.2247 |
| vicreg-b16-e8 | ch0-7 | 0.3095 | 0.7110 | 0.5103 |
| vicreg-b16-e8 | ch8-127 | 0.0606 | 0.3889 | 0.2247 |
| vicreg-b16-e8 | all128 | 0.0589 | 0.3863 | 0.2226 |

## kNN regression

| run | features | alpha | zeta | mean |
|---|---|---|---|---|
| trajreg-b16-e8 | ch0-7 | 0.0360 | 0.5248 | 0.2804 |
| trajreg-b16-e8 | ch8-127 | 0.0564 | 0.4994 | 0.2779 |
| trajreg-b16-e8 | all128 | 0.0300 | 0.4822 | 0.2561 |
| trajreg-wA0-b16-e8 | ch0-7 | 0.0714 | 0.5736 | 0.3225 |
| trajreg-wA0-b16-e8 | ch8-127 | 0.0515 | 0.4023 | 0.2269 |
| trajreg-wA0-b16-e8 | all128 | 0.0479 | 0.4126 | 0.2303 |
| vicreg-b16-e8 | ch0-7 | 0.0727 | 0.6676 | 0.3702 |
| vicreg-b16-e8 | ch8-127 | 0.0521 | 0.4479 | 0.2500 |
| vicreg-b16-e8 | all128 | 0.0531 | 0.4541 | 0.2536 |

