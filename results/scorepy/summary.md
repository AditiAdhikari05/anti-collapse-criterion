# score.py validation results (VAL split only)

MSE on z-scored (α, ζ); lower is better. Linear = linear probe, kNN = kNN regression, as reported by score.py. The per-row λ and k chosen by score.py are in the source logs and omitted here. Val only; no test numbers.

Source logs: `/scratch/ae2417/logs/export-emb-{72492..72496,73298..73300}.out`.

Runs: random-init (job 72492), vicreg-b16-final (job 72493), noreg-b16-final (job 72494), sigreg-b16-final (job 72495), sigreg-fixed-b16-final (job 72496), trajreg-b16-final (job 73298), trajreg-wA0-b16-final (job 73299), trajreg-wA0-b16-s1-final (job 73300).


## Pooling: `mean`

| run | linear α | linear ζ | linear mean | kNN α | kNN ζ | kNN mean |
|---|---|---|---|---|---|---|
| random-init | 0.1014 | 0.4009 | 0.2512 | 0.0503 | 0.5364 | 0.2934 |
| vicreg-b16-final | 0.0735 | 0.4572 | 0.2654 | 0.1217 | 0.5429 | 0.3323 |
| noreg-b16-final | 0.6207 | 0.8596 | 0.7401 | 0.6274 | 0.9008 | 0.7641 |
| sigreg-b16-final | 0.7664 | 0.8596 | 0.8130 | 0.5865 | 0.8473 | 0.7169 |
| sigreg-fixed-b16-final | 0.4892 | 0.8854 | 0.6873 | 0.6055 | 0.8471 | 0.7263 |
| trajreg-b16-final | 0.0200 | 0.3743 | 0.1972 | 0.0235 | 0.3280 | 0.1758 |
| trajreg-wA0-b16-final | 0.0456 | 0.3400 | 0.1928 | 0.0390 | 0.2765 | 0.1577 |
| trajreg-wA0-b16-s1-final | 0.0405 | 0.3379 | 0.1892 | 0.0482 | 0.2944 | 0.1713 |

## Pooling: `meanstd`

| run | linear α | linear ζ | linear mean | kNN α | kNN ζ | kNN mean |
|---|---|---|---|---|---|---|
| random-init | 0.0214 | 0.2496 | 0.1355 | 0.0252 | 0.3077 | 0.1664 |
| vicreg-b16-final | 0.0668 | 0.4013 | 0.2341 | 0.0942 | 0.3558 | 0.2250 |
| noreg-b16-final | 0.4943 | 0.7222 | 0.6082 | 0.5370 | 1.2791 | 0.9081 |
| sigreg-b16-final | 0.3522 | 0.5775 | 0.4649 | 0.5272 | 1.5247 | 1.0260 |
| sigreg-fixed-b16-final | 0.1679 | 0.4143 | 0.2911 | 0.5325 | 1.0464 | 0.7894 |
| trajreg-b16-final | 0.0179 | 0.2912 | 0.1545 | 0.0360 | 0.2331 | 0.1346 |
| trajreg-wA0-b16-final | 0.0393 | 0.2858 | 0.1626 | 0.0484 | 0.2536 | 0.1510 |
| trajreg-wA0-b16-s1-final | 0.0381 | 0.2967 | 0.1674 | 0.0589 | 0.2535 | 0.1562 |

## Pooling: `ms_mean`

| run | linear α | linear ζ | linear mean | kNN α | kNN ζ | kNN mean |
|---|---|---|---|---|---|---|
| random-init | 0.0269 | 0.2428 | 0.1348 | 0.0499 | 0.5289 | 0.2894 |
| vicreg-b16-final | 0.0236 | 0.2258 | 0.1247 | 0.0847 | 0.4183 | 0.2515 |
| noreg-b16-final | 0.0608 | 0.2670 | 0.1639 | 0.6318 | 0.7780 | 0.7049 |
| sigreg-b16-final | 0.0735 | 0.2676 | 0.1705 | 0.6023 | 0.7703 | 0.6863 |
| sigreg-fixed-b16-final | 0.0582 | 0.2480 | 0.1531 | 0.5032 | 0.6634 | 0.5833 |
| trajreg-b16-final | 0.0122 | 0.1956 | 0.1039 | 0.0153 | 0.3544 | 0.1848 |
| trajreg-wA0-b16-final | 0.0178 | 0.2108 | 0.1143 | 0.0377 | 0.2747 | 0.1562 |
| trajreg-wA0-b16-s1-final | 0.0196 | 0.1813 | 0.1005 | 0.0376 | 0.2626 | 0.1501 |

## Pooling: `ms_meanstd`

| run | linear α | linear ζ | linear mean | kNN α | kNN ζ | kNN mean |
|---|---|---|---|---|---|---|
| random-init | 0.0103 | 0.1473 | 0.0788 | 0.0232 | 0.2695 | 0.1464 |
| vicreg-b16-final | 0.0147 | 0.1730 | 0.0939 | 0.0605 | 0.2619 | 0.1612 |
| noreg-b16-final | 0.0208 | 0.1759 | 0.0983 | 0.2255 | 0.4845 | 0.3550 |
| sigreg-b16-final | 0.0241 | 0.1732 | 0.0986 | 0.1837 | 0.4432 | 0.3134 |
| sigreg-fixed-b16-final | 0.0198 | 0.1831 | 0.1014 | 0.1796 | 0.4582 | 0.3189 |
| trajreg-b16-final | 0.0082 | 0.1609 | 0.0846 | 0.0172 | 0.2396 | 0.1284 |
| trajreg-wA0-b16-final | 0.0107 | 0.1641 | 0.0874 | 0.0334 | 0.2353 | 0.1344 |
| trajreg-wA0-b16-s1-final | 0.0109 | 0.1499 | 0.0804 | 0.0330 | 0.2261 | 0.1295 |

## Pooling: `ms_meanstd_pca64`

| run | linear α | linear ζ | linear mean | kNN α | kNN ζ | kNN mean |
|---|---|---|---|---|---|---|
| random-init | 0.0186 | 0.2339 | 0.1262 | 0.2244 | 0.3172 | 0.2708 |
| vicreg-b16-final | 0.0554 | 0.3714 | 0.2134 | 0.2149 | 0.3464 | 0.2806 |
| noreg-b16-final | 0.0661 | 0.3004 | 0.1833 | 0.3625 | 0.4169 | 0.3897 |
| sigreg-b16-final | 0.0877 | 0.2722 | 0.1799 | 0.3053 | 0.3313 | 0.3183 |
| sigreg-fixed-b16-final | 0.0764 | 0.2899 | 0.1832 | 0.2712 | 0.4125 | 0.3419 |
| trajreg-b16-final | 0.0185 | 0.3412 | 0.1798 | 0.1153 | 0.3485 | 0.2319 |
| trajreg-wA0-b16-final | 0.0380 | 0.3028 | 0.1704 | 0.0877 | 0.2993 | 0.1935 |
| trajreg-wA0-b16-s1-final | 0.0376 | 0.2868 | 0.1622 | 0.1399 | 0.3310 | 0.2355 |

## Pooling: `ms_meanstd_pca128`

| run | linear α | linear ζ | linear mean | kNN α | kNN ζ | kNN mean |
|---|---|---|---|---|---|---|
| random-init | 0.0143 | 0.2140 | 0.1141 | 0.8746 | 0.5029 | 0.6888 |
| vicreg-b16-final | 0.0452 | 0.2899 | 0.1676 | 0.3726 | 1.3512 | 0.8619 |
| noreg-b16-final | 0.0537 | 0.2604 | 0.1570 | 0.8614 | 1.1679 | 1.0147 |
| sigreg-b16-final | 0.0736 | 0.2479 | 0.1607 | 0.7903 | 1.5517 | 1.1710 |
| sigreg-fixed-b16-final | 0.0673 | 0.2386 | 0.1529 | 0.7393 | 1.1250 | 0.9322 |
| trajreg-b16-final | 0.0163 | 0.3089 | 0.1626 | 0.2652 | 0.5070 | 0.3861 |
| trajreg-wA0-b16-final | 0.0288 | 0.2820 | 0.1554 | 0.1577 | 0.3877 | 0.2727 |
| trajreg-wA0-b16-s1-final | 0.0303 | 0.2888 | 0.1595 | 0.1999 | 0.4004 | 0.3002 |
