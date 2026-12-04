# Task 1 permutation tests

(CV seed 0, 5 folds, 99 permutations per group; DESIGN 6-1 runs I (B2 - B1) always and H, R, C only where the CV 95% interval of B3+g - B3 lies above zero in Label-AUC or below zero in log loss. A group is reported only when all permutations of all folds exist with the main run's stamp; otherwise it shows 'incomplete (n of 99)' and no p. Every permutation refits with the same rule (patience 100).)

Observed: the paired lineage-weighted difference of the main run (I: B2 - B1; H, R, C: B3+g - B3). Null: the same
difference with the model refitted on permuted herb vectors (uniform permutation among the herbs that occur in >= 1
formula of the fold's fitting groups and have a block of the group; the blocks of a group move together; R =
co-occurrence + usage). Label-AUC: the mean over the 5 folds of the split values (the permuted model's own value minus the
observed reference). The Deviance R2 increment has the p of log loss (B1 is not refitted). count = permutations at least as
good as the observed (Label-AUC, nDCG@10, Recall@10, AUC: permuted >= observed; log loss, lower-better: permuted <= observed);
one-sided p = (1 + count) / (1 + n). nnz ratio = non-zeros
of the whole permuted fitting matrix / the observed one, over 5 folds x n permutations (permutation_nnz.tsv).

slope and intercept: of the observed models A / B of the statistic (CV seed 0 held-out calibration; the permuted models' is not recorded).

| group | statistic | measure | observed | null mean [min, max] | count | p | nnz ratio mean [min, max] | slope | intercept |
|---|---|---|---|---|---|---|---|---|---|
| I | B2 - B1 | Label-AUC | +0.026454 | +0.002321 [-0.000137, +0.004260] | 0 of 99 (permuted >= observed) | 0.01 | 0.998 [0.996, 1.001] | 1.009 / 1.004 | -0.007 / -0.007 |
| I | B2 - B1 | Label-AUC (weighted) | +0.039479 | +0.004232 [+0.000054, +0.006868] | 0 of 99 (permuted >= observed) | 0.01 | 0.998 [0.996, 1.001] | 1.009 / 1.004 | -0.007 / -0.007 |
| I | B2 - B1 | nDCG@10 | +0.014779 | -0.000002 [-0.001089, +0.001136] | 0 of 99 (permuted >= observed) | 0.01 | 0.998 [0.996, 1.001] | 1.009 / 1.004 | -0.007 / -0.007 |
| I | B2 - B1 | Recall@10 | +0.019452 | +0.000373 [-0.001130, +0.002100] | 0 of 99 (permuted >= observed) | 0.01 | 0.998 [0.996, 1.001] | 1.009 / 1.004 | -0.007 / -0.007 |
| I | B2 - B1 | AUC | +0.011098 | -0.004347 [-0.006203, -0.003116] | 0 of 99 (permuted >= observed) | 0.01 | 0.998 [0.996, 1.001] | 1.009 / 1.004 | -0.007 / -0.007 |
| I | B2 - B1 | log loss (bits per formula) | -0.130014 | +0.014566 [+0.008380, +0.022223] | 0 of 99 (permuted <= observed) | 0.01 | 0.998 [0.996, 1.001] | 1.009 / 1.004 | -0.007 / -0.007 |
| H | B3+H - B3 | Label-AUC | +0.016127 | +0.001330 [-0.006984, +0.006378] | 0 of 99 (permuted >= observed) | 0.01 | 0.999 [0.993, 1.002] | 1.003 / 0.997 | -0.004 / -0.004 |
| H | B3+H - B3 | Label-AUC (weighted) | +0.013409 | +0.002468 [-0.002020, +0.006859] | 0 of 99 (permuted >= observed) | 0.01 | 0.999 [0.993, 1.002] | 1.003 / 0.997 | -0.004 / -0.004 |
| H | B3+H - B3 | nDCG@10 | +0.006981 | +0.005156 [+0.003408, +0.006926] | 0 of 99 (permuted >= observed) | 0.01 | 0.999 [0.993, 1.002] | 1.003 / 0.997 | -0.004 / -0.004 |
| H | B3+H - B3 | Recall@10 | +0.012506 | +0.009355 [+0.005510, +0.012939] | 1 of 99 (permuted >= observed) | 0.02 | 0.999 [0.993, 1.002] | 1.003 / 0.997 | -0.004 / -0.004 |
| H | B3+H - B3 | AUC | +0.024731 | +0.012068 [+0.009137, +0.014660] | 0 of 99 (permuted >= observed) | 0.01 | 0.999 [0.993, 1.002] | 1.003 / 0.997 | -0.004 / -0.004 |
| H | B3+H - B3 | log loss (bits per formula) | -0.133776 | -0.060471 [-0.082921, -0.044994] | 0 of 99 (permuted <= observed) | 0.01 | 0.999 [0.993, 1.002] | 1.003 / 0.997 | -0.004 / -0.004 |
| R | B3+R - B3 | Label-AUC | +0.014322 | -0.006536 [-0.013652, -0.000469] | 0 of 99 (permuted >= observed) | 0.01 | 0.996 [0.988, 0.998] | 0.993 / 0.997 | -0.009 / -0.004 |
| R | B3+R - B3 | Label-AUC (weighted) | +0.011878 | -0.005826 [-0.012993, -0.001552] | 0 of 99 (permuted >= observed) | 0.01 | 0.996 [0.988, 0.998] | 0.993 / 0.997 | -0.009 / -0.004 |
| R | B3+R - B3 | nDCG@10 | +0.007417 | +0.002447 [+0.000465, +0.004378] | 0 of 99 (permuted >= observed) | 0.01 | 0.996 [0.988, 0.998] | 0.993 / 0.997 | -0.009 / -0.004 |
| R | B3+R - B3 | Recall@10 | +0.012141 | +0.004200 [+0.001502, +0.007479] | 0 of 99 (permuted >= observed) | 0.01 | 0.996 [0.988, 0.998] | 0.993 / 0.997 | -0.009 / -0.004 |
| R | B3+R - B3 | AUC | +0.010490 | -0.000905 [-0.003017, +0.001425] | 0 of 99 (permuted >= observed) | 0.01 | 0.996 [0.988, 0.998] | 0.993 / 0.997 | -0.009 / -0.004 |
| R | B3+R - B3 | log loss (bits per formula) | -0.109447 | -0.001015 [-0.019055, +0.019660] | 0 of 99 (permuted <= observed) | 0.01 | 0.996 [0.988, 0.998] | 0.993 / 0.997 | -0.009 / -0.004 |
| C | B3+C - B3 | Label-AUC | +0.001827 | not run | | | | 1.002 / 0.997 | -0.006 / -0.004 |
| C | B3+C - B3 | Label-AUC (weighted) | +0.001524 | not run | | | | 1.002 / 0.997 | -0.006 / -0.004 |
| C | B3+C - B3 | nDCG@10 | +0.003399 | not run | | | | 1.002 / 0.997 | -0.006 / -0.004 |
| C | B3+C - B3 | Recall@10 | +0.006306 | not run | | | | 1.002 / 0.997 | -0.006 / -0.004 |
| C | B3+C - B3 | AUC | +0.011111 | not run | | | | 1.002 / 0.997 | -0.006 / -0.004 |
| C | B3+C - B3 | log loss (bits per formula) | -0.049314 | not run | | | | 1.002 / 0.997 | -0.006 / -0.004 |
