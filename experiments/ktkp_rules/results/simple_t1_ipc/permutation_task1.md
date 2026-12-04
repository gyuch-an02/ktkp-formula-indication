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
| I | B2 - B1 | Label-AUC | +0.117573 | +0.013645 [+0.007355, +0.021700] | 0 of 99 (permuted >= observed) | 0.01 | 0.980 [0.964, 1.000] | 0.991 / 0.992 | -0.000 / +0.002 |
| I | B2 - B1 | Label-AUC (weighted) | +0.128170 | +0.017452 [+0.011700, +0.024283] | 0 of 99 (permuted >= observed) | 0.01 | 0.980 [0.964, 1.000] | 0.991 / 0.992 | -0.000 / +0.002 |
| I | B2 - B1 | nDCG@10 | +0.067979 | +0.000858 [-0.002249, +0.003812] | 0 of 99 (permuted >= observed) | 0.01 | 0.980 [0.964, 1.000] | 0.991 / 0.992 | -0.000 / +0.002 |
| I | B2 - B1 | Recall@10 | +0.109761 | +0.005962 [-0.000675, +0.011822] | 0 of 99 (permuted >= observed) | 0.01 | 0.980 [0.964, 1.000] | 0.991 / 0.992 | -0.000 / +0.002 |
| I | B2 - B1 | AUC | +0.048140 | +0.000647 [-0.000361, +0.001613] | 0 of 99 (permuted >= observed) | 0.01 | 0.980 [0.964, 1.000] | 0.991 / 0.992 | -0.000 / +0.002 |
| I | B2 - B1 | log loss (bits per formula) | -0.703401 | -0.003202 [-0.015040, +0.012421] | 0 of 99 (permuted <= observed) | 0.01 | 0.980 [0.964, 1.000] | 0.991 / 0.992 | -0.000 / +0.002 |
| H | B3+H - B3 | Label-AUC | +0.014116 | +0.005327 [-0.000892, +0.010930] | 0 of 99 (permuted >= observed) | 0.01 | 1.000 [0.998, 1.001] | 0.990 / 0.988 | +0.005 / +0.000 |
| H | B3+H - B3 | Label-AUC (weighted) | +0.010021 | +0.006192 [+0.004046, +0.010078] | 1 of 99 (permuted >= observed) | 0.02 | 1.000 [0.998, 1.001] | 0.990 / 0.988 | +0.005 / +0.000 |
| H | B3+H - B3 | nDCG@10 | +0.009753 | +0.005209 [+0.000929, +0.009421] | 0 of 99 (permuted >= observed) | 0.01 | 1.000 [0.998, 1.001] | 0.990 / 0.988 | +0.005 / +0.000 |
| H | B3+H - B3 | Recall@10 | +0.008643 | +0.003154 [-0.003589, +0.009265] | 1 of 99 (permuted >= observed) | 0.02 | 1.000 [0.998, 1.001] | 0.990 / 0.988 | +0.005 / +0.000 |
| H | B3+H - B3 | AUC | +0.003197 | +0.001841 [+0.000736, +0.003299] | 1 of 99 (permuted >= observed) | 0.02 | 1.000 [0.998, 1.001] | 0.990 / 0.988 | +0.005 / +0.000 |
| H | B3+H - B3 | log loss (bits per formula) | -0.101477 | -0.049859 [-0.082787, -0.027429] | 0 of 99 (permuted <= observed) | 0.01 | 1.000 [0.998, 1.001] | 0.990 / 0.988 | +0.005 / +0.000 |
| R | B3+R - B3 | Label-AUC | +0.017472 | +0.001846 [-0.002888, +0.008461] | 0 of 99 (permuted >= observed) | 0.01 | 0.996 [0.989, 0.999] | 0.988 / 0.988 | -0.001 / +0.000 |
| R | B3+R - B3 | Label-AUC (weighted) | +0.014673 | +0.001565 [-0.001462, +0.005352] | 0 of 99 (permuted >= observed) | 0.01 | 0.996 [0.989, 0.999] | 0.988 / 0.988 | -0.001 / +0.000 |
| R | B3+R - B3 | nDCG@10 | +0.020682 | -0.000668 [-0.003803, +0.002909] | 0 of 99 (permuted >= observed) | 0.01 | 0.996 [0.989, 0.999] | 0.988 / 0.988 | -0.001 / +0.000 |
| R | B3+R - B3 | Recall@10 | +0.019989 | -0.001966 [-0.008265, +0.004038] | 0 of 99 (permuted >= observed) | 0.01 | 0.996 [0.989, 0.999] | 0.988 / 0.988 | -0.001 / +0.000 |
| R | B3+R - B3 | AUC | +0.006842 | -0.000134 [-0.000891, +0.000895] | 0 of 99 (permuted >= observed) | 0.01 | 0.996 [0.989, 0.999] | 0.988 / 0.988 | -0.001 / +0.000 |
| R | B3+R - B3 | log loss (bits per formula) | -0.172379 | +0.004607 [-0.028902, +0.033974] | 0 of 99 (permuted <= observed) | 0.01 | 0.996 [0.989, 0.999] | 0.988 / 0.988 | -0.001 / +0.000 |
| C | B3+C - B3 | Label-AUC | +0.003820 | +0.002225 [-0.006997, +0.009127] | 29 of 99 (permuted >= observed) | 0.30 | 1.000 [0.999, 1.000] | 0.984 / 0.988 | -0.000 / +0.000 |
| C | B3+C - B3 | Label-AUC (weighted) | +0.002664 | +0.003120 [+0.000094, +0.005671] | 73 of 99 (permuted >= observed) | 0.74 | 1.000 [0.999, 1.000] | 0.984 / 0.988 | -0.000 / +0.000 |
| C | B3+C - B3 | nDCG@10 | +0.000716 | +0.002082 [-0.000600, +0.004680] | 90 of 99 (permuted >= observed) | 0.91 | 1.000 [0.999, 1.000] | 0.984 / 0.988 | -0.000 / +0.000 |
| C | B3+C - B3 | Recall@10 | -0.000988 | -0.000298 [-0.004945, +0.005704] | 60 of 99 (permuted >= observed) | 0.61 | 1.000 [0.999, 1.000] | 0.984 / 0.988 | -0.000 / +0.000 |
| C | B3+C - B3 | AUC | +0.001001 | +0.000878 [+0.000226, +0.001500] | 35 of 99 (permuted >= observed) | 0.36 | 1.000 [0.999, 1.000] | 0.984 / 0.988 | -0.000 / +0.000 |
| C | B3+C - B3 | log loss (bits per formula) | -0.014094 | -0.013789 [-0.026210, +0.001797] | 49 of 99 (permuted <= observed) | 0.50 | 1.000 [0.999, 1.000] | 0.984 / 0.988 | -0.000 / +0.000 |
