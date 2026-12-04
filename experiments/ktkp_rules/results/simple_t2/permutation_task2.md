# Task 2 permutation tests, herb ranking

(CV seed 0, 5 folds, 99 permutations per group; DESIGN 6-1 runs I (B2 - B1) always and H, R, C only where the CV 95% interval of B3+g - B3 lies above zero in Label-AUC or below zero in log loss. A group is reported only when all permutations of all folds exist with the main run's stamp; otherwise it shows 'incomplete (n of 99)' and no p. Every permutation refits with the same rule (patience 100).)

Observed: the paired lineage-weighted difference of the main run (I: B2 - B1; H, R, C: B3+g - B3). Null: the same
difference with the model refitted on permuted herb vectors (uniform permutation among the herbs that occur in >= 1
formula of the fold's fitting groups and have a block of the group; the blocks of a group move together; R =
co-occurrence + usage). Label-AUC: the mean over the 5 folds of the split values (the permuted model's own value minus the
observed reference). The Deviance R2 increment has the p of log loss (B1 is not refitted). count = permutations at least as
good as the observed (Label-AUC, nDCG@10, Recall@10, AUC: permuted >= observed; log loss, lower-better: permuted <= observed);
one-sided p = (1 + count) / (1 + n). nnz ratio = non-zeros
of the whole permuted fitting matrix / the observed one, over 5 folds x n permutations (permutation_nnz.tsv). The dose part was not permuted.

slope and intercept: of the observed models A / B of the statistic (CV seed 0 held-out calibration; the permuted models' is not recorded).

| group | statistic | measure | observed | null mean [min, max] | count | p | nnz ratio mean [min, max] | slope | intercept |
|---|---|---|---|---|---|---|---|---|---|
| I | B2 - B1 | Label-AUC | +0.014659 | +0.001150 [+0.000110, +0.002294] | 0 of 99 (permuted >= observed) | 0.01 | 1.000 [0.999, 1.000] | 1.005 / 1.004 | +0.041 / +0.039 |
| I | B2 - B1 | Label-AUC (weighted) | +0.012580 | +0.001253 [+0.000216, +0.001984] | 0 of 99 (permuted >= observed) | 0.01 | 1.000 [0.999, 1.000] | 1.005 / 1.004 | +0.041 / +0.039 |
| I | B2 - B1 | nDCG@10 | +0.004430 | +0.000097 [-0.000240, +0.000509] | 0 of 99 (permuted >= observed) | 0.01 | 1.000 [0.999, 1.000] | 1.005 / 1.004 | +0.041 / +0.039 |
| I | B2 - B1 | Recall@10 | +0.004597 | +0.000106 [-0.000311, +0.000703] | 0 of 99 (permuted >= observed) | 0.01 | 1.000 [0.999, 1.000] | 1.005 / 1.004 | +0.041 / +0.039 |
| I | B2 - B1 | AUC | +0.003228 | +0.000051 [-0.000099, +0.000224] | 0 of 99 (permuted >= observed) | 0.01 | 1.000 [0.999, 1.000] | 1.005 / 1.004 | +0.041 / +0.039 |
| I | B2 - B1 | log loss (bits per formula) | -0.192303 | -0.007321 [-0.014653, +0.000093] | 0 of 99 (permuted <= observed) | 0.01 | 1.000 [0.999, 1.000] | 1.005 / 1.004 | +0.041 / +0.039 |
| H | B3+H - B3 | Label-AUC | +0.055171 | +0.000869 [-0.005155, +0.004587] | 0 of 99 (permuted >= observed) | 0.01 | 1.376 [0.952, 1.813] | 1.001 / 1.010 | +0.037 / +0.041 |
| H | B3+H - B3 | Label-AUC (weighted) | +0.050809 | +0.017501 [+0.015010, +0.019884] | 0 of 99 (permuted >= observed) | 0.01 | 1.376 [0.952, 1.813] | 1.001 / 1.010 | +0.037 / +0.041 |
| H | B3+H - B3 | nDCG@10 | +0.012444 | +0.006289 [+0.004517, +0.007493] | 0 of 99 (permuted >= observed) | 0.01 | 1.376 [0.952, 1.813] | 1.001 / 1.010 | +0.037 / +0.041 |
| H | B3+H - B3 | Recall@10 | +0.013362 | +0.005699 [+0.003397, +0.007641] | 0 of 99 (permuted >= observed) | 0.01 | 1.376 [0.952, 1.813] | 1.001 / 1.010 | +0.037 / +0.041 |
| H | B3+H - B3 | AUC | +0.010616 | +0.001346 [+0.000788, +0.002089] | 0 of 99 (permuted >= observed) | 0.01 | 1.376 [0.952, 1.813] | 1.001 / 1.010 | +0.037 / +0.041 |
| H | B3+H - B3 | log loss (bits per formula) | -0.986195 | -0.289200 [-0.334857, -0.250042] | 0 of 99 (permuted <= observed) | 0.01 | 1.376 [0.952, 1.813] | 1.001 / 1.010 | +0.037 / +0.041 |
| R | B3+R - B3 | Label-AUC | +0.047936 | -0.020137 [-0.024618, -0.014102] | 0 of 99 (permuted >= observed) | 0.01 | 1.263 [1.170, 1.362] | 1.001 / 1.010 | +0.038 / +0.041 |
| R | B3+R - B3 | Label-AUC (weighted) | +0.043650 | -0.009914 [-0.014051, -0.006509] | 0 of 99 (permuted >= observed) | 0.01 | 1.263 [1.170, 1.362] | 1.001 / 1.010 | +0.038 / +0.041 |
| R | B3+R - B3 | nDCG@10 | +0.008065 | -0.001638 [-0.003852, +0.000384] | 0 of 99 (permuted >= observed) | 0.01 | 1.263 [1.170, 1.362] | 1.001 / 1.010 | +0.038 / +0.041 |
| R | B3+R - B3 | Recall@10 | +0.010523 | -0.002593 [-0.004821, -0.000510] | 0 of 99 (permuted >= observed) | 0.01 | 1.263 [1.170, 1.362] | 1.001 / 1.010 | +0.038 / +0.041 |
| R | B3+R - B3 | AUC | +0.009722 | -0.002524 [-0.003324, -0.001732] | 0 of 99 (permuted >= observed) | 0.01 | 1.263 [1.170, 1.362] | 1.001 / 1.010 | +0.038 / +0.041 |
| R | B3+R - B3 | log loss (bits per formula) | -0.859494 | +0.163894 [+0.111965, +0.235878] | 0 of 99 (permuted <= observed) | 0.01 | 1.263 [1.170, 1.362] | 1.001 / 1.010 | +0.038 / +0.041 |
| C | B3+C - B3 | Label-AUC | -0.003945 | -0.010785 [-0.014923, -0.006681] | 0 of 99 (permuted >= observed) | 0.01 | 0.997 [0.960, 1.032] | 1.005 / 1.010 | +0.039 / +0.041 |
| C | B3+C - B3 | Label-AUC (weighted) | +0.011699 | +0.002861 [-0.000184, +0.004974] | 0 of 99 (permuted >= observed) | 0.01 | 0.997 [0.960, 1.032] | 1.005 / 1.010 | +0.039 / +0.041 |
| C | B3+C - B3 | nDCG@10 | +0.004026 | +0.001458 [-0.000345, +0.003854] | 0 of 99 (permuted >= observed) | 0.01 | 0.997 [0.960, 1.032] | 1.005 / 1.010 | +0.039 / +0.041 |
| C | B3+C - B3 | Recall@10 | +0.003010 | +0.001026 [-0.000543, +0.003300] | 2 of 99 (permuted >= observed) | 0.03 | 0.997 [0.960, 1.032] | 1.005 / 1.010 | +0.039 / +0.041 |
| C | B3+C - B3 | AUC | -0.000445 | -0.001355 [-0.001807, -0.000911] | 0 of 99 (permuted >= observed) | 0.01 | 0.997 [0.960, 1.032] | 1.005 / 1.010 | +0.039 / +0.041 |
| C | B3+C - B3 | log loss (bits per formula) | -0.146197 | -0.025691 [-0.067395, +0.011141] | 0 of 99 (permuted <= observed) | 0.01 | 0.997 [0.960, 1.032] | 1.005 / 1.010 | +0.039 / +0.041 |
