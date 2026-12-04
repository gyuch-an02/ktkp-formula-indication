# SHAP of the auxiliary raw-structure model B3+H+R+C-raw (DESIGN.md section 11)

**Read with the numbers.** SHAP here decomposes the raw score of the binary model (its log-odds, before Platt calibration), not a calibrated probability. A large SHAP value does not mean that the herb property is a biological cause of the indication; it is a decomposition of the model score. Formula-profile columns are constant within a formula and act on the score of a candidate only through interaction with the candidate identity; TreeSHAP splits that interaction credit between the features.

**Auxiliary analysis (DESIGN 5, 6 and 11; user decision 2026-11-25).** This model has the formula-level raw columns of before that date (the herb dose shares and the outside share of K, the profile of every block: properties, efficacy terms, used parts, family, co-occurrence, compound classes, fingerprint) next to the coverage and matching columns, so SHAP can be read per feature. It is not one of the ten models of the ladder; the main model of Task 1 (`../README.md`) has candidate-specific columns only.

## What was computed

- Model: B3+H+R+C-raw, LightGBM binary objective, CV seed 0, folds 0-4, Task 1: the boosters the main run saved (`results/simple_t<T>/models/`), loaded, not refitted; the stamp of the main run is in `stamp.json`.
- Row sets (DESIGN 11 point 5): sample = every positive row of the held-out formulas and 100 other candidates per formula (`default_rng([20261123, formula index])`); top10 = the model's ten best candidates of every held-out formula; positive = the documented candidates. Each row is explained once; a set aggregates its rows.
- Values: `Booster.predict(pred_contrib=True)` (LightGBM TreeSHAP) on float64 copies of the rows; the expected value is excluded from every sum. Net contribution = mean over rows of |sum of the set's SHAP|; signed = mean of the sum; mean_abs = mean of the summed |SHAP|; share = mean_abs of a set over the groups' total. Per fold, then mean (range) over the folds.
- Groups: B1 (identity, frequency), Listed (주치), K (the composition: Task 1 the herb dose shares and the outside share, Task 2 query indications), H, R (co-occurrence and usage), C (each with its coverage and matching columns).

## Checks (the loaded model reproduces the run)

| task | fold | rows | rows_sample | rows_top10 | rows_positive | sum_check_max_abs_diff | saved_score_max_abs_diff | seconds | maxrss_gb |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 182563 | 168102 | 16570 | 2402 | 1.954e-14 | 4.768e-07 | 267.8 | 6.4 |
| 1 | 1 | 189053 | 174160 | 17190 | 2260 | 1.865e-14 | 4.768e-07 | 167.3 | 5.8 |
| 1 | 2 | 187031 | 172082 | 16970 | 2382 | 2.132e-14 | 4.768e-07 | 232.7 | 6.3 |
| 1 | 3 | 245517 | 226252 | 22310 | 3152 | 1.243e-14 | 4.767e-07 | 197.9 | 5.8 |
| 1 | 4 | 162160 | 149378 | 14730 | 2078 | 1.421e-14 | 4.768e-07 | 182.1 | 6.2 |

## Task 1: groups and blocks (sample rows)

| set | net | signed | mean sum abs | share | columns | split on | per column | per used column |
|---|---|---|---|---|---|---|---|---|
| B1 (identity + frequency) | 0.4808 (0.3754-0.5507) | -0.03661 (-0.04872--0.01562) | 0.5366 (0.4364-0.6125) | 0.1467 (0.1294-0.1682) | 2 (2-2) | 2 (2-2) | 0.2683 (0.2182-0.3063) | 0.2683 (0.2182-0.3063) |
| Listed indications (주치) | 0.04388 (0.04116-0.05039) | -0.001548 (-0.002608--0.0004292) | 0.04388 (0.04116-0.05039) | 0.01236 (0.008771-0.01739) | 1 (1-1) | 1 (1-1) | 0.04388 (0.04116-0.05039) | 0.04388 (0.04116-0.05039) |
| Composition K | 0.008461 (0.00386-0.01755) | -0.0005853 (-0.002955-0.0009283) | 0.01321 (0.00509-0.03144) | 0.003312 (0.001756-0.006701) | 677 (664-691) | 9 (4-18) | 1.947e-05 (7.518e-06-4.597e-05) | 0.001382 (0.00107-0.001747) |
| H (herb properties) | 0.3711 (0.3318-0.4241) | -0.02308 (-0.04004--0.01028) | 0.6616 (0.5376-0.8154) | 0.1799 (0.1672-0.1876) | 2516 (2496-2548) | 99 (64-146) | 0.0002631 (0.000211-0.0003259) | 0.007103 (0.005585-0.00917) |
| R (co-occurrence + usage) | 0.1907 (0.1668-0.2126) | -0.01958 (-0.06562-0.009924) | 1.101 (0.8412-1.428) | 0.2966 (0.2869-0.3043) | 682 (669-696) | 411.6 (319-527) | 0.001614 (0.001233-0.002073) | 0.002672 (0.002624-0.00271) |
| C (compounds) | 0.183 (0.1545-0.2051) | -0.001629 (-0.03138-0.01854) | 1.343 (1.028-1.769) | 0.3611 (0.3411-0.377) | 2079 (2079-2079) | 725.2 (527-999) | 0.0006461 (0.0004944-0.0008509) | 0.001865 (0.001771-0.00195) |
| Candidate identity | 0.3478 (0.2016-0.4049) | -0.04079 (-0.05552--0.02303) | 0.3478 (0.2016-0.4049) | 0.09402 (0.06955-0.113) | 1 (1-1) | 1 (1-1) | 0.3478 (0.2016-0.4049) | 0.3478 (0.2016-0.4049) |
| Candidate frequency | 0.1888 (0.108-0.2348) | 0.00418 (0.001105-0.007409) | 0.1888 (0.108-0.2348) | 0.05272 (0.02974-0.08102) | 1 (1-1) | 1 (1-1) | 0.1888 (0.108-0.2348) | 0.1888 (0.108-0.2348) |
| Listed-indication share | 0.04388 (0.04116-0.05039) | -0.001548 (-0.002608--0.0004292) | 0.04388 (0.04116-0.05039) | 0.01236 (0.008771-0.01739) | 1 (1-1) | 1 (1-1) | 0.04388 (0.04116-0.05039) | 0.04388 (0.04116-0.05039) |
| Composition K | 0.008461 (0.00386-0.01755) | -0.0005853 (-0.002955-0.0009283) | 0.01321 (0.00509-0.03144) | 0.003312 (0.001756-0.006701) | 677 (664-691) | 9 (4-18) | 1.947e-05 (7.518e-06-4.597e-05) | 0.001382 (0.00107-0.001747) |
| H nature | 0.02147 (0.01596-0.02916) | -0.001316 (-0.004431-0.001935) | 0.03006 (0.02451-0.03855) | 0.00839 (0.005223-0.01143) | 5 (5-5) | 4.2 (3-5) | 0.006013 (0.004901-0.007711) | 0.007322 (0.004901-0.008937) |
| H taste | 0.008572 (0.003353-0.01516) | 0.0006422 (-0.0003902-0.002305) | 0.01101 (0.004232-0.02004) | 0.003148 (0.001352-0.006915) | 7 (7-7) | 3.8 (3-5) | 0.001573 (0.0006046-0.002863) | 0.003159 (0.001058-0.006681) |
| H meridian | 0.01028 (0.006703-0.01362) | 7.249e-05 (-0.001261-0.001091) | 0.0173 (0.008058-0.02387) | 0.004719 (0.00278-0.007629) | 12 (12-12) | 7.6 (3-10) | 0.001442 (0.0006715-0.001989) | 0.002369 (0.001676-0.002984) |
| H efficacy | 0.03507 (0.0259-0.04823) | -2.719e-05 (-0.002111-0.002961) | 0.1088 (0.0674-0.1626) | 0.02864 (0.02154-0.03466) | 1853 (1837-1870) | 62 (33-92) | 5.873e-05 (3.669e-05-8.829e-05) | 0.001781 (0.001523-0.002042) |
| H used part | 0.008332 (0.002325-0.01593) | -0.0003442 (-0.0006486--0.0001198) | 0.01071 (0.002591-0.0196) | 0.002661 (0.0008701-0.004723) | 258.4 (252-269) | 5 (2-10) | 4.209e-05 (9.633e-06-7.778e-05) | 0.002111 (0.0009075-0.003843) |
| H family | 0.00835 (0.003701-0.01269) | 0.0004228 (-0.0005637-0.001914) | 0.01495 (0.005834-0.02322) | 0.003851 (0.002013-0.005522) | 372.6 (365-377) | 11.4 (6-19) | 4.007e-05 (1.547e-05-6.175e-05) | 0.001339 (0.0009723-0.001854) |
| H coverage | 0.001321 (0-0.002083) | 5.714e-05 (-0.0001386-0.0003421) | 0.001337 (0-0.002083) | 0.0003665 (0-0.0005947) | 4 (4-4) | 1 (0-2) | 0.0003343 (0-0.0005207) | 0.001439 (0.0009305-0.002083) |
| H matching | 0.3766 (0.3369-0.4331) | -0.02258 (-0.03767--0.005347) | 0.4674 (0.3993-0.5587) | 0.1282 (0.1069-0.1406) | 4 (4-4) | 4 (4-4) | 0.1169 (0.09983-0.1397) | 0.1169 (0.09983-0.1397) |
| R co-occurrence | 0.1768 (0.1533-0.196) | -0.02506 (-0.04653-0.008351) | 0.9328 (0.7321-1.21) | 0.2512 (0.2367-0.2578) | 676 (663-690) | 406.8 (315-521) | 0.001379 (0.001083-0.001771) | 0.00229 (0.00224-0.002324) |
| R usage | 0.009527 (0.005031-0.01793) | -0.0007654 (-0.003261-0.001977) | 0.01156 (0.006189-0.02166) | 0.003293 (0.001491-0.006921) | 3 (3-3) | 2.8 (2-3) | 0.003854 (0.002063-0.007219) | 0.004576 (0.002063-0.01083) |
| R coverage | 0.003669 (0-0.009937) | 0.0003999 (-0.0001252-0.00118) | 0.003731 (0-0.009956) | 0.0009227 (0-0.002742) | 2 (2-2) | 1 (0-2) | 0.001866 (0-0.004978) | 0.003211 (0.0006073-0.004978) |
| R matching | 0.1533 (0.1022-0.1991) | 0.005843 (-0.01928-0.03304) | 0.1533 (0.1022-0.1991) | 0.04113 (0.03525-0.04321) | 1 (1-1) | 1 (1-1) | 0.1533 (0.1022-0.1991) | 0.1533 (0.1022-0.1991) |
| C compound class | 0.01302 (0.00923-0.02277) | -0.0001169 (-0.002849-0.0007864) | 0.02308 (0.01579-0.03836) | 0.006148 (0.005048-0.009244) | 27 (27-27) | 10.8 (7-14) | 0.0008547 (0.000585-0.001421) | 0.002149 (0.001499-0.003196) |
| C fingerprint | 0.1714 (0.1464-0.1912) | 0.004363 (-0.02866-0.02861) | 1.234 (0.9506-1.63) | 0.3319 (0.3038-0.3475) | 2048 (2048-2048) | 710.8 (517-983) | 0.0006024 (0.0004642-0.0007961) | 0.001749 (0.001659-0.001878) |
| C coverage | 0.002069 (0.0007943-0.006122) | 0.000271 (-6.053e-05-0.001127) | 0.002245 (0.0007943-0.006326) | 0.0006079 (0.0002697-0.001742) | 2 (2-2) | 1.6 (1-2) | 0.001122 (0.0003972-0.003163) | 0.001312 (0.0005596-0.003163) |
| C matching | 0.06637 (0.03507-0.09433) | -0.006146 (-0.01314-3.643e-05) | 0.08414 (0.04027-0.1125) | 0.02245 (0.01389-0.03189) | 2 (2-2) | 2 (2-2) | 0.04207 (0.02014-0.05624) | 0.04207 (0.02014-0.05624) |

Top 15 H columns (`withinH_top15.tsv`):

| rank | block | name | label | mean_abs | min | max |
|---|---|---|---|---|---|---|
| 1 | H matching | matching: H2 | H matching: H2 | 0.2041 | 0.135 | 0.2518 |
| 2 | H matching | matching: H1 | H matching: H1 | 0.1926 | 0.1667 | 0.2185 |
| 3 | H matching | matching: H3 | H matching: H3 | 0.04133 | 0.01779 | 0.07963 |
| 4 | H matching | matching: H4 | H matching: H4 | 0.0294 | 0.02491 | 0.03762 |
| 5 | nature | 온(溫) | H nature: warm | 0.01403 | 0.003085 | 0.02271 |
| 6 | nature | 열(熱) | H nature: hot | 0.006082 | 0.00149 | 0.01571 |
| 7 | taste | 고(苦) | H taste: bitter | 0.005754 | 0.0003443 | 0.01034 |
| 8 | efficacy | 청열(淸熱) | H efficacy: cheongyeol | 0.005634 | 0 | 0.02063 |
| 9 | used part | 뿌리 | H used part: ppuri | 0.005439 | 0.001428 | 0.01333 |
| 10 | nature | 한(寒) | H nature: cold | 0.004815 | 0 | 0.01171 |
| 11 | efficacy | 조습(燥濕) | H efficacy: joseup | 0.004034 | 0 | 0.009254 |
| 12 | efficacy | 양혈(凉血) | H efficacy: yanghyeol | 0.003604 | 0 | 0.01375 |
| 13 | efficacy | 해독(解毒) | H efficacy: haedok | 0.003426 | 0 | 0.009675 |
| 14 | nature | 평(平) | H nature: neutral | 0.003321 | 0 | 0.007699 |
| 15 | meridian | 폐(肺) | H meridian: lung | 0.003207 | 0.001261 | 0.007163 |

Top 30 columns (`columns_top30.tsv`; the fingerprint bits are not listed one by one, the block C fingerprint is in the groups table above):

| rank | group | block | name | label | mean_abs | min | max | folds_split_on |
|---|---|---|---|---|---|---|---|---|
| 1 | B1 | identity | Candidate identity | Candidate identity | 0.3478 | 0.2016 | 0.4049 | 5 |
| 2 | H | H matching | matching: H2 | H matching: H2 | 0.2041 | 0.135 | 0.2518 | 5 |
| 3 | H | H matching | matching: H1 | H matching: H1 | 0.1926 | 0.1667 | 0.2185 | 5 |
| 4 | B1 | frequency | candidate frequency (log share) | Candidate frequency | 0.1888 | 0.108 | 0.2348 | 5 |
| 5 | R | R matching | matching: R | R matching: R | 0.1533 | 0.1022 | 0.1991 | 5 |
| 6 | C | C matching | matching: C1 | C matching: C1 | 0.04811 | 0.02142 | 0.07017 | 5 |
| 7 | Listed | listed | listed-indication share | Listed-indication share | 0.04388 | 0.04116 | 0.05039 | 5 |
| 8 | H | H matching | matching: H3 | H matching: H3 | 0.04133 | 0.01779 | 0.07963 | 5 |
| 9 | C | C matching | matching: C2 | C matching: C2 | 0.03603 | 0.01835 | 0.0601 | 5 |
| 10 | H | H matching | matching: H4 | H matching: H4 | 0.0294 | 0.02491 | 0.03762 | 5 |
| 11 | H | nature | 온(溫) | H nature: warm | 0.01403 | 0.003085 | 0.02271 | 5 |
| 12 | R | co-occurrence | 강잠(僵蠶) | R co-occurrence: gangjam | 0.007564 | 0 | 0.02559 | 3 |
| 13 | H | nature | 열(熱) | H nature: hot | 0.006082 | 0.00149 | 0.01571 | 5 |
| 14 | R | co-occurrence | 봉밀(蜂蜜)A | R co-occurrence: bongmilA | 0.005892 | 0 | 0.02842 | 2 |
| 15 | H | taste | 고(苦) | H taste: bitter | 0.005754 | 0.0003443 | 0.01034 | 5 |
| 16 | R | usage | log_share | R usage: log_share | 0.005639 | 0.002318 | 0.008966 | 5 |
| 17 | H | efficacy | 청열(淸熱) | H efficacy: cheongyeol | 0.005634 | 0 | 0.02063 | 3 |
| 18 | R | co-occurrence | 홍화(紅花) | R co-occurrence: honghwa | 0.005581 | 0.0009279 | 0.01914 | 5 |
| 19 | H | used part | 뿌리 | H used part: ppuri | 0.005439 | 0.001428 | 0.01333 | 5 |
| 20 | R | co-occurrence | 백작(白芍) | R co-occurrence: baekjak | 0.005271 | 0.00323 | 0.007766 | 5 |
| 21 | C | compound class | cls_Monoterpenoid | C class: Monoterpenoid | 0.005173 | 0 | 0.01728 | 3 |
| 22 | R | co-occurrence | 연육(蓮肉) | R co-occurrence: yeonyuk | 0.004997 | 0 | 0.01124 | 4 |
| 23 | R | co-occurrence | 초용담(草龍膽) | R co-occurrence: choyongdam | 0.004844 | 0 | 0.01825 | 4 |
| 24 | H | nature | 한(寒) | H nature: cold | 0.004815 | 0 | 0.01171 | 4 |
| 25 | R | co-occurrence | 시호(柴胡)A | R co-occurrence: sihoA | 0.004808 | 0.002009 | 0.01171 | 5 |
| 26 | R | co-occurrence | 회생지황(懷生地黃) | R co-occurrence: hoesaengjihwang | 0.004674 | 0 | 0.02082 | 3 |
| 27 | R | co-occurrence | 하고초(夏枯草)A | R co-occurrence: hagochoA | 0.004669 | 0 | 0.02019 | 4 |
| 28 | R | co-occurrence | 향백지(香白芷)A | R co-occurrence: hyangbaekjiA | 0.004493 | 0.001188 | 0.01255 | 5 |
| 29 | R | co-occurrence | 포공영(蒲公英)A | R co-occurrence: pogongyeongA | 0.00443 | 0 | 0.0112 | 4 |
| 30 | R | co-occurrence | 천마(天麻)A | R co-occurrence: cheonmaA | 0.00439 | 0.0008974 | 0.007678 | 5 |

## Files

- `groups.tsv` (mean and fold range; rows_set sample / top10 / positive), `groups_folds.tsv`, `columns_top30.tsv`, `withinH_top15.tsv`, `examples.tsv`, `checks.tsv`; figures `blocks_t<T>.png`, `slide_left_top10*.png`, `slide_right_withinH*.png`; `_work/` per split.
- Names: nature, taste and meridian as in the KTKP fields; labels English for nature, taste, meridian, compound class and the family's Latin name; otherwise Hangul romanised syllable by syllable (감초 -> gamcho).
