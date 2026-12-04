# SHAP of the full model B3+H+R+C (DESIGN.md section 11)

**Read with the numbers.** SHAP here decomposes the raw score of the binary model (its log-odds, before Platt calibration), not a calibrated probability. A large SHAP value does not mean that the herb property is a biological cause of the indication; it is a decomposition of the model score. Formula-profile columns are constant within a formula and act on the score of a candidate only through interaction with the candidate identity; TreeSHAP splits that interaction credit between the features.

Task 1: this model has candidate-specific columns only (22 columns, DESIGN 5; K is the one column match:K), so its blocks are K matching, H matching, R matching, C matching, the block coverages, usage, listed share, frequency and identity. The feature-level SHAP (nature, taste, meridian, efficacy, used part, family, herb composition, ...) is that of the auxiliary raw-structure model B3+H+R+C-raw in `raw/`.

## What was computed

- Model: B3+H+R+C, LightGBM binary objective, CV seed 0, folds 0-4, both tasks: the boosters the main run saved (`results/simple_t<T>/models/`), loaded, not refitted; the stamp of the main run is in `stamp.json`.
- Row sets (DESIGN 11 point 5): sample = every positive row of the held-out formulas and 100 other candidates per formula (`default_rng([20261123, formula index])`); top10 = the model's ten best candidates of every held-out formula; positive = the documented candidates. Each row is explained once; a set aggregates its rows.
- Values: `Booster.predict(pred_contrib=True)` (LightGBM TreeSHAP) on float64 copies of the rows; the expected value is excluded from every sum. Net contribution = mean over rows of |sum of the set's SHAP|; signed = mean of the sum; mean_abs = mean of the summed |SHAP|; share = mean_abs of a set over the groups' total. Per fold, then mean (range) over the folds.
- Groups: B1 (identity, frequency), Listed (주치), K (the composition: Task 1 the one column match:K, Task 2 query indications), H, R (co-occurrence and usage), C (each with its coverage and matching columns).

## Checks (the loaded model reproduces the run)

| task | fold | rows | rows_sample | rows_top10 | rows_positive | sum_check_max_abs_diff | saved_score_max_abs_diff | seconds | maxrss_gb |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 182554 | 168102 | 16570 | 2402 | 1.332e-14 | 4.766e-07 | 66 | 5.4 |
| 1 | 1 | 189011 | 174160 | 17190 | 2260 | 1.155e-14 | 4.768e-07 | 65.3 | 5.4 |
| 1 | 2 | 187032 | 172082 | 16970 | 2382 | 1.066e-14 | 4.768e-07 | 65.8 | 5.4 |
| 1 | 3 | 245421 | 226252 | 22310 | 3152 | 1.066e-14 | 4.768e-07 | 80.9 | 5.4 |
| 1 | 4 | 162143 | 149378 | 14730 | 2078 | 1.066e-14 | 4.757e-07 | 64.2 | 5.4 |
| 2 | 0 | 317211 | 298113 | 27800 | 20113 | 1.505e-13 | 4.768e-07 | 339.8 | 5.4 |
| 2 | 1 | 322706 | 302708 | 28370 | 19008 | 6.75e-14 | 4.768e-07 | 444.2 | 5.4 |
| 2 | 2 | 335948 | 315816 | 29420 | 21616 | 6.484e-14 | 4.767e-07 | 385.9 | 5.4 |
| 2 | 3 | 421491 | 395756 | 37080 | 24956 | 5.24e-14 | 4.768e-07 | 420.3 | 5.4 |
| 2 | 4 | 288573 | 271112 | 25340 | 17712 | 4.219e-14 | 4.768e-07 | 344.7 | 5.4 |

## Task 1: groups and blocks (sample rows)

| set | net | signed | mean sum abs | share | columns | split on | per column | per used column |
|---|---|---|---|---|---|---|---|---|
| B1 (identity + frequency) | 0.4218 (0.3982-0.4439) | -0.02322 (-0.03034--0.01649) | 0.4837 (0.4596-0.5009) | 0.3179 (0.3011-0.3389) | 2 (2-2) | 2 (2-2) | 0.2418 (0.2298-0.2505) | 0.2418 (0.2298-0.2505) |
| Listed indications (주치) | 0.04065 (0.03625-0.0471) | -0.001513 (-0.003589-0.0002396) | 0.04065 (0.03625-0.0471) | 0.02671 (0.02395-0.03171) | 1 (1-1) | 1 (1-1) | 0.04065 (0.03625-0.0471) | 0.04065 (0.03625-0.0471) |
| Composition K | 0.2527 (0.2219-0.2712) | 0.01271 (0.001105-0.0352) | 0.2527 (0.2219-0.2712) | 0.1661 (0.1441-0.1835) | 1 (1-1) | 1 (1-1) | 0.2527 (0.2219-0.2712) | 0.2527 (0.2219-0.2712) |
| H (herb properties) | 0.1963 (0.1642-0.2151) | 0.0008802 (-0.0211-0.01258) | 0.3345 (0.2984-0.3708) | 0.2196 (0.2019-0.2408) | 8 (8-8) | 8 (8-8) | 0.04181 (0.0373-0.04635) | 0.04181 (0.0373-0.04635) |
| R (co-occurrence + usage) | 0.1404 (0.1171-0.1539) | 0.01225 (-0.00334-0.02982) | 0.2849 (0.25-0.307) | 0.187 (0.1691-0.1954) | 6 (6-6) | 6 (6-6) | 0.04748 (0.04167-0.05117) | 0.04748 (0.04167-0.05117) |
| C (compounds) | 0.07254 (0.06194-0.08163) | -0.003739 (-0.008038--0.0008398) | 0.1257 (0.1161-0.1374) | 0.08263 (0.07344-0.08921) | 4 (4-4) | 4 (4-4) | 0.03143 (0.02902-0.03434) | 0.03143 (0.02902-0.03434) |
| Candidate identity | 0.2124 (0.2005-0.2267) | -0.03484 (-0.03903--0.02826) | 0.2124 (0.2005-0.2267) | 0.1395 (0.1313-0.1508) | 1 (1-1) | 1 (1-1) | 0.2124 (0.2005-0.2267) | 0.2124 (0.2005-0.2267) |
| Candidate frequency | 0.2713 (0.2508-0.3004) | 0.01162 (0.008691-0.01475) | 0.2713 (0.2508-0.3004) | 0.1784 (0.1688-0.2032) | 1 (1-1) | 1 (1-1) | 0.2713 (0.2508-0.3004) | 0.2713 (0.2508-0.3004) |
| Listed-indication share | 0.04065 (0.03625-0.0471) | -0.001513 (-0.003589-0.0002396) | 0.04065 (0.03625-0.0471) | 0.02671 (0.02395-0.03171) | 1 (1-1) | 1 (1-1) | 0.04065 (0.03625-0.0471) | 0.04065 (0.03625-0.0471) |
| K matching | 0.2527 (0.2219-0.2712) | 0.01271 (0.001105-0.0352) | 0.2527 (0.2219-0.2712) | 0.1661 (0.1441-0.1835) | 1 (1-1) | 1 (1-1) | 0.2527 (0.2219-0.2712) | 0.2527 (0.2219-0.2712) |
| H coverage | 0.02049 (0.0131-0.02706) | 0.0003194 (-0.002695-0.002734) | 0.02481 (0.0169-0.03073) | 0.01628 (0.01107-0.01944) | 4 (4-4) | 4 (4-4) | 0.006203 (0.004224-0.007683) | 0.006203 (0.004224-0.007683) |
| H matching | 0.1959 (0.1639-0.2157) | 0.0005608 (-0.02172-0.01161) | 0.3096 (0.274-0.3441) | 0.2033 (0.1853-0.2235) | 4 (4-4) | 4 (4-4) | 0.07741 (0.0685-0.08602) | 0.07741 (0.0685-0.08602) |
| R usage | 0.1421 (0.1168-0.1637) | 0.001414 (-0.02251-0.02647) | 0.184 (0.1523-0.2068) | 0.1208 (0.103-0.1392) | 3 (3-3) | 3 (3-3) | 0.06133 (0.05077-0.06892) | 0.06133 (0.05077-0.06892) |
| R coverage | 0.009878 (0.004487-0.01972) | 0.001319 (-0.000223-0.002646) | 0.01055 (0.004875-0.02081) | 0.00691 (0.003085-0.01352) | 2 (2-2) | 2 (2-2) | 0.005275 (0.002438-0.01041) | 0.005275 (0.002438-0.01041) |
| R matching | 0.09034 (0.06979-0.09941) | 0.009518 (-0.0004358-0.0238) | 0.09034 (0.06979-0.09941) | 0.05927 (0.04699-0.06409) | 1 (1-1) | 1 (1-1) | 0.09034 (0.06979-0.09941) | 0.09034 (0.06979-0.09941) |
| C coverage | 0.03106 (0.02396-0.03694) | 0.0009098 (-0.005843-0.004564) | 0.03576 (0.02925-0.04228) | 0.02359 (0.01851-0.02846) | 2 (2-2) | 2 (2-2) | 0.01788 (0.01463-0.02114) | 0.01788 (0.01463-0.02114) |
| C matching | 0.05884 (0.04644-0.07141) | -0.004648 (-0.009455--0.002195) | 0.08995 (0.07587-0.1058) | 0.05904 (0.05108-0.06929) | 2 (2-2) | 2 (2-2) | 0.04497 (0.03794-0.05288) | 0.04497 (0.03794-0.05288) |

Top 15 H columns (`withinH_top15.tsv`):

| rank | block | name | label | mean_abs | min | max |
|---|---|---|---|---|---|---|
| 1 | H matching | matching: H1 | H matching: H1 | 0.1197 | 0.09627 | 0.1312 |
| 2 | H matching | matching: H2 | H matching: H2 | 0.1058 | 0.08798 | 0.1209 |
| 3 | H matching | matching: H3 | H matching: H3 | 0.05071 | 0.02937 | 0.07829 |
| 4 | H matching | matching: H4 | H matching: H4 | 0.03343 | 0.02269 | 0.04522 |
| 5 | H coverage | coverage: H3 | H coverage: H3 | 0.01324 | 0.009115 | 0.01846 |
| 6 | H coverage | coverage: H4 | H coverage: H4 | 0.004805 | 0.001688 | 0.009589 |
| 7 | H coverage | coverage: H1 | H coverage: H1 | 0.004399 | 0.00337 | 0.006004 |
| 8 | H coverage | coverage: H2 | H coverage: H2 | 0.00237 | 0.001655 | 0.002725 |

Top 30 columns (`columns_top30.tsv`; the fingerprint bits are not listed one by one, the block C fingerprint is in the groups table above):

| rank | group | block | name | label | mean_abs | min | max | folds_split_on |
|---|---|---|---|---|---|---|---|---|
| 1 | B1 | frequency | candidate frequency (log share) | Candidate frequency | 0.2713 | 0.2508 | 0.3004 | 5 |
| 2 | K | K matching | matching: K | K matching: K | 0.2527 | 0.2219 | 0.2712 | 5 |
| 3 | B1 | identity | Candidate identity | Candidate identity | 0.2124 | 0.2005 | 0.2267 | 5 |
| 4 | H | H matching | matching: H1 | H matching: H1 | 0.1197 | 0.09627 | 0.1312 | 5 |
| 5 | R | usage | log_share | R usage: log_share | 0.1102 | 0.08918 | 0.1262 | 5 |
| 6 | H | H matching | matching: H2 | H matching: H2 | 0.1058 | 0.08798 | 0.1209 | 5 |
| 7 | R | R matching | matching: R | R matching: R | 0.09034 | 0.06979 | 0.09941 | 5 |
| 8 | H | H matching | matching: H3 | H matching: H3 | 0.05071 | 0.02937 | 0.07829 | 5 |
| 9 | C | C matching | matching: C2 | C matching: C2 | 0.04941 | 0.03701 | 0.06224 | 5 |
| 10 | Listed | listed | listed-indication share | Listed-indication share | 0.04065 | 0.03625 | 0.0471 | 5 |
| 11 | C | C matching | matching: C1 | C matching: C1 | 0.04054 | 0.03756 | 0.04352 | 5 |
| 12 | R | usage | median_dose_share | R usage: median_dose_share | 0.03928 | 0.02697 | 0.05602 | 5 |
| 13 | R | usage | largest_dose_share | R usage: largest_dose_share | 0.03448 | 0.02622 | 0.04651 | 5 |
| 14 | H | H matching | matching: H4 | H matching: H4 | 0.03343 | 0.02269 | 0.04522 | 5 |
| 15 | C | C coverage | coverage: C1 | C coverage: C1 | 0.01806 | 0.01479 | 0.02228 | 5 |
| 16 | C | C coverage | coverage: C2 | C coverage: C2 | 0.0177 | 0.01446 | 0.02048 | 5 |
| 17 | H | H coverage | coverage: H3 | H coverage: H3 | 0.01324 | 0.009115 | 0.01846 | 5 |
| 18 | R | R coverage | coverage: R | R coverage: R | 0.005529 | 0.002352 | 0.01046 | 5 |
| 19 | R | R coverage | coverage: U | R coverage: U | 0.00502 | 0.001684 | 0.01035 | 5 |
| 20 | H | H coverage | coverage: H4 | H coverage: H4 | 0.004805 | 0.001688 | 0.009589 | 5 |
| 21 | H | H coverage | coverage: H1 | H coverage: H1 | 0.004399 | 0.00337 | 0.006004 | 5 |
| 22 | H | H coverage | coverage: H2 | H coverage: H2 | 0.00237 | 0.001655 | 0.002725 | 5 |

## Task 2: groups and blocks (sample rows)

| set | net | signed | mean sum abs | share | columns | split on | per column | per used column |
|---|---|---|---|---|---|---|---|---|
| B1 (identity + frequency) | 1.398 (1.381-1.412) | 0.02541 (0.001884-0.0514) | 1.532 (1.509-1.551) | 0.5514 (0.5356-0.563) | 2 (2-2) | 2 (2-2) | 0.7658 (0.7547-0.7756) | 0.7658 (0.7547-0.7756) |
| Listed indications (주치) | 0.02502 (0.02387-0.02567) | 0.0001703 (-0.0005097-0.001652) | 0.02502 (0.02387-0.02567) | 0.009006 (0.008703-0.009447) | 1 (1-1) | 1 (1-1) | 0.02502 (0.02387-0.02567) | 0.02502 (0.02387-0.02567) |
| Composition K | 0.07645 (0.06756-0.0921) | 0.002533 (-0.007537-0.008619) | 0.1316 (0.112-0.1651) | 0.04725 (0.04081-0.05699) | 912 (843-1003) | 102 (84-116) | 0.0001439 (0.0001267-0.0001684) | 0.001296 (0.001131-0.001538) |
| H (herb properties) | 0.2429 (0.2364-0.2482) | 0.0104 (0.006149-0.01651) | 0.363 (0.3424-0.3811) | 0.1306 (0.124-0.1344) | 2518 (2494-2530) | 6 (4-8) | 0.0001442 (0.0001373-0.0001506) | 0.06322 (0.04494-0.08561) |
| R (co-occurrence + usage) | 0.2751 (0.2624-0.2864) | 0.0233 (0.002037-0.03979) | 0.6826 (0.6517-0.7202) | 0.2456 (0.2398-0.2566) | 677.6 (663-691) | 297.8 (265-325) | 0.001008 (0.0009598-0.001069) | 0.002303 (0.002049-0.002517) |
| C (compounds) | 0.02792 (0.02066-0.03457) | 0.0002152 (-0.002777-0.002304) | 0.04474 (0.03661-0.05317) | 0.01608 (0.01335-0.01836) | 2079 (2079-2079) | 43.8 (37-49) | 2.152e-05 (1.761e-05-2.557e-05) | 0.001045 (0.0007628-0.001437) |
| Candidate identity | 0.2783 (0.2642-0.2878) | 0.006081 (-0.006488-0.01591) | 0.2783 (0.2642-0.2878) | 0.1002 (0.09724-0.1042) | 1 (1-1) | 1 (1-1) | 0.2783 (0.2642-0.2878) | 0.2783 (0.2642-0.2878) |
| Candidate frequency | 1.253 (1.236-1.273) | 0.01933 (-0.01403-0.05789) | 1.253 (1.236-1.273) | 0.4513 (0.4363-0.464) | 1 (1-1) | 1 (1-1) | 1.253 (1.236-1.273) | 1.253 (1.236-1.273) |
| Listed-indication share | 0.02502 (0.02387-0.02567) | 0.0001703 (-0.0005097-0.001652) | 0.02502 (0.02387-0.02567) | 0.009006 (0.008703-0.009447) | 1 (1-1) | 1 (1-1) | 0.02502 (0.02387-0.02567) | 0.02502 (0.02387-0.02567) |
| Composition K | 0.07645 (0.06756-0.0921) | 0.002533 (-0.007537-0.008619) | 0.1316 (0.112-0.1651) | 0.04725 (0.04081-0.05699) | 912 (843-1003) | 102 (84-116) | 0.0001439 (0.0001267-0.0001684) | 0.001296 (0.001131-0.001538) |
| H nature | 0 (0-0) | 0 (0-0) | 0 (0-0) | 0 (0-0) | 5 (5-5) | 0 (0-0) | 0 (0-0) | nan (nan-nan) |
| H taste | 0 (0-0) | 0 (0-0) | 0 (0-0) | 0 (0-0) | 7 (7-7) | 0 (0-0) | 0 (0-0) | nan (nan-nan) |
| H meridian | 0.0001946 (0-0.0004424) | 1.059e-05 (-9.554e-06-3.721e-05) | 0.0002139 (0-0.0005388) | 7.66e-05 (0-0.0001964) | 12 (12-12) | 0.8 (0-2) | 1.783e-05 (0-4.49e-05) | 0.0002667 (0.0002213-0.0003095) |
| H efficacy | 0.0002429 (0-0.001215) | 2.255e-05 (0-0.0001128) | 0.0002429 (0-0.001215) | 8.854e-05 (0-0.0004427) | 1854 (1840-1873) | 0.2 (0-1) | 1.32e-07 (0-6.601e-07) | 0.001215 (0.001215-0.001215) |
| H used part | 0.0001739 (0-0.0005004) | 0.0001059 (0-0.0003827) | 0.0001739 (0-0.0005004) | 6.173e-05 (0-0.0001728) | 257.6 (248-266) | 0.4 (0-1) | 6.811e-07 (0-2.001e-06) | 0.0004348 (0.0003693-0.0005004) |
| H family | 0.0001783 (0-0.0003917) | -4.351e-05 (-0.0001173-0) | 0.0001783 (0-0.0003917) | 6.485e-05 (0-0.0001412) | 374.4 (367-379) | 0.6 (0-1) | 4.739e-07 (0-1.047e-06) | 0.0002972 (0.0002463-0.0003917) |
| H coverage | 0 (0-0) | 0 (0-0) | 0 (0-0) | 0 (0-0) | 4 (4-4) | 0 (0-0) | 0 (0-0) | nan (nan-nan) |
| H matching | 0.243 (0.2364-0.2483) | 0.01031 (0.006068-0.0164) | 0.3622 (0.3424-0.3803) | 0.1303 (0.124-0.1342) | 4 (4-4) | 4 (4-4) | 0.09055 (0.08561-0.09508) | 0.09055 (0.08561-0.09508) |
| R co-occurrence | 0.04179 (0.03511-0.05343) | -0.01829 (-0.0347--0.01016) | 0.1772 (0.1481-0.2065) | 0.06373 (0.054-0.07476) | 671.6 (657-685) | 293.8 (261-321) | 0.0002641 (0.0002201-0.0003142) | 0.0006034 (0.0005659-0.0007144) |
| R usage | 0.2716 (0.2544-0.2966) | 0.01001 (-0.01546-0.02977) | 0.2743 (0.2552-0.3005) | 0.09873 (0.0924-0.1096) | 3 (3-3) | 3 (3-3) | 0.09143 (0.08505-0.1002) | 0.09143 (0.08505-0.1002) |
| R coverage | 0 (0-0) | 0 (0-0) | 0 (0-0) | 0 (0-0) | 2 (2-2) | 0 (0-0) | 0 (0-0) | nan (nan-nan) |
| R matching | 0.2311 (0.2182-0.2469) | 0.03158 (0.01873-0.042) | 0.2311 (0.2182-0.2469) | 0.08316 (0.07955-0.08939) | 1 (1-1) | 1 (1-1) | 0.2311 (0.2182-0.2469) | 0.2311 (0.2182-0.2469) |
| C compound class | 0.0001944 (0-0.0004139) | -1.005e-05 (-5.535e-05-1.431e-05) | 0.0002224 (0-0.0004919) | 8.123e-05 (0-0.000181) | 27 (27-27) | 1.2 (0-3) | 8.239e-06 (0-1.822e-05) | 0.0001926 (0.000164-0.0002075) |
| C fingerprint | 0.005071 (0.004383-0.006394) | 0.0005458 (0.000285-0.0008212) | 0.01242 (0.01076-0.01553) | 0.004476 (0.003716-0.005662) | 2048 (2048-2048) | 40.6 (33-47) | 6.062e-06 (5.256e-06-7.584e-06) | 0.0003075 (0.0002724-0.0003452) |
| C coverage | 0 (0-0) | 0 (0-0) | 0 (0-0) | 0 (0-0) | 2 (2-2) | 0 (0-0) | 0 (0-0) | nan (nan-nan) |
| C matching | 0.02608 (0.01766-0.03283) | -0.0003206 (-0.003205-0.002074) | 0.03211 (0.02087-0.04241) | 0.01152 (0.007609-0.01464) | 2 (2-2) | 2 (2-2) | 0.01605 (0.01044-0.0212) | 0.01605 (0.01044-0.0212) |

Top 15 H columns (`withinH_top15.tsv`):

| rank | block | name | label | mean_abs | min | max |
|---|---|---|---|---|---|---|
| 1 | H matching | matching: H2 | H matching: H2 | 0.1653 | 0.1557 | 0.1816 |
| 2 | H matching | matching: H1 | H matching: H1 | 0.1112 | 0.08881 | 0.1249 |
| 3 | H matching | matching: H3 | H matching: H3 | 0.05028 | 0.03834 | 0.06541 |
| 4 | H matching | matching: H4 | H matching: H4 | 0.03545 | 0.02242 | 0.04774 |
| 5 | efficacy | 청열(淸熱) | H efficacy: cheongyeol | 0.0002429 | 0 | 0.001215 |
| 6 | used part | 뿌리 | H used part: ppuri | 0.0001739 | 0 | 0.0005004 |
| 7 | family | class:Liliopsida | H family: class:Liliopsida | 7.835e-05 | 0 | 0.0003917 |
| 8 | meridian | 비(脾) | H meridian: spleen | 7.19e-05 | 0 | 0.0003595 |
| 9 | meridian | 신(腎) | H meridian: kidney | 6.19e-05 | 0 | 0.0003095 |
| 10 | family | Ephedraceae | H family: Ephedraceae | 5.068e-05 | 0 | 0.0002534 |
| 11 | family | class:Magnoliopsida | H family: class:Magnoliopsida | 4.927e-05 | 0 | 0.0002463 |
| 12 | meridian | 대장(大腸) | H meridian: large intestine | 4.427e-05 | 0 | 0.0002213 |
| 13 | meridian | 폐(肺) | H meridian: lung | 3.586e-05 | 0 | 0.0001793 |
| 14 | H coverage | coverage: H1 | H coverage: H1 | 0 | 0 | 0 |
| 15 | H coverage | coverage: H2 | H coverage: H2 | 0 | 0 | 0 |

Top 30 columns (`columns_top30.tsv`; the fingerprint bits are not listed one by one, the block C fingerprint is in the groups table above):

| rank | group | block | name | label | mean_abs | min | max | folds_split_on |
|---|---|---|---|---|---|---|---|---|
| 1 | B1 | frequency | candidate frequency (log share) | Candidate frequency | 1.253 | 1.236 | 1.273 | 5 |
| 2 | B1 | identity | Candidate identity | Candidate identity | 0.2783 | 0.2642 | 0.2878 | 5 |
| 3 | R | usage | log_share | R usage: log_share | 0.2715 | 0.2544 | 0.2954 | 5 |
| 4 | R | R matching | matching: R | R matching: R | 0.2311 | 0.2182 | 0.2469 | 5 |
| 5 | H | H matching | matching: H2 | H matching: H2 | 0.1653 | 0.1557 | 0.1816 | 5 |
| 6 | H | H matching | matching: H1 | H matching: H1 | 0.1112 | 0.08881 | 0.1249 | 5 |
| 7 | H | H matching | matching: H3 | H matching: H3 | 0.05028 | 0.03834 | 0.06541 | 5 |
| 8 | H | H matching | matching: H4 | H matching: H4 | 0.03545 | 0.02242 | 0.04774 | 5 |
| 9 | Listed | listed | listed-indication share | Listed-indication share | 0.02502 | 0.02387 | 0.02567 | 5 |
| 10 | C | C matching | matching: C1 | C matching: C1 | 0.01794 | 0.01446 | 0.02366 | 5 |
| 11 | C | C matching | matching: C2 | C matching: C2 | 0.01416 | 0.006409 | 0.02423 | 5 |
| 12 | K | composition | 상한(傷寒) | K: sanghan | 0.007513 | 0.004517 | 0.009649 | 5 |
| 13 | K | composition | 자한(自汗) | K: jahan | 0.007501 | 0.003437 | 0.01256 | 5 |
| 14 | K | composition | 설사(泄瀉) | K: seolsa | 0.007471 | 0.001426 | 0.01353 | 5 |
| 15 | K | composition | 두통(頭痛) | K: dutong | 0.007348 | 0.002623 | 0.01065 | 5 |
| 16 | R | co-occurrence | 감초(甘草)A | R co-occurrence: gamchoA | 0.006303 | 0.003905 | 0.009328 | 5 |
| 17 | K | composition | 구토(嘔吐) | K: guto | 0.00425 | 0.0003563 | 0.008908 | 5 |
| 18 | K | composition | 파상풍(破傷風) | K: pasangpung | 0.00356 | 0.002925 | 0.004963 | 5 |
| 19 | K | composition | 복통(腹痛) | K: boktong | 0.003206 | 0.0002645 | 0.005909 | 5 |
| 20 | R | co-occurrence | 백출(白朮)A | R co-occurrence: baekchulA | 0.002678 | 0 | 0.004015 | 4 |
| 21 | R | co-occurrence | 인삼(人蔘)A | R co-occurrence: insamA | 0.002557 | 0.0005278 | 0.007174 | 5 |
| 22 | K | composition | 옹저(癰疽) | K: ongjeo | 0.002457 | 0.0008788 | 0.005351 | 5 |
| 23 | R | co-occurrence | 곽향엽(藿香葉) | R co-occurrence: gwakhyangyeop | 0.002425 | 0.0001181 | 0.005716 | 5 |
| 24 | K | composition | 하리(下痢) | K: hari | 0.002403 | 0.001488 | 0.003364 | 5 |
| 25 | K | composition | 해수(咳嗽) | K: haesu | 0.002225 | 0.0007572 | 0.004933 | 5 |
| 26 | R | co-occurrence | 작약(芍藥)A | R co-occurrence: jakyakA | 0.002143 | 0.0004298 | 0.005532 | 5 |
| 27 | R | co-occurrence | 길경(桔梗) | R co-occurrence: gilgyeong | 0.00203 | 0.0002155 | 0.006292 | 5 |
| 28 | K | composition | 구금(口噤) | K: gugeum | 0.001987 | 0 | 0.00336 | 4 |
| 29 | K | composition | 발열(發熱) | K: balyeol | 0.001967 | 0 | 0.005025 | 4 |
| 30 | R | co-occurrence | 지실(枳實)A | R co-occurrence: jisilA | 0.001948 | 0.0002016 | 0.003286 | 5 |

## Top-10 diversity (DESIGN 11 point 6; `diversity.tsv`)

Per model, CV seed 0, the folds of the run pooled: distinct candidates in any top 10, share of top-10 places held by the 10 most frequent candidates, mean Jaccard of the top-10 sets of random formula pairs, mean overlap with B1's top 10.

| model | formulas | distinct | top10_share | mean_jaccard | shared_with_base | task |
|---|---|---|---|---|---|---|
| B1 | 8777 | 13 | 0.9 | 0.7857 | 10 | 1 |
| B2 | 8777 | 328 | 0.6176 | 0.3213 | 6.386 | 1 |
| B3 | 8777 | 578 | 0.5197 | 0.2174 | 5.296 | 1 |
| B3+H | 8777 | 724 | 0.4279 | 0.1457 | 4.31 | 1 |
| B3+R | 8777 | 713 | 0.4134 | 0.1363 | 4.138 | 1 |
| B3+C | 8777 | 721 | 0.5017 | 0.1985 | 5.077 | 1 |
| B3+H+R | 8777 | 820 | 0.371 | 0.1118 | 3.708 | 1 |
| B3+H+C | 8777 | 718 | 0.4284 | 0.1442 | 4.283 | 1 |
| B3+R+C | 8777 | 755 | 0.4168 | 0.1387 | 4.203 | 1 |
| B3+H+R+C | 8777 | 830 | 0.358 | 0.1066 | 3.583 | 1 |
| B2+H | 8777 | 712 | 0.4558 | 0.1641 | 4.589 | 1 |
| B2+R | 8777 | 491 | 0.4855 | 0.1918 | 4.909 | 1 |
| B2+C | 8777 | 427 | 0.5634 | 0.2567 | 5.662 | 1 |
| B2+H+R | 8777 | 671 | 0.4115 | 0.1375 | 4.126 | 1 |
| B2+H+C | 8777 | 721 | 0.4393 | 0.1523 | 4.449 | 1 |
| B2+R+C | 8777 | 467 | 0.4315 | 0.1511 | 4.337 | 1 |
| B2+H+R+C | 8777 | 689 | 0.4126 | 0.1349 | 4.145 | 1 |
| B1+K | 8777 | 636 | 0.6273 | 0.3149 | 6.38 | 1 |
| B1+H | 8777 | 508 | 0.6111 | 0.3004 | 6.182 | 1 |
| B1+R | 8777 | 221 | 0.7128 | 0.4372 | 7.315 | 1 |
| B1+C | 8777 | 238 | 0.7871 | 0.5442 | 8.149 | 1 |
| B1+K+H | 8777 | 733 | 0.4898 | 0.1878 | 4.948 | 1 |
| B1+K+R | 8777 | 662 | 0.4647 | 0.1703 | 4.695 | 1 |
| B1+K+C | 8777 | 614 | 0.5579 | 0.2381 | 5.557 | 1 |
| B1+H+R | 8777 | 642 | 0.5111 | 0.209 | 5.113 | 1 |
| B1+H+C | 8777 | 616 | 0.584 | 0.2746 | 5.884 | 1 |
| B1+R+C | 8777 | 463 | 0.6128 | 0.3081 | 6.261 | 1 |
| B1+K+H+R | 8777 | 750 | 0.4266 | 0.1452 | 4.236 | 1 |
| B1+K+H+C | 8777 | 763 | 0.4804 | 0.1785 | 4.844 | 1 |
| B1+K+R+C | 8777 | 685 | 0.4403 | 0.1507 | 4.449 | 1 |
| B1+H+R+C | 8777 | 647 | 0.499 | 0.1944 | 4.96 | 1 |
| B1+K+H+R+C | 8777 | 735 | 0.4389 | 0.1492 | 4.383 | 1 |
| B2-equal | 8777 | 304 | 0.6094 | 0.318 | 6.29 | 1 |
| B3-raw | 8777 | 683 | 0.3557 | 0.1024 | 3.526 | 1 |
| B3+H+R+C-raw | 8777 | 817 | 0.3352 | 0.09356 | 3.343 | 1 |
| B1 | 14801 | 12 | 0.9311 | 0.8509 | 10 | 2 |
| B2 | 14801 | 105 | 0.8831 | 0.7492 | 9.355 | 2 |
| B3 | 14801 | 335 | 0.8129 | 0.5848 | 8.247 | 2 |
| B3+H | 14801 | 204 | 0.6962 | 0.4168 | 6.956 | 2 |
| B3+R | 14801 | 204 | 0.7389 | 0.4785 | 7.429 | 2 |
| B3+C | 14801 | 147 | 0.7689 | 0.5197 | 7.768 | 2 |
| B3+H+R | 14801 | 212 | 0.6804 | 0.3954 | 6.895 | 2 |
| B3+H+C | 14801 | 186 | 0.6923 | 0.4133 | 6.988 | 2 |
| B3+R+C | 14801 | 182 | 0.6963 | 0.4327 | 6.789 | 2 |
| B3+H+R+C | 14801 | 216 | 0.6744 | 0.3923 | 6.794 | 2 |

## Files

- `groups.tsv` (mean and fold range; rows_set sample / top10 / positive), `groups_folds.tsv`, `columns_top30.tsv`, `withinH_top15.tsv`, `examples.tsv`, `diversity.tsv`, `checks.tsv`; figures `blocks_t<T>.png`, `slide_left_top10*.png`, `slide_right_withinH*.png`; `_work/` per split.
- Names: nature, taste and meridian as in the KTKP fields; labels English for nature, taste, meridian, compound class and the family's Latin name; otherwise Hangul romanised syllable by syllable (감초 -> gamcho).
