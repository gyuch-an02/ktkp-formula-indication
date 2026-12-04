# Auto-generated tables (analysis.py)

Analysis set: 18126 formulas, 7146 families (train 14790, test 3336).

## Coverage of the data
```
{
 "formulas_listed": 20120,
 "formulas_with_detail": 19488,
 "detail_empty_responses": 285,
 "detail_with_indication": 18288,
 "detail_without_indication": 1200,
 "formulas_ind_known(analysis universe)": 20120,
 "formulas_ind_partial_only_from_dis": 547,
 "diseases_listed": 12500,
 "diseases_fetched": 12500,
 "disease_fetch_complete": true,
 "herbs_fetched": 5492,
 "herbs_with_monograph_ind": 4925,
 "formulas_with_herbs": 19163,
 "formulas_without_herbs": 957,
 "formulas_no_herb_in_mat": 970,
 "formula_herb_pairs": 140196,
 "pairs_in_inverted_medPreInfos": 140056,
 "pairs_added_by_preMedCd_only": 140,
 "pairs_added_by_name_only": 0,
 "formulas_inv_vs_preMedCd_differ": 140,
 "list_pre_herb_names_unmapped_to_mat": 839,
 "ambiguous_herb_names(skipped in name map)": 3,
 "formulas_fully_dosed": 10868,
 "formulas_detail_with_preMed": 18539,
 "detail_preDis_vs_inverted_disPreCd_inconsistent": 0,
 "families_total": 10663,
 "families_test": 2138,
 "bad_xml_files": {},
 "detail_code_range": [
  "P0000001",
  "P0020462"
 ],
 "lineages": {
  "thr": 0.8,
  "rule": "Jaccard >= 0.8, all pairs",
  "n_lineages": 7944,
  "largest": 663,
  "n_singletons": 5043,
  "test_lineages": 1588,
  "test_formulas": 3696
 },
 "lineages09": {
  "thr": 0.9,
  "rule": "Jaccard >= 0.9, all pairs (sensitivity)",
  "n_lineages": 8491,
  "largest": 318,
  "n_singletons": 5401,
  "test_lineages": 1699,
  "test_formulas": 3786
 },
 "lineages_size3rule": {
  "thr": 0.8,
  "rule": "Jaccard >= 0.8, pairs of formulas with >= 3 herbs only (sensitivity)",
  "n_lineages": 8804,
  "largest": 312,
  "n_singletons": 5709,
  "test_lineages": 1744,
  "test_formulas": 3898
 },
 "analysis_formulas": 18126,
 "analysis_families": 7146,
 "analysis_train": 14790,
 "analysis_test": 3336,
 "analysis_fully_dosed": 10388,
 "analysis_excluded_ind_known_but_no_ind_or_no_herb": 1994
}
```

## Step 1 summary (mean over formulas; diff = real - null; CI = family bootstrap)
| group | n_formulas | n_families | usize_mean | usize_median | cov_L1 | null_L1 | diff_L1 | diff_L1_lo | diff_L1_hi | cov_L2 | null_L2 | diff_L2 | diff_L2_lo | diff_L2_hi | cov_L3 | null_L3 | diff_L3 | diff_L3_lo | diff_L3_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 18126 | 7146 | 58.7878 | 54.0000 | 0.0864 | 0.0250 | 0.0614 | 0.0576 | 0.0653 | 0.2067 | 0.0806 | 0.1261 | 0.1207 | 0.1314 | 0.2422 | 0.0956 | 0.1466 | 0.1410 | 0.1523 |
| train | 14790 | 5718 | 58.7147 | 54.0000 | 0.0854 | 0.0245 | 0.0608 | 0.0564 | 0.0657 | 0.2049 | 0.0795 | 0.1255 | 0.1195 | 0.1319 | 0.2405 | 0.0946 | 0.1459 | 0.1398 | 0.1527 |
| test | 3336 | 1428 | 59.1121 | 53.0000 | 0.0910 | 0.0273 | 0.0637 | 0.0549 | 0.0728 | 0.2144 | 0.0857 | 0.1287 | 0.1171 | 0.1414 | 0.2498 | 0.1004 | 0.1494 | 0.1364 | 0.1624 |
| all (|U|>0 only) | 18076 | 7130 | 58.9504 | 54.0000 | 0.0866 | 0.0251 | 0.0615 | 0.0574 | 0.0658 | 0.2073 | 0.0808 | 0.1264 | 0.1209 | 0.1320 | 0.2429 | 0.0959 | 0.1470 | 0.1411 | 0.1529 |

## Step 1 precision (share of U(F) that is a formula indication)
| group | prec_L1 | nullprec_L1 | prec_L2 | nullprec_L2 | prec_L3 | nullprec_L3 | micro_cov_L1 | micro_cov_L2 | micro_cov_L3 |
|---|---|---|---|---|---|---|---|---|---|
| all | 0.0045 | 0.0013 | 0.0135 | 0.0049 | 0.0161 | 0.0058 | 0.0805 | 0.2027 | 0.2327 |
| train | 0.0044 | 0.0013 | 0.0134 | 0.0049 | 0.0159 | 0.0058 | 0.0788 | 0.2002 | 0.2297 |
| test | 0.0047 | 0.0013 | 0.0142 | 0.0051 | 0.0169 | 0.0060 | 0.0879 | 0.2139 | 0.2458 |
| all (|U|>0 only) | 0.0045 | 0.0013 | 0.0135 | 0.0050 | 0.0161 | 0.0058 | 0.0806 | 0.2031 | 0.2330 |

## Step 1 strata
| group | n_formulas | usize_mean | cov_L1 | null_L1 | diff_L1 | cov_L2 | null_L2 | diff_L2 | cov_L3 | null_L3 | diff_L3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n_herbs_bin=1 | 1195 | 7.3866 | 0.0362 | 0.0049 | 0.0314 | 0.0681 | 0.0128 | 0.0553 | 0.0907 | 0.0161 | 0.0746 |
| n_herbs_bin=2 | 1682 | 15.9156 | 0.0519 | 0.0087 | 0.0432 | 0.1088 | 0.0262 | 0.0826 | 0.1371 | 0.0322 | 0.1049 |
| n_herbs_bin=3 | 1615 | 25.1827 | 0.0748 | 0.0115 | 0.0632 | 0.1680 | 0.0403 | 0.1277 | 0.1982 | 0.0479 | 0.1504 |
| n_herbs_bin=4-5 | 3254 | 38.6435 | 0.0749 | 0.0158 | 0.0590 | 0.1802 | 0.0540 | 0.1261 | 0.2123 | 0.0643 | 0.1480 |
| n_herbs_bin=6-8 | 4089 | 59.1790 | 0.0854 | 0.0254 | 0.0600 | 0.2189 | 0.0831 | 0.1358 | 0.2558 | 0.0980 | 0.1578 |
| n_herbs_bin=9-12 | 3949 | 83.0904 | 0.1134 | 0.0368 | 0.0767 | 0.2684 | 0.1171 | 0.1513 | 0.3125 | 0.1402 | 0.1723 |
| n_herbs_bin=13+ | 2342 | 125.3066 | 0.1169 | 0.0487 | 0.0681 | 0.2856 | 0.1531 | 0.1325 | 0.3247 | 0.1790 | 0.1457 |
| era=1400-1599 | 3067 | 54.2012 | 0.0781 | 0.0223 | 0.0558 | 0.1954 | 0.0735 | 0.1220 | 0.2275 | 0.0875 | 0.1400 |
| era=1600-1799 | 8943 | 57.2664 | 0.0921 | 0.0242 | 0.0679 | 0.2183 | 0.0785 | 0.1398 | 0.2566 | 0.0942 | 0.1624 |
| era=1800-1899 | 823 | 69.9259 | 0.1086 | 0.0329 | 0.0758 | 0.2672 | 0.1030 | 0.1642 | 0.3091 | 0.1238 | 0.1853 |
| era=<1400 | 3895 | 53.3828 | 0.0572 | 0.0183 | 0.0389 | 0.1501 | 0.0656 | 0.0845 | 0.1795 | 0.0765 | 0.1030 |
| era=>=1900 | 1298 | 89.3105 | 0.1335 | 0.0519 | 0.0816 | 0.2759 | 0.1417 | 0.1342 | 0.3161 | 0.1631 | 0.1529 |
| era=unknown | 100 | 58.2000 | 0.1690 | 0.0311 | 0.1379 | 0.3189 | 0.0994 | 0.2195 | 0.3442 | 0.1118 | 0.2325 |
| book_class=Chinese | 12271 | 55.7834 | 0.0759 | 0.0221 | 0.0538 | 0.1868 | 0.0731 | 0.1137 | 0.2197 | 0.0863 | 0.1334 |
| book_class=Korean | 5855 | 65.0845 | 0.1083 | 0.0312 | 0.0771 | 0.2483 | 0.0964 | 0.1519 | 0.2894 | 0.1151 | 0.1742 |
| primary_book=경악전서 | 1481 | 51.5658 | 0.0977 | 0.0239 | 0.0738 | 0.2322 | 0.0784 | 0.1538 | 0.2651 | 0.0919 | 0.1732 |
| primary_book=동의방제와 처방해설 | 186 | 74.9570 | 0.0817 | 0.0332 | 0.0484 | 0.2548 | 0.1118 | 0.1430 | 0.2870 | 0.1272 | 0.1598 |
| primary_book=동의보감 | 3929 | 56.4673 | 0.1007 | 0.0238 | 0.0768 | 0.2366 | 0.0799 | 0.1567 | 0.2778 | 0.0974 | 0.1804 |
| primary_book=동의사상신편 | 250 | 52.9280 | 0.0674 | 0.0363 | 0.0310 | 0.1818 | 0.1011 | 0.0807 | 0.2105 | 0.1163 | 0.0942 |
| primary_book=방약합편 | 637 | 68.9608 | 0.1042 | 0.0341 | 0.0700 | 0.2633 | 0.1061 | 0.1573 | 0.3055 | 0.1266 | 0.1789 |
| primary_book=방제학 | 89 | 58.5730 | 0.1594 | 0.0309 | 0.1284 | 0.3235 | 0.1058 | 0.2177 | 0.3520 | 0.1205 | 0.2315 |
| primary_book=세의득효방 | 3164 | 50.1027 | 0.0573 | 0.0181 | 0.0392 | 0.1459 | 0.0632 | 0.0827 | 0.1795 | 0.0748 | 0.1047 |
| primary_book=수세보원 | 1152 | 70.4844 | 0.0819 | 0.0305 | 0.0514 | 0.2061 | 0.0933 | 0.1127 | 0.2371 | 0.1094 | 0.1277 |
| primary_book=신간의림상원수세보원 | 23 | 80.0435 | 0.0801 | 0.0116 | 0.0685 | 0.2416 | 0.0642 | 0.1775 | 0.2696 | 0.0784 | 0.1911 |
| primary_book=우수경험방집 | 693 | 105.3059 | 0.1618 | 0.0614 | 0.1004 | 0.2961 | 0.1571 | 0.1390 | 0.3442 | 0.1839 | 0.1603 |
| primary_book=의방집해 | 640 | 54.7906 | 0.0882 | 0.0200 | 0.0682 | 0.1992 | 0.0760 | 0.1232 | 0.2400 | 0.0877 | 0.1524 |
| primary_book=의종금감 | 1513 | 55.4640 | 0.0841 | 0.0237 | 0.0604 | 0.1855 | 0.0667 | 0.1188 | 0.2253 | 0.0821 | 0.1431 |
| primary_book=의학입문 | 2508 | 54.0873 | 0.0747 | 0.0223 | 0.0524 | 0.1966 | 0.0747 | 0.1219 | 0.2243 | 0.0865 | 0.1378 |
| primary_book=의학정전 | 852 | 57.9812 | 0.0810 | 0.0223 | 0.0587 | 0.1935 | 0.0713 | 0.1223 | 0.2413 | 0.0929 | 0.1484 |
| primary_book=청강의감 | 158 | 95.2658 | 0.1773 | 0.0587 | 0.1186 | 0.3671 | 0.1759 | 0.1912 | 0.3997 | 0.1913 | 0.2084 |
| primary_book=태평혜민화제국방 | 811 | 67.9297 | 0.0593 | 0.0199 | 0.0393 | 0.1692 | 0.0773 | 0.0919 | 0.1850 | 0.0855 | 0.0995 |
| [train] n_herbs_bin=1 | 1027 | 7.5005 | 0.0340 | 0.0048 | 0.0292 | 0.0671 | 0.0129 | 0.0542 | 0.0904 | 0.0162 | 0.0742 |
| [train] n_herbs_bin=2 | 1390 | 16.0669 | 0.0526 | 0.0085 | 0.0441 | 0.1081 | 0.0259 | 0.0822 | 0.1375 | 0.0315 | 0.1060 |
| [train] n_herbs_bin=3 | 1337 | 25.0269 | 0.0812 | 0.0116 | 0.0697 | 0.1689 | 0.0396 | 0.1292 | 0.1952 | 0.0469 | 0.1483 |
| [train] n_herbs_bin=4-5 | 2667 | 39.0240 | 0.0739 | 0.0158 | 0.0580 | 0.1805 | 0.0530 | 0.1275 | 0.2111 | 0.0633 | 0.1478 |
| [train] n_herbs_bin=6-8 | 3290 | 59.5760 | 0.0837 | 0.0253 | 0.0584 | 0.2206 | 0.0834 | 0.1372 | 0.2587 | 0.0989 | 0.1598 |
| [train] n_herbs_bin=9-12 | 3143 | 83.2456 | 0.1127 | 0.0362 | 0.0764 | 0.2672 | 0.1169 | 0.1503 | 0.3122 | 0.1403 | 0.1719 |
| [train] n_herbs_bin=13+ | 1936 | 125.6043 | 0.1133 | 0.0472 | 0.0661 | 0.2784 | 0.1498 | 0.1286 | 0.3185 | 0.1758 | 0.1428 |
| [train] book_class=Chinese | 9979 | 55.6809 | 0.0758 | 0.0216 | 0.0542 | 0.1858 | 0.0721 | 0.1137 | 0.2180 | 0.0852 | 0.1328 |
| [train] book_class=Korean | 4811 | 65.0073 | 0.1052 | 0.0305 | 0.0747 | 0.2446 | 0.0947 | 0.1499 | 0.2872 | 0.1139 | 0.1732 |
| [test] n_herbs_bin=1 | 168 | 6.6905 | 0.0501 | 0.0054 | 0.0447 | 0.0741 | 0.0122 | 0.0618 | 0.0923 | 0.0159 | 0.0764 |
| [test] n_herbs_bin=2 | 292 | 15.1952 | 0.0485 | 0.0095 | 0.0390 | 0.1119 | 0.0276 | 0.0843 | 0.1353 | 0.0355 | 0.0998 |
| [test] n_herbs_bin=3 | 278 | 25.9317 | 0.0438 | 0.0115 | 0.0323 | 0.1641 | 0.0436 | 0.1206 | 0.2131 | 0.0528 | 0.1603 |
| [test] n_herbs_bin=4-5 | 587 | 36.9148 | 0.0794 | 0.0159 | 0.0635 | 0.1784 | 0.0587 | 0.1198 | 0.2176 | 0.0687 | 0.1490 |
| [test] n_herbs_bin=6-8 | 799 | 57.5444 | 0.0925 | 0.0259 | 0.0666 | 0.2123 | 0.0821 | 0.1302 | 0.2437 | 0.0942 | 0.1495 |
| [test] n_herbs_bin=9-12 | 806 | 82.4851 | 0.1163 | 0.0388 | 0.0775 | 0.2733 | 0.1179 | 0.1554 | 0.3141 | 0.1400 | 0.1740 |
| [test] n_herbs_bin=13+ | 406 | 123.8867 | 0.1340 | 0.0562 | 0.0779 | 0.3202 | 0.1691 | 0.1511 | 0.3538 | 0.1942 | 0.1596 |
| [test] book_class=Chinese | 2292 | 56.2295 | 0.0765 | 0.0241 | 0.0524 | 0.1912 | 0.0772 | 0.1140 | 0.2272 | 0.0912 | 0.1360 |
| [test] book_class=Korean | 1044 | 65.4406 | 0.1227 | 0.0343 | 0.0884 | 0.2655 | 0.1043 | 0.1611 | 0.2995 | 0.1207 | 0.1789 |

## Step 1 herb subsets by monograph-source relation
| group | n_formulas | herbs | mean_k | usize_mean | cov_L1 | cov_L2 | cov_L3 | null_L1 | null_L2 | null_L3 | diff_L1 | diff_L2 | diff_L3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| monograph_earlier_or_same_year | 4496 | 37232 | 8.2811 | 67.0449 | 0.0991 | 0.2234 | 0.2631 | 0.0324 | 0.0946 | 0.1111 | 0.0667 | 0.1289 | 0.1520 |
| monograph_later | 10646 | 66052 | 6.2044 | 50.7537 | 0.0681 | 0.1711 | 0.2009 | 0.0200 | 0.0672 | 0.0790 | 0.0481 | 0.1038 | 0.1218 |
| no_monograph_source | 1049 | 1087 | 1.0362 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0039 | 0.0121 | 0.0152 | -0.0039 | -0.0121 | -0.0152 |
| same_book | 3914 | 27246 | 6.9612 | 56.0636 | 0.0997 | 0.2361 | 0.2773 | 0.0235 | 0.0776 | 0.0948 | 0.0762 | 0.1585 | 0.1825 |
| unknown_year | 100 | 802 | 8.0200 | 58.2000 | 0.1690 | 0.3189 | 0.3442 | 0.0287 | 0.0983 | 0.1144 | 0.1403 | 0.2206 | 0.2299 |

## Step 1 emergent (top 30 names)
| name | n_formula_pairs | n_uncovered_L3 | uncovered_rate |
|---|---|---|---|
| 상한(傷寒) | 209 | 195 | 0.933 |
| 발열(發熱) | 244 | 128 | 0.525 |
| 번갈(煩渴) | 158 | 105 | 0.665 |
| 오심(惡心) | 91 | 86 | 0.945 |
| 복통(腹痛) | 257 | 84 | 0.327 |
| 비위허약(脾胃虛弱) | 111 | 82 | 0.739 |
| 오한(惡寒) | 96 | 82 | 0.854 |
| 신열(身熱) | 79 | 79 | 1.000 |
| 번조(煩躁) | 82 | 78 | 0.951 |
| 구토(嘔吐) | 223 | 75 | 0.336 |
| 불사음식(不思飮食) | 145 | 75 | 0.517 |
| 구건(口乾) | 82 | 74 | 0.902 |
| 무한(無汗) | 76 | 74 | 0.974 |
| 비위불화(脾胃不和) | 73 | 73 | 1.000 |
| 구금(口噤) | 75 | 72 | 0.960 |
| 조열(潮熱) | 99 | 71 | 0.717 |
| 자한(自汗) | 213 | 71 | 0.333 |
| 한출(汗出) | 69 | 69 | 1.000 |
| 기허(氣虛) | 86 | 69 | 0.802 |
| 수족궐랭(手足厥冷) | 69 | 69 | 1.000 |
| 두목혼현(頭目昏眩) | 68 | 68 | 1.000 |
| 복만(腹滿) | 71 | 68 | 0.958 |
| 신중(身重) | 68 | 68 | 1.000 |
| 번조(煩燥) | 77 | 67 | 0.870 |
| 제허(諸虛) | 63 | 63 | 1.000 |
| 중풍(中風) | 175 | 62 | 0.354 |
| 면색위황(面色萎黃) | 62 | 62 | 1.000 |
| 담연(痰涎) | 61 | 61 | 1.000 |
| 담성(痰盛) | 62 | 61 | 0.984 |
| 건구(乾嘔) | 62 | 61 | 0.984 |

```
{
 "emergent": {
  "pairs": 45815,
  "uncovered_pairs_L3": 35155,
  "share_micro": 0.767325111862927,
  "mean_per_formula": 0.7577933728308281,
  "share_formulas_with_any_emergent": 0.8699106256206555,
  "share_formulas_fully_emergent": 0.5802162639302659
 },
 "sensitivity_minlen": {
  "minlen_2": [
   0.126058143986891,
   0.14657269152015928
  ],
  "minlen_1": [
   0.12964993260507093,
   0.1482332415417288
  ],
  "cov_minlen_1": [
   0.22083804328999396,
   0.2635606329579286
  ],
  "nullcov_minlen_1": [
   0.09118811068492302,
   0.11532739141619987
  ]
 },
 "step2": {
  "vocab": 2257,
  "carry_over_positive_share": 0.2650522657693687,
  "pos_rate_a": 0.0008862542520380279,
  "pos_rate_b": 0.0031312641574846663,
  "pairs_a": 40910382,
  "pairs_b": 3069048
 }
}
```

## Step 2 metrics (95% family-bootstrap CI)
| setting | targets | cand | score | n_formulas | n_pairs | pos_rate | pooled_roc | pooled_roc_lo | pooled_roc_hi | pooled_pr | pooled_pr_lo | pooled_pr_hi | mean_formula_auc | mean_formula_auc_lo | mean_formula_auc_hi | n_valid_formulas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | all_targets | a | i_freq | 18126 | 40910382 | 0.0009 | 0.6910 | 0.6855 | 0.6961 | 0.0036 | 0.0034 | 0.0038 | 0.6753 | 0.6691 | 0.6810 | 15691 |
| all | all_targets | a | ii_union | 18126 | 40910382 | 0.0009 | 0.5972 | 0.5936 | 0.6011 | 0.0021 | 0.0020 | 0.0023 | 0.6085 | 0.6041 | 0.6130 | 15691 |
| all | all_targets | a | iv_context | 18126 | 40910382 | 0.0009 | 0.6124 | 0.6083 | 0.6164 | 0.0070 | 0.0064 | 0.0076 | 0.6329 | 0.6285 | 0.6373 | 15691 |
| all | all_targets | a | v1_union_then_freq | 18126 | 40910382 | 0.0009 | 0.7041 | 0.6991 | 0.7087 | 0.0038 | 0.0036 | 0.0040 | 0.6997 | 0.6936 | 0.7052 | 15691 |
| all | all_targets | a | v2_context_plus_union | 18126 | 40910382 | 0.0009 | 0.6517 | 0.6461 | 0.6572 | 0.0073 | 0.0069 | 0.0078 | 0.6910 | 0.6859 | 0.6959 | 15691 |
| all | fully_dosed_targets | a | i_freq | 10388 | 23445716 | 0.0009 | 0.6928 | 0.6863 | 0.6992 | 0.0037 | 0.0035 | 0.0040 | 0.6769 | 0.6696 | 0.6842 | 9073 |
| all | fully_dosed_targets | a | ii_union | 10388 | 23445716 | 0.0009 | 0.5984 | 0.5940 | 0.6025 | 0.0022 | 0.0020 | 0.0023 | 0.6081 | 0.6028 | 0.6135 | 9073 |
| all | fully_dosed_targets | a | iii_dose | 10388 | 23445716 | 0.0009 | 0.5990 | 0.5947 | 0.6032 | 0.0023 | 0.0022 | 0.0025 | 0.6085 | 0.6032 | 0.6139 | 9073 |
| all | fully_dosed_targets | a | iv_context | 10388 | 23445716 | 0.0009 | 0.6144 | 0.6099 | 0.6191 | 0.0072 | 0.0066 | 0.0080 | 0.6347 | 0.6289 | 0.6401 | 9073 |
| all | fully_dosed_targets | a | v1_union_then_freq | 10388 | 23445716 | 0.0009 | 0.7040 | 0.6979 | 0.7098 | 0.0038 | 0.0036 | 0.0041 | 0.6996 | 0.6923 | 0.7069 | 9073 |
| all | fully_dosed_targets | a | v2_context_plus_union | 10388 | 23445716 | 0.0009 | 0.6548 | 0.6479 | 0.6618 | 0.0074 | 0.0069 | 0.0080 | 0.6919 | 0.6860 | 0.6977 | 9073 |
| all | all_targets | b | i_freq | 18126 | 3069048 | 0.0031 | 0.7365 | 0.7291 | 0.7437 | 0.0103 | 0.0097 | 0.0110 | 0.7215 | 0.7131 | 0.7298 | 6990 |
| all | all_targets | b | ii_union | 18126 | 3069048 | 0.0031 | 0.6081 | 0.6008 | 0.6150 | 0.0055 | 0.0051 | 0.0060 | 0.6116 | 0.6045 | 0.6187 | 6990 |
| all | all_targets | b | iv_context | 18126 | 3069048 | 0.0031 | 0.6661 | 0.6592 | 0.6729 | 0.0222 | 0.0199 | 0.0249 | 0.6716 | 0.6641 | 0.6789 | 6990 |
| all | all_targets | b | v1_union_then_freq | 18126 | 3069048 | 0.0031 | 0.7163 | 0.7095 | 0.7228 | 0.0086 | 0.0080 | 0.0094 | 0.7214 | 0.7137 | 0.7290 | 6990 |
| all | all_targets | b | v2_context_plus_union | 18126 | 3069048 | 0.0031 | 0.7224 | 0.7140 | 0.7302 | 0.0203 | 0.0184 | 0.0224 | 0.7144 | 0.7063 | 0.7218 | 6990 |
| all | fully_dosed_targets | b | i_freq | 10388 | 1889504 | 0.0031 | 0.7394 | 0.7297 | 0.7484 | 0.0104 | 0.0097 | 0.0111 | 0.7246 | 0.7139 | 0.7347 | 4297 |
| all | fully_dosed_targets | b | ii_union | 10388 | 1889504 | 0.0031 | 0.6099 | 0.6015 | 0.6189 | 0.0054 | 0.0050 | 0.0060 | 0.6145 | 0.6054 | 0.6239 | 4297 |
| all | fully_dosed_targets | b | iii_dose | 10388 | 1889504 | 0.0031 | 0.6392 | 0.6291 | 0.6497 | 0.0061 | 0.0057 | 0.0065 | 0.6309 | 0.6202 | 0.6412 | 4297 |
| all | fully_dosed_targets | b | iv_context | 10388 | 1889504 | 0.0031 | 0.6637 | 0.6555 | 0.6722 | 0.0207 | 0.0183 | 0.0239 | 0.6711 | 0.6622 | 0.6796 | 4297 |
| all | fully_dosed_targets | b | v1_union_then_freq | 10388 | 1889504 | 0.0031 | 0.7185 | 0.7099 | 0.7271 | 0.0085 | 0.0079 | 0.0095 | 0.7242 | 0.7142 | 0.7336 | 4297 |
| all | fully_dosed_targets | b | v2_context_plus_union | 10388 | 1889504 | 0.0031 | 0.7226 | 0.7132 | 0.7328 | 0.0197 | 0.0176 | 0.0223 | 0.7179 | 0.7080 | 0.7276 | 4297 |
| train | all_targets | a | i_freq | 14790 | 33381030 | 0.0009 | 0.6921 | 0.6861 | 0.6981 | 0.0035 | 0.0032 | 0.0038 | 0.6762 | 0.6695 | 0.6829 | 12756 |
| train | all_targets | a | ii_union | 14790 | 33381030 | 0.0009 | 0.5954 | 0.5915 | 0.5998 | 0.0020 | 0.0019 | 0.0022 | 0.6076 | 0.6028 | 0.6125 | 12756 |
| train | all_targets | a | iv_context | 14790 | 33381030 | 0.0009 | 0.6032 | 0.5996 | 0.6074 | 0.0061 | 0.0056 | 0.0067 | 0.6214 | 0.6167 | 0.6262 | 12756 |
| train | all_targets | a | v1_union_then_freq | 14790 | 33381030 | 0.0009 | 0.7046 | 0.6994 | 0.7100 | 0.0036 | 0.0034 | 0.0038 | 0.7009 | 0.6942 | 0.7073 | 12756 |
| train | all_targets | a | v2_context_plus_union | 14790 | 33381030 | 0.0009 | 0.6437 | 0.6373 | 0.6509 | 0.0066 | 0.0061 | 0.0070 | 0.6826 | 0.6772 | 0.6882 | 12756 |
| train | fully_dosed_targets | a | i_freq | 8480 | 19139360 | 0.0009 | 0.6939 | 0.6869 | 0.7007 | 0.0037 | 0.0034 | 0.0040 | 0.6766 | 0.6680 | 0.6845 | 7385 |
| train | fully_dosed_targets | a | ii_union | 8480 | 19139360 | 0.0009 | 0.5973 | 0.5929 | 0.6022 | 0.0021 | 0.0019 | 0.0023 | 0.6073 | 0.6014 | 0.6133 | 7385 |
| train | fully_dosed_targets | a | iii_dose | 8480 | 19139360 | 0.0009 | 0.5979 | 0.5934 | 0.6029 | 0.0023 | 0.0021 | 0.0024 | 0.6077 | 0.6018 | 0.6137 | 7385 |
| train | fully_dosed_targets | a | iv_context | 8480 | 19139360 | 0.0009 | 0.6050 | 0.6005 | 0.6098 | 0.0063 | 0.0057 | 0.0071 | 0.6231 | 0.6175 | 0.6290 | 7385 |
| train | fully_dosed_targets | a | v1_union_then_freq | 8480 | 19139360 | 0.0009 | 0.7042 | 0.6982 | 0.7103 | 0.0037 | 0.0035 | 0.0040 | 0.6994 | 0.6910 | 0.7072 | 7385 |
| train | fully_dosed_targets | a | v2_context_plus_union | 8480 | 19139360 | 0.0009 | 0.6477 | 0.6401 | 0.6563 | 0.0067 | 0.0062 | 0.0073 | 0.6842 | 0.6773 | 0.6909 | 7385 |
| train | all_targets | b | i_freq | 14790 | 2498323 | 0.0031 | 0.7378 | 0.7292 | 0.7456 | 0.0101 | 0.0094 | 0.0108 | 0.7216 | 0.7124 | 0.7309 | 5627 |
| train | all_targets | b | ii_union | 14790 | 2498323 | 0.0031 | 0.6053 | 0.5980 | 0.6134 | 0.0052 | 0.0048 | 0.0057 | 0.6102 | 0.6021 | 0.6184 | 5627 |
| train | all_targets | b | iv_context | 14790 | 2498323 | 0.0031 | 0.6520 | 0.6451 | 0.6595 | 0.0190 | 0.0170 | 0.0215 | 0.6585 | 0.6506 | 0.6667 | 5627 |
| train | all_targets | b | v1_union_then_freq | 14790 | 2498323 | 0.0031 | 0.7149 | 0.7072 | 0.7223 | 0.0081 | 0.0075 | 0.0090 | 0.7203 | 0.7116 | 0.7290 | 5627 |
| train | all_targets | b | v2_context_plus_union | 14790 | 2498323 | 0.0031 | 0.7123 | 0.7039 | 0.7206 | 0.0179 | 0.0162 | 0.0200 | 0.7048 | 0.6960 | 0.7137 | 5627 |
| train | fully_dosed_targets | b | i_freq | 8480 | 1539220 | 0.0031 | 0.7430 | 0.7325 | 0.7525 | 0.0104 | 0.0095 | 0.0112 | 0.7258 | 0.7147 | 0.7366 | 3474 |
| train | fully_dosed_targets | b | ii_union | 8480 | 1539220 | 0.0031 | 0.6072 | 0.5980 | 0.6174 | 0.0052 | 0.0048 | 0.0058 | 0.6121 | 0.6019 | 0.6224 | 3474 |
| train | fully_dosed_targets | b | iii_dose | 8480 | 1539220 | 0.0031 | 0.6356 | 0.6240 | 0.6468 | 0.0059 | 0.0055 | 0.0064 | 0.6278 | 0.6163 | 0.6398 | 3474 |
| train | fully_dosed_targets | b | iv_context | 8480 | 1539220 | 0.0031 | 0.6499 | 0.6414 | 0.6587 | 0.0181 | 0.0159 | 0.0210 | 0.6566 | 0.6468 | 0.6666 | 3474 |
| train | fully_dosed_targets | b | v1_union_then_freq | 8480 | 1539220 | 0.0031 | 0.7184 | 0.7089 | 0.7274 | 0.0081 | 0.0074 | 0.0091 | 0.7233 | 0.7125 | 0.7341 | 3474 |
| train | fully_dosed_targets | b | v2_context_plus_union | 8480 | 1539220 | 0.0031 | 0.7129 | 0.7024 | 0.7234 | 0.0176 | 0.0155 | 0.0202 | 0.7077 | 0.6968 | 0.7187 | 3474 |
| test | all_targets | a | i_freq | 3336 | 7529352 | 0.0009 | 0.6908 | 0.6798 | 0.7016 | 0.0039 | 0.0034 | 0.0044 | 0.6728 | 0.6596 | 0.6862 | 2935 |
| test | all_targets | a | ii_union | 3336 | 7529352 | 0.0009 | 0.6052 | 0.5966 | 0.6141 | 0.0026 | 0.0023 | 0.0031 | 0.6123 | 0.6023 | 0.6219 | 2935 |
| test | all_targets | a | iv_context | 3336 | 7529352 | 0.0009 | 0.6114 | 0.6030 | 0.6196 | 0.0065 | 0.0055 | 0.0080 | 0.6243 | 0.6149 | 0.6338 | 2935 |
| test | all_targets | a | v1_union_then_freq | 3336 | 7529352 | 0.0009 | 0.7092 | 0.6991 | 0.7190 | 0.0046 | 0.0040 | 0.0053 | 0.6992 | 0.6858 | 0.7125 | 2935 |
| test | all_targets | a | v2_context_plus_union | 3336 | 7529352 | 0.0009 | 0.6565 | 0.6455 | 0.6680 | 0.0082 | 0.0070 | 0.0095 | 0.6856 | 0.6748 | 0.6962 | 2935 |
| test | fully_dosed_targets | a | i_freq | 1908 | 4306356 | 0.0009 | 0.6908 | 0.6762 | 0.7045 | 0.0037 | 0.0032 | 0.0043 | 0.6747 | 0.6577 | 0.6922 | 1688 |
| test | fully_dosed_targets | a | ii_union | 1908 | 4306356 | 0.0009 | 0.6031 | 0.5936 | 0.6137 | 0.0027 | 0.0023 | 0.0034 | 0.6115 | 0.5984 | 0.6241 | 1688 |
| test | fully_dosed_targets | a | iii_dose | 1908 | 4306356 | 0.0009 | 0.6039 | 0.5942 | 0.6144 | 0.0026 | 0.0023 | 0.0030 | 0.6121 | 0.5990 | 0.6247 | 1688 |
| test | fully_dosed_targets | a | iv_context | 1908 | 4306356 | 0.0009 | 0.6119 | 0.6022 | 0.6224 | 0.0063 | 0.0052 | 0.0079 | 0.6282 | 0.6156 | 0.6411 | 1688 |
| test | fully_dosed_targets | a | v1_union_then_freq | 1908 | 4306356 | 0.0009 | 0.7091 | 0.6957 | 0.7217 | 0.0047 | 0.0040 | 0.0058 | 0.7013 | 0.6838 | 0.7176 | 1688 |
| test | fully_dosed_targets | a | v2_context_plus_union | 1908 | 4306356 | 0.0009 | 0.6561 | 0.6412 | 0.6722 | 0.0099 | 0.0079 | 0.0129 | 0.6843 | 0.6699 | 0.6992 | 1688 |
| test | all_targets | b | i_freq | 3336 | 570725 | 0.0033 | 0.7312 | 0.7131 | 0.7486 | 0.0113 | 0.0096 | 0.0133 | 0.7239 | 0.7058 | 0.7418 | 1363 |
| test | all_targets | b | ii_union | 3336 | 570725 | 0.0033 | 0.6193 | 0.6034 | 0.6355 | 0.0070 | 0.0060 | 0.0084 | 0.6169 | 0.6010 | 0.6327 | 1363 |
| test | all_targets | b | iv_context | 3336 | 570725 | 0.0033 | 0.6644 | 0.6487 | 0.6797 | 0.0227 | 0.0180 | 0.0298 | 0.6656 | 0.6507 | 0.6819 | 1363 |
| test | all_targets | b | v1_union_then_freq | 3336 | 570725 | 0.0033 | 0.7211 | 0.7039 | 0.7373 | 0.0110 | 0.0093 | 0.0132 | 0.7283 | 0.7110 | 0.7443 | 1363 |
| test | all_targets | b | v2_context_plus_union | 3336 | 570725 | 0.0033 | 0.7327 | 0.7165 | 0.7486 | 0.0239 | 0.0193 | 0.0298 | 0.7138 | 0.6961 | 0.7307 | 1363 |
| test | fully_dosed_targets | b | i_freq | 1908 | 350284 | 0.0032 | 0.7219 | 0.6983 | 0.7440 | 0.0102 | 0.0087 | 0.0122 | 0.7186 | 0.6936 | 0.7419 | 823 |
| test | fully_dosed_targets | b | ii_union | 1908 | 350284 | 0.0032 | 0.6216 | 0.6004 | 0.6423 | 0.0072 | 0.0059 | 0.0095 | 0.6244 | 0.6038 | 0.6447 | 823 |
| test | fully_dosed_targets | b | iii_dose | 1908 | 350284 | 0.0032 | 0.6556 | 0.6337 | 0.6776 | 0.0070 | 0.0060 | 0.0084 | 0.6435 | 0.6192 | 0.6670 | 823 |
| test | fully_dosed_targets | b | iv_context | 1908 | 350284 | 0.0032 | 0.6612 | 0.6408 | 0.6825 | 0.0202 | 0.0153 | 0.0279 | 0.6742 | 0.6532 | 0.6945 | 823 |
| test | fully_dosed_targets | b | v1_union_then_freq | 1908 | 350284 | 0.0032 | 0.7165 | 0.6937 | 0.7378 | 0.0113 | 0.0092 | 0.0149 | 0.7270 | 0.7041 | 0.7491 | 823 |
| test | fully_dosed_targets | b | v2_context_plus_union | 1908 | 350284 | 0.0032 | 0.7351 | 0.7145 | 0.7545 | 0.0232 | 0.0178 | 0.0306 | 0.7266 | 0.7052 | 0.7476 | 823 |

## Step 2 differences
| setting | targets | cand | comparison | metric | diff | lo | hi | excludes_0 |
|---|---|---|---|---|---|---|---|---|
| all | all_targets | a | ii_union - i_freq | pooled_roc | -0.0938 | -0.0999 | -0.0873 | True |
| all | all_targets | a | ii_union - i_freq | pooled_pr | -0.0015 | -0.0017 | -0.0012 | True |
| all | all_targets | a | ii_union - i_freq | mean_formula_auc | -0.0667 | -0.0735 | -0.0602 | True |
| all | all_targets | a | iv_context - i_freq | pooled_roc | -0.0786 | -0.0853 | -0.0719 | True |
| all | all_targets | a | iv_context - i_freq | pooled_pr | 0.0034 | 0.0028 | 0.0041 | True |
| all | all_targets | a | iv_context - i_freq | mean_formula_auc | -0.0424 | -0.0489 | -0.0353 | True |
| all | all_targets | a | v1_union_then_freq - i_freq | pooled_roc | 0.0131 | 0.0106 | 0.0157 | True |
| all | all_targets | a | v1_union_then_freq - i_freq | pooled_pr | 0.0002 | -0.0001 | 0.0004 | False |
| all | all_targets | a | v1_union_then_freq - i_freq | mean_formula_auc | 0.0244 | 0.0210 | 0.0278 | True |
| all | all_targets | a | v2_context_plus_union - i_freq | pooled_roc | -0.0393 | -0.0472 | -0.0319 | True |
| all | all_targets | a | v2_context_plus_union - i_freq | pooled_pr | 0.0037 | 0.0033 | 0.0042 | True |
| all | all_targets | a | v2_context_plus_union - i_freq | mean_formula_auc | 0.0157 | 0.0089 | 0.0227 | True |
| all | all_targets | a | iv_context - ii_union | pooled_roc | 0.0151 | 0.0106 | 0.0200 | True |
| all | all_targets | a | iv_context - ii_union | pooled_pr | 0.0049 | 0.0044 | 0.0055 | True |
| all | all_targets | a | iv_context - ii_union | mean_formula_auc | 0.0243 | 0.0186 | 0.0300 | True |
| all | fully_dosed_targets | a | ii_union - i_freq | pooled_roc | -0.0944 | -0.1018 | -0.0868 | True |
| all | fully_dosed_targets | a | ii_union - i_freq | pooled_pr | -0.0016 | -0.0018 | -0.0013 | True |
| all | fully_dosed_targets | a | ii_union - i_freq | mean_formula_auc | -0.0688 | -0.0767 | -0.0607 | True |
| all | fully_dosed_targets | a | iii_dose - i_freq | pooled_roc | -0.0938 | -0.1012 | -0.0862 | True |
| all | fully_dosed_targets | a | iii_dose - i_freq | pooled_pr | -0.0014 | -0.0017 | -0.0012 | True |
| all | fully_dosed_targets | a | iii_dose - i_freq | mean_formula_auc | -0.0683 | -0.0762 | -0.0601 | True |
| all | fully_dosed_targets | a | iv_context - i_freq | pooled_roc | -0.0783 | -0.0859 | -0.0708 | True |
| all | fully_dosed_targets | a | iv_context - i_freq | pooled_pr | 0.0035 | 0.0028 | 0.0043 | True |
| all | fully_dosed_targets | a | iv_context - i_freq | mean_formula_auc | -0.0421 | -0.0507 | -0.0339 | True |
| all | fully_dosed_targets | a | v1_union_then_freq - i_freq | pooled_roc | 0.0112 | 0.0082 | 0.0144 | True |
| all | fully_dosed_targets | a | v1_union_then_freq - i_freq | pooled_pr | 0.0001 | -0.0002 | 0.0004 | False |
| all | fully_dosed_targets | a | v1_union_then_freq - i_freq | mean_formula_auc | 0.0227 | 0.0186 | 0.0271 | True |
| all | fully_dosed_targets | a | v2_context_plus_union - i_freq | pooled_roc | -0.0380 | -0.0467 | -0.0294 | True |
| all | fully_dosed_targets | a | v2_context_plus_union - i_freq | pooled_pr | 0.0037 | 0.0031 | 0.0042 | True |
| all | fully_dosed_targets | a | v2_context_plus_union - i_freq | mean_formula_auc | 0.0150 | 0.0065 | 0.0236 | True |
| all | fully_dosed_targets | a | iv_context - ii_union | pooled_roc | 0.0161 | 0.0107 | 0.0214 | True |
| all | fully_dosed_targets | a | iv_context - ii_union | pooled_pr | 0.0050 | 0.0045 | 0.0058 | True |
| all | fully_dosed_targets | a | iv_context - ii_union | mean_formula_auc | 0.0266 | 0.0194 | 0.0334 | True |
| all | fully_dosed_targets | a | iii_dose - ii_union | pooled_roc | 0.0006 | 0.0004 | 0.0008 | True |
| all | fully_dosed_targets | a | iii_dose - ii_union | pooled_pr | 0.0002 | 0.0000 | 0.0003 | True |
| all | fully_dosed_targets | a | iii_dose - ii_union | mean_formula_auc | 0.0005 | 0.0002 | 0.0007 | True |
| all | fully_dosed_targets | a | iv_context - iii_dose | pooled_roc | 0.0154 | 0.0100 | 0.0208 | True |
| all | fully_dosed_targets | a | iv_context - iii_dose | pooled_pr | 0.0049 | 0.0043 | 0.0056 | True |
| all | fully_dosed_targets | a | iv_context - iii_dose | mean_formula_auc | 0.0262 | 0.0190 | 0.0330 | True |
| all | all_targets | b | ii_union - i_freq | pooled_roc | -0.1285 | -0.1387 | -0.1184 | True |
| all | all_targets | b | ii_union - i_freq | pooled_pr | -0.0049 | -0.0054 | -0.0042 | True |
| all | all_targets | b | ii_union - i_freq | mean_formula_auc | -0.1100 | -0.1204 | -0.0997 | True |
| all | all_targets | b | iv_context - i_freq | pooled_roc | -0.0704 | -0.0794 | -0.0613 | True |
| all | all_targets | b | iv_context - i_freq | pooled_pr | 0.0119 | 0.0097 | 0.0144 | True |
| all | all_targets | b | iv_context - i_freq | mean_formula_auc | -0.0499 | -0.0600 | -0.0403 | True |
| all | all_targets | b | v1_union_then_freq - i_freq | pooled_roc | -0.0202 | -0.0259 | -0.0143 | True |
| all | all_targets | b | v1_union_then_freq - i_freq | pooled_pr | -0.0018 | -0.0023 | -0.0010 | True |
| all | all_targets | b | v1_union_then_freq - i_freq | mean_formula_auc | -0.0001 | -0.0064 | 0.0062 | False |
| all | all_targets | b | v2_context_plus_union - i_freq | pooled_roc | -0.0142 | -0.0245 | -0.0041 | True |
| all | all_targets | b | v2_context_plus_union - i_freq | pooled_pr | 0.0100 | 0.0083 | 0.0118 | True |
| all | all_targets | b | v2_context_plus_union - i_freq | mean_formula_auc | -0.0071 | -0.0175 | 0.0033 | False |
| all | all_targets | b | iv_context - ii_union | pooled_roc | 0.0581 | 0.0492 | 0.0662 | True |
| all | all_targets | b | iv_context - ii_union | pooled_pr | 0.0167 | 0.0146 | 0.0192 | True |
| all | all_targets | b | iv_context - ii_union | mean_formula_auc | 0.0601 | 0.0501 | 0.0693 | True |
| all | fully_dosed_targets | b | ii_union - i_freq | pooled_roc | -0.1294 | -0.1415 | -0.1172 | True |
| all | fully_dosed_targets | b | ii_union - i_freq | pooled_pr | -0.0049 | -0.0056 | -0.0042 | True |
| all | fully_dosed_targets | b | ii_union - i_freq | mean_formula_auc | -0.1101 | -0.1233 | -0.0969 | True |
| all | fully_dosed_targets | b | iii_dose - i_freq | pooled_roc | -0.1001 | -0.1130 | -0.0870 | True |
| all | fully_dosed_targets | b | iii_dose - i_freq | pooled_pr | -0.0043 | -0.0050 | -0.0036 | True |
| all | fully_dosed_targets | b | iii_dose - i_freq | mean_formula_auc | -0.0937 | -0.1078 | -0.0800 | True |
| all | fully_dosed_targets | b | iv_context - i_freq | pooled_roc | -0.0756 | -0.0873 | -0.0640 | True |
| all | fully_dosed_targets | b | iv_context - i_freq | pooled_pr | 0.0103 | 0.0080 | 0.0133 | True |
| all | fully_dosed_targets | b | iv_context - i_freq | mean_formula_auc | -0.0535 | -0.0651 | -0.0417 | True |
| all | fully_dosed_targets | b | v1_union_then_freq - i_freq | pooled_roc | -0.0209 | -0.0282 | -0.0127 | True |
| all | fully_dosed_targets | b | v1_union_then_freq - i_freq | pooled_pr | -0.0018 | -0.0025 | -0.0009 | True |
| all | fully_dosed_targets | b | v1_union_then_freq - i_freq | mean_formula_auc | -0.0004 | -0.0080 | 0.0078 | False |
| all | fully_dosed_targets | b | v2_context_plus_union - i_freq | pooled_roc | -0.0168 | -0.0292 | -0.0033 | True |
| all | fully_dosed_targets | b | v2_context_plus_union - i_freq | pooled_pr | 0.0094 | 0.0074 | 0.0117 | True |
| all | fully_dosed_targets | b | v2_context_plus_union - i_freq | mean_formula_auc | -0.0067 | -0.0191 | 0.0054 | False |
| all | fully_dosed_targets | b | iv_context - ii_union | pooled_roc | 0.0538 | 0.0423 | 0.0644 | True |
| all | fully_dosed_targets | b | iv_context - ii_union | pooled_pr | 0.0153 | 0.0129 | 0.0183 | True |
| all | fully_dosed_targets | b | iv_context - ii_union | mean_formula_auc | 0.0565 | 0.0449 | 0.0686 | True |
| all | fully_dosed_targets | b | iii_dose - ii_union | pooled_roc | 0.0293 | 0.0194 | 0.0389 | True |
| all | fully_dosed_targets | b | iii_dose - ii_union | pooled_pr | 0.0006 | 0.0001 | 0.0011 | True |
| all | fully_dosed_targets | b | iii_dose - ii_union | mean_formula_auc | 0.0164 | 0.0096 | 0.0235 | True |
| all | fully_dosed_targets | b | iv_context - iii_dose | pooled_roc | 0.0245 | 0.0109 | 0.0368 | True |
| all | fully_dosed_targets | b | iv_context - iii_dose | pooled_pr | 0.0146 | 0.0122 | 0.0177 | True |
| all | fully_dosed_targets | b | iv_context - iii_dose | mean_formula_auc | 0.0402 | 0.0273 | 0.0529 | True |
| train | all_targets | a | ii_union - i_freq | pooled_roc | -0.0967 | -0.1037 | -0.0894 | True |
| train | all_targets | a | ii_union - i_freq | pooled_pr | -0.0015 | -0.0018 | -0.0012 | True |
| train | all_targets | a | ii_union - i_freq | mean_formula_auc | -0.0686 | -0.0756 | -0.0615 | True |
| train | all_targets | a | iv_context - i_freq | pooled_roc | -0.0889 | -0.0961 | -0.0818 | True |
| train | all_targets | a | iv_context - i_freq | pooled_pr | 0.0026 | 0.0020 | 0.0033 | True |
| train | all_targets | a | iv_context - i_freq | mean_formula_auc | -0.0547 | -0.0617 | -0.0471 | True |
| train | all_targets | a | v1_union_then_freq - i_freq | pooled_roc | 0.0125 | 0.0098 | 0.0156 | True |
| train | all_targets | a | v1_union_then_freq - i_freq | pooled_pr | 0.0001 | -0.0002 | 0.0004 | False |
| train | all_targets | a | v1_union_then_freq - i_freq | mean_formula_auc | 0.0248 | 0.0209 | 0.0285 | True |
| train | all_targets | a | v2_context_plus_union - i_freq | pooled_roc | -0.0484 | -0.0567 | -0.0394 | True |
| train | all_targets | a | v2_context_plus_union - i_freq | pooled_pr | 0.0031 | 0.0026 | 0.0036 | True |
| train | all_targets | a | v2_context_plus_union - i_freq | mean_formula_auc | 0.0064 | -0.0009 | 0.0141 | False |
| train | all_targets | a | iv_context - ii_union | pooled_roc | 0.0078 | 0.0033 | 0.0127 | True |
| train | all_targets | a | iv_context - ii_union | pooled_pr | 0.0041 | 0.0036 | 0.0047 | True |
| train | all_targets | a | iv_context - ii_union | mean_formula_auc | 0.0138 | 0.0077 | 0.0205 | True |
| train | fully_dosed_targets | a | ii_union - i_freq | pooled_roc | -0.0966 | -0.1044 | -0.0882 | True |
| train | fully_dosed_targets | a | ii_union - i_freq | pooled_pr | -0.0016 | -0.0019 | -0.0014 | True |
| train | fully_dosed_targets | a | ii_union - i_freq | mean_formula_auc | -0.0694 | -0.0784 | -0.0603 | True |
| train | fully_dosed_targets | a | iii_dose - i_freq | pooled_roc | -0.0959 | -0.1038 | -0.0875 | True |
| train | fully_dosed_targets | a | iii_dose - i_freq | pooled_pr | -0.0014 | -0.0017 | -0.0012 | True |
| train | fully_dosed_targets | a | iii_dose - i_freq | mean_formula_auc | -0.0689 | -0.0779 | -0.0599 | True |
| train | fully_dosed_targets | a | iv_context - i_freq | pooled_roc | -0.0889 | -0.0969 | -0.0803 | True |
| train | fully_dosed_targets | a | iv_context - i_freq | pooled_pr | 0.0026 | 0.0019 | 0.0034 | True |
| train | fully_dosed_targets | a | iv_context - i_freq | mean_formula_auc | -0.0535 | -0.0623 | -0.0439 | True |
| train | fully_dosed_targets | a | v1_union_then_freq - i_freq | pooled_roc | 0.0104 | 0.0073 | 0.0140 | True |
| train | fully_dosed_targets | a | v1_union_then_freq - i_freq | pooled_pr | -0.0000 | -0.0003 | 0.0003 | False |
| train | fully_dosed_targets | a | v1_union_then_freq - i_freq | mean_formula_auc | 0.0228 | 0.0185 | 0.0276 | True |
| train | fully_dosed_targets | a | v2_context_plus_union - i_freq | pooled_roc | -0.0462 | -0.0550 | -0.0352 | True |
| train | fully_dosed_targets | a | v2_context_plus_union - i_freq | pooled_pr | 0.0030 | 0.0025 | 0.0036 | True |
| train | fully_dosed_targets | a | v2_context_plus_union - i_freq | mean_formula_auc | 0.0075 | -0.0018 | 0.0168 | False |
| train | fully_dosed_targets | a | iv_context - ii_union | pooled_roc | 0.0077 | 0.0021 | 0.0131 | True |
| train | fully_dosed_targets | a | iv_context - ii_union | pooled_pr | 0.0042 | 0.0037 | 0.0050 | True |
| train | fully_dosed_targets | a | iv_context - ii_union | mean_formula_auc | 0.0159 | 0.0084 | 0.0234 | True |
| train | fully_dosed_targets | a | iii_dose - ii_union | pooled_roc | 0.0006 | 0.0004 | 0.0009 | True |
| train | fully_dosed_targets | a | iii_dose - ii_union | pooled_pr | 0.0002 | 0.0001 | 0.0003 | True |
| train | fully_dosed_targets | a | iii_dose - ii_union | mean_formula_auc | 0.0004 | 0.0002 | 0.0007 | True |
| train | fully_dosed_targets | a | iv_context - iii_dose | pooled_roc | 0.0070 | 0.0014 | 0.0125 | True |
| train | fully_dosed_targets | a | iv_context - iii_dose | pooled_pr | 0.0040 | 0.0034 | 0.0048 | True |
| train | fully_dosed_targets | a | iv_context - iii_dose | mean_formula_auc | 0.0154 | 0.0080 | 0.0230 | True |
| train | all_targets | b | ii_union - i_freq | pooled_roc | -0.1325 | -0.1430 | -0.1211 | True |
| train | all_targets | b | ii_union - i_freq | pooled_pr | -0.0049 | -0.0055 | -0.0042 | True |
| train | all_targets | b | ii_union - i_freq | mean_formula_auc | -0.1114 | -0.1230 | -0.1003 | True |
| train | all_targets | b | iv_context - i_freq | pooled_roc | -0.0857 | -0.0951 | -0.0757 | True |
| train | all_targets | b | iv_context - i_freq | pooled_pr | 0.0089 | 0.0070 | 0.0114 | True |
| train | all_targets | b | iv_context - i_freq | mean_formula_auc | -0.0632 | -0.0738 | -0.0524 | True |
| train | all_targets | b | v1_union_then_freq - i_freq | pooled_roc | -0.0229 | -0.0288 | -0.0164 | True |
| train | all_targets | b | v1_union_then_freq - i_freq | pooled_pr | -0.0020 | -0.0026 | -0.0011 | True |
| train | all_targets | b | v1_union_then_freq - i_freq | mean_formula_auc | -0.0014 | -0.0085 | 0.0060 | False |
| train | all_targets | b | v2_context_plus_union - i_freq | pooled_roc | -0.0255 | -0.0362 | -0.0145 | True |
| train | all_targets | b | v2_context_plus_union - i_freq | pooled_pr | 0.0078 | 0.0062 | 0.0097 | True |
| train | all_targets | b | v2_context_plus_union - i_freq | mean_formula_auc | -0.0169 | -0.0283 | -0.0055 | True |
| train | all_targets | b | iv_context - ii_union | pooled_roc | 0.0468 | 0.0370 | 0.0561 | True |
| train | all_targets | b | iv_context - ii_union | pooled_pr | 0.0138 | 0.0119 | 0.0162 | True |
| train | all_targets | b | iv_context - ii_union | mean_formula_auc | 0.0483 | 0.0373 | 0.0589 | True |
| train | fully_dosed_targets | b | ii_union - i_freq | pooled_roc | -0.1358 | -0.1481 | -0.1221 | True |
| train | fully_dosed_targets | b | ii_union - i_freq | pooled_pr | -0.0052 | -0.0059 | -0.0044 | True |
| train | fully_dosed_targets | b | ii_union - i_freq | mean_formula_auc | -0.1137 | -0.1272 | -0.0996 | True |
| train | fully_dosed_targets | b | iii_dose - i_freq | pooled_roc | -0.1075 | -0.1211 | -0.0927 | True |
| train | fully_dosed_targets | b | iii_dose - i_freq | pooled_pr | -0.0044 | -0.0052 | -0.0036 | True |
| train | fully_dosed_targets | b | iii_dose - i_freq | mean_formula_auc | -0.0979 | -0.1129 | -0.0833 | True |
| train | fully_dosed_targets | b | iv_context - i_freq | pooled_roc | -0.0931 | -0.1048 | -0.0807 | True |
| train | fully_dosed_targets | b | iv_context - i_freq | pooled_pr | 0.0078 | 0.0057 | 0.0105 | True |
| train | fully_dosed_targets | b | iv_context - i_freq | mean_formula_auc | -0.0692 | -0.0812 | -0.0566 | True |
| train | fully_dosed_targets | b | v1_union_then_freq - i_freq | pooled_roc | -0.0246 | -0.0326 | -0.0161 | True |
| train | fully_dosed_targets | b | v1_union_then_freq - i_freq | pooled_pr | -0.0023 | -0.0030 | -0.0013 | True |
| train | fully_dosed_targets | b | v1_union_then_freq - i_freq | mean_formula_auc | -0.0025 | -0.0111 | 0.0063 | False |
| train | fully_dosed_targets | b | v2_context_plus_union - i_freq | pooled_roc | -0.0301 | -0.0435 | -0.0161 | True |
| train | fully_dosed_targets | b | v2_context_plus_union - i_freq | pooled_pr | 0.0072 | 0.0053 | 0.0096 | True |
| train | fully_dosed_targets | b | v2_context_plus_union - i_freq | mean_formula_auc | -0.0181 | -0.0314 | -0.0050 | True |
| train | fully_dosed_targets | b | iv_context - ii_union | pooled_roc | 0.0427 | 0.0309 | 0.0544 | True |
| train | fully_dosed_targets | b | iv_context - ii_union | pooled_pr | 0.0129 | 0.0108 | 0.0157 | True |
| train | fully_dosed_targets | b | iv_context - ii_union | mean_formula_auc | 0.0445 | 0.0311 | 0.0583 | True |
| train | fully_dosed_targets | b | iii_dose - ii_union | pooled_roc | 0.0283 | 0.0160 | 0.0395 | True |
| train | fully_dosed_targets | b | iii_dose - ii_union | pooled_pr | 0.0008 | 0.0002 | 0.0012 | True |
| train | fully_dosed_targets | b | iii_dose - ii_union | mean_formula_auc | 0.0157 | 0.0081 | 0.0236 | True |
| train | fully_dosed_targets | b | iv_context - iii_dose | pooled_roc | 0.0143 | -0.0002 | 0.0289 | False |
| train | fully_dosed_targets | b | iv_context - iii_dose | pooled_pr | 0.0122 | 0.0101 | 0.0150 | True |
| train | fully_dosed_targets | b | iv_context - iii_dose | mean_formula_auc | 0.0288 | 0.0141 | 0.0432 | True |
| test | all_targets | a | ii_union - i_freq | pooled_roc | -0.0856 | -0.0977 | -0.0726 | True |
| test | all_targets | a | ii_union - i_freq | pooled_pr | -0.0012 | -0.0017 | -0.0007 | True |
| test | all_targets | a | ii_union - i_freq | mean_formula_auc | -0.0605 | -0.0750 | -0.0457 | True |
| test | all_targets | a | iv_context - i_freq | pooled_roc | -0.0795 | -0.0917 | -0.0675 | True |
| test | all_targets | a | iv_context - i_freq | pooled_pr | 0.0026 | 0.0017 | 0.0041 | True |
| test | all_targets | a | iv_context - i_freq | mean_formula_auc | -0.0485 | -0.0636 | -0.0341 | True |
| test | all_targets | a | v1_union_then_freq - i_freq | pooled_roc | 0.0184 | 0.0127 | 0.0243 | True |
| test | all_targets | a | v1_union_then_freq - i_freq | pooled_pr | 0.0007 | 0.0002 | 0.0014 | True |
| test | all_targets | a | v1_union_then_freq - i_freq | mean_formula_auc | 0.0264 | 0.0194 | 0.0342 | True |
| test | all_targets | a | v2_context_plus_union - i_freq | pooled_roc | -0.0343 | -0.0493 | -0.0181 | True |
| test | all_targets | a | v2_context_plus_union - i_freq | pooled_pr | 0.0043 | 0.0033 | 0.0056 | True |
| test | all_targets | a | v2_context_plus_union - i_freq | mean_formula_auc | 0.0129 | -0.0015 | 0.0274 | False |
| test | all_targets | a | iv_context - ii_union | pooled_roc | 0.0062 | -0.0049 | 0.0168 | False |
| test | all_targets | a | iv_context - ii_union | pooled_pr | 0.0039 | 0.0029 | 0.0053 | True |
| test | all_targets | a | iv_context - ii_union | mean_formula_auc | 0.0120 | -0.0005 | 0.0241 | False |
| test | fully_dosed_targets | a | ii_union - i_freq | pooled_roc | -0.0877 | -0.1040 | -0.0699 | True |
| test | fully_dosed_targets | a | ii_union - i_freq | pooled_pr | -0.0010 | -0.0016 | -0.0002 | True |
| test | fully_dosed_targets | a | ii_union - i_freq | mean_formula_auc | -0.0632 | -0.0820 | -0.0442 | True |
| test | fully_dosed_targets | a | iii_dose - i_freq | pooled_roc | -0.0869 | -0.1033 | -0.0691 | True |
| test | fully_dosed_targets | a | iii_dose - i_freq | pooled_pr | -0.0011 | -0.0017 | -0.0005 | True |
| test | fully_dosed_targets | a | iii_dose - i_freq | mean_formula_auc | -0.0626 | -0.0814 | -0.0438 | True |
| test | fully_dosed_targets | a | iv_context - i_freq | pooled_roc | -0.0790 | -0.0953 | -0.0618 | True |
| test | fully_dosed_targets | a | iv_context - i_freq | pooled_pr | 0.0026 | 0.0015 | 0.0043 | True |
| test | fully_dosed_targets | a | iv_context - i_freq | mean_formula_auc | -0.0465 | -0.0654 | -0.0276 | True |
| test | fully_dosed_targets | a | v1_union_then_freq - i_freq | pooled_roc | 0.0183 | 0.0112 | 0.0262 | True |
| test | fully_dosed_targets | a | v1_union_then_freq - i_freq | pooled_pr | 0.0010 | 0.0003 | 0.0020 | True |
| test | fully_dosed_targets | a | v1_union_then_freq - i_freq | mean_formula_auc | 0.0266 | 0.0172 | 0.0367 | True |
| test | fully_dosed_targets | a | v2_context_plus_union - i_freq | pooled_roc | -0.0347 | -0.0545 | -0.0126 | True |
| test | fully_dosed_targets | a | v2_context_plus_union - i_freq | pooled_pr | 0.0062 | 0.0043 | 0.0091 | True |
| test | fully_dosed_targets | a | v2_context_plus_union - i_freq | mean_formula_auc | 0.0096 | -0.0098 | 0.0296 | False |
| test | fully_dosed_targets | a | iv_context - ii_union | pooled_roc | 0.0088 | -0.0045 | 0.0219 | False |
| test | fully_dosed_targets | a | iv_context - ii_union | pooled_pr | 0.0036 | 0.0024 | 0.0051 | True |
| test | fully_dosed_targets | a | iv_context - ii_union | mean_formula_auc | 0.0167 | 0.0019 | 0.0323 | True |
| test | fully_dosed_targets | a | iii_dose - ii_union | pooled_roc | 0.0008 | 0.0003 | 0.0013 | True |
| test | fully_dosed_targets | a | iii_dose - ii_union | pooled_pr | -0.0001 | -0.0007 | 0.0003 | False |
| test | fully_dosed_targets | a | iii_dose - ii_union | mean_formula_auc | 0.0006 | 0.0001 | 0.0011 | True |
| test | fully_dosed_targets | a | iv_context - iii_dose | pooled_roc | 0.0080 | -0.0053 | 0.0211 | False |
| test | fully_dosed_targets | a | iv_context - iii_dose | pooled_pr | 0.0036 | 0.0026 | 0.0052 | True |
| test | fully_dosed_targets | a | iv_context - iii_dose | mean_formula_auc | 0.0161 | 0.0013 | 0.0317 | True |
| test | all_targets | b | ii_union - i_freq | pooled_roc | -0.1119 | -0.1320 | -0.0896 | True |
| test | all_targets | b | ii_union - i_freq | pooled_pr | -0.0043 | -0.0060 | -0.0025 | True |
| test | all_targets | b | ii_union - i_freq | mean_formula_auc | -0.1070 | -0.1292 | -0.0845 | True |
| test | all_targets | b | iv_context - i_freq | pooled_roc | -0.0669 | -0.0846 | -0.0488 | True |
| test | all_targets | b | iv_context - i_freq | pooled_pr | 0.0114 | 0.0070 | 0.0181 | True |
| test | all_targets | b | iv_context - i_freq | mean_formula_auc | -0.0583 | -0.0773 | -0.0379 | True |
| test | all_targets | b | v1_union_then_freq - i_freq | pooled_roc | -0.0102 | -0.0226 | 0.0035 | False |
| test | all_targets | b | v1_union_then_freq - i_freq | pooled_pr | -0.0003 | -0.0019 | 0.0018 | False |
| test | all_targets | b | v1_union_then_freq - i_freq | mean_formula_auc | 0.0044 | -0.0084 | 0.0179 | False |
| test | all_targets | b | v2_context_plus_union - i_freq | pooled_roc | 0.0014 | -0.0192 | 0.0214 | False |
| test | all_targets | b | v2_context_plus_union - i_freq | pooled_pr | 0.0126 | 0.0088 | 0.0177 | True |
| test | all_targets | b | v2_context_plus_union - i_freq | mean_formula_auc | -0.0101 | -0.0309 | 0.0111 | False |
| test | all_targets | b | iv_context - ii_union | pooled_roc | 0.0450 | 0.0226 | 0.0664 | True |
| test | all_targets | b | iv_context - ii_union | pooled_pr | 0.0156 | 0.0110 | 0.0224 | True |
| test | all_targets | b | iv_context - ii_union | mean_formula_auc | 0.0487 | 0.0298 | 0.0694 | True |
| test | fully_dosed_targets | b | ii_union - i_freq | pooled_roc | -0.1003 | -0.1278 | -0.0713 | True |
| test | fully_dosed_targets | b | ii_union - i_freq | pooled_pr | -0.0030 | -0.0048 | -0.0007 | True |
| test | fully_dosed_targets | b | ii_union - i_freq | mean_formula_auc | -0.0942 | -0.1217 | -0.0659 | True |
| test | fully_dosed_targets | b | iii_dose - i_freq | pooled_roc | -0.0663 | -0.0977 | -0.0331 | True |
| test | fully_dosed_targets | b | iii_dose - i_freq | pooled_pr | -0.0033 | -0.0050 | -0.0015 | True |
| test | fully_dosed_targets | b | iii_dose - i_freq | mean_formula_auc | -0.0751 | -0.1042 | -0.0457 | True |
| test | fully_dosed_targets | b | iv_context - i_freq | pooled_roc | -0.0607 | -0.0844 | -0.0355 | True |
| test | fully_dosed_targets | b | iv_context - i_freq | pooled_pr | 0.0099 | 0.0053 | 0.0171 | True |
| test | fully_dosed_targets | b | iv_context - i_freq | mean_formula_auc | -0.0444 | -0.0706 | -0.0186 | True |
| test | fully_dosed_targets | b | v1_union_then_freq - i_freq | pooled_roc | -0.0054 | -0.0227 | 0.0118 | False |
| test | fully_dosed_targets | b | v1_union_then_freq - i_freq | pooled_pr | 0.0011 | -0.0009 | 0.0043 | False |
| test | fully_dosed_targets | b | v1_union_then_freq - i_freq | mean_formula_auc | 0.0084 | -0.0088 | 0.0261 | False |
| test | fully_dosed_targets | b | v2_context_plus_union - i_freq | pooled_roc | 0.0132 | -0.0129 | 0.0406 | False |
| test | fully_dosed_targets | b | v2_context_plus_union - i_freq | pooled_pr | 0.0129 | 0.0082 | 0.0193 | True |
| test | fully_dosed_targets | b | v2_context_plus_union - i_freq | mean_formula_auc | 0.0080 | -0.0185 | 0.0354 | False |
| test | fully_dosed_targets | b | iv_context - ii_union | pooled_roc | 0.0396 | 0.0096 | 0.0693 | True |
| test | fully_dosed_targets | b | iv_context - ii_union | pooled_pr | 0.0129 | 0.0079 | 0.0201 | True |
| test | fully_dosed_targets | b | iv_context - ii_union | mean_formula_auc | 0.0498 | 0.0232 | 0.0763 | True |
| test | fully_dosed_targets | b | iii_dose - ii_union | pooled_roc | 0.0340 | 0.0112 | 0.0559 | True |
| test | fully_dosed_targets | b | iii_dose - ii_union | pooled_pr | -0.0002 | -0.0023 | 0.0013 | False |
| test | fully_dosed_targets | b | iii_dose - ii_union | mean_formula_auc | 0.0191 | 0.0033 | 0.0353 | True |
| test | fully_dosed_targets | b | iv_context - iii_dose | pooled_roc | 0.0056 | -0.0240 | 0.0363 | False |
| test | fully_dosed_targets | b | iv_context - iii_dose | pooled_pr | 0.0132 | 0.0085 | 0.0205 | True |
| test | fully_dosed_targets | b | iv_context - iii_dose | mean_formula_auc | 0.0307 | 0.0001 | 0.0614 | True |

## Dose-role lens: grade distribution
| grade | herbs | herbs_with_monograph | triples | share_herbs | mean_dose_share | mean_n_herbs_in_formula | share_triples | n_formulas_all_equal_shares |
|---|---|---|---|---|---|---|---|---|
| 1.0000 | 29604.0000 | 29338.0000 | 253258.0000 | 0.3679 | 0.2079 | 9.3918 | 0.3543 | 1488.0000 |
| 2.0000 | 4891.0000 | 4864.0000 | 43245.0000 | 0.0608 | 0.1544 | 9.4500 | 0.0605 |  |
| 3.0000 | 14537.0000 | 14446.0000 | 132440.0000 | 0.1806 | 0.1108 | 8.6378 | 0.1853 |  |
| 4.0000 | 31445.0000 | 31247.0000 | 285868.0000 | 0.3907 | 0.0594 | 13.0679 | 0.3999 |  |

## Dose-role lens: carry-over and lift by grade (family bootstrap CI)
| level | grade | triples | carry_rate | carry_lo | carry_hi | expected_rate | lift | lift_lo | lift_hi |
|---|---|---|---|---|---|---|---|---|---|
| L3 | 1 | 253258.0000 | 0.0181 | 0.0172 | 0.0190 | 0.0064 | 2.8342 | 2.6904 | 2.9798 |
| L3 | 2 | 43245.0000 | 0.0175 | 0.0154 | 0.0197 | 0.0064 | 2.7340 | 2.3965 | 3.0730 |
| L3 | 3 | 132440.0000 | 0.0161 | 0.0150 | 0.0172 | 0.0062 | 2.5890 | 2.4135 | 2.7685 |
| L3 | 4 | 285868.0000 | 0.0138 | 0.0130 | 0.0148 | 0.0062 | 2.2456 | 2.1057 | 2.4034 |
| L3 | all | 714811.0000 | 0.0160 | 0.0153 | 0.0166 | 0.0063 | 2.5512 | 2.4441 | 2.6562 |
| L3 | 1 minus 2 |  | 0.0005 | -0.0017 | 0.0028 |  | 0.1002 | -0.2434 | 0.4577 |
| L3 | 1 minus 3 |  | 0.0020 | 0.0006 | 0.0033 |  | 0.2453 | 0.0342 | 0.4540 |
| L3 | 1 minus 4 |  | 0.0042 | 0.0031 | 0.0053 |  | 0.5886 | 0.4059 | 0.7696 |
| L1 | 1 | 253258.0000 | 0.0050 | 0.0046 | 0.0055 | 0.0015 | 3.4160 | 3.1260 | 3.7011 |
| L1 | 2 | 43245.0000 | 0.0049 | 0.0038 | 0.0061 | 0.0015 | 3.2218 | 2.5032 | 4.0056 |
| L1 | 3 | 132440.0000 | 0.0046 | 0.0040 | 0.0052 | 0.0015 | 2.9746 | 2.6059 | 3.3602 |
| L1 | 4 | 285868.0000 | 0.0038 | 0.0034 | 0.0042 | 0.0016 | 2.3573 | 2.1224 | 2.6029 |
| L1 | all | 714811.0000 | 0.0044 | 0.0041 | 0.0047 | 0.0015 | 2.8836 | 2.6827 | 3.0770 |
| L1 | 1 minus 2 |  | 0.0002 | -0.0011 | 0.0013 |  | 0.1942 | -0.6426 | 0.9597 |
| L1 | 1 minus 3 |  | 0.0005 | -0.0002 | 0.0012 |  | 0.4413 | 0.0013 | 0.8985 |
| L1 | 1 minus 4 |  | 0.0013 | 0.0007 | 0.0018 |  | 1.0587 | 0.7181 | 1.3900 |
