# Case studies (DESIGN 12; post hoc, descriptive)

Run: `/data3/newhome/gyuch_an02/stemma/experiments/ktkp_rules/results/simple_t1` (Task 1, code level, cross-validation seeds 0, 1, 2). No model was fitted for these tables.

## 12-1 Lineages that are hard to predict

Lineages with >= 10 evaluated CV formulas: 85. nDCG@10 per lineage as in the report (formula -> (lineage, seed) -> seed mean); in_vocab_share: documented indications (formula, indication, seed) in the fold's candidate vocabulary. The 5 lowest of the full model:

| lineage | formulas | ndcg_B2 | ndcg_B3 | ndcg_B3+H+R+C | in_vocab_share |
|---|---|---|---|---|---|
| 가감온담탕 | 12 | 0.0027 | 0.0 | 0.0 | 0.4444 |
| 구배환 | 13 | 0.0 | 0.0 | 0.0 | 0.1667 |
| 수태지감산 | 11 | 0.0 | 0.0 | 0.0 | 0.3111 |
| 금상산 | 12 | 0.0 | 0.0 | 0.0043 | 0.3684 |
| 가미소풍산 | 20 | 0.0026 | 0.0025 | 0.0048 | 0.5312 |

Relation of each documented indication to the full model's top 10 (first that holds: hit, name-related by the name rule of DESIGN 5, same IPC A61P subgroup other than 43/00 and bare A61P, only those catch-all classes, none); share: of the group's documented indications (formula, indication, seed); pairs_B1, share_B1: the same for B1's top 10 (candidate frequency only, one list for every formula), the reference:

| group | in_vocab | relation | pairs | share | pairs_B1 | share_B1 | lineages | formulas |
|---|---|---|---|---|---|---|---|---|
| every CV formula | True | hit | 6003 | 0.087 | 3288 | 0.048 | 3756 | 8777 |
| every CV formula | True | name-related | 2512 | 0.036 | 1581 | 0.023 | 3756 | 8777 |
| every CV formula | True | same IPC class | 15013 | 0.218 | 15888 | 0.23 | 3756 | 8777 |
| every CV formula | True | catch-all class only | 271 | 0.004 | 365 | 0.005 | 3756 | 8777 |
| every CV formula | True | none | 13631 | 0.197 | 16308 | 0.236 | 3756 | 8777 |
| every CV formula | False | name-related | 3080 | 0.045 | 2084 | 0.03 | 3756 | 8777 |
| every CV formula | False | same IPC class | 12125 | 0.176 | 10435 | 0.151 | 3756 | 8777 |
| every CV formula | False | catch-all class only | 424 | 0.006 | 270 | 0.004 | 3756 | 8777 |
| every CV formula | False | none | 15965 | 0.231 | 18805 | 0.272 | 3756 | 8777 |
| five hardest lineages | True | hit | 4 | 0.009 | 6 | 0.013 | 5 | 68 |
| five hardest lineages | True | name-related | 13 | 0.029 | 0 | 0.0 | 5 | 68 |
| five hardest lineages | True | same IPC class | 63 | 0.14 | 68 | 0.151 | 5 | 68 |
| five hardest lineages | True | catch-all class only | 0 | 0.0 | 1 | 0.002 | 5 | 68 |
| five hardest lineages | True | none | 108 | 0.24 | 113 | 0.251 | 5 | 68 |
| five hardest lineages | False | name-related | 4 | 0.009 | 2 | 0.004 | 5 | 68 |
| five hardest lineages | False | same IPC class | 64 | 0.142 | 62 | 0.138 | 5 | 68 |
| five hardest lineages | False | catch-all class only | 5 | 0.011 | 1 | 0.002 | 5 | 68 |
| five hardest lineages | False | none | 189 | 0.42 | 197 | 0.438 | 5 | 68 |
| 가감온담탕 | True | hit | 0 | 0.0 | 6 | 0.067 | 1 | 12 |
| 가감온담탕 | True | name-related | 3 | 0.033 | 0 | 0.0 | 1 | 12 |
| 가감온담탕 | True | same IPC class | 12 | 0.133 | 15 | 0.167 | 1 | 12 |
| 가감온담탕 | True | none | 25 | 0.278 | 19 | 0.211 | 1 | 12 |
| 가감온담탕 | False | same IPC class | 9 | 0.1 | 9 | 0.1 | 1 | 12 |
| 가감온담탕 | False | none | 41 | 0.456 | 41 | 0.456 | 1 | 12 |
| 가미소풍산 | True | hit | 3 | 0.016 | 0 | 0.0 | 1 | 20 |
| 가미소풍산 | True | name-related | 5 | 0.026 | 0 | 0.0 | 1 | 20 |
| 가미소풍산 | True | same IPC class | 39 | 0.203 | 42 | 0.219 | 1 | 20 |
| 가미소풍산 | True | none | 55 | 0.286 | 60 | 0.312 | 1 | 20 |
| 가미소풍산 | False | name-related | 2 | 0.01 | 0 | 0.0 | 1 | 20 |
| 가미소풍산 | False | same IPC class | 35 | 0.182 | 33 | 0.172 | 1 | 20 |
| 가미소풍산 | False | catch-all class only | 1 | 0.005 | 0 | 0.0 | 1 | 20 |
| 가미소풍산 | False | none | 52 | 0.271 | 57 | 0.297 | 1 | 20 |
| 구배환 | True | name-related | 3 | 0.045 | 0 | 0.0 | 1 | 13 |
| 구배환 | True | same IPC class | 3 | 0.045 | 0 | 0.0 | 1 | 13 |
| 구배환 | True | none | 5 | 0.076 | 11 | 0.167 | 1 | 13 |
| 구배환 | False | same IPC class | 3 | 0.045 | 3 | 0.045 | 1 | 13 |
| 구배환 | False | catch-all class only | 3 | 0.045 | 0 | 0.0 | 1 | 13 |
| 구배환 | False | none | 49 | 0.742 | 52 | 0.788 | 1 | 13 |
| 금상산 | True | hit | 1 | 0.018 | 0 | 0.0 | 1 | 12 |
| 금상산 | True | name-related | 2 | 0.035 | 0 | 0.0 | 1 | 12 |
| 금상산 | True | same IPC class | 4 | 0.07 | 5 | 0.088 | 1 | 12 |
| 금상산 | True | none | 14 | 0.246 | 16 | 0.281 | 1 | 12 |
| 금상산 | False | name-related | 2 | 0.035 | 2 | 0.035 | 1 | 12 |
| 금상산 | False | same IPC class | 7 | 0.123 | 9 | 0.158 | 1 | 12 |
| 금상산 | False | none | 27 | 0.474 | 25 | 0.439 | 1 | 12 |
| 수태지감산 | True | same IPC class | 5 | 0.111 | 6 | 0.133 | 1 | 11 |
| 수태지감산 | True | catch-all class only | 0 | 0.0 | 1 | 0.022 | 1 | 11 |
| 수태지감산 | True | none | 9 | 0.2 | 7 | 0.156 | 1 | 11 |
| 수태지감산 | False | same IPC class | 10 | 0.222 | 8 | 0.178 | 1 | 11 |
| 수태지감산 | False | catch-all class only | 1 | 0.022 | 1 | 0.022 | 1 | 11 |
| 수태지감산 | False | none | 20 | 0.444 | 22 | 0.489 | 1 | 11 |

Formulas of the five lineages (CV seed 0): documented indications [in or out of the vocabulary; relation] and the full model's top 10: `hard_formulas.tsv`.

## 12-2 Indications outside the union of the herbs' listed indications that the full model ranks in the top 10

Documented CV pairs in the candidate vocabulary of all three seeds and outside the union: 9086. Of these, ranked in the top 10 by B3+H+R+C in every seed and by B2 in none: 238 (2.6%).

Examples: the largest median rank gain over B2, one per lineage and indication:

| formula | name | lineage | indication | rank B1 (s0/s1/s2) | rank B2 (s0/s1/s2) | rank B3 (s0/s1/s2) | rank B3+H+R+C (s0/s1/s2) |
|---|---|---|---|---|---|---|---|
| P0001065 | 백배환(百杯丸)B | 백배환 | 신허요통(腎虛腰痛) | 252/279/121 | 685/817/569 | 34/64/7 | 1/4/1 |
| P0006528 | 자설(紫雪)B | 자설 | 발반(發斑) | 305/467/371 | 313/488/396 | 25/106/58 | 10/9/8 |
| P0012141 | 시호육합탕(柴胡六合湯) | 시호육합탕 | 임신상한(妊娠傷寒) | 426/356/256 | 435/380/236 | 42/29/25 | 3/1/6 |
| P0016653 | 원지탕(遠志湯) | 원지탕 | 심허(心虛) | 209/380/479 | 249/351/675 | 23/25/65 | 8/8/3 |
| P0017918 | 가미지황탕2(加味地黃湯2)A | 가감금궤신기환 | 당뇨병(糖尿病) | 462/345/289 | 441/326/271 | 88/3/20 | 5/2/5 |

Associations in the train formulas outside the example's lineage (`associations.tsv`): P(e) the share of those formulas documenting e; per herb of the formula P(e | h) and n(h); the top pairs of its herbs by P(e | h, h') with >= 5 formulas, next to P(e | h) and P(e | h'). These are co-occurrences in the literature records, not an interaction or synergy; pair-specific terms did not replicate across lineages in the aggregate analysis (results/additivity).

### 백배환(百杯丸)B (P0001065) -> 신허요통(腎虛腰痛)

P(e) = 0.0020

| herbs | dose_share | n | p_e |
|---|---|---|---|
| 귀판(龜板) | 0.208 | 34 | 0.0294 |
| 목별자(木鼈子) | 0.042 | 67 | 0.0 |
| 몰약(沒藥)A | 0.042 | 330 | 0.0061 |
| 우슬(牛膝)A | 0.208 | 450 | 0.0067 |
| 유향(乳香)A | 0.042 | 452 | 0.0022 |
| 육종용(肉蓯蓉)A | 0.104 | 210 | 0.0143 |
| 자연동(自然銅) | 0.042 | 26 | 0.0 |
| 파고지(破故紙) | 0.208 | 212 | 0.0755 |
| 호골(虎骨) | 0.104 | 25 | 0.0 |

| herbs | n | p_e | p_e_first | p_e_second |
|---|---|---|---|---|
| 몰약(沒藥)A + 파고지(破故紙) | 7 | 0.2857 | 0.0061 | 0.0755 |
| 귀판(龜板) + 파고지(破故紙) | 7 | 0.1429 | 0.0294 | 0.0755 |
| 유향(乳香)A + 파고지(破故紙) | 7 | 0.1429 | 0.0022 | 0.0755 |

### 자설(紫雪)B (P0006528) -> 발반(發斑)

P(e) = 0.0014

| herbs | dose_share | n | p_e |
|---|---|---|---|
| 감초(甘草)A | 0.031 | 5653 | 0.0028 |
| 목향(木香)A | 0.019 | 1309 | 0.0008 |
| 서각(犀角)A | 0.038 | 223 | 0.0179 |
| 석고(石膏) | 0.184 | 465 | 0.0258 |
| 승마(升麻)A | 0.023 | 710 | 0.0085 |
| 영양각(羚羊角)A | 0.038 | 94 | 0.0106 |
| 정향(丁香)A | 0.019 | 417 | 0.0024 |
| 침향(沈香)A | 0.019 | 332 | 0.003 |
| 한수석(寒水石)A | 0.184 | 137 | 0.0073 |
| 현삼(玄蔘)A | 0.061 | 218 | 0.0046 |
| 황금(黃芩) | 0.383 | 1572 | 0.0051 |

| herbs | n | p_e | p_e_first | p_e_second |
|---|---|---|---|---|
| 승마(升麻)A + 한수석(寒水石)A | 5 | 0.2 | 0.0085 | 0.0073 |
| 영양각(羚羊角)A + 정향(丁香)A | 5 | 0.2 | 0.0106 | 0.0024 |
| 석고(石膏) + 영양각(羚羊角)A | 7 | 0.1429 | 0.0258 | 0.0106 |

### 시호육합탕(柴胡六合湯) (P0012141) -> 임신상한(妊娠傷寒)

P(e) = 0.0011

| herbs | dose_share | n | p_e |
|---|---|---|---|
| 당귀(當歸)A | 0.23 | 2975 | 0.003 |
| 백작약(白芍藥)A | 0.23 | 1407 | 0.0043 |
| 숙지황(熟地黃)A | 0.23 | 1118 | 0.0063 |
| 시호(柴胡)A | 0.04 | 1062 | 0.0009 |
| 천궁(川芎)A | 0.23 | 2094 | 0.0053 |
| 황금(黃芩) | 0.04 | 1575 | 0.0019 |

| herbs | n | p_e | p_e_first | p_e_second |
|---|---|---|---|---|
| 숙지황(熟地黃)A + 천궁(川芎)A | 440 | 0.0159 | 0.0063 | 0.0053 |
| 백작약(白芍藥)A + 숙지황(熟地黃)A | 455 | 0.011 | 0.0043 | 0.0063 |
| 백작약(白芍藥)A + 천궁(川芎)A | 654 | 0.0092 | 0.0043 | 0.0053 |

### 원지탕(遠志湯) (P0016653) -> 심허(心虛)

P(e) = 0.0014

| herbs | dose_share | n | p_e |
|---|---|---|---|
| 감초(甘草)A | 0.046 | 5656 | 0.0014 |
| 당귀(當歸)A | 0.138 | 2975 | 0.0024 |
| 맥문동(麥門冬)A | 0.138 | 949 | 0.0095 |
| 백복신(白茯神)A | 0.064 | 100 | 0.03 |
| 산조인(酸棗仁)A | 0.138 | 236 | 0.0127 |
| 석곡(石斛)A | 0.138 | 142 | 0.0 |
| 원지(遠志)A | 0.138 | 353 | 0.017 |
| 인삼(人蔘)A | 0.064 | 2963 | 0.0037 |
| 황기(黃芪)A | 0.138 | 1161 | 0.0026 |

| herbs | n | p_e | p_e_first | p_e_second |
|---|---|---|---|---|
| 백복신(白茯神)A + 원지(遠志)A | 52 | 0.0577 | 0.03 | 0.017 |
| 백복신(白茯神)A + 산조인(酸棗仁)A | 48 | 0.0417 | 0.03 | 0.0127 |
| 백복신(白茯神)A + 황기(黃芪)A | 27 | 0.037 | 0.03 | 0.0026 |

### 가미지황탕2(加味地黃湯2)A (P0017918) -> 당뇨병(糖尿病)

P(e) = 0.0013

| herbs | dose_share | n | p_e |
|---|---|---|---|
| 누로(漏蘆)A | 0.286 | 17 | 0.0 |
| 목단피(牧丹皮)A | 0.086 | 387 | 0.0181 |
| 백복령(白茯苓) | 0.086 | 1530 | 0.0078 |
| 산수유(山茱萸) | 0.114 | 276 | 0.0435 |
| 산약(山藥)A | 0.114 | 491 | 0.0285 |
| 숙지황(熟地黃)A | 0.229 | 1061 | 0.0141 |
| 택사(澤瀉)A | 0.086 | 738 | 0.0122 |

| herbs | n | p_e | p_e_first | p_e_second |
|---|---|---|---|---|
| 숙지황(熟地黃)A + 택사(澤瀉)A | 113 | 0.0796 | 0.0141 | 0.0122 |
| 산약(山藥)A + 택사(澤瀉)A | 103 | 0.0777 | 0.0285 | 0.0122 |
| 목단피(牧丹皮)A + 산약(山藥)A | 91 | 0.0769 | 0.0181 | 0.0285 |

