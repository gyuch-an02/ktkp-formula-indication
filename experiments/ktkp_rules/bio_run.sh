#!/usr/bin/env bash
# PILOT. Biological question (README section 9): do documented formula indications follow the herbs' targets on the human interactome,
# and is there molecular combination beyond the best single herb? Needs the KTKP tables (run.sh) and the local raw data under data/raw (no network, no LLM).
# At most BIO_THREADS (default 4) threads. Python runs in isolated mode (-I) because it reads downloaded data.
set -euo pipefail
cd "$(dirname "$0")"
PY=/data3/newhome/gyuch_an02/stemma-ranking/.venv/bin/python
export BIO_THREADS=${BIO_THREADS:-4} STEP3_THREADS=${BIO_THREADS:-4}
mkdir -p results/bio/_work
$PY -I bio_network.py base       # label-free tables of the analysis set through step3_models (spl, fam_id) ~ 1 min
$PY -I bio_network.py map        # name mapping, coverage per split, representativeness
$PY -I bio_network.py prox       # herb and union z, 3 seeds x 2 interactomes ~ 15 min
$PY -I bio_network.py validate   # the proximity code against Gan 2023 S8 and S5-1 ~ 5 min
BIO_RCOMB=${BIO_RCOMB:-20} $PY -I bio_network.py combo   # size-matched combination null, herb-pair separation, herb-size variants ~ 1-2 h
$PY -I bio_network.py tests      # T1-T3 (train and test, scored once)
$PY -I bio_network.py t4         # T4: proximity as a feature of the step-3 logistic regression and LightGBM
$PY -I bio_network.py b1         # B1 (added after review, round 1): herb-level positive control, herbs as bootstrap units, seconds
$PY -I bio_network.py b2         # B2: formulas ranked within each symptom (SID), size-adjusted best-herb z, train and test, ~4 min
$PY -I bio_network.py m1         # M1 (added after the B1/B2 nulls, round 1): molecular indication transfer between herb-disjoint formulas, herb-target-shuffle null, ~1 h
$PY -I bio_network.py m3         # M3: herb level, stratified Mantel permutation test, ~10 min
$PY -I bio_network.py m2         # M2: the M1 score as one feature of the step-3 model B (LR and LightGBM, 3 seeds), ~30 min
$PY -I bio_network.py holm       # Holm over the four primary claims of 9.8 (M1, M2 LR, M2 LightGBM, M3)
$PY -I bio_network.py selftest
$PY -I bio_network.py report     # results/bio/summary.md and README section 9, from the TSVs
$PY -I bio_network.py plots      # results/bio/fig_bio_main.png (not committed before the PI approves figures)
