#!/usr/bin/env bash
# phylogenetic-signal study (README 12): taxonomy, PH1, PH2. CPU only. usage: bash phylo_run.sh [declare|score]
# declare: inputs, taxonomy, report (declarations only).  score: PH1 and PH2 (parallel train CV, real scores, shuffled-taxonomy nulls), report, selftest.
set -euo pipefail
cd "$(dirname "$0")"
PY=/data3/newhome/gyuch_an02/stemma-ranking/.venv/bin/python
export PHYLO_THREADS=${PHYLO_THREADS:-3}
L=results/phylo
mkdir -p $L/_work
if [ "${1:-score}" = declare ]; then
  $PY phylo_tests.py inputs; $PY phylo_tests.py tax; $PY phylo_tests.py report
  exit 0
fi
$PY phylo_tests.py ph1 > $L/_work/log_ph1.txt 2>&1 &
P1=$!
pids=()
for w in genus family family_gd comp_pop comp_any; do $PY phylo_tests.py ph2cv $w > $L/_work/log_cv_$w.txt 2>&1 & pids+=($!); done
wait "${pids[@]}"
pids=()
$PY phylo_tests.py ph2real > $L/_work/log_real.txt 2>&1 & pids+=($!)
for w in genus family family_gd; do for s in 0 1 2; do $PY phylo_tests.py ph2null $w $s > $L/_work/log_null_${w}_$s.txt 2>&1 & pids+=($!); done; done
wait "${pids[@]}"
wait $P1
{ $PY phylo_tests.py ph1book; $PY phylo_tests.py ph2; $PY phylo_tests.py report; $PY phylo_tests.py selftest; } > $L/_work/log_final.txt 2>&1
