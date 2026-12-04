#!/usr/bin/env bash
# README section 11: interpretable rules. R1 dose role (conditional logistic regression), R2 herb pairs beyond single herbs, R3 therapeutic categories (IPC A61P).
# Needs the KTKP tables (run.sh), the step-3 module (imported read-only) and the disease XML under data/ktkp_api/dis. CPU only; RULES_THREADS (default 4) threads per stage.
# Order: ipc -> report --design (declared claims, committed before any test scoring) -> selftest -> r1, r2, r3 (parallel) -> report.
set -euo pipefail
cd "$(dirname "$0")"
PY=/data3/newhome/gyuch_an02/stemma-ranking/.venv/bin/python
export RULES_THREADS=${RULES_THREADS:-4}
mkdir -p results/rules/_work
$PY -I rules_tests.py ipc                      # results/rules/dis_ipc.tsv, ipc_summary.tsv (seconds)
$PY -I rules_tests.py report --design          # README section 11 design and declared claims; PROGRESS.txt
$PY -I rules_tests.py selftest                 # ~3 min
for st in r1 r2 r3; do
  $PY -I rules_tests.py $st > results/rules/_work/log_$st.txt 2>&1 &
  eval "pid_$st=$!"
done
wait $pid_r1; wait $pid_r2; wait $pid_r3
$PY -I rules_tests.py report                   # results/rules/summary.md and README section 11 from the TSVs
