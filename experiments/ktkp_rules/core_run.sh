#!/usr/bin/env bash
# Steps 2-3 of the simplified README 13 design: core comparison (3 seeds + threshold sensitivity + dense check), then the
# power analysis (planted pair effects; OR x share of identifiable terms x 20 replicates). Logs: results/additivity/_work.
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/data3/newhome/gyuch_an02/stemma-ranking/.venv/bin/python; W=results/additivity/_work; mkdir -p $W/power
fail() { echo "$(date +%H:%M) $*" >> $W/failed.txt; }
if [ "${1:-all}" != power ]; then
  for s in 0 1 2; do $PY core.py $s > $W/log_core_m5_l5_s$s.txt 2>&1 || fail "core seed $s"; done
  for m in 3 10; do CORE_M=$m $PY core.py 0 > $W/log_core_m${m}_l5_s0.txt 2>&1 || fail "core M $m"; done
  for l in 3 10; do CORE_L=$l $PY core.py 0 > $W/log_core_m5_l${l}_s0.txt 2>&1 || fail "core L $l"; done
  CORE_DENSE=5 CORE_L=10 $PY core.py 0 > $W/log_core_m5_l10_s0_dense5.txt 2>&1 || fail "core dense"
  echo "$(date +%H:%M) core done" >> $W/progress.txt
fi
CA=$($PY -c "import pickle; print(pickle.load(open('$W/core_m5_l5_s0.pkl','rb'))['CA'])")
for r in $(seq 0 19); do for f in 0.03 0.1 0.3; do for o in 1.5 2 3 5; do echo "$o,$f,$r"; done; done; done |
  xargs -P 4 -I{} sh -c "CORE_PLANT={} CORE_FIXC=$CA CORE_JOBS=12 $PY core.py 0 > $W/power/log_{}.txt 2>&1 || echo \"\$(date +%H:%M) plant {}\" >> $W/failed.txt"
echo "$(date +%H:%M) power done" >> $W/progress.txt
