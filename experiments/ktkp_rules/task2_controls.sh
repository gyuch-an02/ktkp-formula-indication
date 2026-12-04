#!/usr/bin/env bash
# Task 2 controls (2026-11-22): permuted-monograph negative control (3 seeds x 5 folds -> results/task2_permuted; the permuted
# tables of t1_controls.py, given as TABLES) and one-at-a-time sensitivity of the hand-set constants (seed 0 x 5 folds ->
# results/task2_sens/<variant>); then the reports (task2_formula.py per variant, task2_controls.py).
#   bash task2_controls.sh LOGDIR TABLES [parallel jobs, default 8]
set -u
K=$(cd "$(dirname "$0")" && pwd)                      # this checkout
export PY=${PY:-python}                              # interpreter: export PY before calling
export D=${1:?log directory} TABLES=${2:?permuted tables directory}
export STEP3_DEVICE=cpu STEP3_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE
export CUDA_VISIBLE_DEVICES= CUDA_DEVICE_ORDER=PCI_BUS_ID
unset TASK2_SMOKE TASK2_OUT TASK2_ARMS TASK2_MINSUP TASK2_KNN TASK2_NNEG KTKP_TABLES KTKP_SPLIT
case "$D$PY$TABLES" in *" "*) echo "log directory, interpreter and table paths must not contain spaces" >&2; exit 2;; esac
cd "$K" && mkdir -p "$D" || exit 1                # the checkout path may contain spaces
step() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $D/progress.log; }
job() { name=$1; shift; env "$@" > $D/$name.log 2>&1 && step "done $name" || step "FAILED $name"; }
export -f job step
step "start controls"
L0=$(wc -l < $D/progress.log)                  # this run starts at line L0 (the log appends across runs)
SA=TASK2_ARMS=M2,M4,M4k,M7
{
  for s in 0 1 2; do for f in 0 1 2 3 4; do
    echo "perm_s${s}_f$f KTKP_TABLES=$TABLES TASK2_OUT=task2_permuted TASK2_ARMS=M0,M1,M1k,M2,M4,M4k $PY task2_formula.py --seed $s --fold $f"
  done; done
  for f in 0 1 2 3 4; do
    for m in 3 10; do echo "minsup${m}_f$f TASK2_MINSUP=$m TASK2_OUT=task2_sens/minsup$m $SA $PY task2_formula.py --seed 0 --fold $f"; done
    for k in 10 50; do echo "knn${k}_f$f TASK2_KNN=$k TASK2_OUT=task2_sens/knn$k $SA $PY task2_formula.py --seed 0 --fold $f"; done
    for n in 50 300; do echo "nneg${n}_f$f TASK2_NNEG=$n TASK2_OUT=task2_sens/nneg$n $SA $PY task2_formula.py --seed 0 --fold $f"; done
  done
} | xargs -P ${3:-8} -L 1 bash -c 'job "$@"' _ || { step "FAILED dispatch (xargs exit $?)"; exit 1; }   # stop before the reports
step "control runs finished; reports"
for v in minsup3 minsup10 knn10 knn50 nneg50 nneg300; do
  TASK2_OUT=task2_sens/$v $PY task2_formula.py > $D/report_$v.log 2>&1 || step "FAILED report $v"
done
$PY task2_controls.py > $D/report_controls.log 2>&1 && step "done controls report" || step "FAILED controls report"
if tail -n +$L0 $D/progress.log | grep -q FAILED; then step "finished with failures"; exit 1; fi   # non-zero exit on any failed job or report
step "all done"
