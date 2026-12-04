#!/usr/bin/env bash
# Task 1 controls (2026-11-22): default reproduction of one saved split (seed 0 fold 0 set a into the log dir), permuted-monograph
# negative control (3 seeds x 5 folds, set a -> results/outer_cv_permuted), one-at-a-time sensitivity of the hand-set constants
# (seed 0 x 5 folds, set a -> results/outer_cv_sens/<variant>), cross-fitting test; then the reports (t1_controls.py report).
#   bash t1_controls.sh LOGDIR [parallel jobs, default 10]; the permuted tables go to LOGDIR/tables_permuted (task2_controls.sh reuses them)
set -u
K=$(cd "$(dirname "$0")" && pwd)                      # this checkout
export PY=${PY:-python}                              # interpreter: export PY before calling
export D=${1:?log directory}
export STEP3_DEVICE=cpu STEP3_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE
export CUDA_VISIBLE_DEVICES= CUDA_DEVICE_ORDER=PCI_BUS_ID
case "$D$PY" in *" "*) echo "log directory, interpreter and table paths must not contain spaces" >&2; exit 2;; esac
cd "$K" && mkdir -p "$D" || exit 1                # the checkout path may contain spaces
step() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $D/progress.log; }
job() { name=$1; shift; env "$@" > $D/$name.log 2>&1 && step "done $name" || step "FAILED $name"; }
export -f job step
step start
L0=$(wc -l < $D/progress.log)                  # this run starts at line L0 (the log appends across runs)
$PY t1_controls.py tables $D/tables_permuted > $D/tables.log 2>&1 || { step "FAILED tables"; exit 1; }
A="--sets a"; SA=OUTER_CV_ARMS=M0,M2,M4,M4k,M7
{
  echo "default_s0_f0 OUTER_CV_OUT=$D/default $PY outer_cv.py --seed 0 --fold 0 $A"
  echo "crossfit $PY test_outer_cv_crossfit.py"
  for s in 0 1 2; do for f in 0 1 2 3 4; do
    echo "perm_s${s}_f$f KTKP_TABLES=$D/tables_permuted OUTER_CV_OUT=outer_cv_permuted OUTER_CV_ARMS=M0,M1,M1k,M2,M4,M4k $PY outer_cv.py --seed $s --fold $f $A"
  done; done
  for f in 0 1 2 3 4; do
    echo "minsup3_f$f KTKP_MIN_VOCAB=3 OUTER_CV_MINSUP=3 OUTER_CV_OUT=outer_cv_sens/minsup3 $SA $PY outer_cv.py --seed 0 --fold $f $A"
    echo "minsup10_f$f OUTER_CV_MINSUP=10 OUTER_CV_OUT=outer_cv_sens/minsup10 $SA $PY outer_cv.py --seed 0 --fold $f $A"
    for k in 10 50; do echo "knn${k}_f$f KTKP_KNN=$k OUTER_CV_OUT=outer_cv_sens/knn$k $SA $PY outer_cv.py --seed 0 --fold $f $A"; done
    for n in 50 300; do echo "nneg${n}_f$f OUTER_CV_NNEG=$n OUTER_CV_OUT=outer_cv_sens/nneg$n $SA $PY outer_cv.py --seed 0 --fold $f $A"; done
  done
} | xargs -P ${2:-10} -L 1 bash -c 'job "$@"' _ || { step "FAILED dispatch (xargs exit $?)"; exit 1; }   # stop before the reports
step "runs finished; reports"
OUTER_CV_OUT=outer_cv_permuted $PY outer_cv.py > $D/report_perm.log 2>&1 || step "FAILED report permuted"
for v in minsup3 minsup10 knn10 knn50 nneg50 nneg300; do OUTER_CV_OUT=outer_cv_sens/$v $PY outer_cv.py > $D/report_$v.log 2>&1 || step "FAILED report $v"; done
$PY t1_controls.py report > $D/report_controls.log 2>&1 || step "FAILED controls report"
if tail -n +$L0 $D/progress.log | grep -q FAILED; then step "finished with failures"; exit 1; fi   # non-zero exit on any failed job or report
step "all done"
