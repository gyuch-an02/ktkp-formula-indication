#!/usr/bin/env bash
# Record support, Part B (2026-11-22; rules in results/record_support/README.md): learning curves on seed 0, folds 0-4 (Task 1
# set a, Task 2; arms M0, M1k, M2, M4k; fitting lineages subsampled to 10%, 25%, 50% -> results/outer_cv_frac/<f>,
# results/task2_frac/<f>), the default reproduction of seed 0 fold 0 of both tasks (knobs unset, into LOGDIR/default_t*), then
# the per-fraction reports, the combined report (record_support.py --curves) and the default check (--default-check).
#   bash record_support_run.sh LOGDIR [parallel jobs, default 16]
set -u
K=$(cd "$(dirname "$0")" && pwd)                      # this checkout
export PY=${PY:-python}                              # interpreter: export PY before calling
export D=${1:?log directory}
export STEP3_DEVICE=cpu STEP3_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE
export CUDA_VISIBLE_DEVICES= CUDA_DEVICE_ORDER=PCI_BUS_ID
unset OUTER_CV_FITFRAC TASK2_FITFRAC OUTER_CV_ARMS TASK2_ARMS OUTER_CV_OUT TASK2_OUT KTKP_SPLIT KTKP_TABLES
case "$D$PY" in *" "*) echo "log directory and interpreter paths must not contain spaces" >&2; exit 2;; esac
cd "$K" && mkdir -p "$D" || exit 1
step() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $D/progress.log; }
job() { name=$1; shift; env "$@" > $D/$name.log 2>&1 && step "done $name" || step "FAILED $name"; }
export -f job step
step start
L0=$(wc -l < $D/progress.log)                  # this run starts at line L0 (the log appends across runs)
ARMS=M0,M1k,M2,M4k
{                                              # Task 1 first: the longer jobs
  echo "default_t1 OUTER_CV_OUT=$D/default_t1 $PY outer_cv.py --seed 0 --fold 0"
  for f in 0.5 0.25 0.1; do for k in 0 1 2 3 4; do
    echo "t1_${f}_f$k OUTER_CV_FITFRAC=$f OUTER_CV_OUT=outer_cv_frac/$f OUTER_CV_ARMS=$ARMS $PY outer_cv.py --seed 0 --fold $k --sets a"
  done; done
  echo "default_t2 TASK2_OUT=$D/default_t2 $PY task2_formula.py --seed 0 --fold 0"
  for f in 0.5 0.25 0.1; do for k in 0 1 2 3 4; do
    echo "t2_${f}_f$k TASK2_FITFRAC=$f TASK2_OUT=task2_frac/$f TASK2_ARMS=$ARMS $PY task2_formula.py --seed 0 --fold $k"
  done; done
} | xargs -P ${2:-16} -L 1 bash -c 'job "$@"' _ || { step "FAILED dispatch (xargs exit $?)"; exit 1; }   # stop before the reports
step "runs finished; reports"
for f in 0.1 0.25 0.5; do
  OUTER_CV_OUT=outer_cv_frac/$f $PY outer_cv.py > $D/report_t1_$f.log 2>&1 || step "FAILED report t1 $f"
  TASK2_OUT=task2_frac/$f $PY task2_formula.py > $D/report_t2_$f.log 2>&1 || step "FAILED report t2 $f"
done
$PY record_support.py --curves > $D/curves.log 2>&1 || step "FAILED curves"
$PY record_support.py --default-check $D/default_t1 $D/default_t2 > $D/default_check.log 2>&1 || step "FAILED default check"
if tail -n +$L0 $D/progress.log | grep -q FAILED; then step "finished with failures"; exit 1; fi   # non-zero exit on any failed job or report
step "all done"
