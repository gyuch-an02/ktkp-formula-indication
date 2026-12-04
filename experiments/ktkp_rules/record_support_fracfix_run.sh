#!/usr/bin/env bash
# Fixed-candidate learning curve (2026-11-22; rules in results/record_support/README.md, "Part C"): seeds 0-2, folds 0-4,
# Task 1 set a and Task 2, arms M0, M1k, M2, M4k; fitting lineages subsampled to 10, 25, 50, 100% (OUTER_CV_FITFRAC,
# TASK2_FITFRAC) with the candidates of the 10% sample at every fraction (OUTER_CV_CANDFRAC = TASK2_CANDFRAC = 0.1)
# -> results/outer_cv_fracfix/<f>, results/task2_fracfix/<f>; the default reproduction of seed 0 fold 0 of both tasks (knobs
# unset, into LOGDIR/default_t*); then the per-fraction reports, the combined report and identity check
# (record_support_fracfix.py), the default check and the test (test_record_support_fracfix.py).
#   bash record_support_fracfix_run.sh LOGDIR [parallel jobs, default 16]
set -u
K=$(cd "$(dirname "$0")" && pwd)                      # this checkout
export PY=${PY:-python}                              # interpreter: export PY before calling
export D=${1:?log directory}
export STEP3_DEVICE=cpu STEP3_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE
export CUDA_VISIBLE_DEVICES= CUDA_DEVICE_ORDER=PCI_BUS_ID
unset OUTER_CV_FITFRAC TASK2_FITFRAC OUTER_CV_CANDFRAC TASK2_CANDFRAC OUTER_CV_ARMS TASK2_ARMS OUTER_CV_OUT TASK2_OUT KTKP_SPLIT KTKP_TABLES
case "$D$PY" in *" "*) echo "log directory and interpreter paths must not contain spaces" >&2; exit 2;; esac
cd "$K" && mkdir -p "$D" || exit 1
step() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $D/progress.log; }
job() { name=$1; shift; env "$@" > $D/$name.log 2>&1 && step "done $name" || step "FAILED $name"; }
export -f job step
step start
L0=$(wc -l < $D/progress.log)                  # this run starts at line L0 (the log appends across runs)
ARMS=M0,M1k,M2,M4k
t1() { echo "t1_${1}_s${2}_f$3 OUTER_CV_FITFRAC=$1 OUTER_CV_CANDFRAC=0.1 OUTER_CV_OUT=outer_cv_fracfix/$1 OUTER_CV_ARMS=$ARMS $PY outer_cv.py --seed $2 --fold $3 --sets a"; }
t2() { echo "t2_${1}_s${2}_f$3 TASK2_FITFRAC=$1 TASK2_CANDFRAC=0.1 TASK2_OUT=task2_fracfix/$1 TASK2_ARMS=$ARMS $PY task2_formula.py --seed $2 --fold $3"; }
{                                              # canaries (10%, seed 0, fold 0) and the default refits first, then the longer jobs
  t1 0.1 0 0; t2 0.1 0 0
  echo "default_t1 OUTER_CV_OUT=$D/default_t1 $PY outer_cv.py --seed 0 --fold 0 --sets a"
  echo "default_t2 TASK2_OUT=$D/default_t2 $PY task2_formula.py --seed 0 --fold 0"
  for f in 1.0 0.5 0.25 0.1; do for s in 0 1 2; do for k in 0 1 2 3 4; do
    [ "$f$s$k" = 0.100 ] || { t1 $f $s $k; t2 $f $s $k; }
  done; done; done
} | xargs -P ${2:-16} -L 1 bash -c 'job "$@"' _ || { step "FAILED dispatch (xargs exit $?)"; exit 1; }   # stop before the reports
step "runs finished; reports"
for f in 0.1 0.25 0.5 1.0; do
  OUTER_CV_OUT=outer_cv_fracfix/$f $PY outer_cv.py > $D/report_t1_$f.log 2>&1 || step "FAILED report t1 $f"
  TASK2_OUT=task2_fracfix/$f $PY task2_formula.py > $D/report_t2_$f.log 2>&1 || step "FAILED report t2 $f"
done
$PY record_support_fracfix.py > $D/fracfix.log 2>&1 || step "FAILED fracfix report"
$PY record_support_fracfix.py --default-check $D/default_t1 $D/default_t2 > $D/default_check.log 2>&1 || step "FAILED default check"
$PY test_record_support_fracfix.py > $D/test.log 2>&1 || step "FAILED test"
if tail -n +$L0 $D/progress.log | grep -q FAILED; then step "finished with failures"; exit 1; fi   # non-zero exit on any failed job or report
step "all done"
