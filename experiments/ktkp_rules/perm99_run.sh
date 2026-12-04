#!/usr/bin/env bash
# Repeated permutation test of the monograph reassignment control (perm99.py, PROTOCOL.md 2026-11-23): permutations 1..N of the
# herb -> monograph assignment (seed 20261122 + k), M4k refitted on the five seed-0 folds of Task 1 (outer_cv.py set a) and Task 2
# (task2_formula.py); permutation 1 also refits M2 (identity check against the saved values); a true-tables refit of M4k on seed 0
# fold 0 checks that a refit reproduces the saved values (m4k_reproduction.tsv). Jobs are queued by permutation, both tasks
# together, so a partial run holds the first K permutations. The tables and runs of permutation k live in SCRATCH/p<k> and are
# deleted once perm99.py collect has stored the per-formula M4k values (results/{outer_cv,task2}_perm99/perm/p<kkk>.tsv.gz).
# Resumable: collected permutations are skipped and finished folds of an uncollected one are not rerun. Ends with perm99.py report.
#   bash perm99_run.sh LOGDIR SCRATCH [parallel jobs, default 12] [last permutation N, default 99]
set -u
export K=$(cd "$(dirname "$0")" && pwd)               # this checkout
export PY=${PY:-python}                              # interpreter: export PY before calling
export D=${1:?log directory} SCR=${2:?scratch directory}
J=${3:-12} N=${4:-99}
export STEP3_DEVICE=cpu STEP3_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE
export CUDA_VISIBLE_DEVICES= CUDA_DEVICE_ORDER=PCI_BUS_ID
unset OUTER_CV_OUT OUTER_CV_ARMS OUTER_CV_MINSUP OUTER_CV_NNEG OUTER_CV_SMOKE OUTER_CV_FITFRAC OUTER_CV_CANDFRAC \
      TASK2_SMOKE TASK2_OUT TASK2_ARMS TASK2_MINSUP TASK2_KNN TASK2_NNEG TASK2_FITFRAC TASK2_CANDFRAC \
      KTKP_TABLES KTKP_SPLIT KTKP_KNN KTKP_MIN_VOCAB KTKP_STRUCT STEP3_OUT
case "$D$PY$SCR" in *" "*) echo "log directory, interpreter and scratch paths must not contain spaces" >&2; exit 2;; esac
cd "$K" && mkdir -p "$D" "$SCR" || exit 1
step() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $D/progress.log; }
wdir() { [ $1 = 0 ] && echo $SCR/repro || echo $SCR/p$1; }      # permutation 0 = the true tables (reproduction check)
marker() { [ $2 = t1 ] && echo $(wdir $1)/t1/_work/s0_f$3/a.json || echo $(wdir $1)/t2/_work/s0_f$3/done.json; }
collected() { local n=$(printf %03d $1); [ -e results/outer_cv_perm99/perm/p$n.tsv.gz ] && [ -e results/task2_perm99/perm/p$n.tsv.gz ]; }
tables() {   # permuted tables of permutation $1, written once (under the permutation's lock)
  ( flock 9
    [ -e $SCR/p$1/tables/.done ] && exit 0
    $PY perm99.py tables $1 $SCR/p$1/tables > $D/tables_p$1.log 2>&1 && touch $SCR/p$1/tables/.done
  ) 9> $SCR/p$1.lock
}
finish() {   # once all ten folds of permutation $1 are done: collect, then delete its scratch (once, under its lock)
  ( flock 9
    collected $1 && exit 0
    for t in t1 t2; do for f in 0 1 2 3 4; do [ -e $(marker $1 $t $f) ] || exit 0; done; done
    $PY perm99.py collect $1 $SCR/p$1 > $D/collect_p$1.log 2>&1 || { step "FAILED collect p$1"; exit 1; }
    rm -rf $SCR/p$1 && step "collected p$1"
  ) 9> $SCR/p$1.lock
}
job() {   # permutation k (0: true tables, fold 0), task t1 | t2, fold f
  k=$1 t=$2 f=$3 W=$(wdir $1) tabs= arms=M4k
  if [ $k != 0 ]; then
    tables $k || { step "FAILED tables p$k"; return; }
    tabs=KTKP_TABLES=$W/tables
    [ $k = 1 ] && arms=M2,M4k
  fi
  if [ $t = t1 ]; then cmd="OUTER_CV_OUT=$W/t1 OUTER_CV_ARMS=$arms $PY outer_cv.py --seed 0 --fold $f --sets a"
  else cmd="TASK2_OUT=$W/t2 TASK2_ARMS=$arms $PY task2_formula.py --seed 0 --fold $f"; fi
  env $tabs $cmd > $D/p${k}_${t}_f$f.log 2>&1 && step "done p$k $t f$f" || { step "FAILED p$k $t f$f"; return; }
  [ $k = 0 ] || finish $k
}
export -f step wdir marker collected tables finish job
step "start (permutations 1..$N, $J jobs)"
L0=$(wc -l < $D/progress.log)                  # this run starts at line L0 (the log appends across runs)
for k in $(seq 1 $N); do [ -d $SCR/p$k ] && finish $k; done            # permutations finished but not collected by an earlier run
{
  [ -e results/task2_perm99/m4k_reproduction.tsv ] || for t in t1 t2; do [ -e $(marker 0 $t 0) ] || echo "0 $t 0"; done
  for k in $(seq 1 $N); do
    collected $k && continue
    for t in t1 t2; do for f in 0 1 2 3 4; do [ -e $(marker $k $t $f) ] || echo "$k $t $f"; done; done
  done
} | xargs -P $J -L 1 bash -c 'job "$@"' _ || { step "FAILED dispatch (xargs exit $?)"; exit 1; }
for k in $(seq 1 $N); do [ -d $SCR/p$k ] && finish $k; done
rm -f $SCR/p*.lock
if [ ! -e results/task2_perm99/m4k_reproduction.tsv ] && [ -e $(marker 0 t1 0) ] && [ -e $(marker 0 t2 0) ]; then
  $PY perm99.py repro $SCR/repro > $D/repro.log 2>&1 && rm -rf $SCR/repro && step "done reproduction check" || step "FAILED reproduction check"
fi
$PY perm99.py report > $D/report.log 2>&1 && step "done report" || step "FAILED report"
if tail -n +$L0 $D/progress.log | grep -q FAILED; then step "finished with failures"; exit 1; fi
step "all done"
