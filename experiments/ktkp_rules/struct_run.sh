#!/usr/bin/env bash
# Structure source S (PROTOCOL.md, 2026-11-22 night): Task 1 (set a) and Task 2 on the 15 CV splits and the 3 test-lineage splits,
# arms M0, M4, M7 (refitted: they must equal the saved runs) and M0+S, M4+S, M7+S; then the reports and struct_report.py.
# Output: results/outer_cv_struct, results/task2_struct. Splits with a done marker are skipped (as in outer_cv.py / task2_formula.py).
# Usage: PY=<model interpreter> bash struct_run.sh <log dir> [parallel jobs, default 12]
set -u
cd "$(dirname "$0")"
LOG=$1; NJ=${2:-12}
: "${PY:?set PY to the model interpreter}"
mkdir -p "$LOG"
export PY LOG
export STEP3_DEVICE=cpu STEP3_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE
export CUDA_VISIBLE_DEVICES= CUDA_DEVICE_ORDER=PCI_BUS_ID KTKP_STRUCT=1
export OUTER_CV_OUT=outer_cv_struct TASK2_OUT=task2_struct
export OUTER_CV_ARMS=M0,M4,M7,M0+S,M4+S,M7+S TASK2_ARMS=M0,M4,M7,M0+S,M4+S,M7+S
{ for s in 0 1 2; do echo "outer_cv.py --seed $s --fold test --sets a"; done
  for s in 0 1 2; do for f in 0 1 2 3 4; do echo "outer_cv.py --seed $s --fold $f --sets a"; done; done
  for s in 0 1 2; do echo "task2_formula.py --seed $s --fold test"; for f in 0 1 2 3 4; do echo "task2_formula.py --seed $s --fold $f"; done; done
} > "$LOG/jobs.txt"
job() {
  local tag; tag=$(echo "$*" | tr ' ' '_' | tr -d '-')
  echo "$(date '+%F %T') start $*" >> "$LOG/progress.log"
  if "$PY" "$@" > "$LOG/$tag.log" 2>&1; then echo "$(date '+%F %T') done $*" >> "$LOG/progress.log"
  else echo "$(date '+%F %T') FAILED $*" >> "$LOG/progress.log"; fi
}
export -f job
xargs -P "$NJ" -L 1 bash -c 'job "$@"' _ < "$LOG/jobs.txt"
if grep -q FAILED "$LOG/progress.log"; then echo "a split failed; reports not run" >> "$LOG/progress.log"; exit 1; fi
for cmd in "outer_cv.py" "outer_cv.py --test" "task2_formula.py" "task2_formula.py --test" "struct_report.py"; do
  job $cmd
done
! grep -q FAILED "$LOG/progress.log"
