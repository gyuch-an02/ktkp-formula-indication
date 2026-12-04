#!/usr/bin/env bash
# The single driver of the study (DESIGN.md section 10; decisions D27, D28). Stages in order:
#   manifest   raw KTKP files against the tracked sha256 manifest
#   tables     build_tables.py, lineage_split.py checks
#   chemistry  map_pubchem.py build (offline, from the PubChem cache), struct_bits.py (.venv-chem), map_gbif.py build (offline, from the GBIF cache: block H4)
#   tests      every test file and map_gbif.py selftest; any failure stops the run (the gate)
#   (every stage below that fits or reports Task 1 also runs it at the IPC label level, DESIGN 6-4: simple_run.py / simple_report.py --ipc,
#   results/simple_t1_ipc; no match-rule run and no SHAP at that level)
#   tune       the equal-budget tuning (DESIGN 6-1): every model of the main match rule (Task 1: M1, 35 models; Task 2: M2, 10) on CV seed 0 fold 0, one
#              fit per configuration of simple_run.TUNE_GRID (feature_fraction x min_data_in_leaf x lambda_l2: 8; a smoke run: the
#              default and one other), the training rule (early stopping, patience 100, cap 10,000); then one job per task that chooses the configuration of each model (the best stopping
#              measure at the best round; the dose regression on its L2) and writes results/simple_t<T>/tuning.tsv. Every fit of the
#              stages after it uses its model's chosen configuration
#   fits       every model of every split (Task 1 and 2; CV seeds 0-2 x folds 0-4 and test x seeds 0-2; the match-rule
#              sensitivity B1, B2), then one job per split that assembles its tables; the fits of CV seed 0 fold 0 (main match rule)
#              also record the learning curves by boosting round inside the fit (curves/<model>.tsv; DESIGN 6-1; that fit is trained for max(1,000, the rounds the patience-100 rule trains) rounds, never beyond the cap, and kept at the patience-100 round), there is no stage of its own
#   sensitivity  100-round fixed refits of B2, B3, B3+H+R+C (CV seed 0, both tasks)
#   rule       simple_report.py --rule: the permutation groups from the CV contrast table (DESIGN 6-1)
#   perms      99 permutations per selected group on CV seed 0 (I always)
#   report     simple_report.py (the tables and the learning-curve figures)
#   shap       simple_shap.py per split (Task 1 also the auxiliary raw-structure model B3+H+R+C-raw), then its report
#   summary    simple_summary.py -> results/simple_report.md
# The network stages (collect.py, map_pubchem.py fetch, map_gbif.py fetch) stay outside: their caches are inputs frozen by the manifest.
# Before anything runs the driver clears the environment variables the modules read, and it refuses to start when an output
# folder of the run is not empty (a run is never resumed or mixed with another). Every process it starts records in its stamp the
# sha256 of every repository file it loaded, this script among them (KTKP_DRIVER), next to the inputs, libraries and environment.
# After the fits, the sensitivity stage, the permutations, the report and SHAP it checks that all outputs of the stage carry one
# stamp and that what the stamp recorded still equals the files and environment now (provenance.require_accepted); a commit that
# changes none of those files does not matter. One log: results/run_all.log.
#   bash run_all.sh [--dry-run | --smoke] [J]
# --dry-run prints the stages and commands and runs nothing. --smoke goes through every stage on the smoke split set, CV seed 0
# fold 0 of both tasks (the tuning on 2 configurations, every model, the match-rule runs, the fixed-round refits, 2 permutations per group, the report,
# SHAP and the summary on those splits; no test split, and the match-rule tests and the slow fold tests of the gate are left out), on
# a dirty tree (the stamps then say not clean; a main run never reuses them). Its tables say so: simple_report.py, simple_shap.py and
# simple_summary.py are started with --smoke and cover only that split set (simple_report.set_plan); a main run needs every split.
# J = jobs at once (default 14; every model job uses 3 threads).
# Output root: RES (default results) is where the run writes everything it produces (simple_t1, simple_t2, the match-rule runs,
# simple_shap, simple_report.md, run_all.log); it is exported to the programs as KTKP_RESULTS. A smoke run can write outside the
# repository: RES=/some/folder bash run_all.sh --smoke. The inputs under results/ (the structure and taxonomy tables) are read from the
# repository whatever RES says, and the tables, mappings and bits the first stages rebuild are written where they always are.
# A main run starts only on a clean tree: no change or untracked file in the paths of provenance.CODE (provenance.dirty()).
# One run at a time: the first stages rebuild data/ktkp_api/tables, structure_mapping, structure_bits and taxonomy_mapping in place and the fits read them, so
# a run (smoke runs included) takes an exclusive lock on data/ktkp_api/.run_all.lock for its whole life and a second one refuses to start
# while the first holds it (N-CP-05). A dry run takes no lock.
# Environment (for the tests of this script): RES, PY, CHEM (the interpreters), LOCK (the lock file).
set -u
cd "$(dirname "$0")" || exit 1
MODE=run
J=14
for a in "$@"; do
  case $a in
    --dry-run) MODE=dry ;;
    --smoke) MODE=smoke ;;
    [0-9]*) J=$a ;;
    *) echo "usage: bash run_all.sh [--dry-run | --smoke] [J]" >&2; exit 2 ;;
  esac
done
RES=${RES:-results}
PY=${PY:-/data3/newhome/gyuch_an02/stemma-ranking/.venv/bin/python}
CHEM=${CHEM:-/data3/newhome/gyuch_an02/stemma/.venv-chem/bin/python}
LOG=$RES/run_all.log
SMOKE=; [ $MODE = smoke ] && SMOKE=--smoke
NPERM=99; PERM_STEP=11; FOLDS="0 1 2 3 4"  # permutations per group; jobs of PERM_STEP permutations (9 jobs of 11 per fold); CV folds
CONFIGS="0 1 2 3 4 5 6 7"                                 # the configurations of simple_run.TUNE_GRID the tune stage fits (simple_run.grid_indices)
[ $MODE = smoke ] && { NPERM=2; PERM_STEP=2; FOLDS=0; CONFIGS="0 7"; }   # the smoke split set (simple_report.set_plan): CV seed 0 fold 0, 2 permutations per group; the default and the configuration that changes all three parameters
LOCK=${LOCK:-$(git rev-parse --show-toplevel)/data/ktkp_api/.run_all.lock}
OUTS="$RES/simple_t1 $RES/simple_t2 $RES/simple_t1_name $RES/simple_t2_name $RES/simple_t1_ipc $RES/simple_shap $RES/simple_report.md $RES/run_all.log"
# models from the most to the least expensive (the raw-structure models, then blocks C > R > H); Task 1 also fits the B2-based models, the B1-based
# models without I (DESIGN 6-3), B2-equal and the two raw-structure models; the IPC label level (DESIGN 6-4) fits the same Task 1 models
M1="B3+H+R+C-raw B3-raw B3+H+R+C B2+H+R+C B1+K+H+R+C B1+H+R+C B3+R+C B2+R+C B1+K+R+C B1+R+C B3+H+C B2+H+C B1+K+H+C B1+H+C B3+C B2+C B1+K+C B1+C B3+H+R B2+H+R B1+K+H+R B1+H+R B3+R B2+R B1+K+R B1+R B3+H B2+H B1+K+H B1+H B3 B1+K B2-equal B2 B1"
M2="B3+H+R+C B3+R+C B3+H+C B3+C B3+H+R B3+R B3+H B3 B2 B1"
FIXED_MODELS="B2 B3 B3+H+R+C"; FIXED=100

# ---- one run at a time: the inputs are rebuilt in place (N-CP-05); the lock lives as long as this shell and its children ----
if [ $MODE != dry ]; then
  mkdir -p "$(dirname "$LOCK")" && exec 8>>"$LOCK" || { echo "run_all.sh: cannot open the lock file $LOCK" >&2; exit 3; }
  flock -n 8 || { echo "run_all.sh: refusing to start, another run holds $LOCK (it rebuilds the tables and structure inputs in place and its fits read them)" >&2; exit 3; }
fi

# ---- refuse to start when an output folder of the run is not empty ----
dirty=
for d in $OUTS; do
  if [ -d "$d" ] && [ -n "$(ls -A "$d")" ] || [ -f "$d" ]; then dirty="$dirty $d"; fi
done
if [ -n "$dirty" ]; then
  if [ $MODE = dry ]; then echo "check: not empty:$dirty (a real run refuses to start; archive or remove them first)"
  else echo "run_all.sh: refusing to start, output not empty:$dirty" >&2; exit 3; fi
else
  echo "check: no output folder of the run exists or all are empty"
fi

# ---- the environment: clear what the modules read, set what the runs use ----
if [ $MODE = dry ]; then
  echo "+ unset (provenance.ENV_UNSET) KTKP_SPLIT STEP3_OUT STEP3_SLOT_ORDER"
else
  for v in $($PY -c 'import provenance as p; print(*p.ENV_UNSET)') KTKP_SPLIT STEP3_OUT STEP3_SLOT_ORDER; do unset "$v"; done
  mkdir -p "$RES"
fi
export STEP3_DEVICE=cpu STEP3_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE
export CUDA_VISIBLE_DEVICES= CUDA_DEVICE_ORDER=PCI_BUS_ID
export KTKP_VENV_MAIN=$(dirname "$(dirname "$PY")") KTKP_VENV_CHEM=$(dirname "$(dirname "$CHEM")")   # the venvs whose libraries every stamp lists (provenance.venvs)
export KTKP_DRIVER=$(git rev-parse --show-prefix)$(basename "$0")     # the processes record this script's sha256 (provenance.code_files)
export KTKP_RESULTS=$(realpath -m "$RES")                              # the output root of every program (provenance.RESULTS)
export MODE LOG PY CHEM SMOKE RES
if [ $MODE = dry ]; then echo "output root: $KTKP_RESULTS (KTKP_RESULTS; RES)"; fi

# ---- a main run starts only on a clean tree: the paths of provenance.CODE, nothing else ----
if [ $MODE = dry ]; then echo "+ [clean-tree] provenance.dirty(): stops the run when a path of provenance.CODE has a change or an untracked file (--smoke allows it)"
elif [ $MODE = smoke ]; then echo "check: smoke run, uncommitted changes in the code are allowed (the stamps say not clean)"
else
  d=$($PY -c 'import provenance as pv; print(pv.dirty())') || { echo "run_all.sh: cannot read the git state" >&2; exit 3; }
  if [ -n "$d" ]; then echo "run_all.sh: refusing to start, uncommitted changes in the code or spec (provenance.CODE; --smoke allows them):" >&2; echo "$d" >&2; exit 3; fi
  echo "check: the code and spec paths are committed"
fi

say() { if [ $MODE = dry ]; then echo "$*"; else echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; fi; }
job() {   # TAG command...: run it, append its output as one block to the log, fail when it fails
  local tag=$1 t rc; shift
  t=$(mktemp)
  "$@" > "$t" 2>&1; rc=$?
  { flock 9; { echo "=== $(date '+%m-%d %H:%M:%S') $tag (exit $rc)"; cat "$t"; } >> "$LOG"; } 9>>"$LOG.lock"
  rm -f "$t"
  [ $rc = 0 ] || { echo "$(date '+%m-%d %H:%M:%S') FAILED $tag" | tee -a "$LOG" >&2; return 255; }   # 255 makes xargs stop at once
}
run_cmd() { local tag=$1; shift; if [ "$MODE" = dry ]; then echo "+ [$tag] $*"; else job "$tag" "$@"; fi; }
par() {   # job lines on stdin ("function arguments"): up to J at once; in a dry run, printed one by one
  if [ "$MODE" = dry ]; then while read -r l; do $l; done; else xargs -P "$J" -L 1 bash -c '"$@"' _; fi
}
# a last argument 'ipc' runs the job at the IPC label level of Task 1 (DESIGN 6-4: simple_run.py --ipc, results/simple_t1_ipc)
fit_job() { run_cmd "fit t$1${6:+ $6} s$2 f$3 $4 $5" $PY simple_run.py --task "$1" --seed "$2" --fold "$3" --match "$4" --model "$5" ${6:+--$6} $SMOKE; }
split_job() { run_cmd "split t$1${5:+ $5} s$2 f$3 $4" $PY simple_run.py --task "$1" --seed "$2" --fold "$3" --match "$4" ${5:+--$5} $SMOKE; }
rounds_job() { run_cmd "rounds t$1${4:+ $4} f$2 $3:$FIXED" $PY simple_run.py --task "$1" --fold "$2" --rounds "$3:$FIXED" ${4:+--$4} $SMOKE; }
tune_job() { run_cmd "tune t$1${4:+ $4} $2 c$3" $PY simple_run.py --task "$1" --fold 0 --tune "$2:$3" ${4:+--$4} $SMOKE; }
tune_select_job() { run_cmd "tune-select t$1${2:+ $2}" $PY simple_run.py --task "$1" --fold 0 --tune-select ${2:+--$2} $SMOKE; }
perm_job() { run_cmd "perm t$1${4:+ $4} f$2 $3" $PY simple_run.py --task "$1" --fold "$2" --perm "$3" ${4:+--$4} $SMOKE; }
shap_job() { run_cmd "shap t$1 f$2 ${3:-B3+H+R+C}" $PY simple_shap.py --task "$1" --fold "$2" ${3:+--model "$3"} $SMOKE; }   # $3: the saved model (default B3+H+R+C; Task 1: B3+H+R+C-raw, the feature-level SHAP)
test_job() { local tag=$1 py=$2; shift 2; run_cmd "test $tag" "$py" "$@"; }
export -f say job run_cmd fit_job split_job rounds_job tune_job tune_select_job perm_job shap_job test_job
export M1 M2 FIXED

check_stamps() {   # LABEL files...: the stamps of all files are identical and still match the files and environment they recorded
  local label=$1; shift                      # (provenance.require_accepted; the commit is not compared); stops the run otherwise
  if [ $MODE = dry ]; then echo "+ [stamps] $label: provenance.require_accepted(the stamps of $*, threads=3)"; return 0; fi
  local files; files=$(find "$@" -type f \( -name done.json -o -name stamp.json -o -path '*/fits/*.json' -o -path '*/perm/*.json' \
                       -o -path '*/rounds/*.json' -o -path '*/tune/*.json' -o -name tuning.json \) 2>/dev/null)
  [ -n "$files" ] || { say "stamps $label: no stamped output found in $*"; return 1; }
  $PY -c 'import sys, provenance as pv
try: pv.require_accepted({p: pv.read(p) for p in sys.argv[3:]}, "stamps " + sys.argv[2], threads=3, allow_dirty=sys.argv[1] == "smoke")
except RuntimeError as e: sys.exit(str(e))' "$MODE" "$label" $files >> "$LOG" 2>&1 \
    && say "stamps $label: identical and still current" || { say "stamps $label: FAILED (see the log)"; return 1; }
}
splits() { for t in 1 2; do for f in 0 1 2 3 4 test; do for s in 0 1 2; do echo $t $s $f; done; done; done; }
smoke_splits() { printf '1 0 0\n2 0 0\n'; }
models() {   # fit jobs of the splits on stdin (task seed fold): main rule, most expensive first (Task 1 also at the IPC level), then the match-rule sensitivity
  local S; S=$(cat)
  for m in $M1; do echo "$S" | while read -r t s f; do
    if [ "$t" = 1 ] || [[ " $M2 " == *" $m "* ]]; then echo fit_job $t $s $f code $m; fi
    if [ "$t" = 1 ]; then echo fit_job $t $s $f code $m ipc; fi; done; done
  echo "$S" | while read -r t s f; do for m in B2 B1; do echo fit_job $t $s $f name $m; done; done
}
assemble() { while read -r t s f; do echo split_job $t $s $f code; echo split_job $t $s $f name; if [ "$t" = 1 ]; then echo split_job $t $s $f code ipc; fi; done; }

stage_manifest() { run_cmd manifest $PY raw_manifest.py check; }
stage_tables() { run_cmd tables $PY build_tables.py && run_cmd split-checks $PY lineage_split.py checks; }
stage_chemistry() { run_cmd mapping $CHEM -B map_pubchem.py build && run_cmd bits $CHEM -B struct_bits.py && run_cmd taxonomy $PY -B map_gbif.py build; }
stage_tests() {
  { echo test_job data_rules $PY test_data_rules.py; echo test_job build_chem $PY test_build_chem.py
    echo test_job struct_bits $CHEM test_struct_bits.py; echo test_job gbif $PY map_gbif.py selftest
    if [ $MODE != smoke ]; then echo test_job match_rule $PY test_match_rule.py
      echo test_job folds_t1 $PY test_simple_folds.py 1; echo test_job folds_t2 $PY test_simple_folds.py 2; fi
    echo test_job provenance $PY test_provenance.py; echo test_job units $PY test_simple_units.py; echo test_job report $PY test_simple_report.py
    echo test_job shap $PY test_simple_shap.py; echo test_job summary $PY test_simple_summary.py
    echo test_job driver $PY test_run_all.py; } | par
}
tune_jobs() {   # the models from the most to the least expensive (Task 1: M1, also at the IPC level; Task 2: M2), every configuration of each, then the choice
  for m in $M1; do for k in $CONFIGS; do echo tune_job 1 $m $k; echo tune_job 1 $m $k ipc; if [[ " $M2 " == *" $m "* ]]; then echo tune_job 2 $m $k; fi; done; done
}
stage_tune() {
  tune_jobs | par && printf 'tune_select_job 1\ntune_select_job 2\ntune_select_job 1 ipc\n' | par \
    && check_stamps tune $RES/simple_t1 $RES/simple_t2 $RES/simple_t1_ipc
}
stage_fits() {
  if [ $MODE = smoke ]; then smoke_splits | models | par && smoke_splits | assemble | par
  else splits | models | par && splits | assemble | par; fi && check_stamps fits $RES/simple_t1 $RES/simple_t2 $RES/simple_t1_name $RES/simple_t2_name $RES/simple_t1_ipc
}
stage_sensitivity() {
  { for t in 1 2; do for f in $FOLDS; do for m in $FIXED_MODELS; do echo rounds_job $t $f $m; [ $t = 1 ] && echo rounds_job $t $f $m ipc; done; done; done; } | par \
    && check_stamps sensitivity $RES/simple_t1 $RES/simple_t2 $RES/simple_t1_ipc
}
stage_rule() { run_cmd rule $PY simple_report.py --rule $SMOKE && run_cmd "rule ipc" $PY simple_report.py --rule --ipc $SMOKE; }
rule_groups() {   # folder: the groups with run_permutations True in its permutation_rule.tsv (columns: task group ... run_permutations)
  awk -F'\t' 'NR == 1 { for (i = 1; i <= NF; i++) { if ($i == "group") g = i; if ($i == "run_permutations") r = i }; next }
              $r == "True" { printf "%s", $g }' "$RES/$1/permutation_rule.tsv"
}
perm_jobs() {   # task 1, task 2, then task 1 at the IPC level (its own rule)
  for x in "1 simple_t1" "2 simple_t2" "1 simple_t1_ipc ipc"; do
    set -- $x
    for g in $(rule_groups $2 | fold -w1); do for a in $(seq 1 $PERM_STEP $NPERM); do for f in $FOLDS; do
      echo perm_job $1 $f $g:$a-$((a + PERM_STEP - 1)) ${3:-}; done; done; done
  done
}
stage_perms() {
  if [ $MODE = dry ] && [ ! -f "$RES/simple_t1/permutation_rule.tsv" ]; then
    echo "  (permutation jobs: from permutation_rule.tsv after the rule stage: --task T --fold F --perm G:a-b for each group G in the rule, I always, a = 1, 12, ..., 89, F = 0-4)"
    return 0
  fi
  for d in simple_t1 simple_t2 simple_t1_ipc; do [ -f "$RES/$d/permutation_rule.tsv" ] || { say "missing $RES/$d/permutation_rule.tsv (rule stage)"; return 1; }; done
  perm_jobs | par && check_stamps perms $RES/simple_t1 $RES/simple_t2 $RES/simple_t1_ipc
}
stage_report() {
  run_cmd report $PY simple_report.py $SMOKE && run_cmd "report ipc" $PY simple_report.py --ipc $SMOKE \
    && check_stamps report $RES/simple_t1/stamp.json $RES/simple_t2/stamp.json $RES/simple_t1_ipc/stamp.json
}
stage_shap() {
  [ $MODE != dry ] || echo "  (plus --fold test per task when the run saved the test-split booster t<T>_s0_ftest_B3+H+R+C.txt, and for Task 1 the raw-structure model B3+H+R+C-raw the same way)"
  { for t in 1 2; do for f in $FOLDS; do echo shap_job $t $f; done
      if [ -e "$RES/simple_t$t/models/t${t}_s0_ftest_B3+H+R+C.txt" ]; then echo shap_job $t test; fi; done
    for f in $FOLDS; do echo shap_job 1 $f B3+H+R+C-raw; done
    if [ -e "$RES/simple_t1/models/t1_s0_ftest_B3+H+R+C-raw.txt" ]; then echo shap_job 1 test B3+H+R+C-raw; fi; } | par \
    && run_cmd shap-report $PY simple_shap.py --report $SMOKE && check_stamps shap $RES/simple_shap/stamp.json
}
stage_summary() { run_cmd summary $PY simple_summary.py $SMOKE; }

STAGES="manifest tables chemistry tests tune fits sensitivity rule perms report shap summary"      # a smoke run goes through every stage on its smoke splits (V04)
if [ $MODE = dry ]; then echo "mode: dry run (nothing is executed); jobs at once: $J; stages: $STAGES"
else say "run_all.sh $MODE: stages $STAGES; jobs at once $J; commit $(git rev-parse --short HEAD); log $LOG"; fi
n=0
for s in $STAGES; do
  n=$((n + 1))
  say "== stage $n: $s"
  if ! stage_$s; then say "== stage $n: $s FAILED; the run stops here"; exit 1; fi
done
say "== all stages done"
