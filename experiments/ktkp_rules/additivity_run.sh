#!/usr/bin/env bash
# README 13 pipeline. usage: bash additivity_run.sh [train|books|replicates|plant_extra|fullnull|score|auto]   (stage `inputs` runs first if inputs.pkl is missing)
# train: three real seeds (train labels only) on GPUs 1, 3, 0 (nvidia-smi PCI order; never 2 or 4: the vLLM servers), then the train-half stability fits.
# books / replicates / plant_extra / fullnull: a job queue pulled by one process per GPU; finished jobs are skipped. replicates = 20 null + planted K 10, 100, 1000 at 1x (5 each); plant_extra = K 100 at 0.5x and 2x.
# score: test and HERB 2.0 scoring, report, selftest (test labels are used for evaluation only).
# auto: waits for the running `train` (PID in _work/train.pid), then books, interim score + report (needs the replicate-free stages only), replicates, final score + report + selftest, fullnull, report again.
set -euo pipefail
cd "$(dirname "$0")"
PYG=/data3/newhome/gyuch_an02/cdcs/.venv/bin/python
PYC=/data3/newhome/gyuch_an02/stemma-ranking/.venv/bin/python
L=results/additivity/_work
mkdir -p $L
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
GPUS=(1 3 0)
done_of() { case "$1" in books*) echo "books_${1#books }.pkl";; null*) echo "null_${1#null }.pkl";; fullnull*) echo "fullnull_ll_${1#fullnull }.pkl";; plant*) set -- $1; echo "plant_$2_$3_$4.pkl";; esac; }
lane() { g=$1; q=$2; export CUDA_VISIBLE_DEVICES=$g
  while :; do
    job=$(flock $L/queue.lock bash -c "head -1 $q; sed -i 1d $q")
    [ -z "$job" ] && break
    [ -f "$L/$(done_of "$job")" ] && continue
    $PYG additivity.py $job > "$L/log_${job// /_}.txt" 2>&1 || echo "FAILED $job" >> $L/failed.txt
  done; }
run_queue() { q=$L/queue_$1.txt; cat > $q; for g in "${GPUS[@]}"; do lane $g $q & done; wait; }
train() {
  [ -f $L/inputs.pkl ] || $PYC additivity.py inputs > $L/log_inputs.txt 2>&1
  ( export CUDA_VISIBLE_DEVICES=1; $PYG additivity.py real 0 > $L/log_real_0.txt 2>&1; $PYG additivity.py halves > $L/log_halves.txt 2>&1 ) &
  ( export CUDA_VISIBLE_DEVICES=3; $PYG additivity.py real 1 > $L/log_real_1.txt 2>&1 ) &
  ( export CUDA_VISIBLE_DEVICES=0; $PYG additivity.py real 2 > $L/log_real_2.txt 2>&1 ) &
  wait; }
books() { for f in 0 1 2 3 4; do echo "books $f"; done | run_queue books; }
replicates() { { for r in $(seq 0 19); do echo "null $r"; done; for k in 1 0 2; do for r in 0 1 2 3 4; do echo "plant $k 1 $r"; done; done; } | run_queue rep; }
plant_extra() { { for x in 0 2; do for r in 0 1 2 3 4; do echo "plant 1 $x $r"; done; done; } | run_queue plant_extra; }
fullnull() { for r in 0 1 2; do echo "fullnull $r"; done | run_queue fullnull; }
score() { export CUDA_VISIBLE_DEVICES=1; $PYG additivity.py score > $L/log_score.txt 2>&1; $PYG additivity.py report > $L/log_report.txt 2>&1; }       # the torch venv, as the smoke tests; the GPU is only visible, not used
case "${1:-train}" in
  train) train ;;
  books) books ;;
  replicates) replicates ;;
  plant_extra) plant_extra ;;
  fullnull) fullnull ;;
  score) score; CUDA_VISIBLE_DEVICES=1 $PYG additivity.py selftest > $L/log_selftest.txt 2>&1; CUDA_VISIBLE_DEVICES=1 $PYG additivity.py report > $L/log_report.txt 2>&1 ;;
  auto)
    while kill -0 "$(cat $L/train.pid)" 2>/dev/null; do sleep 30; done
    for f in real_s0.pkl real_s1.pkl real_s2.pkl halves.pkl; do [ -f $L/$f ] || { echo "train did not finish: $f missing" >> $L/failed.txt; exit 1; }; done
    echo "$(TZ=Asia/Seoul date +%H:%M) train done, books start" >> $L/auto.log
    books
    echo "$(TZ=Asia/Seoul date +%H:%M) books done, interim score" >> $L/auto.log
    score; echo "$(TZ=Asia/Seoul date +%H:%M) interim report written: commit it and notify the coordinator; replicates start" >> $L/auto.log
    touch $L/interim.done
    replicates
    echo "$(TZ=Asia/Seoul date +%H:%M) replicates done, final score" >> $L/auto.log
    score; CUDA_VISIBLE_DEVICES=1 $PYG additivity.py selftest > $L/log_selftest.txt 2>&1; CUDA_VISIBLE_DEVICES=1 $PYG additivity.py report > $L/log_report.txt 2>&1
    echo "$(TZ=Asia/Seoul date +%H:%M) final report written; full-selection nulls start" >> $L/auto.log
    touch $L/final.done
    fullnull; score; echo "$(TZ=Asia/Seoul date +%H:%M) all done" >> $L/auto.log; touch $L/all.done ;;
esac
