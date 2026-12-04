#!/usr/bin/env bash
# External replication on HERB 2.0 formulas (README section 10). Stages: prep -> refit (GPU card 3, one job, same device configuration as the committed step-3 runs except the card index)
# -> features -> score -> task2 -> report. `refit` and `prep` are independent; run: bash external_run.sh [stage ...]
set -euo pipefail
cd "$(dirname "$0")"
PY=/data3/newhome/gyuch_an02/stemma-ranking/.venv/bin/python
W=results/external/_work; mkdir -p $W
export STEP3_THREADS=4 OMP_WAIT_POLICY=PASSIVE CUDA_DEVICE_ORDER=PCI_BUS_ID
for st in "${@:-prep refit features score task2 report}"; do
  for s in $st; do
    case $s in
      refit) STEP3_DEVICE=gpu CUDA_VISIBLE_DEVICES=3 $PY external_herb2.py refit > $W/log_refit.txt 2>&1 ;;
      *)     STEP3_DEVICE=cpu $PY external_herb2.py $s > $W/log_$s.txt 2>&1 ;;
    esac
  done
done
