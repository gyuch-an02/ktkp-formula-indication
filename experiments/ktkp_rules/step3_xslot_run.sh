#!/usr/bin/env bash
# Cross-slot positive control (added after review, round 1): `design` stage (CPU; rule search, checks, flip fractions), then M2 / M2' / M3 refits at the three flip fractions (1 seed, card 1, 2 concurrent GPU jobs).
# Usage: bash step3_xslot_run.sh   (the design stage must have written results/step3/positive_control_design.tsv; pass DESIGN=1 to run it first)
set -euo pipefail
cd "$(dirname "$0")"
PY=/data3/newhome/gyuch_an02/stemma-ranking/.venv/bin/python
W=results/step3/_work; mkdir -p $W
if [ "${DESIGN:-0}" = 1 ]; then STEP3_THREADS=4 STEP3_DEVICE=cpu $PY step3_models.py design > $W/log_design_xslot.txt 2>&1; fi
export STEP3_THREADS=4 STEP3_DEVICE=gpu CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_WAIT_POLICY=PASSIVE
for tg in 0.005 0.01 0.02; do echo "$PY step3_models.py extra --model A --set b --job inject_xslot_t$tg --seeds 0 > $W/log_extra_A_b_inject_xslot_t$tg.txt 2>&1"; done | xargs -P 2 -I{} bash -c '{}'
