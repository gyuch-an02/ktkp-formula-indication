#!/usr/bin/env bash
# Step 3: lineage split (KTKP_SPLIT=lineage, the default of step3_models.py), M1/M2/M2'/M3 contrasts and the indic_formula comparator, exact bootstrap AP/ROC, dose threshold fitted on train.
# Test-scored final runs, 5-fold group CV x 3 seeds, lineage transfer, group-block drops, report. Outputs: results/step3/.
# Needs the tables with the lineage columns (python lineage_split.py; build_tables.py calls the same code; run.sh calls this script last).
# Device configuration (the same for every run that is compared): LightGBM OpenCL GPU learner and CatBoost GPU on ONE A100 (card 1; CUDA_DEVICE_ORDER=PCI_BUS_ID so the index
# equals nvidia-smi's), at most 2 concurrent GPU jobs; logistic regression, data preparation, prediction and SHAP on the CPU with STEP3_THREADS=4 host threads.
# Results can depend on the device and the thread count, so every result row records both (config column).
set -euo pipefail
cd "$(dirname "$0")"
PY=/data3/newhome/gyuch_an02/stemma-ranking/.venv/bin/python
W=results/step3/_work; mkdir -p $W
export STEP3_THREADS=${STEP3_THREADS:-4} STEP3_DEVICE=gpu CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_WAIT_POLICY=PASSIVE
J=$W/jobs.txt
{
# priority order: the H3 / H1 / dose-threshold material first, then CV x seeds, transfer, block drops, then sets (c) and (a), then split sensitivities
# a final whose pickle exists is not rerun (resume after an interruption: delete the pickle to force a rerun)
[ -f $W/final_A_b.pkl ] || echo "$PY step3_models.py final --model A --set b --ablate --dose > $W/log_final_A_b.txt 2>&1"
[ -f $W/final_B_b.pkl ] || echo "$PY step3_models.py final --model B --set b > $W/log_final_B_b.txt 2>&1"
for sd in 0 1 2; do echo "$PY step3_models.py cv --model A --set b --seed $sd --no-drops --ablate-cv --dose > $W/log_cv_A_b_s$sd.txt 2>&1"; done
for sd in 0 1 2; do echo "$PY step3_models.py cv --model B --set b --seed $sd > $W/log_cv_B_b_s$sd.txt 2>&1"; done
for m in B A; do echo "$PY step3_models.py transfer --model $m --set b > $W/log_transfer_${m}_b.txt 2>&1"; done
for m in B A; do echo "$PY step3_models.py blockdrop --model $m --set b > $W/log_blockdrop_${m}_b.txt 2>&1"; done
echo "$PY step3_models.py final --model A --set c --ablate > $W/log_final_A_c.txt 2>&1"
echo "$PY step3_models.py final --model B --set c > $W/log_final_B_c.txt 2>&1"
for m in B A; do echo "$PY step3_models.py blockdrop --model $m --set c > $W/log_blockdrop_${m}_c.txt 2>&1"; done
# split sensitivities (seed 0, LightGBM + LR, no drops / SHAP): Jaccard >= 0.9 lineages, the name-family split, and the size3rule split (pairs of formulas with >= 3 herbs only)
for sp in "lineage09 _lin09" "family _fam" "size3rule _size3rule"; do set -- $sp
echo "KTKP_SPLIT=$1 $PY step3_models.py final --model A --set b --ablate --seeds 0 --no-drops --shap-n 0 --learners lgb,lr --suffix $2 > $W/log_final_A_b$2.txt 2>&1"
echo "KTKP_SPLIT=$1 $PY step3_models.py final --model B --set b --seeds 0 --no-drops --shap-n 0 --learners lgb,lr --suffix $2 > $W/log_final_B_b$2.txt 2>&1"
done
echo "$PY step3_models.py final --model B --set a > $W/log_final_B_a.txt 2>&1"
echo "$PY step3_models.py final --model A --set a --no-drops > $W/log_final_A_a.txt 2>&1"
} > $J
xargs -a $J -P 2 -I{} bash -c '{}'
$PY step3_models.py report > $W/log_report.txt 2>&1
