#!/usr/bin/env bash
# Task 2: indication set -> formula selection, full-pool end-to-end evaluation. See README section 8. Needs the tables, the split and step3_models.py (imported).
# GPU: A100 card 3 only (CUDA_DEVICE_ORDER=PCI_BUS_ID), at most 2 concurrent GPU jobs; logistic regression, data preparation and metrics on the CPU (STEP3_THREADS=4).
# Order: selftest -> pass a (stage-1 score matrices, 16 blocks) -> stage-1 choice on validation -> shortlist rows (3 validation draws) -> captured mass -> pass b (features of the
#        shortlist rows) -> baselines per block (HEPM, case-based, naive Bayes, matrix factorisation) and their selection on validation -> hyper-parameter grid and selection on validation
#        -> 11 learners x 3 seeds -> 63 layer subsets (test: 3 seeds; validation: block-level models) -> conditional re-ranker ablation -> report.
set -euo pipefail
cd "$(dirname "$0")"
PY=/data3/newhome/gyuch_an02/stemma-ranking/.venv/bin/python
W=results/task2/_work; mkdir -p $W/es1 $W/es2
export STEP3_THREADS=${STEP3_THREADS:-4} STEP3_DEVICE=gpu CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_WAIT_POLICY=PASSIVE CUDA_VISIBLE_DEVICES=3
par() { xargs -a "$1" -P "$2" -I{} bash -c '{}'; }
BL="test 00 01 02 03 04 11 12 13 14 22 23 24 33 34 44"
TB="00 01 02 03 04 11 12 13 14 22 23 24 33 34 44"
ALL=lr,lgb_bin,cb_bin,lr_graded,lgb_xent,cb_xent,xgb_pair,cb_pairlogit,lgb_lambdarank,xgb_ndcg,cb_yetirank
$PY task2_select.py selftest > $W/log_selftest.txt 2>&1
for b in $BL; do echo "$PY task2_select.py blocka --block $b > $W/log_blocka_$b.txt 2>&1"; done > $W/jobs_blocka.txt
par $W/jobs_blocka.txt 2
$PY task2_select.py stage1 --part choose > $W/log_stage1_choose.txt 2>&1
cp results/task2/pool_check.tsv $W/pool_check_draw0.tsv; cp $W/captured_train_validation.tsv $W/choice_check_draw0.tsv   # draw-0 pool and choice tables for the report
$PY task2_select.py stage1 --part rows > $W/log_stage1_rows.txt 2>&1
$PY task2_select.py stage1 --part captured > $W/log_stage1_captured.txt 2>&1
for sd in 1 2; do
  T2_ES_SEED=$sd $PY task2_select.py stage1 --part check > $W/es$sd/log_stage1_check.txt 2>&1
  T2_ES_SEED=$sd $PY task2_select.py stage1 --part rows > $W/es$sd/log_stage1_rows.txt 2>&1
done
{ for b in $BL; do echo "CUDA_VISIBLE_DEVICES= $PY task2_select.py blockb --block $b > $W/log_blockb_$b.txt 2>&1"; done
  for sd in 1 2; do for b in $BL; do echo "CUDA_VISIBLE_DEVICES= T2_ES_SEED=$sd $PY task2_select.py blockb --block $b > $W/es$sd/log_blockb_$b.txt 2>&1"; done; done; } > $W/jobs_blockb.txt
par $W/jobs_blockb.txt 4
# baselines per block (CPU) and their selection on draw-0 validation
{ echo "CUDA_VISIBLE_DEVICES= $PY task2_select.py blocka_base --block test > $W/log_base_test.txt 2>&1"
  for b in $TB; do echo "CUDA_VISIBLE_DEVICES= $PY task2_select.py blocka_base --block $b > $W/log_base_$b.txt 2>&1"; done
  for b in $BL; do echo "CUDA_VISIBLE_DEVICES= $PY task2_select.py blocka_base2 --block $b > $W/log_base2_$b.txt 2>&1"; done; } > $W/jobs_base.txt
par $W/jobs_base.txt 2
CUDA_VISIBLE_DEVICES= $PY task2_select.py select_base > $W/log_select_base.txt 2>&1
# hyper-parameter grid (draw 0, model seed 0) and selection on validation
for hp in small default large; do $PY task2_select.py fit --seed 0 --jobs $ALL --grid $hp > $W/log_grid_$hp.txt 2>&1; done
$PY task2_select.py select_hp > $W/log_select_hp.txt 2>&1
# learners: seed s = model seed s + validation-lineage draw s, selected hyper-parameters
for sd in 0 1 2; do
  if [ $sd = 0 ]; then D=$W; else D=$W/es$sd; fi
  T2_ES_SEED=$sd $PY task2_select.py fit --seed $sd --jobs lgb_lambdarank,lgb_bin,lgb_xent > $D/log_fit_lgb.txt 2>&1
  T2_ES_SEED=$sd $PY task2_select.py fit --seed $sd --jobs xgb_ndcg,xgb_pair > $D/log_fit_xgb.txt 2>&1
  T2_ES_SEED=$sd $PY task2_select.py fit --seed $sd --jobs cb_yetirank,cb_pairlogit,cb_bin,cb_xent > $D/log_fit_cb.txt 2>&1
  CUDA_VISIBLE_DEVICES= T2_ES_SEED=$sd $PY task2_select.py fit --seed $sd --jobs lr,lr_graded > $D/log_fit_lr.txt 2>&1
done
# layer subsets: test (3 seeds) and validation (block-level models); LightGBM on the GPU (<= 2 jobs), logistic regression on the CPU
{ for sd in 0 1 2; do echo "$PY task2_select.py subsets --jobs lgb --seed $sd > $W/log_subsets_lgb_s$sd.txt 2>&1"; done
  for b in $TB; do echo "$PY task2_select.py blocka_subsets --block $b --jobs lgb > $W/log_subval_lgb_$b.txt 2>&1"; done; } > $W/jobs_sub_gpu.txt
{ for sd in 0 1 2; do echo "CUDA_VISIBLE_DEVICES= $PY task2_select.py subsets --jobs lr --seed $sd > $W/log_subsets_lr_s$sd.txt 2>&1"; done
  for b in $TB; do echo "CUDA_VISIBLE_DEVICES= $PY task2_select.py blocka_subsets --block $b --jobs lr > $W/log_subval_lr_$b.txt 2>&1"; done; } > $W/jobs_sub_cpu.txt
par $W/jobs_sub_cpu.txt 2 &
subsets_cpu_pid=$!
par $W/jobs_sub_gpu.txt 2
wait "$subsets_cpu_pid"
$PY task2_select.py ablate_rr > $W/log_rr_choice.txt 2>&1
LW=$($PY -c "import json;print(json.load(open('$W/ablate_rr_choice.json'))['listwise_representative'])")
{ echo "CUDA_VISIBLE_DEVICES= $PY task2_select.py ablate_rr --jobs lr_graded > $W/log_rr_lr.txt 2>&1"; echo "$PY task2_select.py ablate_rr --jobs $LW > $W/log_rr_best.txt 2>&1"; } > $W/jobs_rr.txt
par $W/jobs_rr.txt 2
CUDA_VISIBLE_DEVICES= $PY task2_select.py report > $W/log_report.txt 2>&1
