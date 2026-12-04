#!/usr/bin/env bash
# Step 3 runs added after review (round 1): extra ladder models (M2g, M2s, M2nd), variants without ind_is_compound / ind_name_len, herb-only ladder, small formulas, set (a), CV twins.
# Same device configuration as step3_run.sh (card 1, at most 2 concurrent GPU jobs, 4 host threads). Usage: bash step3_round1_run.sh <batch>   (batches are listed below)
set -euo pipefail
cd "$(dirname "$0")"
PY=/data3/newhome/gyuch_an02/stemma-ranking/.venv/bin/python
W=results/step3/_work; mkdir -p $W
export STEP3_THREADS=${STEP3_THREADS:-4} STEP3_DEVICE=gpu CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${STEP3_CARD:-1} OMP_WAIT_POLICY=PASSIVE
J=$W/jobs_round1_$1.txt
case "$1" in
batch1)
{
echo "$PY step3_models.py extra --model A --set c --job constraints > $W/log_extra_A_c_constraints.txt 2>&1"
for sc in b c; do echo "$PY step3_models.py extra --model A --set $sc --job nocompound > $W/log_extra_A_${sc}_nocompound.txt 2>&1"; done
for sc in b c; do echo "$PY step3_models.py extra --model A --set $sc --job herbonly > $W/log_extra_A_${sc}_herbonly.txt 2>&1"; done
for sc in b c; do echo "$PY step3_models.py extra --model A --set $sc --job herbonly_small > $W/log_extra_A_${sc}_herbonly_small.txt 2>&1"; done
echo "$PY step3_models.py extra --model A --set a --job set_a > $W/log_extra_A_a_set_a.txt 2>&1"
for sd in 0 1 2; do echo "$PY step3_models.py cv --model A --set c --seed $sd --no-drops --ablate-cv > $W/log_cv_A_c_s$sd.txt 2>&1"; done
for sd in 0 1 2; do echo "$PY step3_models.py extra --cv --model A --set b --job constraints --seed $sd > $W/log_cvextra_A_b_constraints_s$sd.txt 2>&1"; done
} > $J
;;
batch2)
{
for sp in "lineage09 _lin09" "family _fam" "size3rule _size3rule"; do set -- $sp; echo "KTKP_SPLIT=$1 $PY step3_models.py extra --model A --set b --job split_sens --suffix $2 > $W/log_xs_A_b_split_sens$2.txt 2>&1"; done
for pi in 0.005 0.01 0.02 0.04 0.08; do echo "$PY step3_models.py extra --model A --set b --job inject_$pi --seeds 0 > $W/log_extra_A_b_inject_$pi.txt 2>&1"; done
for sc in b c; do for src in dongui textbook; do echo "KTKP_MONO_SOURCE=$src $PY step3_models.py extra --model A --set $sc --job h1 --suffix _mono_$src > $W/log_xs_A_${sc}_h1_mono_$src.txt 2>&1"; done; done
for sc in b c; do for tr in C2K K2C; do echo "$PY step3_models.py extra --model A --set $sc --job h1 --transfer $tr > $W/log_xs_A_${sc}_h1_$tr.txt 2>&1"; done; done
} > $J
;;
batch3)
{
for n in 1 2 3 4 5; do echo "KTKP_SPLIT_SALT=$n $PY step3_models.py extra --model A --set b --job h1_ladder_s4 --seeds 0 --suffix _salt$n > $W/log_xs_A_b_salt$n.txt 2>&1"; done
for sd in 0 1 2; do echo "STEP3_SLOT_ORDER=freq $PY step3_models.py cv --model A --set b --seed $sd --no-drops --dose --learners lgb --suffix _freqorder > $W/log_xcv_A_b_s${sd}_freqorder.txt 2>&1"; done
echo "STEP3_SLOT_ORDER=freq $PY step3_models.py final --model A --set b --learners lgb --no-drops --dose --suffix _freqorder > $W/log_final_A_b_freqorder.txt 2>&1"
} > $J
;;
*) echo "unknown batch $1"; exit 1;;
esac
xargs -a $J -P ${PAR:-1} -I{} bash -c '{}'
