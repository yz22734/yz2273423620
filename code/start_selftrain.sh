#!/usr/bin/env bash
# Preprocess and train one self-training round (Dataset008, 009, ...).
#
#   bash code/start_selftrain.sh Dataset008_STv1
#
# Same recipe as the seed run: 3d_fullres only, fold 0, 250 epochs, GPUs 1+3.
# Keeping the recipe fixed is what makes "did the pseudo-labels help?" a fair
# comparison -- only the training set changes between rounds.
#
# GPUS="1 3" by default; GPU0 and GPU2 carry other users' work.

set -u
cd /data0/yangzi/ccrcc || exit 1
source code/env.sh

DS=${1:?dataset name, e.g. Dataset008_STv1}
CONFIG=3d_fullres
FOLD=0
GPUS=${GPUS:-"1 3"}
TR=${TR:-nnUNetTrainer_250epochs}

RAW=nnunet/raw/$DS
PRE=nnunet/preprocessed/$DS
LOG=logs/${DS}_train_fold${FOLD}.log
PRE_LOG=logs/${DS}_preprocess.log

[ -f "$RAW/dataset.json" ] || { echo "missing $RAW/dataset.json"; exit 1; }
N_EXPECT=$(ls "$RAW"/imagesTr/*_0000.nii.gz 2>/dev/null | wc -l)
# plan_and_preprocess takes an int id (nnUNetv2_train takes either)
DSID=$(python -c "from nnunetv2.utilities.dataset_name_id_conversion import convert_dataset_name_to_id as c; print(c('$DS'))")

# one writer at a time on a preprocessed folder
if pgrep -f "plan_and_preproces[s] -d ${DS%%_*}" > /dev/null; then
  echo "=== waiting for a running preprocess of ${DS%%_*} $(date -Is) ===" | tee -a logs/selftrain_waiter.log
  while pgrep -f "plan_and_preproces[s] -d ${DS%%_*}" > /dev/null; do sleep 15; done
fi

have=$(ls "$PRE"/nnUNetPlans_${CONFIG}/*.pkl 2>/dev/null | wc -l)
if [ "$have" -lt "$N_EXPECT" ]; then
  echo "=== preprocess start $(date -Is)  $DS  ($have/$N_EXPECT already) ===" | tee -a logs/selftrain_waiter.log
  nnUNetv2_plan_and_preprocess -d "$DSID" -c "$CONFIG" -np 24 --verify_dataset_integrity \
    > "$PRE_LOG" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "=== preprocess FAILED rc=$rc $(date -Is) ===" | tee -a logs/selftrain_waiter.log
    exit $rc
  fi
else
  echo "=== preprocess already done ($have/$N_EXPECT), skipping ===" | tee -a logs/selftrain_waiter.log
fi

n=$(ls "$PRE"/nnUNetPlans_${CONFIG}/*.pkl 2>/dev/null | wc -l)
echo "=== preprocess done: $n/$N_EXPECT pkl $(date -Is) ===" | tee -a logs/selftrain_waiter.log
if [ "$n" -lt "$N_EXPECT" ]; then
  echo "=== preprocessed only $n/$N_EXPECT -> not training ===" | tee -a logs/selftrain_waiter.log
  exit 1
fi

NGPU=$(echo $GPUS | wc -w)
echo "=== $DS training start $(date -Is)  ${NGPU} gpu(s): $GPUS  $TR  ($N_EXPECT cases) ===" \
  | tee -a logs/selftrain_waiter.log
CUDA_VISIBLE_DEVICES=$(echo $GPUS | tr ' ' ',') \
  nnUNetv2_train "$DS" "$CONFIG" "$FOLD" -tr "$TR" -num_gpus "$NGPU" \
  > "$LOG" 2>&1
rc=$?
echo "=== $DS training exit rc=$rc $(date -Is) ===" | tee -a logs/selftrain_waiter.log
exit $rc
