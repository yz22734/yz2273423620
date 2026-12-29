#!/usr/bin/env bash
# Run a frozen nnU-Net model over the dev or test half of ccrcc+whuh -- the
# ruler.  These cases are never trained on, so whatever this writes is an
# honest external number (dev is looked at every round; test is opened once).
#
#   bash code/predict_ext.sh <dev|test> <gpu> [shard] [n_shards] [tag] [trainer] [DS] [probs]
#
# Maps to 3d_fullres fold 0.  Sharding is by stride inside nnU-Net: every shard
# reads the whole input folder, writes only its slice, and all shards share one
# output folder -- no case twice, none missed.
#
# probs=1 also writes the softmax map (~92 MB/case).  Needed only when the
# per-case confidence has to be measured -- e.g. calibrating the pseudo-label
# selection rule on dev.  Off by default: dev would cost 18 GB, test 100 GB.

set -euo pipefail
cd /data0/yangzi/ccrcc
source code/env.sh
export nnUNet_compile=0

SET=${1:?dev or test}
GPU=${2:?gpu id}
SHARD=${3:-0}
NSHARD=${4:-1}
TAG=${5:-seed}
TR=${6:-nnUNetTrainer_250epochs}
# each self-training round is its own nnU-Net dataset; pass it as the 7th arg
DS=${7:-7}
PROBS=${8:-0}

ROOT=/data0/yangzi/ccrcc/data/ext_nnunet
IN=$ROOT/$SET/in
OUT=$ROOT/$SET/pred_$TAG
LOG=$ROOT/$SET/logs/pred_${TAG}_shard${SHARD}.log

mkdir -p "$OUT" "$ROOT/$SET/logs"
echo "=== $SET/$TAG shard $SHARD/$NSHARD on GPU $GPU  $(date -Is) ===" | tee -a "$LOG"

EXTRA=()
[ "$PROBS" = "1" ] && EXTRA+=(--save_probabilities)
# CONT=1 resumes an interrupted run: nnU-Net skips cases whose .nii.gz and .npz
# already exist instead of overwriting them (needs --save_probabilities to
# check both files).
CONTINUE=()
[ "${CONT:-0}" = "1" ] && CONTINUE+=(--continue_prediction)

CUDA_VISIBLE_DEVICES="$GPU" nnUNetv2_predict \
  -i "$IN" -o "$OUT" -d "$DS" -c 3d_fullres -f 0 \
  -tr "$TR" -p nnUNetPlans \
  -chk checkpoint_final.pth \
  -num_parts "$NSHARD" -part_id "$SHARD" ${EXTRA[@]+"${EXTRA[@]}"} \
  ${CONTINUE[@]+"${CONTINUE[@]}"} >> "$LOG" 2>&1

echo "=== $SET/$TAG shard done  $(date -Is)  $(ls "$OUT"/*.nii.gz 2>/dev/null | wc -l) masks ===" | tee -a "$LOG"
