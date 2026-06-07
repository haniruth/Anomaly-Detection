#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-data/UCF}"
PRETRAINED="${PRETRAINED:-$REPO_ROOT/k400_32_8.pth}"
OUTPUT="${OUTPUT:-output/umil}"
CONFIG="${CONFIG:-configs/ucf/32_5.yaml}"
GPUS="${GPUS:-1}"
TRAIN_OPT_LEVEL="${TRAIN_OPT_LEVEL:-O0}"
TRAIN_USE_CHECKPOINT="${TRAIN_USE_CHECKPOINT:-True}"

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
: "${MPLCONFIGDIR:=/tmp/matplotlib-umil}"
mkdir -p "$MPLCONFIGDIR"
export MPLCONFIGDIR
: "${UMIL_NUM_WORKERS:=2}"
export UMIL_NUM_WORKERS
: "${UMIL_TEST_BATCH_SIZE:=16}"
export UMIL_TEST_BATCH_SIZE
: "${PYTORCH_CUDA_ALLOC_CONF:=expandable_segments:True}"
export PYTORCH_CUDA_ALLOC_CONF
: "${CUDA_MODULE_LOADING:=LAZY}"
export CUDA_MODULE_LOADING

torchrun --standalone --nproc_per_node="$GPUS" main_umil.py \
  -cfg "$CONFIG" \
  --batch-size "${BATCH_SIZE:-1}" \
  --batch-size-umil "${BATCH_SIZE_UMIL:-1}" \
  --accumulation-steps "${ACCUMULATION_STEPS:-8}" \
  --umil-epoch "${UMIL_EPOCH:-30}" \
  --output "$OUTPUT" \
  --pretrained "$PRETRAINED" \
  --opts \
  DATA.ROOT "$DATA_ROOT" \
  TRAIN.USE_CHECKPOINT "$TRAIN_USE_CHECKPOINT" \
  TRAIN.OPT_LEVEL "$TRAIN_OPT_LEVEL" \
  "$@"
