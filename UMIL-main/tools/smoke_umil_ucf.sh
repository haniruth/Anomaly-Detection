#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-data/UCF}"
PRETRAINED="${PRETRAINED:-$REPO_ROOT/k400_32_8.pth}"
OUTPUT="${OUTPUT:-output/smoke_umil}"
CONFIG="${CONFIG:-configs/ucf/32_5.yaml}"
SMOKE_TRAIN="${SMOKE_TRAIN:-labels/UCF_smoke_train.txt}"
SMOKE_TEST="${SMOKE_TEST:-labels/UCF_smoke_test.txt}"
TRAIN_OPT_LEVEL="${TRAIN_OPT_LEVEL:-O0}"

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
: "${MPLCONFIGDIR:=/tmp/matplotlib-umil}"
mkdir -p "$MPLCONFIGDIR"
export MPLCONFIGDIR

python tools/make_ucf_smoke_split.py \
  --dataset-root "$DATA_ROOT" \
  --out-train "$SMOKE_TRAIN" \
  --out-test "$SMOKE_TEST"

torchrun --standalone --nproc_per_node=1 main_umil.py \
  -cfg "$CONFIG" \
  --batch-size "${BATCH_SIZE:-1}" \
  --batch-size-umil "${BATCH_SIZE_UMIL:-1}" \
  --accumulation-steps "${ACCUMULATION_STEPS:-1}" \
  --umil-epoch "${UMIL_EPOCH:-1}" \
  --output "$OUTPUT" \
  --pretrained "$PRETRAINED" \
  --opts \
  DATA.ROOT "$DATA_ROOT" \
  DATA.TRAIN_FILE "$SMOKE_TRAIN" \
  DATA.VAL_FILE "$SMOKE_TEST" \
  TRAIN.EPOCHS "${TRAIN_EPOCHS:-2}" \
  TRAIN.WARMUP_EPOCHS "${WARMUP_EPOCHS:-0}" \
  TRAIN.OPT_LEVEL "$TRAIN_OPT_LEVEL" \
  "$@"
