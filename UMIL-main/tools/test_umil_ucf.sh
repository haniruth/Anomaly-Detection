#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-data/UCF}"
PRETRAINED="${PRETRAINED:-$REPO_ROOT/output/umil/best.pth}"
OUTPUT="${OUTPUT:-output/test}"
CONFIG="${CONFIG:-configs/ucf/32_5.yaml}"
GPUS="${GPUS:-1}"
TRAIN_OPT_LEVEL="${TRAIN_OPT_LEVEL:-O0}"

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
: "${MPLCONFIGDIR:=/tmp/matplotlib-umil}"
mkdir -p "$MPLCONFIGDIR"
export MPLCONFIGDIR

torchrun --standalone --nproc_per_node="$GPUS" main_umil.py \
  -cfg "$CONFIG" \
  --output "$OUTPUT" \
  --only_test \
  --pretrained "$PRETRAINED" \
  --opts \
  DATA.ROOT "$DATA_ROOT" \
  TRAIN.OPT_LEVEL "$TRAIN_OPT_LEVEL" \
  "$@"
