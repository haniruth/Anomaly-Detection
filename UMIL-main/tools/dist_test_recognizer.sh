#!/usr/bin/env bash
set -euo pipefail

GPUS="${1:-${GPUS:-1}}"
TRAIN_OPT_LEVEL="${TRAIN_OPT_LEVEL:-O0}"

torchrun --standalone --nproc_per_node="$GPUS" main_umil.py \
  -cfg configs/ucf/32_5.yaml \
  --output output/test \
  --only_test \
  --pretrained "${PRETRAINED:-output/umil/best.pth}" \
  --opts TRAIN.OPT_LEVEL "$TRAIN_OPT_LEVEL"
