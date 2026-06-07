#!/usr/bin/env bash
set -euo pipefail

GPUS="${1:-${GPUS:-1}}"
TRAIN_OPT_LEVEL="${TRAIN_OPT_LEVEL:-O0}"

torchrun --standalone --nproc_per_node="$GPUS" main_umil.py \
  -cfg configs/ucf/32_5.yaml \
  --batch-size 1 \
  --batch-size-umil 16 \
  --accumulation-steps 8 \
  --output output/umil \
  --pretrained k400_32_8.pth \
  --opts TRAIN.OPT_LEVEL "$TRAIN_OPT_LEVEL"
