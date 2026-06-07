#!/usr/bin/env bash
set -euo pipefail

SESSION="${SESSION:-xd_i3d_text_umil}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
FEATURE_ROOT="${FEATURE_ROOT:-data/i3d-features}"
OUTPUT="${OUTPUT:-output/xd_i3d_text_umil}"
RESULTS="${RESULTS:-../xd_i3d_text_umil_results.txt}"
RESUME="${RESUME:-}"

# This script launches the latest XD-Violence workflow in tmux so training can
# continue even if VS Code Remote or an SSH session disconnects.  Override paths
# and hyperparameters with environment variables instead of editing the script,
# for example:
#   FEATURE_ROOT=/scratch/$USER/datasets/i3d-features EPOCHS=20 bash tools/run_xd_i3d_text_umil_tmux.sh
if [[ -z "${CONDA_SH:-}" ]]; then
  if [[ -f "/scratch/$USER/miniconda3/etc/profile.d/conda.sh" ]]; then
    CONDA_SH="/scratch/$USER/miniconda3/etc/profile.d/conda.sh"
  else
    CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
  fi
fi
ENV_NAME="${ENV_NAME:-umil_wsl2}"

cd "$REPO"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION"
  exit 0
fi

tmux new-session -d -s "$SESSION" "bash -lc '
source \"$CONDA_SH\"
conda activate \"$ENV_NAME\"

# Regenerate and validate list files before training; this catches missing
# crop files or malformed feature shapes early.
python tools/make_xd_i3d_lists.py --feature-root \"$FEATURE_ROOT\" --modality RGB
python tools/validate_xd_i3d_features.py --feature-root \"$FEATURE_ROOT\"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main_umil_features.py \
  --feature-root \"$FEATURE_ROOT\" \
  --train-file labels/XD_rgb_train_i3d.txt \
  --test-file labels/XD_rgb_test_i3d.txt \
  --output \"$OUTPUT\" \
  --results-file \"$RESULTS\" \
  --batch-size ${BATCH_SIZE:-16} \
  --num-workers ${UMIL_NUM_WORKERS:-2} \
  --epochs ${EPOCHS:-20} \
  --umil-epoch ${UMIL_EPOCH:-12} \
  --use-text-labels \
  --clip-pretrained k400_32_8.pth \
  --w-semantic ${W_SEMANTIC:-0.05} \
  ${RESUME:+--resume \"$RESUME\" --resume-model-only}
'"

echo "Started tmux session: $SESSION"
echo "Attach with: tmux attach -t $SESSION"
