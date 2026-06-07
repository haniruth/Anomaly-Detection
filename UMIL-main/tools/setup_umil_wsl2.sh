#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

ENV_NAME="${UMIL_ENV_NAME:-umil_wsl2}"
PYTHON_VERSION="${UMIL_PYTHON_VERSION:-3.11}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is not on PATH. Install Miniconda/Anaconda or initialize conda for this shell." >&2
  exit 1
fi

eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Using existing conda environment: $ENV_NAME"
else
  conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" pip -y
fi

conda activate "$ENV_NAME"

python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url "$PYTORCH_INDEX_URL"
python -m pip install \
  "numpy==1.26.4" \
  pandas \
  yacs \
  pyyaml \
  opencv-python-headless \
  decord \
  ftfy \
  einops \
  termcolor \
  timm==0.4.12 \
  regex \
  tqdm \
  scipy \
  scikit-learn \
  matplotlib

conda install -n "$ENV_NAME" -c conda-forge ffmpeg -y

cd "$REPO_ROOT"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-umil}" \
  python tools/check_umil_env.py --allow-missing-apex

echo ""
echo "Environment ready. Activate it with:"
echo "  conda activate $ENV_NAME"
