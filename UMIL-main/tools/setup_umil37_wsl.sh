#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${UMIL_ENV_NAME:-umil37}"
APEX_DIR="${UMIL_APEX_DIR:-/tmp/apex-umil}"
APEX_MODE="${UMIL_APEX_MODE:-auto}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is not on PATH. Install Miniconda/Anaconda or initialize conda for this shell." >&2
  exit 1
fi

eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Using existing conda environment: $ENV_NAME"
else
  conda create -n "$ENV_NAME" python=3.7 -y
fi

conda activate "$ENV_NAME"

conda install pytorch==1.10.0 torchvision==0.11.1 cudatoolkit=11.3 -c pytorch -c nvidia -y

python -m pip install --upgrade "pip<24" "setuptools<68" wheel
python -m pip install \
  numpy==1.21.6 \
  pandas \
  yacs \
  pyyaml \
  opencv-python-headless==4.5.5.64 \
  decord \
  ftfy \
  einops \
  termcolor \
  timm==0.4.12 \
  regex \
  tqdm \
  scipy==1.7.3 \
  scikit-learn==1.0.2 \
  matplotlib==3.5.3

python -m pip install mmcv-full==1.4.8 \
  -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html

if [ "$APEX_MODE" = "none" ]; then
  echo "Skipping Apex install because UMIL_APEX_MODE=none"
  exit 0
fi

if [ ! -d "$APEX_DIR/.git" ]; then
  git clone https://github.com/NVIDIA/apex "$APEX_DIR"
fi

if [ "$APEX_MODE" = "python" ]; then
  python -m pip install -v --disable-pip-version-check --no-cache-dir --no-build-isolation "$APEX_DIR"
  exit 0
fi

set +e
python -m pip install -v --disable-pip-version-check --no-cache-dir --no-build-isolation \
  --global-option="--cpp_ext" \
  --global-option="--cuda_ext" \
  "$APEX_DIR"
apex_status=$?
set -e

if [ "$apex_status" -ne 0 ]; then
  if [ "$APEX_MODE" = "cuda" ]; then
    echo "Apex CUDA extension install failed and UMIL_APEX_MODE=cuda forbids fallback." >&2
    exit "$apex_status"
  fi
  echo "Apex CUDA extension install failed. Falling back to Python-only Apex."
  set +e
  python -m pip install -v --disable-pip-version-check --no-cache-dir --no-build-isolation "$APEX_DIR"
  apex_python_status=$?
  set -e
  if [ "$apex_python_status" -ne 0 ]; then
    echo "Python-only Apex install failed. UMIL run scripts use TRAIN.OPT_LEVEL O0 and the local code handles missing Apex in that mode." >&2
    if [ "$APEX_MODE" = "python" ]; then
      exit "$apex_python_status"
    fi
  fi
fi
