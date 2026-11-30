#!/usr/bin/env bash
set -euo pipefail
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=4 EXT_PARALLEL=2
export OMP_NUM_THREADS=4
venv=/workspace/avatar/research/aura/environments/sage-20261123-01
uv pip install --python "$venv/bin/python" setuptools==80.9.0 wheel==0.45.1 ninja==1.11.1.4
export PATH="$venv/bin:$PATH"
cd /tmp/aura-sage-build-20261123-01
uv pip install --python "$venv/bin/python" --no-deps --no-build-isolation .
touch /workspace/avatar/research/aura/experiments/rtx1-sage-001/BUILD_OK
