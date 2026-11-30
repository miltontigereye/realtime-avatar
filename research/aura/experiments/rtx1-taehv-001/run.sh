#!/usr/bin/env bash
set -euo pipefail
cd /workspace/avatar/research/aura/experiments/rtx1-taehv-001
export HF_HOME=/workspace/cache/huggingface HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:/workspace/avatar/research/aura/environments/fa4-20261123-01/bin:$PATH"
export PYTHONPATH=/workspace/avatar/research/aura/environments/sage-20261123-01/lib/python3.11/site-packages
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=/workspace/avatar/research/aura/experiments/rtx1-vae-002/.inductor-cache
export TORCHINDUCTOR_COMPILE_THREADS=8
exec /workspace/avatar/research/aura/environments/fa4-20261123-01/bin/python -u "${1:-render_speed.py}"
