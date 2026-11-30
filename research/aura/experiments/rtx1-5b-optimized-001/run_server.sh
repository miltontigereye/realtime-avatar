#!/usr/bin/env bash
set -euo pipefail
cd /workspace/avatar/research/aura/experiments/rtx1-5b-optimized-001
export HF_HOME=/workspace/cache/huggingface HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=/workspace/avatar/research/aura/experiments/rtx1-vae-002/.inductor-cache
export TORCHINDUCTOR_COMPILE_THREADS=8
export AURA_PUBLIC_ORIGIN="${AURA_PUBLIC_ORIGIN:-https://2ipsk1ylcb0iqi-8000.proxy.runpod.net}"
exec /workspace/avatar/research/aura/.venv/bin/python -u serve_optimized.py "$@"
