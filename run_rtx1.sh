#!/usr/bin/env bash
# Launch the deployed real-time AURA-5B service (two-step student + write_rope + cuDNN BF16 + async muxer).
# Every setting can be overridden from the environment; see README Part A.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HF_HOME="${HF_HOME:-/root/hfcache}"
export AVATAR_OPTIMIZED_SOURCE="${AVATAR_OPTIMIZED_SOURCE:-/workspace/avatar/research/aura/experiments/rtx1-deploy-studentB-001/serve_studentAccepted.py}"
export AURA_PUBLIC_ORIGIN="${AURA_PUBLIC_ORIGIN:-https://2ipsk1ylcb0iqi-8000.proxy.runpod.net}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/workspace/avatar/research/aura/experiments/rtx1-vae-002/.inductor-cache}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-8}"
exec "${AVATAR_API_PYTHON:-/workspace/avatar/research/aura/.venv/bin/python}" -u -m avatar_api.rtx1 "$@"
