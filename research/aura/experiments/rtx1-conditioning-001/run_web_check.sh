#!/usr/bin/env bash
set -euo pipefail
cd /workspace/avatar/research/aura/experiments/rtx1-conditioning-001
for attempt in $(seq 1 30); do
 if curl -sf http://127.0.0.1:8000/api/config > /dev/null; then break; fi
 sleep 2
done
export HF_HOME=/workspace/cache/huggingface OMP_NUM_THREADS=8
exec /workspace/avatar/research/aura/.venv/bin/python -u benchmark_web_fast.py --output /workspace/avatar/research/aura/runs/rtx1-fast-web-20261123-01
