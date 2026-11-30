#!/usr/bin/env bash
set -euo pipefail
cd /workspace/avatar/research/aura/experiments/rtx1-5b-optimized-001
export HF_HOME=/workspace/cache/huggingface HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=/workspace/avatar/research/aura/experiments/rtx1-vae-002/.inductor-cache
export TORCHINDUCTOR_COMPILE_THREADS=8
task_python=/workspace/avatar/research/aura/.venv/bin/python
"$task_python" - <<'PY'
import pathlib,time
result=pathlib.Path('/workspace/avatar/research/aura/runs/rtx1-5b-web-20261124-02/results.json')
for _ in range(360):
    if result.is_file():
        break
    time.sleep(5)
else:
    raise RuntimeError('Web validation did not finish within 30 minutes')
PY
"$task_python" check_correctness.py > correctness.log 2>&1
"$task_python" -u screen_quality.py > quality-render.log 2>&1
/workspace/avatar/research/aura/environments/quality-20261123-01/bin/python -u judge_quality.py lighttae_v2 > quality-judge.log 2>&1
"$task_python" archive.py > archive.log 2>&1
echo VALIDATION_COMPLETE
