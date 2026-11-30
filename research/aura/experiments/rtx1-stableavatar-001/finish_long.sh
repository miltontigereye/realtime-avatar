#!/usr/bin/env bash
set -euo pipefail
cd /workspace/avatar/research/aura
while kill -0 "$1" 2>/dev/null; do sleep 5; done
test -f runs/rtx1-stableavatar-long-20261129-01/RENDERS_COMPLETE
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec environments/quality-20261123-01/bin/python -u experiments/rtx1-stableavatar-001/judge.py \
  --run runs/rtx1-stableavatar-long-20261129-01 --cases existing,producer --stability-only
