#!/usr/bin/env bash
# Launch only after the short render process exits; retain failures and all logs.
set -euo pipefail
cd /workspace/avatar/research/aura
while kill -0 "$1" 2>/dev/null; do sleep 5; done
test -f runs/rtx1-stableavatar-20261129-01/RENDERS_COMPLETE
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
environments/quality-20261123-01/bin/python -u experiments/rtx1-stableavatar-001/judge.py \
  --run runs/rtx1-stableavatar-20261129-01 > experiments/rtx1-stableavatar-001/judge-01.log 2>&1 &
judge_pid=$!
bash experiments/rtx1-stableavatar-001/run.sh --out runs/rtx1-stableavatar-long-20261129-01 \
  --seconds 60 --cases existing,producer > experiments/rtx1-stableavatar-001/render-long-01.log 2>&1
environments/quality-20261123-01/bin/python -u experiments/rtx1-stableavatar-001/judge.py \
  --run runs/rtx1-stableavatar-long-20261129-01 --cases existing,producer --stability-only \
  > experiments/rtx1-stableavatar-001/judge-long-01.log 2>&1
wait "$judge_pid"
