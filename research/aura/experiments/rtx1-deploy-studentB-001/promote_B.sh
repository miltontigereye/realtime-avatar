#!/usr/bin/env bash
# Promote variant B to the public demo on rtx1:8000 with automatic rollback (user approved 2026-12-03).
set -u
OLD=/workspace/avatar/releases/demo-20261202-249fedad
NEW=/workspace/avatar/releases/demo-20261203-studentB
A=/workspace/avatar/research/aura
LOG=$NEW/promote-20261203.log
exec > >(tee -a $LOG) 2>&1
echo "PROMOTE_START $(date -u)"
cfg=$(curl -s --max-time 3 http://127.0.0.1:8000/api/config); echo "before: $cfg"
echo "$cfg" | grep -q '"busy": false' || { echo "ABORT: live demo busy"; exit 1; }
OLDPID=$(pgrep -f "avatar_api.rtx1 --host 0.0.0.0 --port 8000" | head -1); echo "old pid $OLDPID cwd $(readlink /proc/$OLDPID/cwd)"
cp /workspace/avatar/deployment.json $NEW/deployment-before.json
TESTPID=$(ss -ltnp | grep ":18001 " | grep -oE "pid=[0-9]+" | cut -d= -f2); [ -n "$TESTPID" ] && kill $TESTPID && echo "stopped test server $TESTPID"
kill $OLDPID; for i in $(seq 1 60); do [ -d /proc/$OLDPID ] || break; sleep 1; done; [ -d /proc/$OLDPID ] && kill -9 $OLDPID
echo "old demo stopped $(date -u)"
cd $NEW && (setsid nohup ./run_rtx1.sh --host 0.0.0.0 --port 8000 > $NEW/server.log 2>&1 < /dev/null &)
ok=0; for i in $(seq 1 120); do curl -s --max-time 3 http://127.0.0.1:8000/api/config > /tmp/cfg8000 && { ok=1; break; }; sleep 5; done
if [ $ok = 0 ]; then
  echo "NEW FAILED TO START - ROLLING BACK"; pkill -f "avatar_api.rtx1 --host 0.0.0.0 --port 8000"; sleep 3
  cd $OLD && (setsid nohup ./run_rtx1.sh --host 0.0.0.0 --port 8000 > $OLD/server-rollback.log 2>&1 < /dev/null &); exit 1
fi
NEWPID=$(pgrep -f "avatar_api.rtx1 --host 0.0.0.0 --port 8000" | head -1); echo "new pid $NEWPID health $(cat /tmp/cfg8000)"
cd $A
if ! .venv/bin/python experiments/rtx1-deploy-studentB-001/web_check.py --base http://127.0.0.1:8000 --out runs/rtx1-deploy-studentB-live-warm-20261203-01 --seconds 6 --warmup-chunks 0 > /tmp/warm8000.txt 2>&1 || ! grep -q '"errors": \[\]' runs/rtx1-deploy-studentB-live-warm-20261203-01/web-check.json; then
  cat /tmp/warm8000.txt; echo "WARM-UP FAILED - ROLLING BACK"; kill $NEWPID; sleep 5
  cd $OLD && (setsid nohup ./run_rtx1.sh --host 0.0.0.0 --port 8000 > $OLD/server-rollback.log 2>&1 < /dev/null &); exit 1
fi
tail -12 /tmp/warm8000.txt
.venv/bin/python experiments/rtx1-deploy-studentB-001/web_check.py --base http://127.0.0.1:8000 --out runs/rtx1-deploy-studentB-live-check-20261203-01 --seconds 20 2>&1 | tail -14
PUB=$(python3 -c "import json;print(json.load(open('/workspace/avatar/deployment.json'))['public_origin'])"); echo "public $PUB: $(curl -s --max-time 10 $PUB/api/config)"
python3 - <<PY
import json
d={"release":"$NEW","previous_release":"$OLD","previous_pid":$OLDPID,"previous_launcher":"$OLD/run_rtx1.sh","port":8000,
   "public_origin":"$PUB","pid":$NEWPID,"status":"running","model":"avatar-quality = AURA-5B variant B two-step student",
   "backend":"$A/experiments/rtx1-deploy-studentB-001/serve_studentB.py","rollback":"stop pid $NEWPID; cd $OLD && ./run_rtx1.sh --host 0.0.0.0 --port 8000",
   "approved_by_user":"2026-12-03 (deploy B; hands judged similar to deployed 4-step)"}
for p in ("/workspace/avatar/deployment.json","$NEW/deployment.json"): open(p,"w").write(json.dumps(d,indent=2))
print(json.dumps(d,indent=1))
PY
ln -sfn $NEW /workspace/avatar/current; echo "current -> $(readlink /workspace/avatar/current)"
echo "PROMOTE_DONE $(date -u)"
