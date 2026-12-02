#!/usr/bin/env bash
# Promote the accepted detail student to rtx1:8000 (user decision 2026-12-03: accepted student, not variant B).
set -u
A=/workspace/avatar/research/aura; D=$A/experiments/rtx1-deploy-studentB-001
B=/workspace/avatar/releases/demo-20261203-studentB
ORIG=/workspace/avatar/releases/demo-20261202-249fedad
NEW=/workspace/avatar/releases/demo-20261203-studentAccepted
PUB=https://2ipsk1ylcb0iqi-8000.proxy.runpod.net
mkdir -p $NEW; LOG=$NEW/promote-20261203.log; exec > >(tee -a $LOG) 2>&1
echo "PROMOTE_START $(date -u)"
cp $A/runs/ckpt-detail-00600/student-00600.pt $D/student-accepted-00600.pt
(cd $D && sha256sum student-accepted-00600.pt serve_studentAccepted.py | tee -a SHA256SUMS)
cp -a $B/avatar_api $B/research $B/tests $B/README.md $B/run_api.sh $NEW/; mkdir -p $NEW/runs
sed -e "s|serve_studentB.py|serve_studentAccepted.py|" $B/run_rtx1.sh > $NEW/run_rtx1.sh; chmod +x $NEW/run_rtx1.sh; grep -E "SOURCE|ORIGIN|HF_HOME" $NEW/run_rtx1.sh
rollback() { echo "ROLLING BACK to 4-step release"; pkill -f "avatar_api.rtx1 --host 0.0.0.0 --port 8000"; sleep 5
  cd $ORIG && (AURA_PUBLIC_ORIGIN=$PUB HF_HOME=/root/hfcache setsid nohup ./run_rtx1.sh --host 0.0.0.0 --port 8000 > $ORIG/server-rollback.log 2>&1 < /dev/null &); exit 1; }
cfg=$(curl -s --max-time 3 http://127.0.0.1:8000/api/config); echo "before: $cfg"
OLDPID=$(pgrep -f "avatar_api.rtx1 --host 0.0.0.0 --port 8000" | head -1); echo "stopping $OLDPID ($(readlink /proc/$OLDPID/cwd))"
kill $OLDPID; for i in $(seq 1 60); do [ -d /proc/$OLDPID ] || break; sleep 1; done; [ -d /proc/$OLDPID ] && kill -9 $OLDPID
cd $NEW && (setsid nohup ./run_rtx1.sh --host 0.0.0.0 --port 8000 > $NEW/server.log 2>&1 < /dev/null &)
ok=0; for i in $(seq 1 120); do curl -s --max-time 3 http://127.0.0.1:8000/api/config >/dev/null && { ok=1; break; }; sleep 5; done; [ $ok = 1 ] || rollback
NEWPID=$(pgrep -f "avatar_api.rtx1 --host 0.0.0.0 --port 8000" | head -1)
echo "new pid $NEWPID cwd $(readlink /proc/$NEWPID/cwd) $(tr '\0' '\n' < /proc/$NEWPID/environ | grep -E 'PUBLIC_ORIGIN|OPTIMIZED_SOURCE' | tr '\n' ' ')"
cd $A
.venv/bin/python $D/web_check.py --base http://127.0.0.1:8000 --out runs/rtx1-deploy-accepted-live-warm-20261203-01 --seconds 6 --warmup-chunks 0 > /tmp/warmA.txt 2>&1
grep -q '"errors": \[\]' runs/rtx1-deploy-accepted-live-warm-20261203-01/web-check.json && grep -q '"chunks": [1-9]' runs/rtx1-deploy-accepted-live-warm-20261203-01/web-check.json || { cat /tmp/warmA.txt; rollback; }
grep -E "student|checkpoint" $NEW/server.log | head -2
.venv/bin/python $D/web_check.py --base http://127.0.0.1:8000 --out runs/rtx1-deploy-accepted-live-check-20261203-01 --seconds 20 2>&1 | tail -14
.venv/bin/python - <<PY || rollback
import asyncio, aiohttp, json
async def main():
    async with aiohttp.ClientSession() as c:
        form=aiohttp.FormData(); form.add_field("model","avatar-quality"); form.add_field("compile","false"); form.add_field("image", open("/workspace/avatar/research/aura/demo/portrait.jpg","rb").read(), filename="portrait.jpg", content_type="image/jpeg")
        async with c.post("http://127.0.0.1:8000/api/sessions", data=form) as r: s=await r.json()
        async with c.ws_connect("http://127.0.0.1:8000"+s["websocket"], origin="$PUB") as ws:
            await ws.send_str(json.dumps({"type": "cancel"}))
            async for m in ws: pass
    print("ORIGIN_WS_OK: browser origin $PUB accepted")
asyncio.run(main())
PY
for i in $(seq 1 30); do curl -s --max-time 3 http://127.0.0.1:8000/api/config | grep -q '"busy": false' && break; sleep 2; done
echo "local: $(curl -s --max-time 3 http://127.0.0.1:8000/api/config)"; echo "public: $(curl -s --max-time 10 $PUB/api/config)"
python3 - <<PY
import json
d={"release":"$NEW","previous_release":"$B","original_4step_release":"$ORIG","port":8000,"public_origin":"$PUB","pid":$NEWPID,"status":"running",
   "model":"avatar-quality = AURA-5B accepted detail two-step student (rtx3-student-detail-20261202-01 step 600)",
   "backend":"$D/serve_studentAccepted.py","checkpoint_sha256":"e4e9a3e313e603dfbf4d0ebb5694d6785f4b5a103f7a15c7d1f1a83f70e22d21",
   "rollback":"stop pid $NEWPID; cd $ORIG && AURA_PUBLIC_ORIGIN=$PUB HF_HOME=/root/hfcache ./run_rtx1.sh --host 0.0.0.0 --port 8000",
   "approved_by_user":"2026-12-03: deploy accepted student (not variant B)"}
for p in ("/workspace/avatar/deployment.json","$NEW/deployment.json"): open(p,"w").write(json.dumps(d,indent=2))
print(json.dumps(d,indent=1))
PY
ln -sfn $NEW /workspace/avatar/current; echo "current -> $(readlink /workspace/avatar/current)"
echo "PROMOTE_DONE $(date -u)"
