"""Replace the idle public demo after validation; restore its launcher on startup failure."""
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "experiments/rtx1-lighttae-demo-001"


def health(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/config", timeout=3) as response:
        return json.load(response)


def launch(folder, script, log):
    return subprocess.Popen(["bash", str(folder / script), "--host", "0.0.0.0", "--port", "8000"],
                            cwd=folder, stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)


def main():
    before = {str(port): health(port) for port in (8000, 8002, 8004)}
    if any(row["busy"] for row in before.values()):
        raise RuntimeError("A demo is active; leave it running")
    web_run = ROOT / "runs/rtx1-5b-web-20261124-02/results.json"
    result = json.loads(web_run.read_text())[0]
    assert result["resolution"] == [1280, 704]
    assert result["runtime"]["decoder"] == "lighttaew2_2_v2.safetensors"
    assert result["streamed_bytes"] > 0
    quality_run = ROOT / "runs/rtx1-5b-quality-20261124-01/quality-lighttae_v2.json"
    quality = json.loads(quality_run.read_text())
    assert quality["automated_gate_passed"], "Do not deploy a failed decoder quality screen"
    pid = 97546
    command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    assert "serve_lighttae.py" in command and "8000" in command, command
    assert Path(f"/proc/{pid}/cwd").resolve() == OLD
    (HERE / "deployment-before.json").write_text(json.dumps({"health": before, "pid": pid, "command": command}, indent=2))
    os.kill(pid, signal.SIGTERM)
    for _ in range(50):
        if not Path(f"/proc/{pid}").exists():
            break
        time.sleep(.1)
    process = launch(HERE, "run_server.sh", (HERE / "public-server.log").open("w"))
    try:
        for _ in range(55):
            if process.poll() is not None:
                raise RuntimeError("New demo exited during startup")
            try:
                status = health(8000)
                break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("New demo did not become healthy")
    except Exception:
        process.terminate()
        rollback = launch(OLD, "run_lighttae_server.sh", (HERE / "rollback.log").open("w"))
        (HERE / "ROLLBACK").write_text(str(rollback.pid))
        raise
    (HERE / "public-server.pid").write_text(str(process.pid) + "\n")
    (HERE / "deployment.json").write_text(json.dumps({"pid": process.pid, "health": status,
        "port": 8000, "default_model": "aura-5b", "models": ["aura-1.3b", "aura-5b"],
        "validation_run": str(web_run), "quality_run": str(quality_run),
        "prior_launcher": str(OLD / "run_lighttae_server.sh")}, indent=2))
    print("DEPLOYED", process.pid, status, flush=True)


if __name__ == "__main__":
    main()
