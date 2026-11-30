"""Freeze executed source, input/checkpoint hashes and environment for this deployment."""
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from aura.configs import CONFIGS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "runs/rtx1-5b-deployment-20261124-01"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


OUT.mkdir(exist_ok=False)
sources = [p for p in HERE.rglob("*") if p.is_file() and p.suffix in {".py", ".sh", ".js", ".html", ".css"}
           and "__pycache__" not in p.parts and "demo" not in p.relative_to(HERE).parts]
sources += [ROOT / "research_kernels/taehv-011dfc2/taehv.py",
            ROOT / "research_kernels/taehv-011dfc2/LICENSE"]
cfg = CONFIGS["aura-5b"]
weights = [Path(hf_hub_download(cfg.repo, cfg.checkpoint)),
           Path(hf_hub_download(cfg.wan_repo, cfg.vae)),
           ROOT / "research_kernels/lightx2v-autoencoders-wan22/lighttaew2_2_v2.safetensors"]
inputs = [HERE / "demo/portrait.jpg", HERE / "demo/speech.wav"]
qual = ROOT / "experiments/rtx1-quality-001/inputs"
inputs += [qual / name for name in ["portrait.jpg", "speech-24k.wav", "fashion_blogger-face.jpg",
           "fashion_blogger-24k.wav", "kitchen_grandmother-face.jpg", "kitchen_grandmother-24k.wav",
           "music_producer-face.jpg", "music_producer-24k.wav"]]
revision = subprocess.run(["git", "-C", "/workspace/avatar", "rev-parse", "HEAD"],
                          capture_output=True, text=True)
manifest = {"sources": {str(p): digest(p) for p in sources},
            "checkpoints": {str(p): digest(p) for p in weights},
            "inputs": {str(p): digest(p) for p in inputs},
            "decoder_revision": "043793f3b3a2ea8db7d0ed8b5a0e8134436d529b",
            "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], text=True),
            "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
            "revision_note": "Executed source hashes and source archive are authoritative for the copied experiment tree."}
(OUT / "provenance.json").write_text(json.dumps(manifest, indent=2))
with tarfile.open(OUT / "source.tar.gz", "w:gz") as archive:
    for p in sources:
        archive.add(p, arcname=str(p.relative_to(ROOT)))
(OUT / "packages.txt").write_text(subprocess.check_output(["uv", "pip", "freeze", "--python", str(ROOT / ".venv/bin/python")], text=True))
print(OUT, flush=True)
