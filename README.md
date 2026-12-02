# RealTime-Avatar Demo and API

A real-time talking-avatar service: upload a portrait, stream speech from a microphone or a file,
and receive a lip-synced video with the speech as it is generated.

| | Deployed service (December 2026) |
| --- | --- |
| Model | **AURA-5B**, accepted two-step student (API id `avatar-quality`) |
| Output | 1280×704, 25 fps playback, H.264 + AAC (fragmented MP4) |
| Generation speed | ≈33 fps (0.49 s per 16-frame chunk through the web API; real time needs ≤ 0.64 s) |
| GPU | NVIDIA RTX PRO 6000 Blackwell (96 GB); about 26 GB used by the service |
| Public URL | <https://2ipsk1ylcb0iqi-8000.proxy.runpod.net> (demo at `/demo`, API guide at `/`) |

This README has three parts:

- **[Part A](#part-a--recreate-the-deployed-aura-5b-service)**: rebuild the deployed service exactly
  (same model, speed optimisations and checks).
- **[Part B](#part-b--api-guide)**: use the HTTP and WebSocket API.
- **[Part C](#part-c--generic-local-install)**: the earlier generic local install (simpler, not real time
  for 5B).

---

## Part A — Recreate the deployed AURA-5B service

The deployed service is a **release folder** (API server and web pages) plus a **backend** that loads
AURA-5B with four speed changes, each validated in the internal results ledger (`docs/rtx-aura-results.md`, kept outside this public repository):

1. **Two-step student**: LoRA and timestep adjustments trained on top of AURA-5B; the first chunk
   still uses the original four steps.
2. **Write-time RoPE** (`kv_rope.py`): keys are rotated once when cached (exact for AURA-5B).
3. **cuDNN BF16 attention** (`bf16_attention.py`) for the visual self-attention.
4. **Asynchronous output muxer** (`async_mux.py`): packing and encoding overlap the next chunk.

Several of these files are research artifacts that are **not in Git**, and some modules contain
absolute paths. **Install everything under `/workspace/avatar`** (or create that path as a symlink).

### A1. What you need

| Item | Requirement |
| --- | --- |
| OS | Linux x86-64 (validated: Ubuntu on RunPod, Python 3.11 and 3.12) |
| GPU | NVIDIA GPU with ≥ 32 GB free VRAM. Only the RTX PRO 6000 Blackwell (96 GB) is validated; speed numbers apply to it only |
| Driver | NVIDIA driver supporting CUDA 12.8 |
| Tools | `ffmpeg`, `curl`, [`uv`](https://docs.astral.sh/uv/) |
| Disk | ~15 GB for the Python environment and code, ~37 GB for model weights (local SSD recommended) |

### A2. Files

| Path under `/workspace/avatar` | Contents | Size |
| --- | --- | --- |
| `releases/demo-20261203-studentAccepted/` | `avatar_api/` (server, registry, web pages), `research/aura/web/`, `run_rtx1.sh` | 49 MB |
| `research/aura/` | `aura` package, `pyproject.toml`, `uv.lock`, `demo/portrait.jpg`, `demo/speech.wav` | small |
| `research/aura/experiments/rtx1-deploy-studentB-001/` | `serve_studentAccepted.py`, `kv_rope.py`, `bf16_attention.py`, `student_infer.py`, `async_mux.py`, `student-accepted-00600.pt`, `web_check.py`, `promote_accepted.sh`, `SHA256SUMS` | 184 MB |
| `research/aura/experiments/rtx1-5b-optimized-001/` | model code actually imported (`aura/`, `web/`, `rope_variants.py`, `taehv_decoder.py`) | 11 MB without `demo/` |
| `research/aura/experiments/rtx1-taehv-001/` | decoder helpers on the import path | 2 MB |
| `research/aura/research_kernels/taehv-011dfc2/` | TAEHV decoder code (absolute path in `taehv_decoder.py`) | small |
| `research/aura/research_kernels/lightx2v-autoencoders-wan22/` | `lighttaew2_2_v2.safetensors` (Hugging Face `lightx2v/Autoencoders`, revision `043793f3b3a2ea8db7d0ed8b5a0e8134436d529b`) | 90 MB |

**Package them on a machine that has them** (for example the current server):

```bash
cd /workspace/avatar
tar czf /root/aura5b-demo-bundle.tgz \
  --exclude='__pycache__' --exclude='*.log' --exclude='.inductor-cache*' \
  --exclude='research/aura/experiments/rtx1-5b-optimized-001/demo' \
  docs releases/demo-20261203-studentAccepted \
  research/aura/aura research/aura/pyproject.toml research/aura/uv.lock research/aura/README.md \
  research/aura/LICENSE.txt research/aura/web research/aura/demo/portrait.jpg research/aura/demo/speech.wav \
  research/aura/experiments/rtx1-deploy-studentB-001 \
  research/aura/experiments/rtx1-5b-optimized-001 \
  research/aura/experiments/rtx1-taehv-001 \
  research/aura/research_kernels/taehv-011dfc2 \
  research/aura/research_kernels/lightx2v-autoencoders-wan22
sha256sum /root/aura5b-demo-bundle.tgz
```

Move it to the new machine. Between RunPod pods, `runpodctl send <file>` and
`runpodctl receive <code>` is fastest (~50 MB/s); `scp` also works. Then extract it and check its hash:

```bash
mkdir -p /workspace/avatar && cd /workspace/avatar
sha256sum /root/aura5b-demo-bundle.tgz       # must match the value printed on the source machine
tar xzf /root/aura5b-demo-bundle.tgz
```

### A3. Python environment

```bash
cd /workspace/avatar/research/aura
uv sync --frozen                 # creates research/aura/.venv from uv.lock (torch 2.8.0 + CUDA 12.8)
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected: `2.8.0+cu128 True <your GPU>`. The release launcher uses `research/aura/.venv/bin/python`
unless `AVATAR_API_PYTHON` points elsewhere.

### A4. Model weights (pinned revisions)

The server runs offline from a local Hugging Face cache. Download the exact revisions once:

```bash
cd /workspace/avatar/research/aura
export HF_HOME=/root/hfcache HF_HUB_DISABLE_XET=1
.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
spec = [
    ("kyutai/AURA-5B", "4442f4e4d59eb912ac09b8d1cc9d52522ee9b0d4",
     ["stage2_dmd/step-5000_merged.safetensors"]),
    ("Wan-AI/Wan2.2-TI2V-5B", "921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
     ["Wan2.2_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/tokenizer.json",
      "google/umt5-xxl/spiece.model", "google/umt5-xxl/tokenizer_config.json",
      "google/umt5-xxl/special_tokens_map.json"]),
    ("jonatasgrosman/wav2vec2-large-xlsr-53-english", "569a6236e92bd5f7652a0420bfe9bb94c5664080",
     ["model.safetensors", "config.json", "preprocessor_config.json", "vocab.json", "special_tokens_map.json"]),
]
for repo, rev, files in spec:
    for f in files:
        print(hf_hub_download(repo, f, revision=rev))
PY
# Make offline lookups (no revision argument) resolve to these snapshots.
for r in kyutai--AURA-5B:4442f4e4d59eb912ac09b8d1cc9d52522ee9b0d4 \
         Wan-AI--Wan2.2-TI2V-5B:921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
         jonatasgrosman--wav2vec2-large-xlsr-53-english:569a6236e92bd5f7652a0420bfe9bb94c5664080; do
  mkdir -p "$HF_HOME/hub/models--${r%%:*}/refs" && echo -n "${r##*:}" > "$HF_HOME/hub/models--${r%%:*}/refs/main"
done
```

If you keep the cache somewhere other than `/root/hfcache`, edit `HF_HOME` in `run_rtx1.sh`.

### A5. Integrity checks

```bash
cd /workspace/avatar/research/aura
sha256sum /root/hfcache/hub/models--kyutai--AURA-5B/snapshots/*/stage2_dmd/step-5000_merged.safetensors
#   59516ad54dab526260162dd86833a551400a78c6755cd8fb9bfc22f20277961b
sha256sum experiments/rtx1-deploy-studentB-001/student-accepted-00600.pt
#   e4e9a3e313e603dfbf4d0ebb5694d6785f4b5a103f7a15c7d1f1a83f70e22d21
sha256sum research_kernels/lightx2v-autoencoders-wan22/lighttaew2_2_v2.safetensors
#   8a85b34fcf31c639c8f9d66dc09ce5d63ead7c57910f54bc4089549306aa8c32
(cd experiments/rtx1-deploy-studentB-001 && sha256sum -c SHA256SUMS)
```

The backend also checks the student checkpoint's hash at load and refuses to start on a mismatch.

### A6. Start the service

The release launcher `releases/demo-20261203-studentAccepted/run_rtx1.sh` sets:

| Variable | Value | Purpose |
| --- | --- | --- |
| `HF_HOME` | `/root/hfcache` | weight cache from A4 |
| `AVATAR_OPTIMIZED_SOURCE` | `.../rtx1-deploy-studentB-001/serve_studentAccepted.py` | backend that loads the student |
| `AURA_PUBLIC_ORIGIN` | the public `https://…` origin | browsers on that origin may open the WebSocket (otherwise 403) |
| `TORCHINDUCTOR_CACHE_DIR` | `.../rtx1-vae-002/.inductor-cache` | reuses compiled kernels between restarts (optional) |

Set `AURA_PUBLIC_ORIGIN` to **your** public URL before the first start (edit the script or export it).
Then start the service:

```bash
cd /workspace/avatar/releases/demo-20261203-studentAccepted
export AURA_PUBLIC_ORIGIN=https://<your-public-host>        # for example the RunPod proxy URL for port 8000
setsid nohup ./run_rtx1.sh --host 0.0.0.0 --port 8000 > server.log 2>&1 < /dev/null &
curl -s http://127.0.0.1:8000/api/config
#   {"gpu": "...", "busy": false, "loaded_model": null, "sample_rate": 24000}
```

**Cold start.** Weights load and the student compiles on the **first** session after each start,
which takes about 2–2.5 minutes. Run one short session yourself (A7) so that no user sees this wait.
`/api/config` then reports `"loaded_model": "avatar-quality"`.

### A7. Warm up and verify

`web_check.py` runs a real session through the API: it creates a session, waits for `ready`,
streams the demo speech at real-time pace as 0.2 s PCM packets, collects chunk events, downloads the
MP4 and probes it.

```bash
cd /workspace/avatar/research/aura
CHECK=experiments/rtx1-deploy-studentB-001/web_check.py
# 1) warm-up (cold start, about 2.5 min)
.venv/bin/python $CHECK --base http://127.0.0.1:8000 --out runs/webcheck-warm-$(date +%s) --seconds 6 --warmup-chunks 0
# 2) measured session on the warm server
.venv/bin/python $CHECK --base http://127.0.0.1:8000 --out runs/webcheck-$(date +%s) --seconds 30
```

Accept the service when the measured session shows **no errors**, **`over_0.64: 0`**, a per-chunk
P50 of about 0.49 s (RTX PRO 6000), and a complete MP4 (1280×704, 25 fps, duration ≈ streamed audio).
Each `--out` folder must be new.

Also check that a browser can connect: open `<public URL>/demo`, choose **AURA-5B**, and click
**Try sample audio**. A 403 on the WebSocket means `AURA_PUBLIC_ORIGIN` does not match the page origin.

### A8. Promote a new release and roll back

Never edit a live release in place. Copy it to a new folder under `releases/`, change the copy, test
it on a **verified free** port (`ss -ltn | grep :<port>`), then promote it. On RunPod, port 8001 belongs
to the platform's nginx and forwards to port 8000, so a "test" there reaches the live service. Use, for
example, port 18001 for tests.

`experiments/rtx1-deploy-studentB-001/promote_accepted.sh` shows the full promotion sequence:

1. Refuse to start if `/api/config` reports `busy: true`.
2. Stop the old server and start the new release on port 8000.
3. Warm it up and run a measured session.
4. Test a WebSocket carrying the public `Origin` header.
5. Write `/workspace/avatar/deployment.json` and point `/workspace/avatar/current` at the release.
6. **Roll back automatically** to the previous release if any check fails.

To roll back by hand, use the command stored in `deployment.json`:

```bash
python3 -c "import json; print(json.load(open('/workspace/avatar/deployment.json'))['rollback'])"
```

### A9. Operating rules

- **One session at a time per GPU.** A second `POST /api/sessions` gets `409` while one is active.
  A session that never connects its WebSocket is cancelled after 60 s.
- **Do not run `nvidia-smi` on the serving GPU** during sessions or timing runs. It caused 0.25–0.46 s
  render stalls in our measurements. Use `/api/config` and `server.log` for monitoring.
- **Clients must pace audio.** The server buffers at most 6 s of PCM and ends a stream that overflows
  it. Start sending only after the `ready` event.
- **Sessions** are stored in `releases/<release>/runs/avatar-api/<session-id>/` (`portrait.jpg`,
  `stream.mp4`). Download URLs last until the server restarts; the files stay on disk.
- **Logs:** `releases/<release>/server.log` (one line per chunk with its render time).
- **No authentication.** Expose the service only through a URL you control.

---

## Part B — API guide

Base URL: `http://<host>:8000` (local) or the public origin. Routes are available under `/api/v1/...`;
`/api/config`, `/api/sessions` and the session stream also work without `v1`.

### B1. Discovery

| Method and path | Returns |
| --- | --- |
| `GET /api/v1/models` | `{"models": [{"id", "name", "fps", "chunk_seconds", "compile", "sample_rate", "generation_fps", "engine"}]}` |
| `GET /api/v1/config` | `{"gpu", "busy", "loaded_model", "sample_rate"}` |

Deployed model entry:

```json
{"id": "avatar-quality", "name": "AURA-5B", "fps": 25, "chunk_seconds": 0.64, "compile": false,
 "sample_rate": 24000, "generation_fps": 32.7, "engine": "2-step student"}
```

`fps` is the video's playback rate; `generation_fps` is the measured generation speed of the deployed
engine. Discovery does not load any weights.

### B2. Session lifecycle

1. **Create:** `POST /api/v1/sessions` as `multipart/form-data`:
   - `model`: `avatar-quality` (the default);
   - `compile`: `false`;
   - `image`: a JPEG, PNG or WebP portrait, optional (the server's sample portrait is used if absent).

   Response: `{"id": "<session-id>", "websocket": "/api/v1/sessions/<id>/stream"}`.
2. **Connect** the WebSocket within 60 s and keep it open for the whole session.
3. **Wait for `ready`**, then stream PCM in real time.
4. **Send `{"type": "finish"}`** when the speech ends, and read messages until `done` and the socket closes.
5. **Download** the MP4 from the `download` URL in `done`.

Other routes:

| Method and path | Purpose |
| --- | --- |
| `GET /api/v1/sessions/{id}` | status: `connected`, `complete`, `cancelled`, `active`, `received_seconds`, `generated_seconds`, `download` |
| `GET /api/v1/sessions/{id}/video` | completed MP4 (`404` until the session is complete) |
| `DELETE /api/v1/sessions/{id}` | cancel a session (also releases one that never connected) |
| `POST /api/v1/unload` | free the model from GPU memory (`409` during a session); the next session reloads it, about 2.5 min |
| `GET /sample/portrait.jpg`, `GET /sample/speech.wav` | sample inputs |

### B3. WebSocket protocol (`/api/v1/sessions/{id}/stream`)

**Client → server**

| Frame | Content |
| --- | --- |
| Binary | PCM audio: mono, **24 kHz**, little-endian **float32** in [-1, 1]. Each packet ≤ 64 KiB and a multiple of 4 bytes; 0.2 s (4,800 samples) per packet works well |
| Text | `{"type": "finish"}` (end of input; remaining audio is still rendered) or `{"type": "cancel"}` (stop now) |

**Server → client**

| Message | Fields |
| --- | --- |
| `status` | `state` (`loading`, `preparing`), `message` |
| `ready` | `fps`, `width`, `height`, `chunk_seconds`, `sample_rate`. **Start sending audio now** |
| `buffer` | `received_seconds`, `generated_seconds` (acknowledges each PCM packet) |
| `chunk` | `chunk` index, `generation_fps`, `render_seconds`, `generated_seconds`, `received_seconds` |
| Binary | fragmented MP4 (H.264 + AAC) bytes, playable as they arrive |
| `done` | `download` (relative URL, or `null` if nothing was generated), `generated_seconds` |
| `error` | `message`; stop sending and close |

Each chunk covers 0.64 s of audio (16 video frames). Real time requires `render_seconds` ≤ 0.64.
The deployed service measures about 0.49 s.

### B4. Limits and errors

| Condition | Response |
| --- | --- |
| Request body > 12 MB, image > 10 MB or > 24 megapixels, invalid image | `413` / `400` |
| Not `multipart/form-data`, unknown model | `400` |
| Another session is active | `409` "The GPU is busy" |
| WebSocket `Origin` not the server's own origin or `AURA_PUBLIC_ORIGIN` | `403` |
| More than 6 s of unread audio | stream ends with "Audio queue is full; pause capture while the model catches up" |
| Malformed PCM packet (size not a multiple of 4, non-finite values) | stream ends |

### B5. Examples

**curl** (create a session):

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/sessions \
  -F model=avatar-quality -F compile=false -F image=@portrait.jpg
```

**Python** (complete session; needs `aiohttp` and `numpy`; input is a mono 24 kHz 16-bit WAV):

```python
import asyncio, json, wave
import aiohttp, numpy as np

BASE = "http://127.0.0.1:8000"

async def main(portrait="portrait.jpg", speech="speech.wav"):
    with wave.open(speech) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype("<f4") / 32768
    async with aiohttp.ClientSession() as http:
        form = aiohttp.FormData()
        form.add_field("model", "avatar-quality")
        form.add_field("compile", "false")
        form.add_field("image", open(portrait, "rb").read(), filename="portrait.jpg", content_type="image/jpeg")
        async with http.post(BASE + "/api/v1/sessions", data=form) as r:
            r.raise_for_status()
            session = await r.json()

        async with http.ws_connect(BASE + session["websocket"]) as ws:
            async def feed():  # real-time pace: 0.2 s of audio every 0.2 s
                for i in range(0, len(pcm), 4800):
                    await ws.send_bytes(pcm[i:i + 4800].tobytes())
                    await asyncio.sleep(0.2)
                await ws.send_str(json.dumps({"type": "finish"}))

            video, feeder = bytearray(), None
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    video += msg.data                      # streamable fragmented MP4
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    event = json.loads(msg.data)
                    if event["type"] == "ready":
                        feeder = asyncio.create_task(feed())
                    elif event["type"] == "chunk":
                        print("chunk", event["chunk"], "render", event["render_seconds"], "s")
                    elif event["type"] in ("done", "error"):
                        print(event)
                        break
            if feeder:
                feeder.cancel()
        open("stream.mp4", "wb").write(video)

asyncio.run(main())
```

A browser client should use the same order: create the session, open the WebSocket from the same
origin, wait for `ready`, capture the microphone at 24 kHz (the demo page uses an AudioWorklet), send
float32 packets, and feed the binary stream to a `MediaSource` for live playback.

---

## Part C — Generic local install

This is the earlier setup: the generic `run_api.sh` server with the standard backend. It installs from
Git without the research artifacts in Part A. It serves the same single model entry (**AURA-5B**,
`avatar-quality`) but runs the released **four-step** model, without the two-step student or the speed
optimisations, so it is not real time, and the "≈33 fps generation" label in the model list refers to
the Part A deployment. Use Part A to reproduce the deployed service.

### C1. Prepare the new computer

These commands target **Ubuntu 24.04, x86-64, Python 3.12**, with an NVIDIA CUDA
GPU. This setup has been exercised on an RTX 5090 with 32 GB VRAM;
other GPUs and smaller memory configurations have not been validated here.
Allow tens of gigabytes for the Python environment and downloaded weights,
plus space for generated videos. Internet access is needed during installation
and for the first download of each model.

On Ubuntu, install the system dependencies:

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv python3-pip \
  build-essential ffmpeg libsndfile1 curl ca-certificates
nvidia-smi
```

`nvidia-smi` must show your GPU. If the NVIDIA driver is missing, install it
through Ubuntu's **Additional Drivers**, reboot, and run `nvidia-smi` again.
Use a current driver compatible with your GPU and CUDA 12.8. See the
[Ubuntu driver installation guide](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/)
and [NVIDIA compatibility guidance](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).

For Windows, first install an NVIDIA Windows driver and
[WSL 2 with Ubuntu](https://learn.microsoft.com/en-us/windows/wsl/install), then
run the Linux commands inside Ubuntu. Do not install a Linux GPU driver inside
WSL. This project's setup has not been validated on WSL; native Windows and
macOS installation are not covered by this guide.

### C2. Get the demo files

On the new computer, clone the repository:

```bash
sudo apt install -y git
git clone https://github.com/miltontigereye/realtime-avatar.git ~/RealTime-Avatar
cd ~/RealTime-Avatar
```

If GitHub asks for authentication, use an account with access to the repository.
Do not copy an existing Python virtual environment between machines; create a
new one in step C3. Model weights and generated videos are not stored in Git.

The sample portrait and audio are also kept outside Git. For the same sample
used by the online demo, download them before starting the server:

```bash
mkdir -p research/aura/demo
curl --fail --location --retry 3 \
  https://2ipsk1ylcb0iqi-8000.proxy.runpod.net/sample/portrait.jpg \
  --output research/aura/demo/portrait.jpg
curl --fail --location --retry 3 \
  https://2ipsk1ylcb0iqi-8000.proxy.runpod.net/sample/speech.wav \
  --output research/aura/demo/speech.wav
```

These sample downloads depend on the online demo being available. Alternatively,
place your own portrait at `research/aura/demo/portrait.jpg` and your own mono
24 kHz PCM16 WAV speech at `research/aura/demo/speech.wav`. You can also upload
your own portrait and audio directly in the browser; if the local sample files
are absent, the sample preview and **Try sample audio** will be unavailable.

<details>
<summary>Alternative: transfer the current local demo without GitHub</summary>

From the original computer's `RealTime-Avatar` directory:

```bash
tar --exclude='__pycache__' --exclude='*.pyc' \
  -czf /tmp/realtime-avatar-demo.tar.gz \
  README.md run_api.sh avatar_api \
  research/aura/pyproject.toml research/aura/README.md \
  research/aura/LICENSE.txt research/aura/aura \
  research/aura/web/__init__.py research/aura/web/server.py \
  research/aura/web/backend.py research/aura/web/media.py \
  research/aura/demo/portrait.jpg research/aura/demo/speech.wav
```

Transfer the archive to the new computer, then extract it into an empty folder:

```bash
mkdir -p ~/RealTime-Avatar
cd ~/RealTime-Avatar
tar --no-same-owner -xzf ~/Downloads/realtime-avatar-demo.tar.gz
```

Change the archive path if needed. This archive includes source code and sample
media, without weights, virtual environments, or generated videos. Continue with
step C3 after extracting.

</details>

### C3. Install Python dependencies

Run from the project directory:

```bash
python3.12 -m venv .venv-demo
.venv-demo/bin/python -m pip install --upgrade pip setuptools wheel

.venv-demo/bin/python -m pip install \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128

.venv-demo/bin/python -m pip install \
  -e ./research/aura \
  'torch==2.8.0' 'torchvision==0.23.0' 'torchaudio==2.8.0' \
  'transformers==4.57.6'

.venv-demo/bin/python -m pip check
```

The GPU packages use the official
[PyTorch 2.8 / CUDA 12.8 installation command](https://pytorch.org/get-started/previous-versions/#v280).
Use this environment rather than installing packages into system Python.

### C4. Check the installation

```bash
ffmpeg -version
.venv-demo/bin/python - <<'PY'
import torch
from avatar_api.server import create_app
from avatar_api.registry import aura_backend

print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA is unavailable: check the NVIDIA driver and GPU installation"
print("GPU:", torch.cuda.get_device_name(0))
x = torch.ones(1, device="cuda")
print("GPU calculation:", (x + 1).item())
print("Backend imports:", type(aura_backend()).__name__)
print("Demo server imports: OK")
PY
```

This checks imports and a basic GPU operation. It does not download weights or
verify a full video render. Complete the first-session steps below for that.

### C5. Start the demo on port 8000

Run these commands from the project directory in each new terminal session:

```bash
cd ~/RealTime-Avatar
export AVATAR_API_PYTHON="$PWD/.venv-demo/bin/python"
export HF_HOME="$HOME/.cache/realtime-avatar"
bash run_api.sh --host 127.0.0.1 --port 8000
```

`AVATAR_API_PYTHON` selects the environment created above. `HF_HOME` selects a
persistent weight cache; keep the same value on later runs to reuse downloads.
No virtual-environment activation is required.

Open in Chrome or Edge:

- **Demo:** <http://localhost:8000/demo>
- **API guide:** <http://localhost:8000/>
- **Available models:** <http://localhost:8000/api/v1/models>

Keep the terminal running. Press `Ctrl+C` to stop the server. Starting the server
and opening the page do not load weights or start generation.

### C6. Download weights and create your first video

1. Open the demo and keep the sample portrait, or upload your own portrait.
2. **AURA-5B** is the only model. Leave compilation disabled.
3. Click **Try sample audio**.
4. Wait for model loading. Missing weights download automatically from the model
   host into the cache selected above. The first use can take substantially longer
   than later sessions; watch the server terminal for download progress or errors.
5. Wait for the generated video to finish, then click **Download video**.

Only the required files download, and later sessions reuse them. You do not
need to download weights manually. If a repository returns an authorization or
license-acceptance error, follow that repository's access instructions and
authenticate with the model host before retrying.

To use your own speech, upload an audio file and click **Stream audio file**, or
click **Start microphone** and allow microphone access. Click **Finish stream**
when you finish speaking. **Cancel** stops pending input. Only one session can
generate video at a time, and generation may take longer than playback.

Session files are saved under `runs/avatar-api/<session-id>/`. Download links
are available while the server retains the session. After a restart, existing
files stay on disk, but the old download URLs are no longer available.

### C7. Access from another computer

For access on the same network, start the server with `--host 0.0.0.0`:

```bash
export AVATAR_API_PYTHON="$PWD/.venv-demo/bin/python"
export HF_HOME="$HOME/.cache/realtime-avatar"
bash run_api.sh --host 0.0.0.0 --port 8000
```

Open `http://<server-ip>:8000/demo` from the other computer. The server's firewall
must allow incoming TCP port 8000 from your network. The service has no built-in
login, so use it on a trusted network or behind an authenticated proxy.

Microphone access requires **localhost or HTTPS**. If SSH access is available,
run this on the computer with your microphone:

```bash
ssh -L 8000:127.0.0.1:8000 user@server
```

Then open <http://localhost:8000/demo> on that computer.

For an HTTPS reverse proxy that supports WebSockets, configure its exact public
origin before starting the server (`AVATAR_PUBLIC_ORIGIN` and `AURA_PUBLIC_ORIGIN` are equivalent):

```bash
export AVATAR_PUBLIC_ORIGIN=https://avatar.example.com
bash run_api.sh --host 0.0.0.0 --port 8000
```

---

## Troubleshooting

| Problem | What to check |
| --- | --- |
| `403` when the browser opens the stream | `AURA_PUBLIC_ORIGIN` (or `AVATAR_PUBLIC_ORIGIN`) must equal the page's origin exactly (scheme + host, no trailing slash). Restart after changing it. |
| First session waits ~2.5 min | Expected cold start (weight load + compilation). Warm up with A7 after every restart. |
| "Audio queue is full" | The client sent audio faster than real time, or before `ready`. Pace packets in real time. |
| `409` "The GPU is busy" | A session is active. Finish or cancel it (`DELETE /api/v1/sessions/{id}`); unconnected sessions expire after 60 s. |
| Chunks slower than 0.64 s | Check that nothing else runs on the GPU and nothing polls `nvidia-smi`. Speeds are validated only on the RTX PRO 6000. |
| Backend refuses to start: checkpoint hash mismatch | The student checkpoint is damaged or the wrong file. Restore it from the bundle and run A5. |
| `FileNotFoundError` for decoder weights or `taehv` | Files are not under `/workspace/avatar/research/aura/research_kernels/` (absolute path). See A2. |
| Port already in use | `ss -ltnp 'sport = :8000'`. On RunPod, ports such as 8001 are used by the platform; pick a verified free port for tests. |
| CUDA out of memory | Another process holds GPU memory, or two servers are loaded. Keep one service per GPU and leave about 10 GB of headroom. AURA-5B needs about 26 GB. |
| Python executable not found (Part C) | Run C3, then set `AVATAR_API_PYTHON` as shown in C5. |
| Import or dependency errors (Part C) | Re-run C3 and `pip check` with `.venv-demo/bin/python`, then repeat C4. |
| Microphone unavailable | Use Chrome or Edge on localhost or HTTPS and allow microphone access. |

Measurement records, quality evaluations and the history of the deployed model are kept in the
internal research ledger (`docs/rtx-aura-results.md`, `docs/rtx-aura-plan.md`), which is not part of this public repository.
