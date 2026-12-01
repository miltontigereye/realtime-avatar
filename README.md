# RealTime-Avatar Demo

Install the demo on a new computer, then create a talking-avatar video from a
portrait and your microphone or an audio file. The demo runs on port **8000**.

## 1. Prepare the new computer

These commands target **Ubuntu 24.04, x86-64, Python 3.12**, with an NVIDIA CUDA
GPU. The existing demo has been exercised on an RTX 5090 with 32 GB VRAM;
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

## 2. Get the demo files

On the new computer, clone the repository:

```bash
sudo apt install -y git
git clone https://github.com/miltontigereye/realtime-avatar.git ~/RealTime-Avatar
cd ~/RealTime-Avatar
```

If GitHub asks for authentication, use an account with access to the repository.
Do not copy an existing Python virtual environment between machines; create a
new one in step 3. Model weights and generated videos are not stored in Git.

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

The internal source paths above are installation details. Public model IDs,
API routes, and the demo URL remain generic.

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
step 3 after extracting.

</details>

## 3. Install Python dependencies

Run from the transferred project directory:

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
The commands pin the main runtime versions used by the existing demo;
other dependencies are resolved from the project's package requirements.
Use this environment rather than installing packages into system Python.

## 4. Check the installation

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

## 5. Start the demo on port 8000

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

## 6. Download weights and create your first video

1. Open the demo and keep the sample portrait, or upload your own portrait.
2. Select **Fast** for the first test. Leave compilation disabled.
3. Click **Try sample audio**.
4. Wait for model loading. Missing weights download automatically from the model
   host into the cache selected above. The first use can take substantially longer
   than later sessions; watch the server terminal for download progress or errors.
5. Wait for the generated video to finish, then click **Download video**.

Only the selected profile's required files download. Shared files are reused.
The first time you select **Quality**, additional files may download. You do not
need to download weights manually. Downloads require sufficient disk space,
internet access, and access to the configured model repositories. If a repository
returns an authorization or license-acceptance error, follow that repository's
access instructions and authenticate with the model host before retrying.

To use your own speech, upload an audio file and click **Stream audio file**, or
click **Start microphone** and allow microphone access. Click **Finish stream**
when you finish speaking. **Cancel** stops pending input. Only one session can
generate video at a time, and generation may take longer than playback.

Session files are saved under `runs/avatar-api/<session-id>/`. Download links
are available while the server retains the session. After a restart, existing
files stay on disk, but the old download URLs are no longer available.

## 7. Access from another computer

For access on the same network, start the server with:

```bash
export AVATAR_API_PYTHON="$PWD/.venv-demo/bin/python"
export HF_HOME="$HOME/.cache/realtime-avatar"
bash run_api.sh --host 0.0.0.0 --port 8000
```

Open `http://<server-ip>:8000/demo` from the other computer. The server's firewall
must allow incoming TCP port 8000 from your network. This makes the service
available on the network; it does not create a public internet address. The
service has no built-in login, so use it on a trusted network or behind an
authenticated proxy.

Microphone access requires **localhost or HTTPS**. If SSH access is available,
run this on the computer with your microphone:

```bash
ssh -L 8000:127.0.0.1:8000 user@server
```

Then open <http://localhost:8000/demo> on that computer. With this tunnel, the
server may keep its loopback binding from step 5.

For an HTTPS reverse proxy that supports WebSockets, configure its exact public
origin before starting the server:

```bash
export AVATAR_PUBLIC_ORIGIN=https://avatar.example.com
export AVATAR_API_PYTHON="$PWD/.venv-demo/bin/python"
export HF_HOME="$HOME/.cache/realtime-avatar"
bash run_api.sh --host 0.0.0.0 --port 8000
```

Replace the example domain with your actual proxy domain. Setting this variable
allows that browser origin; it does not provision a domain, TLS, or a proxy.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Python executable not found | Run step 3, then set `AVATAR_API_PYTHON` as shown in step 5. |
| `nvidia-smi` fails or CUDA is unavailable | Check the driver, reboot if it was just installed, and confirm the CUDA-enabled PyTorch packages are installed in `.venv-demo`. |
| Import or dependency errors | Run the installation commands and `pip check` using `.venv-demo/bin/python`, then repeat step 4. |
| Missing source or sample files | Get the current source from step 2 and download/provide the sample files, or upload your own portrait and audio. |
| Port 8000 is already in use | Stop the earlier demo with `Ctrl+C`, or inspect the listener using `ss -ltnp 'sport = :8000'`. |
| No video during the first session | Check terminal output for model downloads, loading progress, or a failure. Discovery and page loading alone do not verify inference. |
| CUDA out of memory | Close other GPU applications, finish/cancel the current session, release GPU memory in the demo, and retry Fast with compilation disabled. |
| Download failure or disk full | Restore internet access or free disk space, then retry. Keep `HF_HOME` unchanged to reuse cached files. |
| Microphone unavailable | Use Chrome or Edge on localhost or HTTPS, and allow microphone access in browser settings. |
| GPU busy after cancellation | Wait for the current GPU operation and cleanup to finish before starting another session. |

For subsequent runs, repeat **step 5**; dependencies and cached weights are reused.
