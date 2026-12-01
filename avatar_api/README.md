# Shared avatar research API

From the RealTime-Avatar checkout:

```bash
./run_api.sh --host 127.0.0.1 --port 7860
```

- Home and complete API guide: <http://127.0.0.1:7860/>
- Avatar demo: <http://127.0.0.1:7860/demo>
- Model discovery: `GET /api/v1/models`
- Service status: `GET /api/v1/config`

The launcher uses `research/aura/.venv/bin/python`. Follow the Aura checkout's
installation instructions to prepare dependencies and weights. Override the
interpreter with `AVATAR_API_PYTHON`. Inference requires CUDA and FFmpeg; model
weights load on WebSocket connection. The old Aura `run_web_demo.sh` launcher
also starts this service, from the same parent checkout.

The home page documents every endpoint, multipart field, PCM and fragmented-MP4
message, queue limit, completion/cancellation behavior, error status and a complete
Python streaming client. Source: `avatar_api/static/index.html`.

The service defaults to loopback and has no authentication. Use an SSH tunnel or
an authenticated TLS proxy for remote access. Set `AVATAR_PUBLIC_ORIGIN` to the
proxy's exact browser origin (`AURA_PUBLIC_ORIGIN` is a compatibility alias).

## Backend structure

`server.py` owns sessions, validation, WebSocket transport, bounded input/output
queues and one GPU reservation. `registry.py` declares models and lazy backend
factories. `research/aura/web/backend.py` implements the first adapter, preserving
Aura's persistent streaming audio, KV and VAE state. The demo uses this API
rather than a separate server implementation.

To add another research model:

1. Add a `ModelSpec` in `MODELS` with a stable public model ID and display name,
   plus private research and backend-model keys. `describe()` exposes only public
   capabilities; backend names never appear in model discovery. The initial public
   profiles are `avatar-fast` and `avatar-quality`.
2. Register a lazy factory in `BACKENDS` under that research key.
3. Implement `Backend.run(session)` and `Backend.unload()`. Consume mono 24 kHz
   Float32 samples from `session.audio`, check cancellation, and emit documented
   events and fragmented MP4 bytes via `session.emit()`.
4. Save the final video to `session.directory / "stream.mp4"`, set
   `session.complete` only on successful completion, and emit `done` with the
   versioned download path. Release model and stream resources in cleanup.

The server selects the backend from the model registry. Only one backend is
resident at a time. Models within Aura reuse the same adapter and switch cached
weights as needed. No other research models are advertised as implemented.

Runtime files are saved in `runs/avatar-api/<session-id>/`. Session lookup is
in memory: after restart, files persist but old HTTP download URLs return 404.
Delete cancels a session; it does not remove artifacts. Idle weights can be
released with `POST /api/v1/unload`. Unconnected reservations expire after
60 seconds, checked every 10 seconds.

Legacy `/api/config`, `/api/sessions`, session stream/video/delete, and
`/api/unload` paths remain aliases. New clients should use `/api/v1`.

## CPU validation

```bash
research/aura/.venv/bin/python -m unittest discover -s tests -p test_avatar_api.py -v
cd research/aura
OMP_NUM_THREADS=4 .venv/bin/python -m unittest discover -s tests -v
```

Shared API tests use a fake backend to exercise the actual HTTP/WebSocket
session lifecycle without loading weights. Aura's existing tests cover queue
boundaries, cancellation, origins, media timestamps and incremental muxing.
These checks do not measure GPU generation quality or throughput.

## RTX 1 deployment

`run_rtx1.sh` starts the shared API with the existing optimized inference snapshot
on RTX 1. It reuses that machine's Python environment, cached weights, compilation
cache, and media encoder. `avatar_api/rtx1.py` connects the snapshot to the common
backend interface; public model IDs and URLs remain generic. Compilation is
managed internally for this deployment.

The deployed release is selected by `/workspace/avatar/current`; its process ID,
previous launcher, and public origin are recorded in `/workspace/avatar/deployment.json`.
The service listens on port 8000. Source releases, session outputs and logs stay
in `/workspace/avatar/releases/<release>/`. The previous inference snapshot and
launcher are retained for rollback.

To start the selected release manually when port 8000 is free:

```bash
cd /workspace/avatar/current
export AVATAR_PUBLIC_ORIGIN=https://2ipsk1ylcb0iqi-8000.proxy.runpod.net
bash run_rtx1.sh --host 0.0.0.0 --port 8000
```

The public demo is `/demo`, the API guide is `/`, and model discovery is
`/api/v1/models` on the configured public origin.
