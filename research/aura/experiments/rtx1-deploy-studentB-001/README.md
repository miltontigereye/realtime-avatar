# Deployed AURA-5B real-time backend

This folder is the backend of the public demo (API model id `avatar-quality`, shown as **AURA-5B**).
`../../../../run_rtx1.sh` points `AVATAR_OPTIMIZED_SOURCE` at `serve_studentAccepted.py`.

| File | Role |
| --- | --- |
| `serve_studentAccepted.py` | **Deployed backend**: AURA-5B native profile + accepted two-step student (LoRA + timestep deltas on later chunks, timesteps 1000/255; first chunk keeps the released four steps), `write_rope`, cuDNN BF16 attention, async muxer. Checks the checkpoint SHA-256 at load. |
| `kv_rope.py` | Write-time RoPE KV path (exact for AURA-5B's absolute positions). |
| `bf16_attention.py` | cuDNN BF16 visual self-attention. |
| `student_infer.py` | Loads the student's LoRA and timestep deltas into the released model. |
| `async_mux.py` | Overlaps pixel packing, GPU→CPU copy and FFmpeg submission with the next chunk. |
| `web_check.py` | End-to-end API check: session → real-time PCM over WebSocket → chunks → MP4. |
| `promote_accepted.sh` | Promotion to port 8000 with warm-up, browser-origin test and automatic rollback. |
| `serve_studentB.py`, `promote_B.sh` | The evaluated variant B (not deployed), kept for reproducibility. |
| `SHA256SUMS` | Hashes of the deployed files and checkpoints. |

**Weights are not in Git.** The backend expects `student-accepted-00600.pt` in this folder
(SHA-256 `e4e9a3e313e603dfbf4d0ebb5694d6785f4b5a103f7a15c7d1f1a83f70e22d21`); the base model and decoder
come from Hugging Face at pinned revisions. See README Part A for the bundle and download steps.
The AURA code and weights are under the Snap Inc. Non-Commercial License (research use only).

Measured on an RTX PRO 6000 Blackwell: 37.9 FPS in the renderer, 0.49 s per 16-frame chunk through the
web API (real time requires ≤ 0.64 s).
