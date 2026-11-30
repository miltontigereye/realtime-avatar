# AURA 1.3B fast mode on rtx1

All RealTime-Avatar work is performed on rtx1 via SSH, per the user instruction on 2026-11-23. Do not sync changes back to the local checkout. The SSH transport alias used here is rtx1-direct.

## Measured results

GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB. Model: AURA 1.3B, four released diffusion timesteps [1000, 745, 498, 255], BF16 transformer storage except FP32 time/audio modules, BF16 VAE. RoPE frequency angles are generated in FP64 with rotation arithmetic in FP32.

| Variant | Output resolution | Generated FPS | P99 seconds / 16-frame chunk | Evidence |
| --- | --- | --- | --- | --- |
| Original eager baseline | 768x512 | 8.004 | 2.01 | runs/rtx1-fps-20261123-01 |
| Best measured native variant | 768x512 | 15.187 | 1.065 | runs/rtx1-conditioning-20261123-01/conditioning_gpu_pixels |
| Reduced-resolution short screen | 672x448 | 20.998 | 0.769 | runs/rtx1-autotune-20261123-01/max_autotune_672x448 |
| Reduced-resolution paced, 180 chunks | 672x448 | 20.857 | 0.778 | runs/rtx1-realtime-20261123-01 |

The 180 measured chunks cover three minutes of audio at 16 playback FPS, after six warm-up chunks. Maximum render time was 0.781 s; maximum input-start lag was 5.53 ms. The video writer queue stayed at or below one queued chunk; the audio queue was empty at sampled chunk boundaries. Allocated GPU memory stayed at approximately 9271.49 MiB, with no measured recompilations. No input samples were dropped by the harness. FFprobe counted 2976 H.264 frames including six warm-up chunks, 186.04 seconds of media, 16 FPS, and an AAC audio stream.

Generation FPS divides decoded frames by time spent on audio features, DiT, VAE, pixel conversion, GPU-to-CPU transfer and encoder queue submission. It excludes pacing sleeps, model/portrait setup, compilation, final encoder drain and browser/network display. The paced test uses one portrait and repeated sample speech. These results establish the renderer/encoder pace gate at 672x448; they do not establish microphone-to-display latency, perceptual/lip-sync quality, performance for AURA 5B, or 16 FPS at native 768x512. The lower-resolution result must never be presented as a native-resolution speedup.

## Implementation

- Compile the DiT blocks and the causal VAE decoder. Keep VAE feature-cache layouts canonical across calls.
- Precompute fixed prompt projection, per-layer text K/V, reference patch embedding and the four timestep modulations per session. Clear prepared state with the session.
- Convert pixels on the GPU before copying uint8 RGB bytes to the CPU. CPU and GPU pixel bytes match in tests, including the first-chunk frame padding.
- Use a fixed 672x448 bucket for the fast demo. Keep all four timesteps, the KV window and the audio clock unchanged.
- Warm kernels using a disposable session before announcing audio readiness. Close dummy audio and VAE/KV state before starting the real session.

cuDNN convolution tuning and static compilation/fused audio alone did not improve the best native result. Forcing cuDNN attention globally failed on a VAE attention operation and is not enabled. No quantization was introduced.

## Run and restore

The active launcher is `experiments/rtx1-conditioning-001/run_fast_server.sh --host 0.0.0.0 --port 8000`, under tmux session `aura-web`. The dedicated fast UI supports AURA 1.3B only. First-session loading and warm-up can take minutes; the microphone starts after readiness. The original source and launcher remain in the main remote checkout.

Rollback: `bash runs/rtx1-realtime-20261123-01/restore_original_web.sh` (after checking that the demo has no active session).

18 focused tests passed, including cache equivalence through eviction, independent prompt caches, identical pixel bytes, warm-up cleanup, bounded audio and streaming MP4 behavior. The web integration check is saved under runs/rtx1-fast-web-20261123-01.

## Web integration result

The active HTTP/WebSocket demo passed a 22-chunk request using the same portrait/audio at 672x448 and 16 playback FPS. After two warm-up chunks, 320 measured frames took 15.41 seconds: **20.766 generation FPS**, P50 0.77 s and P95/P99 0.78 s per chunk (server timing rounded to 0.01 s). The MP4 contains H.264 video and AAC audio, duration 22.04 s. Evidence: `runs/rtx1-fast-web-20261123-01/results.json`, raw events, GPU samples and MP4.

Cold request-to-ready was 182.23 seconds, including an 84.52-second disposable warm-up session. The first real chunk took 1.28 seconds and the second 0.70 seconds; these are explicitly excluded from the steady-state web result. First-chunk latency remains a startup limitation. The model stays loaded for subsequent sessions. Pixel conversion occurs on the GPU before copying packed bytes to the CPU. Browser/microphone-to-display latency and independent perceptual quality were not measured.
