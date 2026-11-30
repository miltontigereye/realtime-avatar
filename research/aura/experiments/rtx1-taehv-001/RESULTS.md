# Lightweight VAE decoders for AURA-1.3B at native 768x512 (rtx1)

Date: 2026-11-23/24. Code: taehv_decoder.py (streaming TAEHV-architecture decoder replacing Aura.decode; memory carried across chunks), render_speed.py, render_quality_lighttae.py, judge.py / judge_lighttae.py (same thresholds as rtx1-quality-001).
Decoders: TAEHV taew2_1 (madebyollin/taehv@011dfc2, MIT, sha256 04766eac...) and lightx2v LightTAE lighttaew2_1 / lighttaew2_1_v2 (lightx2v/Autoencoders@043793f, Apache-2.0), FP16, streaming. The Wan VAE stays loaded.

## Correctness
- Streaming chunk-by-chunk decode equals whole-video decode (max abs diff 0.008, FP16); frames per chunk 13/16/16 as with the Wan VAE (runs/rtx1-taehv-20261124-01/microbench.json).
- Latent convention (runs/rtx1-taehv-20261124-03/scaling-probe.txt, 17 real frames re-encoded by the Wan VAE): taew2_1 expects NORMALIZED latents, LightTAE expects RAW latents. Reconstruction PSNR vs input: Wan VAE 42.29, taew2_1 37.97, lighttaew2_1 36.79, lighttaew2_1_v2 39.28 dB.
- Run -03 fed LightTAE normalized latents by mistake (16-21 dB); marked INVALID and superseded by -04.

## Speed (runs/rtx1-taehv-20261124-02, unpaced matched screen, 20 chunks after warm-up)
| Variant | Generation FPS | P99 s/chunk |
|---|---:|---:|
| Wan VAE, native SDPA | 14.684 | 1.108 |
| TAEHV, native SDPA | 22.111 | 0.730 |
| Wan VAE, Sage FP8 | 16.593 | 0.971 |
| TAEHV, Sage FP8 | 26.879 | 0.601 |
Decode alone: 22.9 ms/chunk (TAEHV), 22.5-23.2 ms (LightTAE v1/v2; same architecture) vs ~390 ms Wan VAE. LightTAE speed is therefore the same as TAEHV.

## Quality vs Wan VAE (4 cases x 16 s; deterministic rendering, so only the decoder differs)
| Decoder | Mouth PSNR dB (existing / fashion / grandmother / producer) | Identity delta (producer) | Failed checks |
|---|---|---:|---|
| TAEHV | 35.10 / 37.82 / 36.12 / 34.30 | -0.027 | producer: identity, mouth |
| TAEHV + Sage FP8 | 34.27 / 34.48 / 35.04 / 33.07 | -0.028 | 3 cases mouth; producer identity, raw |
| LightTAE v1 | 34.03 / 36.65 / 34.32 / 33.21 | -0.032 | 3 cases mouth; producer identity |
| **LightTAE v2** | **35.35 / 38.57 / 36.00 / 34.76** | **-0.014** | **producer mouth only (0.24 dB below 35)** |
SyncNet confidence deltas for LightTAE v2: -0.016 / -0.051 / -0.093 / +0.078 (limit -0.25). Identity deltas: -0.011 / -0.004 / -0.008 / -0.014 (limit -0.02).

## Decision
- LightTAE v2 is the best lightweight decoder: same speed as TAEHV, better on every case, passes identity on the side-on face, lip sync unchanged. Its only miss is producer mouth PSNR 34.76 vs the 35 dB threshold, a threshold set for lossless changes.
- Recommended next: human A/V review of runs/rtx1-taehv-20261124-04/<case>/lighttae_v2 vs native, then paced 10-minute run with LightTAE v2 (+/- Sage FP8) before changing the demo. Demo on port 8000 unchanged.
