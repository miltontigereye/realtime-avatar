# SageAttention experiment on rtx1

All work is remote via SSH. The main demo on port 8000 remains on its previously validated backend. No local files or demo dependencies were changed.

A separate Python 3.11 environment at environments/sage-20261123-01 reads the existing baseline dependency directory through a .pth file and installs SageAttention only in its own site-packages. CUDA 12.8 builds SM 12.0 kernels. Pinned upstream revision: d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5 (SageAttention 2.2.0), Apache-2.0. Source is under research_kernels/SageAttention-20261123-01.

## Current fast mode profile

At 672x448, four steps, the instrumented means after warm-up are: audio features 18.6 ms, audio tokens 1.1 ms, DiT 445.4 ms, VAE 295.3 ms, pixel conversion/transfer/encoder queue 4.2 ms, total 768.3 ms. Instrumented profiling deliberately synchronizes CUDA; it is diagnostic. Trace and kernel tables are under runs/rtx1-sage-20261123-01/current-fast-profile.

## Matched short throughput screen

| DiT self-attention | Generation FPS | Throughput change | P99 chunk seconds |
| --- | --- | --- | --- |
| Original SDPA | 20.976 | control | 0.769 |
| Sage INT8 QK / FP16 values | 22.216 | +5.91% | 0.726 |
| Sage INT8 QK / FP8 values | 22.962 | +9.47% | 0.703 |

Same model, portrait, cyclic speech, seed, 672x448 resolution, released four timesteps, BF16 model weights, VAE, KV window and compiled execution. Twenty measured 16-frame chunks per variant, after six warm-up chunks. No new graphs during measurement; output finite. The service monitor observed no concurrent demo session. Combined server pipeline timing includes audio, DiT, VAE, GPU pixel packing, transfer and encoder submission; it excludes setup/compilation, final encoder drain and browser playback. This is not a new sustained-streaming claim.

Only long DiT self-attention calls use SageAttention. Text/audio cross-attention and VAE attention remain on original SDPA. Custom PyTorch operators provide fake tensor definitions for full-graph compilation; the real CUDA implementations use per-warp QK quantization, as required by the pinned SM 12.0 dispatch. FP8 PV accumulation uses fp32+fp16; the FP16-value variant uses FP32 accumulation.

## Numerical diagnostics and limits

At the full 672x448 cache length (Q=5880, K=15288), kernel mean times including quantization/smoothing are 1.630 ms (original), 1.323 ms (Sage FP16 values), and 1.124 ms (Sage FP8 values). Random-tensor relative L2 differences are 1.30% and 3.91% respectively.

Raw video comparisons use three spatially subsampled frames from each of seven matching chunks (21 sampled frames per variant), before MP4 compression. Sampled PSNR ranges: 44.12–53.51 dB for FP16 values and 40.01–49.30 dB for FP8 values. These measure differences from baseline and do not establish lip-sync, identity preservation or lossless acceleration. Independent multi-input quality validation is still required before promoting a quantized backend.

20 tests pass, covering existing streaming behavior, cache equivalence, pixel packing, startup cleanup, unchanged cross/audio attention dispatch, and compiler fake tensor shape/dtype/layout. Full videos, raw sampled frames, metrics, numerical comparisons and source provenance are in runs/rtx1-sage-20261123-01. The exact initially executed benchmark is preserved there as benchmark_sage.executed.py; the experiment source later gained an import guard for reuse by the native-resolution test.

The native 768x512 follow-up is implemented in benchmark_native.py and records separate results in runs/rtx1-sage-native-20261123-01. It runs a paced three-minute test only if the candidate's P99 16-frame deadline screen passes.

## Optional isolated demo

`AURA_ATTENTION_BACKEND=sage_fp16_self bash run_sage_server.sh --host 127.0.0.1 --port 8001` starts an opt-in experimental demo from this directory. Use `sage_fp8_self` for the faster measured variant. It uses the isolated environment and labels quality validation as pending. It is not started automatically and does not replace the validated server on port 8000.

The experimental launcher's default is the faster `sage_fp8_self` variant at 672x448. Set `AURA_ATTENTION_BACKEND=sage_fp16_self` for the closer numerical match. Set `AURA_OUTPUT_PROFILE=native` with `sage_fp8_self` for 768x512; this mode checks that its separate native paced-render gate passed before loading a session. Both remain explicitly experimental while independent quality checks are pending.

## Native resolution and paced result

Matched 768x512 short screens: original SDPA 14.940 FPS, Sage FP8 values 16.888 FPS. The quantized candidate then passed a separate three-minute paced test: 16.774 generated FPS, P99 0.968472 s and maximum 0.974738 s per 16-frame chunk. Maximum input-start lag was 16.09 ms. No measured recompilations; no dropped input samples; allocated GPU memory first/last approximately 10869.52 MiB; sampled video queue <=1 and audio queue 0. This is a renderer/encoder deadline pass at native resolution, not a microphone-to-browser latency or perceptual-quality pass. Same single portrait and repeated sample speech; setup and warm-up excluded.

Native sampled raw-frame PSNR versus the matched original backend ranges from 40.96 to 53.32 dB. The independent lip-sync/identity quality gate remains pending. Evidence: runs/rtx1-sage-native-20261123-01 and runs/rtx1-sage-native-paced-20261123-01.

24 tests pass after adding profile guards that reject failed native pace gates and unmeasured native/backend combinations. The experimental fast preview is listening on remote localhost:8002 (tmux aura-sage-preview), using the 672x448 FP8-value mode by default. Port 8001 was already occupied and was left untouched. The validated demo on port 8000 and its dependencies are unchanged. Preview requests still need a cold model load and compilation warm-up.

To run the native profile separately from this experiment directory: `AURA_OUTPUT_PROFILE=native AURA_ATTENTION_BACKEND=sage_fp8_self bash run_sage_server.sh --host 127.0.0.1 --port <free-port>`. Use only one active inference session when comparing the single-stream benchmark numbers.
