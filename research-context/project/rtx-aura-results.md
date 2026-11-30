# RTX Aura experiment results

Updated: 2026-11-29 (Asia/Dhaka). Historical sections consolidate archived local baseline evidence and rtx1 reports. FP8 and 5B engineering measurements are from November 24; the StableAvatar-inspired overlap and SyncCache-inspired 1.3B/5B reuse pilots below were measured on November 29.

This is the single maintained results ledger for RTX Aura. See [plan and milestones](rtx-aura-plan.md) for future work and [literature review](literature-aura-acceleration.md) for untested ideas. Earlier per-experiment reports are retained as historical evidence; statements in them that the demo was unchanged describe their writing time.

Canonical locations, maintained with identical contents:
- Local: `/home/knoledge_base/RealTime-Avatar/docs/rtx-aura-results.md`
- rtx1: `/workspace/avatar/docs/rtx-aura-results.md`

Unless a local path is explicit, `runs/`, `experiments/` and `research_kernels/` below are relative to `/workspace/avatar/research/aura/` on rtx1. Historical raw remote evidence was not copied by the consolidation. New 5B JSON summaries and contact sheets are retained locally under the matching run IDs; videos and raw sampled arrays remain on rtx1. FP8 summaries, logs and source snapshots are also retained locally under `runs/rtx1-fp8-linear-20261124-01/`; videos, sampled faces and profiler traces remain on rtx1.

Current [public demo](https://2ipsk1ylcb0iqi-8000.proxy.runpod.net): the dual-model service defaults to 5B, with 1.3B still selectable. Its [5B configuration and verification](#native-5b-engineering-transfer-short-web-screen) are recorded below; the earlier 1.3B deployment section is historical.

## Publication evidence and claim ledger

All existing measurements below are **development/engineering evidence**. They have not been collected under the held-out paper protocol in [the plan](rtx-aura-plan.md). No result for the proposed mouth/audio-aware reuse method is recorded. Do not relabel historical four-case screens as the final benchmark or count chunks as independent quality samples.

| Claim ID | Candidate statement | Current supporting evidence | Publication status / missing evidence |
| --- | --- | --- | --- |
| C0 | Native 1.3B lightweight-decoder demo exceeds 16 FPS in a short web test | `rtx1-lighttae-web-20261124-01`: 22.5035 FPS, rounded P99 0.72 s | Supported only within stated short-test boundaries; needs repeated sustained testing for broader claims |
| C1 | LightTAE v2 preserves lip sync and identity | Four development cases in `rtx1-taehv-20261124-04` | Limited automated screen; producer mouth fidelity fails 35 dB; needs held-out data, uncertainty and human review |
| C2 / H1 | Proposed policy improves lip-sync–latency frontier over general reuse | None | Untested; P0–P3 required |
| C3 / H2 | Mouth/audio gating explains the improvement | None | Untested; matched-budget mechanism ablations required |
| C4 / H3 | Proposed system sustains native playback with bounded state | None for proposed method; historical paced tests use other profiles | Untested for proposed method and current ten-minute demo target; P4 required |
| C5 | Proposed method transfers to 5B or achieves native 25 FPS | General engineering profile: public 5B web screen 18.824 FPS, P99 0.85 s (`rtx1-5b-public-web-20261124-01`) | 25 FPS target fails; no proposed-method transfer evidence |
| C6 | Benefit generalizes beyond AURA / this GPU | None | Unsupported; additional models/hardware needed before making that claim |

No acceptance, novelty or main-conference-readiness claim follows from this ledger. Final conclusions must follow the observed results, including null or negative findings.

### Paper experiment register

Planned IDs below are reservations, not executed runs. Enter immutable run IDs and evidence when each is actually performed.

| ID | Experiment | Status | Intended output |
| --- | --- | --- | --- |
| E-P01 | Verified general-reuse versus candidate-policy pilot | Not run | Go/no-go and frozen budgets for P1 |
| E-P02 | Held-out main B0/B1/B2/B3/M comparison | Not run | Main table and Pareto curve |
| E-P03 | Uniform/random, region/audio and refresh ablations | Not run | Mechanism table |
| E-P04 | Speech transitions, pose/mask errors and drift | Not run | Failure/robustness analysis |
| E-P05 | Repeated ten-minute native tests and independent display latency | Not run under paper protocol | Sustained systems table/figure |
| E-P06 | 5B transfer and strong compatible acceleration comparisons | Not run | Model transfer table |
| E-P07 | Blinded paired human A/V evaluation | Not run | Perceptual evidence and uncertainty |

### Required record for each publication experiment

Use this schema here when results arrive; raw metrics/configuration stay in the referenced run directory:

```text
Experiment ID / hypothesis / development-or-final split:
Status: planned | running | valid | failed | invalid | superseded
Run IDs / date / source revision and hash / environment and kernel versions:
Model and checkpoint hashes / GPU / dimensions / playback FPS:
Steps / dtype / attention / decoder / cache window / audio lookahead:
Policy and gating overhead / requested and achieved compute budget:
Dataset manifest hash / rights / identity and clip counts / durations / seeds:
Predeclared metrics, regression margins and protocol revision:
Timing boundary / warm-up and measured sample counts / process repetitions:
Per-case quality and detection coverage / paired effects / 95% CI method:
Mean, P50, P95, P99, max latency / FPS / deadline misses:
Per-stage timing / queues / memory trajectory / dropped input / recompilation:
Causality, cache equivalence, eviction and conditioning checks:
Failures and exclusions with reasons / representative-case selection rule:
Raw evidence and commands to regenerate tables/figures:
Claim IDs supported, rejected or still unresolved / deployment state:
```

Freeze a protocol revision before final evaluation, record deviations, and retain every attempt. A final table row needs traceable metrics and settings, valid sample counts and uncertainty; otherwise mark it missing. A null result belongs in this ledger with the same provenance as a successful one. Citation verification belongs in literature; future work belongs in the plan.

## Prior 1.3B demo: verified on rtx1, 2026-11-24

Before the dual-model deployment below, process `python -u serve_lighttae.py --host 0.0.0.0 --port 8000` ran from `experiments/rtx1-lighttae-demo-001`. Launcher: `run_lighttae_server.sh` there. It subclasses FastAura and installs raw-latent LightTAE v2 (`research_kernels/lightx2v-autoencoders/lighttaew2_1_v2.safetensors`).

| Setting | Prior deployed value |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| Model / output / playback | AURA-1.3B / 768×512 / 16 FPS |
| Diffusion timesteps | [1000,745,498,255] |
| Precision | Transformer BF16, time/audio FP32; lightweight decoder FP16 |
| Attention | Original SDPA; no Sage quantization |
| Compilation | Static full-graph DiT blocks, `max-autotune-no-cudagraphs` |
| Runtime optimizations | Prepared conditioning, GPU pixel packing, disposable warm-up |
| Decoder | Streaming LightTAE v2, raw Wan latents |

**Actual short web integration result:** `runs/rtx1-lighttae-web-20261124-01`; also recorded in `experiments/rtx1-lighttae-demo-001/web-check.log`. Twenty measured chunks / 320 frames after two warm-up chunks: 14.22 s render time, **22.5035 generation FPS**, mean/P50 0.71 s and P95/P99 0.72 s. Server timing is rounded to 0.01 s. Request-to-ready 163.55 s, including 64.32 s disposable warm-up; first real warm-up chunks 0.96/0.60 s. Sampled peak whole-GPU memory 8,893 MiB. FFprobe confirms 768×512 H.264 at 16 FPS plus AAC, 22.043 s media duration. Input is the demo portrait and repeated demo speech, no dropped samples in this check.

Timing includes audio features, diffusion, decode, pixel transfer/conversion and encoder queue submission; excludes model/portrait setup, audio waits, encoder drain and browser/network playback. The metadata's `vae_dtype=BF16` describes the retained original VAE; the installed LightTAE decoder is FP16. A short web integration pass is not a ten-minute sustained or microphone-to-display result.

The browser live-edge fix in `WEB_LATENCY_FIX.md` adds a 300 ms start cushion, catch-up playback and a microphone latency readout. Its roughly two-second voice-to-screen estimate is explanatory, not an independently measured latency distribution. JavaScript syntax passed; a transient broken upload was restored and is recorded in that report.

## Baselines and fast profile

All rows use four released steps. 1.3B uses BF16 transformer storage except FP32 time/audio; original 5B VAE is FP32. Frame rates are generation throughput, not playback rate.

| Experiment / source run | Model, dimensions | FPS | P99 chunk s | Scope / decision |
| --- | --- | ---: | ---: | --- |
| Eager baseline: `rtx1-fps-20261123-01` | 1.3B, 768×512 | 8.004 | 2.01 | 20 chunks after 2 warm-up; frozen archive |
| Same baseline | 5B, 1280×704 | 4.047 | 3.9881 | Native playback 25 FPS; optimized engineering screen below |
| Conditioning: `rtx1-conditioning-20261123-01/conditioning_gpu_pixels` | 1.3B, 768×512 | 15.187 | 1.065 | Best native result with the original Wan VAE (no decoder fidelity loss); below the 16 FPS target. Superseded for speed by the LightTAE v2 rows below |
| Autotune: `rtx1-autotune-20261123-01/max_autotune_672x448` | 1.3B, 672×448 | 20.998 | 0.769 | Short reduced-resolution screen |
| Paced: `rtx1-realtime-20261123-01` | 1.3B, 672×448 | 20.857 | 0.778 | 180 measured chunks, max 0.781 s, no dropped harness input |
| Web: `rtx1-fast-web-20261123-01` | 1.3B, 672×448 | 20.766 | 0.78 | Historical fast demo, superseded by active native LightTAE demo |

Baseline archive locally: `research/aura/benchmarks/builds/rtx-pro-6000-blackwell-001/`. Fast-profile source: `experiments/rtx1-conditioning-001/REALTIME_RESULTS.md`. Three-minute reduced-resolution pace test had maximum input-start lag 5.53 ms, video queue ≤1, sampled audio queue 0, allocated GPU memory approximately 9,271.49 MiB and no measured recompilations. This establishes only the renderer/encoder pace gate for that configuration.

Compile/RoPE/VAE/stage-profile experiments also exist (`rtx1-compile-001`, `rtx1-rope-001`, `rtx1-vae-001`, `rtx1-vae-002`, `rtx1-stage-profile-001`; corresponding run directories include compiled/static profiles). Their individual raw outputs were not audited for a separate gain in this consolidation; the table reports the integrated outcome, not an invented attribution to each optimization.

## Attention experiments

Source reports: `experiments/rtx1-sage-001/RESULTS.md`, `rtx1-quality-001/RESULTS.md`, `rtx1-selective-sage-001/RESULTS.md`, `rtx1-fa4-001/RESULTS.md`.

| Run / configuration | Dimensions | FPS | P99 s | Quality / outcome |
| --- | --- | ---: | ---: | --- |
| `rtx1-sage-20261123-01`, SDPA control | 672×448 | 20.976 | 0.769 | Matched short screen |
| Same run, Sage INT8 QK / FP16 values | 672×448 | 22.216 | 0.726 | +5.91% throughput; subsequent quality failure |
| Same run, Sage INT8 QK / FP8 values | 672×448 | 22.962 | 0.703 | +9.47%; subsequent quality failure |
| `rtx1-quality-20261123-02`, FP8 paced | 672×448 | 22.762 | 0.710097 | Stopped at 312 measured seconds; 2 deadline misses; not completed ten minutes |
| `rtx1-quality-fp16-20261123-01`, FP16 paced | 672×448 | 22.139 | 0.729473 | Completed 300 measured seconds; pace pass, quality fail |
| `rtx1-sage-native-paced-20261123-01`, FP8 | 768×512 | 16.774 | 0.968472 | Three-minute renderer pace pass; not current demo |
| `rtx1-selective-sage-20261123-02`, SDPA | 768×512 | 14.598 | 1.104 | Matched selective-policy control |
| Same run, FP16 all steps | 768×512 | 15.775 | 1.021 | Four-case automated quality pass, deadline fail |
| Same run, FP8 all steps | 768×512 | 16.553 | 0.973 | Four-case automated quality pass, thin mouth-fidelity margin |

At 672×448, FP8 fails mouth PSNR for fashion (33.42 dB) and producer (32.56); FP16 fails producer (33.48), against the predeclared 35 dB gate. Lip-sync, identity and sparse temporal regression checks pass all four cases. A pace pass does not override the fidelity failures.

At native 768×512, the later selective-policy screen passes all automated checks for all seven candidates. FP8-all mouth PSNR is 41.3/35.5/37.0/38.5 dB across existing/fashion/grandmother/producer; fashion has only about 0.47 dB margin. Mixed per-step policies lose speed without a clear quality gain (FP8 first three steps: 15.988 FPS, P99 1.007 s; first two: 15.447 FPS, P99 1.044 s). Sage remains experimental; native quality results cannot erase reduced-resolution failures or be transferred to a different decoder.

FA4 microbenchmark (`runs/rtx1-fa4-20261123-01`, BF16, SM120): native long attention 2.787 ms SDPA versus 2.724 ms FA4, relative L2 8.8e-5. Estimated pipeline saving under 1%, below 2% screen; no end-to-end follow-up. Initial tuple-return handling bug was fixed and failed artifacts retained.

## Decoder overlap and VAE layout

Source: `experiments/rtx1-overlap-001/RESULTS.md`. Corrected matched-interior timings supersede preliminary overlap FPS; terminal drain had biased the earlier estimates.

| Configuration | Serial FPS | Overlap FPS | Change |
| --- | ---: | ---: | ---: |
| 1.3B, 768×512, four steps, original BF16 SDPA/VAE | 14.682 | 14.789 | +0.73% |
| Same, 672×448 | 20.953 | 20.891 | −0.29% |

Neither reaches the 2% improvement screen. Native four-case outputs match unsplit rendering bit for bit (64 chunk hashes). At most two chunks in flight; not deployed. Smaller-resolution quality follow-up was interrupted, not completed. VAE-only canonical-layout screens at 672×448 save at most 0.32% (296.225 to 295.270 ms), with synthetic-latent equality; these are decoder diagnostics, not avatar FPS.

Evidence: `runs/rtx1-overlap-20261123-01`, `rtx1-overlap-fast-20261123-01`, `rtx1-vae-layout-20261123-01`, including corrected-window JSON and preserved executed sources.

## Lightweight decoders

Source: `experiments/rtx1-taehv-001/RESULTS.md`. AURA-1.3B, native 768×512, four steps; lightweight decoders FP16. Short matched speed run: `runs/rtx1-taehv-20261124-02`, 20 measured chunks after warm-up.

| Configuration | FPS | P99 s |
| --- | ---: | ---: |
| Original Wan VAE + SDPA | 14.684 | 1.108 |
| TAEHV taew2_1 + SDPA | 22.111 | 0.730 |
| Wan VAE + Sage FP8 | 16.593 | 0.971 |
| TAEHV + Sage FP8 | 26.879 | 0.601 |

Decoder-only times: TAEHV 22.9 ms/chunk; LightTAE v1/v2 22.5–23.2 ms; Wan VAE approximately 390 ms in this screen. The TAEHV throughput rows are not direct LightTAE measurements; the active LightTAE web result above supplies its own evidence.

Quality: four cases ×16 seconds, paired with Wan VAE; mouth PSNR order is existing/fashion/grandmother/producer.

| Decoder / attention | Mouth PSNR dB | Producer identity delta | Failed checks |
| --- | --- | ---: | --- |
| TAEHV / SDPA | 35.10 / 37.82 / 36.12 / 34.30 | −0.027 | Producer identity and mouth |
| TAEHV / Sage FP8 | 34.27 / 34.48 / 35.04 / 33.07 | −0.028 | Three mouth cases; producer identity and raw fidelity |
| LightTAE v1 / SDPA | 34.03 / 36.65 / 34.32 / 33.21 | −0.032 | Three mouth cases; producer identity |
| LightTAE v2 / SDPA | 35.35 / 38.57 / 36.00 / 34.76 | −0.014 | Producer mouth, 0.24 dB below 35 dB gate |

LightTAE v2 SyncNet confidence deltas: −0.016/−0.051/−0.093/+0.078 (limit −0.25); identity deltas −0.011/−0.004/−0.008/−0.014 (limit −0.02). Lip-sync and identity screens pass; this is not a lossless decoder or a documented human A/V review pass. It is now deployed with the fidelity tradeoff disclosed.

Correctness and provenance: chunkwise versus whole-video decoder maximum absolute difference 0.008 in FP16; 13/16/16 initial/subsequent frame accounting retained. TAEHV expects normalized latents; LightTAE expects raw latents. `runs/rtx1-taehv-20261124-03` used wrong normalized LightTAE inputs and is INVALID, superseded by `-04`. Microbench evidence: `-01`; corrected paired quality: `-04`. TAEHV pinned `011dfc2` (MIT); LightX2V Autoencoders pinned `043793f` (Apache-2.0), per source report.

## Native 5B engineering transfer: short web screen

Experiment: `experiments/rtx1-5b-optimized-001/`. Web evidence: `runs/rtx1-5b-web-20261124-02/`; this is a development screen. The existing 1.3B optimizations were adapted to AURA-5B: static full-graph `max-autotune-no-cudagraphs` DiT compilation, prepared invariant conditioning, FP32-inline RoPE, BF16 transformer storage except time/audio modules FP32, CPU text encoder, GPU pixel packing and disposable warm-up. Attention remains SDPA and timesteps remain [1000,745,498,255]. There is no FP8/INT8 quantization or step reduction.

5B uses **Wan2.2, 48 latent channels and spatial stride 16**, so the 1.3B Wan2.1 decoder checkpoint is incompatible. This profile uses streaming **`lighttaew2_2_v2.safetensors`**, FP16, with raw Wan2.2 latent scaling. Checkpoint source: [LightX2V Autoencoders](https://huggingface.co/lightx2v/Autoencoders), pinned `043793f3b3a2ea8db7d0ed8b5a0e8134436d529b` (Apache-2.0). Original Wan2.2 FP32 VAE remains loaded for reference-image encoding and paired diagnostic decoding. The audio encoder, DiT and decoders are co-resident on one RTX PRO 6000 Blackwell; the text encoder is on CPU.

| Short web result | Value |
| --- | ---: |
| Output / playback | 1280×704 / 25 FPS |
| Timed chunks / decoded display frames | 20 / 320 |
| Timed rendering total | 17.08 s |
| Generation throughput | 18.7354 FPS |
| Chunk mean / P50 / P95 / P99 / max | 0.854 / 0.85 / 0.86 / 0.86 / 0.86 s |
| 0.64 s deadline misses in timed window | 20 / 20 |
| Request to ready, including model/portrait setup | 363.25 s |
| Disposable warm-up | 227.51 s / 6 chunks |
| First two real-session chunks, excluded from timing window | 0.69 / 0.76 s |
| Sampled peak whole-GPU memory | 25,532 MiB |

The archived eager 5B baseline is 4.047 FPS, so the observed throughput ratio is approximately **4.63×**. This is a historical configuration comparison, not an isolated attribution or a fresh paired control. **Native 25 FPS fails**: generation takes about 1.334× playback duration. This short test does not establish sustained stability, microphone-to-display latency, concurrency or held-out quality. Idle 1.3B/Sage services remained resident; the memory figure includes them.

Web validation received fragmented H.264/AAC output through the HTTP/WebSocket API. FFprobe confirms 1280×704, 25 FPS and audio; output duration is 14.1227 s for 22 chunks including two warm-up chunks. The timing boundary includes audio features, diffusion, decoding, GPU pixel packing/CPU transfer and encoder queue submission; setup, audio waits, encoder drain and browser/network playback are excluded. Server durations are rounded to 0.01 s. The video encoder profile now permits H.264 level 4.0.

Correctness: `check_correctness.py` passes conditioning reuse versus uncached execution through eviction and a 5B segment boundary on a small 48-channel model; streaming versus whole-video Wan2.2 LightTAE decoding has maximum difference **0.0** on the tested FP16 tensors. Reset and 13-first/16-subsequent frame counts pass. Eight existing web streaming tests and two RoPE precision tests pass. These checks do not replace full-size quality evaluation.

**Paired decoder quality:** `runs/rtx1-5b-quality-20261124-01/`, four development portraits ×16 seconds, 25 FPS, paired on identical generated latents and PCM. Raw pixel diagnostics sample 64 frames per case at approximately four frames/second. This isolates the decoder; it is not a comparison of the entire optimized DiT against upstream eager generation.

| Case | Raw PSNR dB | Mouth PSNR dB | Sync confidence delta | Sync distance delta | Identity cosine delta | Automated checks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Existing | 40.36 | 36.75 | -0.0196 | -0.0878 | -0.0035 | Pass |
| Fashion | 43.48 | 39.63 | -0.0422 | +0.0025 | -0.0012 | Pass |
| Grandmother | 41.93 | 38.21 | +0.0115 | -0.0094 | -0.0010 | Pass |
| Producer | 41.69 | 38.07 | -0.0584 | +0.0555 | +0.0007 | Pass |

All four cases pass the unchanged 35 dB raw/mouth regression gates, sync confidence/distance/offset, identity, temporal, detection, shifted-audio and wrong-audio controls. Producer baseline face detection is 62/64 samples (96.875%), candidate 64/64; other cases detect 64/64 in both. Temporal ratios range from 0.969 to 0.983. The decoder still changes pixels; no lossless equivalence, human paired A/V review, held-out generalization or sustained quality claim follows. The original 1.3B producer-mouth failure remains unchanged.

**Deployment:** the dual-model service now runs on public port 8000 from `experiments/rtx1-5b-optimized-001/run_server.sh`; `deployment.json` records the process and idle-service preflight. Default is 5B (1280×704, 25 FPS playback); 1.3B remains selectable at 768×512 and 16 FPS playback. Browser origin and H.264 codec declaration are configured for the public HTTPS endpoint. The prior 1.3B launcher is retained for rollback. The temporary port-8004 listener was stopped after promotion. Final public checks passed:

- `runs/rtx1-5b-browser-20261124-01/`: actual Chrome 149 through public HTTPS/WebSocket and MSE, default 5B selected, 1280×704 video playing, 99 video frames decoded and 48,533 audio bytes decoded, no JavaScript or media errors. The sample completed and exposed a working download. Total browser test time was 217.67 s, including fresh-process model loading and warm-up; it is not a microphone-to-display measurement or human A/V review.
- `runs/rtx1-5b-public-web-20261124-01/`: final warmed public process, 20 measured chunks / 320 frames after two warm-up chunks, 17.00 s summed server render time, **18.8235 FPS**, mean/P50/P95/P99/max all **0.85 s** at the server's 0.01 s precision, 20/20 misses of the 0.64 s deadline. Initial real-session chunks were 0.70/0.76 s. Request-to-ready was 5.41 s with the model already loaded; the final process's disposable warm-up was 82.92 s using the populated compile cache. Sampled whole-GPU peak was 20,485 MiB; the temporary listener and old 1.3B process were gone, while the idle Sage service remained resident. Client wall throughput for all 22 chunks after ready was 18.563 FPS, including drain/network effects. FFprobe again confirms H.264 1280×704 at 25 FPS plus AAC. This repeat used the public URL and matching browser Origin header. The historical eager-baseline ratio is approximately **4.65×**; the 25 FPS target still fails.

Reproducibility: `runs/rtx1-5b-deployment-20261124-01/` contains executed source hashes and `source.tar.gz`, package versions, AURA/Wan/LightTAE checkpoint hashes and all eight portrait/speech input hashes. Supplementary `dependency-provenance.json` records cached T5/tokenizer and wav2vec2/processor files and hashes. Local JSON summaries, source archive and browser screenshot mirror remote evidence; quality videos and sampled arrays remain on rtx1. No held-out paper-protocol, ten-minute sustained or human A/V review gate is closed.

Attempts preserved: `rtx1-5b-web-20261124-01` failed before inference because port 8003 was occupied by an existing review server. That review server was left running; the successful `-02` test uses port 8004. Startup failure is retained in `server.port-conflict.log`; no result from `-01` is used.

## FP8 feed-forward linear screen: rejected

Source: `experiments/rtx1-fp8-linear-001/`; immutable evidence: `runs/rtx1-fp8-linear-20261124-01/`. This is an engineering screen, not a publication-protocol experiment. The then-active port-8000 demo was not changed during that FP8 experiment.

Matched settings: AURA-1.3B, RTX PRO 6000 Blackwell Server Edition, native 768×512, four steps [1000,745,498,255], SDPA, streaming raw-latent LightTAE v2 FP16, BF16 DiT with the existing FP32 time/audio modules, prepared conditioning and GPU pixel packing. Each variant used a fresh process, six disposable warm-up chunks and twenty timed chunks. The first two timed chunks have initial-cache workloads and are reported separately; steady-state statistics below use the remaining **18 chunks / 288 decoded frames**. There was one process per variant, so these short-run percentiles do not establish sustained tail latency or uncertainty.

The candidate quantizes **60 FFN linears** (`blocks.*.ffn.0` and `.ffn.2`) with TorchAO **0.13.0**, dynamic E4M3 FP8 activations and weights, and per-row scales. Selected linear inputs/outputs retain the BF16 boundary of the original autocast execution. Audio/text cross-attention, modulation, norms, self-attention projections and the decoder retain their baseline precision. TorchAO lives in the experiment's `deps/`; the demo environment was not upgraded. Compilation is static full-graph `max-autotune-no-cudagraphs`.

| Variant / evidence subdirectory | Generation FPS | Mean s | P50 s | P95 s | P99 s | Max s | Peak PyTorch allocation MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 control / `bf16` | 22.4138 | 0.7138 | 0.7122 | 0.7200 | 0.7212 | 0.7215 | 8,006.78 |
| FP8 FFNs / `ffn_bf16` | 23.7426 | 0.6739 | 0.6779 | 0.6807 | 0.6813 | 0.6814 | 7,154.89 |

Throughput improves **5.93%**. Both steady-state windows have zero one-second deadline misses and zero new graphs. Allocation peaks cover process setup/warm-up as well as measurement and exclude the other demo process; they are not whole-GPU residency measurements. Timings include audio extraction, rendering, GPU-to-CPU pixel transfer and encoder queue submission, with deliberate synchronization at timing boundaries. Setup, disposable warm-up, health checks, finite-output checks, profiler capture and encoder drain are excluded; network/browser display is unmeasured.

**Startup caveat:** the first two timed chunks are BF16 0.9176/0.5952 s versus FP8 1.1935/0.5604 s. FP8 therefore has a first-chunk one-second deadline miss even after disposable warm-up; the zero-miss statement applies only to the 18-chunk interior. The first two disposable FP8 warm-up chunks took 158.57/90.59 s including compilation, versus 31.47/15.87 s for BF16. BF16 already had a populated kernel cache; this is not a repeated cold-start comparison.

**Profile:** `bf16/profile.txt` records 342.199 ms in `aten::_flash_attention_forward` in one profiled chunk (49.08% of reported self CUDA time). FP8 records 342.237 ms there and 240 native `aten::_scaled_mm` calls totaling 72.425 ms. Attention already consumes roughly half the control chunk; the earlier literature assumption that linears dominate the DiT is not supported by this profile. Profiling is diagnostic and outside the throughput window.

**Paired quality:** four development cases ×16 seconds, with the same portrait, speech and seed in BF16 and FP8. Evidence: `paired-ffn_bf16/quality-ffn_bf16.json`, `quality-summary.json` and `judge-provenance.json`. The baseline is **BF16 + LightTAE v2**, so this measures additional quantization regression and does not erase the decoder's earlier producer-mouth failure versus Wan VAE.

| Case | Raw PSNR dB | Mouth PSNR dB | Sync confidence delta | Sync distance delta | Identity cosine delta | Failed checks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Existing | 30.80 | 27.34 | +0.1582 | +0.0231 | −0.0096 | Raw and mouth fidelity |
| Fashion | 33.67 | 28.01 | −0.0587 | +0.1119 | −0.0068 | Raw and mouth fidelity |
| Grandmother | 33.37 | 26.54 | −0.2820 | +0.3045 | −0.0088 | Sync confidence/distance, raw and mouth fidelity |
| Producer | 34.30 | 31.80 | +0.0473 | −0.1135 | −0.0117 | Raw and mouth fidelity |

The unchanged gates require raw/mouth PSNR ≥35 dB, sync-confidence delta ≥−0.25, sync-distance delta ≤+0.25 and identity delta ≥−0.02. Identity, face detection, temporal checks, offset checks and shifted/wrong-audio controls pass all four cases; temporal ratios are 1.0001–1.0262. Fidelity fails all four and sync fails grandmother. Pixel fidelity is a regression diagnostic, not a calibrated perceptual judgment; no human A/V pass or ten-minute FP8 paced run is claimed.

**Decision: reject this FFN-only post-training FP8 configuration for deployment.** The 5.93% throughput improvement does not satisfy the existing quality criteria. The live demo retains BF16 linears. Other selective policies, QAT, INT8 and NVFP4 remain unmeasured; this result does not establish that every FP8 policy fails.

Attempts retained:
- `ffn/`: stopped during warm-up after discovering that TorchAO chose FP32 GEMM outputs from pre-autocast FP32 modulation inputs. Sources and `STOPPED` explain the retry. The corrected BF16 boundary has an exact pre-quantization autocast-equivalence test and a passing eager/compiled GPU compatibility smoke check.
- `self_ffn_bf16/`: expanded self-attention/FFN experiment stopped at the busy-demo preflight before model loading or timing. `PREFLIGHT_BUSY` and `preflight.log` are evidence of an unexecuted candidate, not a performance result. It was not retried after the FFN-only quality rejection.

Reproduction entry points: `run.sh` accepts `--policy bf16` for the control or `--policy ffn` for the candidate, with `--chunks 20 --profile --quality` and a fresh `--out` directory. The paired layout uses `bf16/` and `ffn_bf16/` below a common run root. `judge.py` accepts that root with `--run` and the label `--candidate ffn_bf16`, using `environments/quality-20261123-01`. `summarize.py` regenerates `comparison.json`; `archive.py` creates source snapshots and `provenance.json`, including checkpoint/input hashes and package versions. The supplementary provenance records the actual imported `rtx1-conditioning-001/aura/model.py`; the initial BF16 manifest also hashed the root model file. Four focused policy/autocast tests pass locally and on rtx1; the GPU compatibility check is diagnostic, not a quality gate.

## StableAvatar-inspired overlapping windows: do not deploy this configuration

Measured 2026-11-29. Source: `experiments/rtx1-stableavatar-001/`. Immutable runs:
`runs/rtx1-stableavatar-20261129-01` (four paired 16-second development cases) and
`runs/rtx1-stableavatar-long-20261129-01` (preselected existing/producer cases,
60 seconds each). Matching JSON, videos and short contact sheets are retained
locally; raw sampled arrays remain on rtx1. `comparison.json` in the short run
links the render, quality and stability evidence.

**Decision: retain the current baseline.** This adaptation smooths some boundary
proxies and improves lip-sync confidence in two short cases, but does not improve
quality or identity consistently. It halves renderer throughput and fails the
16 FPS playback deadline. No demo process or checkpoint was changed.

### What was actually adapted

This is a bounded, buffered adaptation of **Dynamic Weighted Sliding Windows**
from [StableAvatar, Algorithm 1](https://arxiv.org/html/2508.08248v1), not a full
StableAvatar reproduction. Four-latent-frame windows advance two frames;
overlapping predictions refer to the same absolute timestamps. Logarithmic
weights fuse x0 predictions after each denoising step except the first. With
two overlap points, the log weights are [0, 1], identical to linear endpoint
weights; this experiment cannot establish a special benefit of logarithmic
weighting. Only the committed prefix enters rolling KV history, with four anchor
and four recent frames retained and fixed storage for twelve frames including
the current window. This changes AURA's trained window/context geometry.

The **trained timestep-aware audio adapter and Audio Native Guidance were not
implemented**. They are not drop-in replacements for AURA's released Mimi audio
conditioning. No training or new data acquisition was performed.

Matched settings: AURA-1.3B, one RTX PRO 6000 Blackwell Server Edition,
768×512, four timesteps [1000,745,498,255], compiled static DiT blocks,
SDPA, BF16 DiT with FP32 time/audio modules, and raw-latent FP16 LightTAE v2.
The fresh control uses the unchanged native session. Same portraits, speech,
seeds and precomputed live-Mimi feature partitions are used; candidate noise is
sliced from the same seed-plus-canonical-block random tensors at matching
timestamps. First-chunk decoder padding preserves the output clock.

This is **buffered file evaluation**, not zero-lookahead streaming: overlapping
model windows add 0.5 s of audio context beyond the emitted prefix; preserving
one-second feature partitions adds up to another 0.5 s. Maximum additional audio
lookahead is therefore 1 s. Future-context and changed-window effects are
confounded with fusion; improvements cannot be attributed to fusion alone.

### Short quality screen

Independent established CPU judges: SyncNet with shifted/wrong-audio controls,
FaceNet reference similarity, MTCNN coverage and sampled temporal/pixel proxies.
One seed per development case; no held-out benchmark or statistical superiority
claim. Values below come from `quality-overlap_log.json`.

| Case | Sync confidence, baseline → overlap | Identity delta | Raw / mouth PSNR dB | Sampled temporal-change ratio |
| --- | ---: | ---: | ---: | ---: |
| Existing | 5.604 → 5.923 | −0.0016 | 26.37 / 21.15 | 1.069 |
| Fashion | 5.881 → 5.647 | −0.0001 | 26.47 / 21.13 | 1.107 |
| Grandmother | 5.185 → 5.019 | −0.0460 | 24.54 / 19.37 | 1.225 |
| Producer | 5.104 → 5.566 | −0.0138 | 27.17 / 21.75 | 0.958 |

All four pass detection, sync-confidence/distance/offset regression limits, and
shifted/wrong-audio controls. Sampled face coverage is 100% for both variants.
Grandmother fails the −0.02 identity-delta limit. Fashion and grandmother fail
the 1.10 temporal-change-ratio limit. Every case fails the existing ≥35 dB raw
and mouth regression thresholds. Pixel disagreement includes changed motion;
these failures are not proof of worse absolute perceptual quality, and the
thresholds were not retroactively relaxed. No human audiovisual review passed.

### Sixty-second stability screen

Audio is looped from the same development inputs. First-versus-last-quarter
reference similarity is a conditional identity proxy, not a universal drift
metric. Boundary/interior ratios use the same half-second timestamps for both
variants, including newly introduced candidate seams, on equally downsampled
compressed videos. Lower movement alone could indicate freezing.

| Case | Baseline identity, early → late | Overlap identity, early → late | Boundary/interior L1 ratio, baseline → overlap |
| --- | ---: | ---: | ---: |
| Existing | 0.9090 → 0.9130 | 0.9050 → 0.8996 | 1.045 → 1.004 |
| Producer | 0.7040 → 0.6933 | 0.7008 → 0.7014 | 1.057 → 0.996 |

The normalized boundary proxy improves in both cases; identity drift improves
for producer and worsens for existing. Absolute half-second boundary L1 rises
for existing (1.366 → 1.456) and falls for producer (1.646 → 1.570), so there is
no consistent reduction in absolute transition change. Face coverage remains
100%. These are two one-minute descriptive identity/transition screens, not
long-duration lip-sync validation, a ten-minute sustained gate, or a human A/V
quality result.

### Renderer timing and correctness

Timing pools matched output intervals after the first four output seconds in
each case. Includes rendering, decoding and encoder submission; **excludes
precomputed audio-feature extraction**, model setup/warm-up, encoder drain,
network and display. Idle demo models remained resident; no concurrent inference
was observed. These are unpaced renderer screens, not full live-service FPS.

| Screen / profile | Frames / calls | Generation FPS | Mean / P50 / P95 / P99 / max, seconds per call | Deadline misses |
| --- | ---: | ---: | --- | ---: |
| Four 16 s cases / native | 768 / 48 | 22.907 | 0.6985 / 0.6975 / 0.7060 / 0.7086 / 0.7089 | 0/48 at 1 s |
| Four 16 s cases / overlap | 768 / 96 | 11.623 | 0.6883 / 0.6891 / 0.6935 / 0.6950 / 0.6951 | 96/96 at 0.5 s |
| Two 60 s cases / native | 1792 / 112 | 22.840 | 0.7005 / 0.7004 / 0.7141 / 0.7186 / 0.7223 | 0/112 at 1 s |
| Two 60 s cases / overlap | 1792 / 224 | 11.450 | 0.6987 / 0.6964 / 0.7155 / 0.7202 / 0.7214 | 224/224 at 0.5 s |

Each native call emits 16 frames; each overlap call emits eight. Comparing only
per-call latency would hide the approximately doubled cost per output second.
Streams/GPU and microphone-to-display latency were not established.

Three focused CPU tests passed for matching canonical noise, timestamp/position
handling, commit/eviction and bounded cache storage. In both fresh GPU runs,
disabling overlap reproduced six native chunks exactly (maximum absolute
decoded-video difference 0.0), through eviction and bounded RoPE. Media checks
verify all eight short outputs contain 256 frames and all four long outputs
contain 960 frames, at 768×512 and nominal 16 FPS with audio. AAC priming extends
container durations by about 43 ms; exact average container rate is not used as
the frame-count check. Full buffered file preprocessing is not claimed to have
bounded memory solely because the window/KV/noise components do.

Provenance: source/checkpoint/input hashes are in `metadata.json`;
`evaluation-provenance.json` archives imported sources and evaluation package
versions; `equivalence.json`, `media-validation.json`, `stability.json` and
`comparison.json` provide the checks. The first short judge invocation failed
before evaluation because the Sage environment lacked OpenCV (`judge-01.log`);
the valid retry uses `environments/quality-20261123-01` (`judge-01b.log`). Failed
attempts and raw evidence are preserved. The imported Sage and conditioning
model/pipeline source files were SHA-256 identical.

Reproduce with `bash experiments/rtx1-stableavatar-001/run.sh --out runs/<fresh-id>
--seconds 16`; use `--seconds 60 --cases existing,producer` for the long screen.
Run `judge.py --run <short-run>` in the quality environment and
`judge.py --run <long-run> --cases existing,producer --stability-only` for long
identity/transition measurements. `summarize.py --short <short-run> --long
<long-run>` regenerates the comparison; `archive.py --run <run>` archives
provenance. Helpers require the existing frozen rtx1 experiment dependencies.

No milestone is closed by this pilot. A future trained audio-adapter experiment
would need a separate data/training protocol and causal few-step validation.
This negative overlap result does not establish that StableAvatar's trained
adapter or guidance would fail.

## SyncCache-inspired four-step residual reuse: no accepted improvement

Measured 2026-11-29. Valid run: `runs/rtx1-synccache-20261129-04/`;
implementation: `experiments/rtx1-synccache-001/`. **Retain the native baseline.**
Neither candidate passes the predeclared quality-plus-speed requirement, so
neither qualifies for the conditional longer test. No deployment or milestone
change follows from this screen.

### Adaptation and correctness

This is an adaptation of [SyncCache](https://arxiv.org/html/2606.30849v1), not a
reproduction of its complete method or reported 40/50-step experiments. It reuses
per-block visual residuals while recomputing audio injection. AURA-1.3B uses
768×512 output, four steps `[1000,745,498,255]`, BF16 transformer with FP32
time/audio modules, FP16 LightTAE v2, SDPA and statically compiled blocks
(`max-autotune-no-cudagraphs`) on one NVIDIA RTX PRO 6000 Blackwell Server Edition.
Original one-second chunks and 16 FPS playback are retained: no extra audio
lookahead, overlap, training or step reduction.

Only the third denoising evaluation can reuse visual residuals; the first and
final evaluations and block zero are always computed. `sync_late` reuses layers
24–29 on that evaluation every chunk. `sync_adaptive` can reuse layers 1–29,
gated by a first-block relative-L1 probe with face-region weight 2. The static
face ROI comes from reference-image MTCNN detection outside the timed path; it
is a proxy for human segmentation. Its threshold, **0.8306929916143417**, was
fixed at the 25th percentile of eight native development chunks from the
existing case before paired renders. There is no DP boundary-memory selection
or memory-adaptive allocation. This calibration case is not held out.

The inspected AURA implementation shares current K/V slots across denoising
steps. Skipped blocks defer unread current-slot writes; the final full pass
writes those slots before attention and before history advancement. Dirty-slot
guards prohibit advancing history or starting a new chunk with deferred writes.
This contract does not apply automatically to per-timestep history caches.
Six decoded control chunks exactly match the unwrapped native renderer
(maximum absolute difference **0.0** each), including eviction and bounded RoPE.
The GPU control poisons deferred slots with NaNs before the final full pass to
verify overwrite safety. Five focused CPU tests pass. Every variant recomputes
all **44 audio injections per chunk**; preserving those operations alone does
not guarantee preserved sync or identity.

### Paired speed screen

Four development cases, one seed each, 16 seconds per case and variant. Each row
pools 48 calls / 768 output frames after removing the first four chunks per
case. Includes live Mimi feature extraction, conditioning, rendering, decoding,
packing/transfer and encoder submission. Excludes setup/warm-up, diagnostic raw
sample storage, encoder drain, network, display and audio acquisition. The idle
public demo's weights remained resident; no competing inference was observed.
These are unpaced generation measurements, not microphone-to-display latency
or established streams/GPU.

| Variant | Generation FPS | Change | Mean / P50 / P95 / P99 / max, seconds per call | Reuse chunks | Skipped / scheduled visual blocks |
| --- | ---: | ---: | --- | ---: | ---: |
| Native | 22.4236 | — | 0.71353 / 0.71314 / 0.71814 / 0.71850 / 0.71868 | 0/48 | 0/5760 |
| Late layers | 23.4824 | +4.72% | 0.68136 / 0.68139 / 0.68676 / 0.68759 / 0.68813 | 48/48 | 288/5760 |
| Adaptive | 23.6323 | +5.39% | 0.67704 / 0.71409 / 0.72076 / 0.72325 / 0.72505 | 12/48 | 348/5760 |

All profiles have zero one-second deadline misses. Adaptive reuse activates only
on the existing/calibration case (28.608 versus 22.376 FPS). The other three
cases perform zero reuse, match the sampled control pixels and quality metrics,
and are slightly slower: fashion 22.387 versus 22.510, grandmother 22.325 versus
22.425, producer 22.300 versus 22.384 FPS. Its pooled gain is not a demonstrated
general improvement, and its P99 is worse than native.

Stage means / P99 in milliseconds; remaining percentiles are in `comparison.json`:

| Variant | Mimi | Audio conditioning | DiT timeline | Decoder | Packing/transfer/queue |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 19.01 / 21.72 | 0.49 / 0.88 | 666.91 / 669.89 | 22.56 / 23.00 | 4.50 / 7.72 |
| Late layers | 18.39 / 19.23 | 0.50 / 1.41 | 635.53 / 638.92 | 22.52 / 22.82 | 4.35 / 6.95 |
| Adaptive | 18.38 / 19.22 | 0.53 / 1.30 | 631.16 / 672.46 | 22.44 / 22.68 | 4.46 / 9.01 |

GPU event timelines include host launch/gating gaps; packing uses wall time.
These stages are not isolated kernel benchmarks and need not sum exactly to
wall latency. All variants warm the same residual buffers: **1,368,391,680 bytes**
plus **37,748,736 bytes** for the probe. This prototype is not memory optimized;
no total-process peak-memory or sustained-memory improvement is established.

### Quality decision

Same automated thresholds as the preceding development screens: raw and mouth
PSNR ≥35 dB, identity delta ≥−0.02, SyncNet confidence delta ≥−0.25, distance
delta ≤+0.25, and temporal-change ratio ≤1.10, alongside detection and audio
controls. No thresholds were relaxed after viewing results.

| Variant / case | Sync confidence delta | FaceNet identity delta | Raw / mouth PSNR dB | Failed checks |
| --- | ---: | ---: | ---: | --- |
| Late / existing | +0.1833 | −0.02455 | 25.49 / 22.22 | Identity, raw, mouth, temporal |
| Late / fashion | −0.3918 | −0.02695 | 30.74 / 27.76 | Identity, sync distance/confidence, raw, mouth |
| Late / grandmother | −0.4442 | −0.03319 | 25.57 / 21.56 | Identity, sync confidence, raw, mouth, temporal |
| Late / producer | −0.1534 | −0.09674 | 26.86 / 27.01 | Identity, raw, mouth |
| Adaptive / existing | +0.2091 | −0.04170 | 25.96 / 23.32 | Identity, raw, mouth, temporal |
| Adaptive / other three | 0 | 0 | Identical sampled pixels | None; zero reuse and no speed gain |

Late-layer temporal ratios are 1.147 for existing and 1.129 for grandmother;
adaptive existing is 1.331. Face coverage is 100% except native/adaptive producer
at 63/64 (98.44%); all pass the 95% coverage limit. Shifted- and wrong-audio
controls pass. FaceNet is an identity proxy, and pixel disagreement includes
changed motion; these failures do not establish worse absolute perceptual
quality. No human audiovisual review or sustained stability test was completed.
The narrow conclusion is that these four-step policies fail the unchanged
quality-preservation screen, not that the full published SyncCache method fails.

### Evidence and reproduction

All twelve MP4s pass media checks: 256 frames each, 768×512, nominal 16 FPS,
with audio. AAC priming adds approximately 43 ms to container duration. Local
copies include outputs, eight comparison contact sheets, quality/timing JSONs,
source snapshots, and provenance; raw sampled arrays remain on rtx1.
`metadata.json`, `checkpoint-provenance.json`, `evaluation-provenance.json`,
`text-context-provenance.json`, `equivalence.json`, `cache-memory.json` and
`media-validation.json` record the source/input/weight hashes and checks.

Failed attempts are preserved: `-01` lacked the wrapper's `.cross_attn`
interface; `-02` stopped before model loading because an early judge had created
the renderer's output directory; `-03` failed the compiled standalone K/V-prefix
numerical-equivalence check before measured renders. That shortcut was removed
in favor of final native writes plus poison validation. No discrepancy magnitude
or cause was established for `-03`. The valid `-04` run reused the exact saved
default-prompt embedding from `-03` to avoid repeated CPU T5 loading; all variants
share that tensor and its provenance. None of the failed attempts contributes
timing or quality results.

On rtx1, run `bash experiments/rtx1-synccache-001/run.sh --out runs/<fresh-id>`;
optionally pass `--text-context <saved-default-prompt-tensor>`. The quality
environment is `environments/quality-20261123-01/bin/python`: invoke
`experiments/rtx1-synccache-001/judge.py --run runs/<fresh-id>` after rendering.
Run `summarize.py --run <run>` and `archive.py --run <run>` from the same
experiment directory using the appropriate existing Python environment. These
helpers refuse evidence overwrite and depend on the frozen prior AURA helpers.

## SyncCache-inspired reuse on 5B: small speed gain, quality gate fails

Measured 2026-11-29. Run: `runs/rtx1-synccache5b-20261129-01/`;
source/config: `experiments/rtx1-synccache5b-001/`. **Retain native 5B.**
Neither candidate satisfies the predeclared quality-plus-speed gate. No longer
screen, deployment change or milestone closure follows from this comparison.

### Matched 5B profile and checks

AURA-5B at **1280×704**, four steps `[1000,745,498,255]`, BF16 DiT except
FP32 time/audio modules, FP16 Wan 2.2 LightTAE v2, SDPA, static compiled blocks
(`max-autotune-no-cudagraphs`), one NVIDIA RTX PRO 6000 Blackwell Server Edition.
Live Wav2Vec2 uses its existing bounded 1.28-second left-context window and
current-block audio, with no added future block or lookahead. Original 16-frame
chunks last **0.64 seconds at 25 FPS playback**. Audio acquisition, network and
display are excluded from generation timing; 0.64-second block acquisition is
not evidence of zero live latency.

Same reuse policy as the preceding 1.3B pilot: only the third evaluation can
reuse; layers 24–29 for `sync_late`, layers 1–29 gated by the first-block,
face-weighted relative-L1 probe for `sync_adaptive`. Audio injection is recomputed
all 44 times per chunk, and final native K/V writes are mandatory. Face ROIs
were detected from the existing 5B reference PNGs; latent patch spacing is
32 pixels, versus 16 in 1.3B. The adaptive threshold **0.7911512851715088** is
the 25th percentile of 13 native calibration chunks (8.32 seconds), fixed before
paired renders; face-region weight remains 2. Calibration uses the existing
case, so it is not held out. No human segmentation, DP allocation or training.

Five CPU policy tests pass locally; test package versions and source hash are
in archived `cpu-tests.json`. On rtx1, six decoded chunks match the unwrapped
native renderer exactly, maximum absolute difference **0.0** each, including
K/V eviction and poisoned-current-slot overwrite safety. Native 5B has
`rope_reindex=False`, preserved here; this is not a bounded-RoPE validation.
The saved default-prompt embedding is shared by all variants. Before cross-size
reuse, actual SHA-256 checks verified identical T5 weights and every tokenizer
file in the Wan 2.1/2.2 repositories (`text-transfer.json`).

### Timing

Four paired 16-second development cases, one seed each; 25 chunks / 400 output
frames per clip. Remove the first seven chunks (4.48 seconds) per case. Each
aggregate row measures **72 calls / 1152 output frames**. Includes live audio
feature extraction, conditioning, DiT, decoder, packing/transfer and encoder
submission. Excludes initialization, compilation/warm-up, diagnostic raw sample
storage, encoder drain, audio acquisition, network and display. An independent
CPU quality worker overlaps rendering on the host; the public demo stays idle
with its weights resident and no observed competing GPU inference. These short,
ordered single-run measurements do not establish statistical superiority.

| Variant | Generation FPS | Change | Mean / P50 / P95 / P99 / max, seconds per call | Reuse chunks | Skipped / scheduled blocks |
| --- | ---: | ---: | --- | ---: | ---: |
| Native | 17.5968 | — | 0.90925 / 0.91055 / 0.91794 / 0.92015 / 0.92067 | 0/72 | 0/8640 |
| Late layers | 18.5405 | +5.36% | 0.86298 / 0.87081 / 0.87767 / 0.87843 / 0.87885 | 72/72 | 432/8640 |
| Adaptive | 18.5366 | +5.34% | 0.86316 / 0.91383 / 0.92149 / 0.92494 / 0.92557 | 18/72 | 522/8640 |

**All 72 measured calls in every variant miss the 0.64-second playback deadline.**
None reaches native 25 FPS playback. Adaptive has a worse median/P99 than native;
its entire reuse gain is confined to the calibration case, 22.273 versus 17.637
FPS. The other cases do zero reuse and run slightly slower: fashion 17.626
versus 17.636, grandmother 17.499 versus 17.533, producer 17.540 versus 17.582.
Their 64 sampled frames per case are pixel-identical to native
(`zero-reuse-equivalence.json`). There is no matched-compute mechanism ablation
establishing that adaptive gating is better than fixed reuse.

Stage means / P99, milliseconds; full percentiles in `comparison.json`:

| Variant | Wav2Vec2 | Audio conditioning | DiT timeline | Decoder | Packing/transfer/queue |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 10.05 / 13.01 | 0.94 / 1.35 | 832.30 / 837.58 | 15.55 / 15.71 | 50.31 / 57.47 |
| Late layers | 9.74 / 10.11 | 0.90 / 1.16 | 794.76 / 798.29 | 15.55 / 15.70 | 41.96 / 55.23 |
| Adaptive | 10.16 / 14.19 | 0.98 / 1.35 | 789.35 / 840.38 | 15.55 / 15.69 | 47.01 / 60.38 |

GPU timelines include host launch/gating/preprocessing gaps; packing is wall
time. Encoding backpressure and CPU activity can affect wall speed; stages are
not isolated kernel costs and need not sum exactly. All variants warm identical
residual buffers, **1,567,948,800 bytes** plus **43,253,760 probe bytes**. Whole-run
PyTorch peaks, including setup/verification, are 22,060,218,368 allocated and
22,382,903,296 reserved bytes for the experiment process; they exclude the
separate demo process and are not per-variant peak-memory gains.

### Quality and comparison with 1.3B

Same automated limits as the 1.3B screen, including ≥35 dB raw/mouth PSNR,
identity delta ≥−0.02 and temporal ratio ≤1.10. No post-hoc threshold changes.

| Variant / case | Sync confidence delta | FaceNet identity delta | Raw / mouth PSNR dB | Failed checks |
| --- | ---: | ---: | ---: | --- |
| Late / existing | −0.1497 | +0.00290 | 27.28 / 24.69 | Raw, mouth |
| Late / fashion | +0.0221 | +0.01470 | 27.85 / 23.70 | Raw, mouth |
| Late / grandmother | +0.0754 | −0.01152 | 27.82 / 23.52 | Raw, mouth |
| Late / producer | −0.0166 | −0.02061 | 26.46 / 24.08 | Identity, raw, mouth |
| Adaptive / existing | +0.0266 | −0.00560 | 27.37 / 24.92 | Raw, mouth, temporal |
| Adaptive / other three | 0 | 0 | Identical sampled pixels | None; zero reuse |

All sync-distance/confidence/offset limits, informative-baseline checks, detection
limits, shifted-audio and wrong-audio controls pass. Late-layer temporal ratios
are 1.075 / 0.970 / 0.978 / 1.032 for existing/fashion/grandmother/producer;
adaptive existing is **1.148**, above the 1.10 limit. Detection is 100% except
late producer at **61/64 (95.31%)**, just above the 95% gate. Producer's identity
failure is also narrow (−0.02061 versus −0.02); these are proxies, not definitive
perceptual judgments. Pixel differences include changed motion. No human
A/V review or sustained stability claim is established.

Unlike the 1.3B late-layer trial, the 5B version passes automated sync limits
in all cases and identity limits in three of four. This is a descriptive
within-model regression comparison, not evidence that 5B has universally better
quality. Both sizes fail the complete quality-preservation gate. 1.3B was tested
at 768×512 / 16 FPS playback with Mimi and a Wan 2.1 decoder, versus 5B at
1280×704 / 25 FPS playback with Wav2Vec2 and a Wan 2.2 decoder; absolute FPS
across sizes does not isolate model size.

### Evidence and reproduction

`comparison.json`, full `quality-*.json`, `equivalence.json`,
`zero-reuse-equivalence.json`, `calibration.json`, `cache-memory.json`,
`checkpoint-provenance.json`, `evaluation-provenance.json` and archived sources
record settings, hashes, failures and decision. All twelve MP4s pass media
validation: 400 frames each, 1280×704, nominal 25 FPS, with audio. AAC priming
adds approximately 43 ms to container duration. Videos, JSON, logs and eight
contact sheets are retained locally under the matching run ID; raw arrays stay
on rtx1. No failed render attempt contributes results. The remote GPU environment
lacked pytest; focused tests ran in the local environment and GPU equivalence
ran in the actual rtx1 runtime.

Reproduce on rtx1 with `bash experiments/rtx1-synccache5b-001/run.sh --out
runs/<fresh-id> --text-context <verified-default-prompt-tensor>`; the default
without cached context also loads T5 normally. The transfer check and prepared
ROIs must exist before execution. Run `judge.py --run <run>` in
`environments/quality-20261123-01`; then `summarize.py --run <run>`,
`checkpoint_provenance.py --run <run>` and `archive.py --run <run>` using the
appropriate existing environments. Evidence writers refuse overwrite. No
service configuration was changed.

## Failures, limitations and pending work

- Selective Sage attempt `rtx1-selective-sage-20261123-01` failed on compiler specialization limits; use `-02` results. Quality preflight `rtx1-quality-20261123-01` was abandoned; use `-02`. LightTAE web attempt `.failed-venv` is retained; use the successful unsuffixed run.
- No completed ten-minute native LightTAE v2 paced run or independent microphone-to-display distribution was found in the reviewed reports. The FP8 FFN result above is rejected on quality. The short optimized 5B screen above remains below 25 FPS; no reduced-step result or cross-chunk research comparison is established here.
- Four-input automated screens are limited evidence. Pixel fidelity thresholds are regression limits, not a calibrated perceptual verdict. Results at different resolution, decoder or attention settings must not be merged into a single validated profile.
- Historical runs have different measurement counts and boundaries. Compare variants within their matched experiment; differences between control rows are not isolated gains. Short-run P99 values have limited tail coverage.

## Adding an experiment

Append the experiment/run IDs, date, hypothesis, exact GPU/model/resolution/steps/dtypes/decoder/attention, input and source/config/checkpoint hashes, timing boundaries, sample and warm-up counts, mean/P50/P95/P99 and memory/queue diagnostics. Link raw evidence, record quality and causal/cache checks, failures, decision and deployment state. Use a fresh run directory; preserve previous evidence. Update the companion plan only after its stated exit criteria are met, then synchronize all three maintained documents (literature, plan, results) and verify SHA-256.
