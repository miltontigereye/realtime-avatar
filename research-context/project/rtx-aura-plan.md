# RTX Aura research plan and milestones

Updated: 2026-11-29 (Asia/Dhaka).

This is the single maintained plan and milestone tracker for RTX Aura acceleration. Measured outcomes belong in [rtx-aura-results.md](rtx-aura-results.md); the [literature review](literature-aura-acceleration.md) supplies research candidates, not completed results. This tracker covers the AURA acceleration branch, not completion of the separate LiveAvatar-Tiny milestones in PROJECT_PLAN.md.

Canonical locations, maintained with identical contents:
- Local: `/home/knoledge_base/RealTime-Avatar/docs/rtx-aura-plan.md`
- rtx1: `/workspace/avatar/docs/rtx-aura-plan.md`

## Initial Guidelines



## Objective and current stage

Accelerate AURA on one RTX PRO 6000 Blackwell while preserving speech timing, identity, causal execution and bounded streaming state. Native targets are 16 playback FPS at 768×512 for 1.3B and 25 playback FPS at 1280×704 for 5B. Retain four released diffusion steps unless explicitly labeling a separate experiment.

Current stage: native 1.3B and 5B demo profiles are deployed with compatible streaming LightTAE v2 decoders. The native 5B short web screen reached 18.824 FPS, P99 0.85 s (historical eager baseline 4.047 FPS), and all four paired decoder quality screens passed. Real Chrome playback of video/audio through the public HTTPS interface passed. This remains below native 25 FPS / 0.64 s; sustained validation and human A/V review remain open. The isolated 1.3B FP8 FFN screen was rejected on fidelity/sync and remains disabled.

Active demo: `experiments/rtx1-5b-optimized-001/run_server.sh`, public port 8000 on rtx1. Default 5B: 1280×704, 25 FPS playback, Wan2.2 LightTAE v2; selectable 1.3B: 768×512, 16 FPS playback, Wan2.1 LightTAE v2. Both use steps [1000,745,498,255], compiled DiT, ordinary SDPA, FP16 streaming lightweight decoding and BF16 transformer storage except time/audio FP32. Sage attention and reduced-step inference are disabled. The prior 1.3B source/launcher is retained for rollback; its published speed numbers are historical, not a fresh retest of the model selector.

StableAvatar pilot (2026-11-29): the isolated 1.3B buffered overlapping-window adaptation was tested on four paired 16-second development cases and two 60-second drift screens. Boundary proxies improve in some comparisons, but sync/identity effects are mixed, one identity gate fails, and renderer throughput falls from about 23 to 11.5 FPS. Do not deploy this configuration. The trained audio adapter and Audio Native Guidance remain untested. See the StableAvatar section in [the results ledger](rtx-aura-results.md); no milestone exit is claimed.

SyncCache pilot (2026-11-29): four-step visual-residual reuse on 1.3B was tested on four paired 16-second development cases with live audio-feature extraction. Late-layer reuse gains 4.72% pooled generation throughput but fails quality in all four cases; adaptive reuse gains 5.39% pooled, confined to the calibration case where quality also fails. Other adaptive cases perform no reuse and are slightly slower. Retain the baseline; no candidate qualifies for the conditional longer screen, no deployment change, and no research milestone is closed. See the SyncCache section in [the results ledger](rtx-aura-results.md).

SyncCache 5B comparison (2026-11-29): at native 1280×704, four steps, BF16 DiT and FP16 Wan 2.2 LightTAE, the four-case screen measures 17.5968 FPS native, 18.5405 late-layer reuse (+5.36%) and 18.5366 adaptive (+5.34%). All miss the 25 FPS playback deadline; late reuse fails fidelity in all cases and narrowly fails producer identity, while adaptive gains only on the calibration case and fails its fidelity/temporal gates. Retain native 5B, with no longer screen or deployment change. The paired automated checks are development evidence; no milestone or held-out research gate is closed. See the 5B SyncCache section in [the results ledger](rtx-aura-results.md).

## Milestones

| ID | Deliverable and exit criterion | State / evidence |
| --- | --- | --- |
| A0 | Archive reproducible eager baselines for both sizes, with settings and timing boundaries | Complete: `rtx1-fps-20261123-01` and local frozen build |
| A1 | Profile and optimize compilation, invariant conditioning and pixel transfer; establish renderer pace gate | Complete for reduced 672×448 1.3B: three-minute paced and short web runs. Native compiled Wan-VAE path still below 16 FPS |
| A2 | Screen attention backends, decoder overlap and lightweight decoders with paired quality checks | Initial screen complete: FA4 and overlap below 2% speed gate; Sage quality depends on resolution; LightTAE v2 chosen with disclosed fidelity loss |
| A3 | Deploy native LightTAE v2 demo and verify HTTP/WebSocket output, audio, dimensions and short throughput | Complete for short web integration: 22.504 FPS, P99 0.72 s. Does not close A4 |
| A4 | Validate the exact native deployed profile over at least ten measured minutes, broader inputs and human A/V review | Pending; immediate next milestone |
| A5 | Reduce DiT time using isolated, quality-gated FP8/INT8 linear or asymmetric-step experiments | Initial FP8 FFN screen complete and rejected: 23.743 vs 22.414 FPS, four fidelity failures and one sync failure (`rtx1-fp8-linear-20261124-01`). Milestone remains open; other policies, INT8 and asymmetric steps unmeasured |
| A6 | Accelerate 5B to native 25 FPS (16 frames per 0.64 s), with sustained and quality evidence | In progress: native 5B compiled SDPA + Wan2.2 LightTAE v2 short web screen: 18.824 FPS, P99 0.85 s (`rtx1-5b-public-web-20261124-01`), versus eager 4.047 FPS. Four paired decoder screens pass; deployed on port 8000. Below the 25 FPS / 0.64 s target; sustained and human A/V checks remain open |
| R0 | Establish whether mouth/audio-aware cross-chunk reuse has a defensible research gap | Pending full primary-source reading and matched-compute go/no-go experiment |

Completion refers only to each row's stated scope. A running demo or short throughput pass does not prove sustained end-to-end real time.

## Next actions in order

Publication priority: P0/P1 run first, alongside A4, before substantial work on A5/A6. A faster demo alone does not establish the paper's research claim. This list is the authoritative order; literature §5.4 and §6.8 rankings are inputs to it.

1. **P0 novelty audit.** Read ScoutCache, EchoCache, LightningCP, PreSTP, X-Cache and the AURA paper (plus its official optimized pipeline) in full. Record each in the literature citation format and complete its related-work comparison table and novelty decision record.
2. **P1 data and pilot.** Identify licensed/consented portrait and speech sources for ≥30 held-out identities and build the split manifest (research-only licences such as CC-BY-NC are acceptable for the paper; new identifiable people follow `docs/ethics-and-consent.md`). Check the AURA weights licence for publishing derived results and code. Run the disposable matched-compute pilot (E-P01) on development data only.
3. Freeze the exact A3 source/configuration and input/checkpoint hashes in a fresh run. Complete human paired A/V review of LightTAE v2 versus Wan VAE, including the side-view producer case. Expand portraits and speech; retain the original four cases.
4. Run the exact deployed native SDPA + LightTAE v2 profile for at least ten measured minutes after warm-up. Record mean/P50/P95/P99, maximum chunk time, deadline misses, queue growth, dropped samples, recompilation and memory over time. Measure microphone-to-display latency separately; browser latency display alone is not an independent validation.
5. Use the fresh native profile and rejected FP8 FFN screen in the results ledger: attention consumes roughly half the profiled chunk; FFN FP8 gains 5.93% throughput but fails the unchanged quality gates. Keep that policy out of the demo. Further linear experiments need a distinct selective policy or quality-aware quantization approach and fresh matched evidence; INT8/NVFP4 compatibility and quality remain untested. Preserve higher precision in conditioning/modulation and compare at identical resolution, audio, portrait, steps and seed. Do not promote a speed result over a quality failure.
6. Probe four anchor steps and two or three later steps in a separate experiment. Explicitly invalidate incompatible timestep caches; verify cached/uncached equivalence and lips. Do not silently reuse missing timestep histories.
7. For 5B, use the new native compiled SDPA + Wan2.2 LightTAE v2 engineering profile as the measured starting point (18.824 FPS, P99 0.85 s; four paired decoder screens pass). Separate component speed attribution is still unmeasured. Reduce DiT latency only with fresh matched quality gates, then repeat integrated and sustained tests. Native playback needs P99 within 0.64 s per 16-frame chunk; lower playback targets must be labeled separately.

## Research go/no-go

Read ScoutCache, EchoCache, LightningCP, PreSTP and the AURA paper in full before claiming novelty. Compare a general cross-chunk reuse baseline against mouth/audio-gated reuse at equal average compute on 1.3B. Measure SyncNet confidence/distance/offset, identity, lip detail, temporal stability and suitable distributional video quality on enough clips. If general reuse preserves lips equally well, pursue an engineering report/demo. Continue the research route only if the proposed policy demonstrates a reproducible lip-sync advantage, then evaluate 5B. No publication claim is established by the current screens.

## Measurement and update rules

- Keep all stages co-resident on one GPU for integrated claims; distinguish diagnostic kernels from pipeline timing. Report GPU, dimensions, dtype, steps, playback rate and timing boundary with every result.
- FPS is total measured decoded frames / total measured generation time. Separate setup, warm-up, pacing waits and terminal drain. Preserve failures and superseded results; never overwrite a run.
- Retain existing quality thresholds: a failed lossless threshold stays failed. LightTAE v2's producer mouth PSNR miss is an explicit fidelity tradeoff, even though lip-sync and identity screens pass.
- For accelerated candidates, validate bounded caches/queues, causal audio accounting and conditioning, alongside quality and speed. Compare latency distributions and equal-compute baselines.
- Record new experiments in the single results file with source run IDs, settings, quality decision, deployment state and limitations. Update milestone state here only when its exit evidence exists.
- Maintain the three literature/plan/results documents in both locations and compare SHA-256 after copying. Existing experiment reports and raw runs remain historical evidence, not competing current trackers. Synchronize only intended edits to these three files; preserve unrelated project plans.

## Paper objective and hypotheses

Working title: **Lip-Sync-Preserving Acceleration of Few-Step Streaming Talking Avatars**. This is a provisional scope, not a claim of novelty or publication readiness. Venue and submission date remain undecided; check actual venue scope, deadlines and artifact policies when selecting one.

- H1 (research): mouth/audio-aware reuse gives a better lip-sync–latency Pareto frontier than the strongest verified general reuse baseline at matched compute on the same model.
- H2 (mechanism): the benefit comes from protecting speech-sensitive computation, beyond generic face masks, audio energy alone or uniformly allocating the same compute.
- H3 (systems): the combined method can meet native playback deadlines during sustained single-GPU operation with bounded state and acceptable identity/temporal quality. Report separately for 1.3B and 5B; a 5B real-time result is an ambitious target, not a prerequisite for every possible paper scope.

Current engineering results support baseline feasibility only. H1–H3 are unproven for the proposed method. Decide scope from evidence; do not promise a venue or acceptance.

## Publication milestones and gates

| ID | Deliverable | Exit criterion | Current state |
| --- | --- | --- | --- |
| P0 | Verified related work and novelty audit | Full readings of closest methods and upstream AURA; exact differences and reproducible baseline choice documented in literature | Pending |
| P1 | Frozen evaluation protocol and research pilot | Disjoint development/final splits, fixed metrics/budgets and a matched-compute pilot comparing general reuse with candidate gating | Pending |
| P2 | Method specification and implementation | Causal inputs, gating equations/pseudocode, per-timestep reuse, invalidation, failure behavior, overhead and bounded-state analysis; focused correctness tests | Pending |
| P3 | Main comparisons and mechanism ablations | H1/H2 tested with paired clips/seeds, uncertainty, budget sweep and full run provenance; negative outcomes retained | Pending |
| P4 | Generalization and sustained deployment evaluation | Held-out identities/audio and stress cases; A4 plus proposed-method pace tests; 5B transfer where supported | Pending |
| P5 | Paper and artifact freeze | Every table/figure/claim linked to valid runs, reproducible configs and scripts, limitations, data rights and citations checked | Pending |

P0/P1 are the immediate research priorities. Do not start large training or claim the method is new before P0. A small disposable pilot can test feasibility while reading, but cannot serve as the held-out final result.

## Evaluation protocol to freeze at P1

**Data and separation.** Build a manifest of licensed/consented portrait and speech sources, identities, durations, conditions, hashes and split assignments. Keep appearance references disjoint from target evaluation footage. Select data under the repository's provenance and consent rules; check official data terms before acquisition. Use speaker/identity-disjoint development and final test sets. The existing four demo cases are development screens, not an unseen benchmark. Reserve the final set before policy tuning; do not select thresholds or best checkpoints on it.

Planning floor: at least 30 held-out identities with two speech clips each and three paired generation seeds per configuration, subject to a pilot-based uncertainty/power assessment and data availability. Freeze the final count and rationale before final evaluation; increase it if uncertainty is too wide. Cover frontal/profile pose, speech rate, silence, head motion and difficult illumination; report subgroup counts. Generated seeds are repeated measurements, not new independent identities. Long stress streams are evaluated separately from short-clip quality.

**Methods and controls.** Compare (B0) upstream eager AURA, (B1) strong compiled exact-compute baseline, (B2) compiled baseline plus selected lightweight decoder, (B3) strongest verified compatible general reuse/pruning method, and (M) proposed mouth/audio-aware policy on the same B2 foundation. Add the strongest compatible quantization/step baseline after screening. If an official closest method cannot run on AURA, disclose the adaptation and fidelity checks; label a simplified reimplementation honestly. Compare M against B3 on a shared Wan decoder as well, so decoder fidelity cannot explain a method advantage. Keep portraits, audio bytes, seeds, dimensions, cache windows and schedules paired; explicitly label any changed schedule/precision.

**Budgets and ablations.** On development data choose a sweep from low to high compute, then freeze configurations. Compare matched average measured DiT time (with a declared matching tolerance) and matched quality, reporting total pipeline time including policy overhead and requested versus achieved budgets. Include no reuse, uniform/random reuse, face-only, audio-only, mouth-only, combined mouth+audio, and periodic refresh controls at equal budget; ablate cache age/history and each engineering component. Test silence-to-speech transitions, mask/tracker error, sudden pose changes, accumulated drift and recovery. Keep masks/gating causal and include their runtime. Do not infer a causal mechanism solely from a favorable aggregate score.

**Metrics and statistics.** Primary outcome: lip-sync–latency Pareto comparison using SyncNet confidence/distance/offset with validated audio-shift controls. Report face identity, lip detail, temporal stability, face detection coverage and failed samples. Use LipScore only after its implementation and validity are established. Pixel PSNR to the unchanged renderer measures regression, not true perceptual quality. Add distributional video quality only with a justified real reference set, preprocessing and enough clips; the four demo cases do not support a reliable FVD claim. Use paired, randomized and blinded A/V preference comparisons under an appropriate consent/review protocol; freeze participant/task/sample counts and analysis before collecting judgments.

Predeclare primary metrics, acceptable regression margins and the comparison rule at P1 using development data and measurement variability. Preserve the existing 35 dB engineering threshold and its historical failures; any perceptual acceptance criterion is a separately justified criterion, not a retroactive replacement. Report per-case results, paired effects and 95% confidence intervals using identity-clustered resampling or an appropriate repeated-measures model. Never treat correlated chunks as independent test subjects. Report seed variation and all failed/missing evaluations; no method selection on final-test scores.

**Systems evaluation.** Run all stages on one GPU without competing inference. Report stage timings, mean/P50/P95/P99/max latency, total-frame throughput, deadline misses, audio lookahead, startup, policy overhead, memory/queue trajectories and input drops. Run at least ten measured minutes per selected final profile after warm-up and repeat with three fresh process starts to expose runtime variability. Report cold and warm behavior separately. Measure microphone-to-display with an independent timestamp/alignment method; current UI estimates are diagnostic. P99 deadline targets: ≤1 s for native 1.3B, ≤0.64 s for native 5B, alongside no growing queues or unreported audio loss. State streams/GPU at the P99 deadline; if only one stream was tested, report that limit.

## Planned paper tables and figures

| Output | Content / supporting gate |
| --- | --- |
| Table 1 | Verified closest-work comparison: causal/few-step setting, conditioning, region granularity, quality and timing protocol (P0) |
| Table 2 | Held-out quality and integrated throughput/latency for B0–B3 and M, including uncertainty (P3) |
| Table 3 | Matched-budget component and policy ablations (P3) |
| Table 4 | 1.3B/5B transfer, sustained deadline misses, memory and concurrency (P4; label missing cells) |
| Figure 1 | Causal method diagram and bounded cache lifecycle (P2) |
| Figure 2 | Lip-sync–latency Pareto curves with uncertainty (P3) |
| Figure 3 | Representative paired successes/failures and speech-transition behavior, selected by a declared rule (P3/P4) |
| Figure 4 | Long-stream latency, queue, memory and quality drift (P4) |

Manuscript outline: problem and measured gap; verified related work; causal method; frozen evaluation protocol; main results and ablations; failure analysis and limitations; reproducibility and data/consent statement. Keep drafting material within these three maintained files until a manuscript is explicitly created. Do not add another status/plan/results document.

Artifact gate: archive source revision, configs, environment/kernel versions, checkpoint/input hashes, seeds, manifests, raw metrics and table/figure generation commands; rerun selected results from the frozen artifact. Release only data/weights permitted by their licenses and consent. Distinguish measured on-device throughput from end-to-end experience, tested hardware from generalization claims, and engineering integration from algorithmic contribution.
