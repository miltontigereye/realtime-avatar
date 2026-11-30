# RTX 1 deployed AURA demo

Source snapshot of the dual-model service verified on 2026-11-30. Public page:
https://2ipsk1ylcb0iqi-8000.proxy.runpod.net

On the existing RTX 1 installation:

```bash
cd /workspace/avatar/research/aura
bash experiments/rtx1-5b-optimized-001/run_server.sh --host 0.0.0.0 --port 8000
```

Check whether port 8000 already has a running demo before launching another process.
The launcher assumes the existing `.venv`, model downloads and compile cache on RTX 1.
It uses `/workspace` paths and is not a portable installation script.

The default 5B profile renders at 1280×704 with 25 FPS playback; the selectable
1.3B profile uses 768×512 with 16 FPS playback. Both use four denoising steps,
SDPA, compiled DiT, BF16 transformer storage except FP32 time/audio modules,
and an FP16 streaming LightTAE v2 decoder. FP8 is disabled.
Playback rates do not establish sustained generation throughput.

Required decoder files, omitted from Git:

- `research_kernels/lightx2v-autoencoders/lighttaew2_1_v2.safetensors`
- `research_kernels/lightx2v-autoencoders-wan22/lighttaew2_2_v2.safetensors`

The server imports the adapter in `experiments/rtx1-taehv-001` and the decoder
implementation in `research_kernels/taehv-011dfc2`. Its local `aura/` and `web/`
folders preserve the deployed runtime. Weights, portraits, speech, generated
videos, logs and environments are excluded. Test and quality scripts require
those external inputs and their original research environments.

See [the maintained results ledger](../../../../research-context/project/rtx-aura-results.md)
and [the plan](../../../../research-context/project/rtx-aura-plan.md) for measurements,
quality failures and remaining sustained-throughput and human-review gates.
