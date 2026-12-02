"""Public-demo backend: accepted detail two-step student on the native AURA-5B profile (user chose it over variant B, 2026-12-03).

Identical to rtx1-5b-optimized-001/serve_optimized.py (1280x704, BF16 DiT except FP32 time/audio,
FP32-inline RoPE, static max-autotune-no-cudagraphs blocks, streaming LightTAE v2, prepared
conditioning, GPU pixel packing) plus the components validated in the results ledger:

- accepted detail student (rtx3-student-detail-20261202-01, step 600): LoRA on self-attention
  q/k/v/o and timestep deltas, active only on later chunks, which use timesteps (1000, 255);
  the first chunk keeps the released four steps and no LoRA;
- write-time RoPE KV path (kv_rope.py, exact for 5B);
- cuDNN BF16 visual self-attention (bf16_attention.py, Q0-v1 neutral);
- asynchronous output muxer (async_mux.py) overlapping packing/encoding with the next chunk.

All helper files are byte-for-byte snapshots of the validated experiment files; the checkpoint
is checked against its SHA-256 at load. Do not poll nvidia-smi on this GPU while streaming.
"""
import hashlib
import logging
import sys
import time
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch._dynamo.utils import counters

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
OPT = EXP / "rtx1-5b-optimized-001"
sys.path[:0] = [str(HERE), str(OPT), str(EXP / "rtx1-taehv-001")]

from aura.pipeline import Aura, AuraVideoSession, DEFAULT_PROMPT  # noqa: E402
from aura.streaming_audio import LiveAudioFeatures, SAMPLE_RATE  # noqa: E402
from rope_variants import install as install_rope  # noqa: E402
import taehv_decoder  # noqa: E402
from web import server as _web_server  # noqa: E402

import async_mux  # noqa: E402
import bf16_attention  # noqa: E402
import kv_rope  # noqa: E402
import student_infer  # noqa: E402

WIDTH, HEIGHT = 1280, 704
WEIGHTS = ROOT / "research_kernels/lightx2v-autoencoders-wan22/lighttaew2_2_v2.safetensors"
CHECKPOINT = HERE / "student-accepted-00600.pt"
CHECKPOINT_SHA256 = "e4e9a3e313e603dfbf4d0ebb5694d6785f4b5a103f7a15c7d1f1a83f70e22d21"
STUDENT_STEPS = (1000, 255)
_RENDER_INSTALLED = False


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _install_student_render(d_mod, d_head):
    """Later chunks: student schedule, timestep-remapped prepared conditioning plus deltas, LoRA on.

    Equivalent to the evaluated ScheduleController('two') + student_infer.install_render chain.
    """
    global _RENDER_INSTALLED
    if _RENDER_INSTALLED:
        return
    inner = AuraVideoSession.render

    def render(session, features):
        if session.index == 0:
            student_infer.Flag.on = False
            return inner(session, features)
        cfg, prepared = session.aura.cfg, session.prepared
        native = tuple(cfg.denoising_steps)
        student = []
        for s, t in enumerate(STUDENT_STEPS):
            ref, ctx, e, e0, kv = prepared[native.index(t)]
            delta = torch.stack([d_mod[s], torch.zeros_like(d_mod[s])], dim=1)[None]
            student.append((ref, ctx, e + d_head[s][None], e0 + delta, kv))
        session.aura.cfg = replace(cfg, denoising_steps=STUDENT_STEPS)
        session.prepared = student
        student_infer.Flag.on = True
        try:
            return inner(session, features)
        finally:
            session.aura.cfg, session.prepared = cfg, prepared
            student_infer.Flag.on = False

    AuraVideoSession.render = render
    _RENDER_INSTALLED = True


class StudentAcceptedAura(Aura):
    def __init__(self, name="aura-5b", **kwargs):
        if name != "aura-5b":
            raise ValueError("The accepted student exists only for aura-5b")
        if not WEIGHTS.is_file():
            raise FileNotFoundError(WEIGHTS)
        digest = _sha256(CHECKPOINT)
        if digest != CHECKPOINT_SHA256:
            raise RuntimeError(f"Student checkpoint hash mismatch: {digest}")
        kwargs.update(compile=False, bf16_transformer=True,
                      offload_text_encoder=True, offload_transformer_for_decode=False)
        super().__init__(name, **kwargs)
        self.cfg = replace(self.cfg, buckets={HEIGHT / WIDTH: (HEIGHT, WIDTH)})
        self.prepare_static = self.gpu_pixels = True
        install_rope("fp32_inline")
        # Validated additions, installed before compilation.
        if kv_rope.install(self.model, "write_rope").__name__ != "KVCache":
            raise RuntimeError("write_rope must keep the released KVCache")
        bf16_attention.install(self.model, {"resolution": [WIDTH, HEIGHT]})
        bf16_attention.configure("cudnn")
        state, train_cfg, step = student_infer.load(CHECKPOINT, "cpu")
        lora = student_infer.install_lora(self.model, state, train_cfg["rank"], train_cfg["alpha"])
        device = next(self.model.parameters()).device
        _install_student_render(state["d_mod"].to(device, torch.float32), state["d_head"].to(device, torch.float32))
        torch.backends.cudnn.benchmark = False
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        for index, block in enumerate(self.model.blocks):
            self.model.blocks[index] = torch.compile(
                block, dynamic=False, fullgraph=True, mode="max-autotune-no-cudagraphs")
        taehv_decoder.install(self, weights=str(WEIGHTS), raw=True)
        self._warmed = False
        self.runtime_info = {
            "model": name, "resolution": [WIDTH, HEIGHT], "playback_fps": self.fps,
            "steps": {"first_chunk": list(self.cfg.denoising_steps), "later_chunks": list(STUDENT_STEPS)},
            "student": {"checkpoint": CHECKPOINT.name, "sha256": digest, "train_step": step, "lora_modules": lora,
                        "recipe": "detail 0.5, motion 0.25, full-frame 0.25 (accepted detail student)"},
            "attention": "cuDNN BF16 visual self-attention", "kv_path": "write_rope",
            "muxer": "async (side stream + worker thread)",
            "profile": "max-autotune-no-cudagraphs", "compile_dynamic": False,
            "prepared_conditioning": True, "gpu_pixel_packing": True,
            "transformer": "BF16 except time/audio FP32", "text_encoder_device": "CPU",
            "decoder": WEIGHTS.name, "decoder_dtype": "FP16", "raw_latents": True,
            "cold_start_requires_compilation": True,
            "quality_note": "Accepted detail student: Q0-v1 dev pass with user identity override, held-out pass (results ledger).",
        }

    @torch.no_grad()
    def start_stream(self, image, prompt=DEFAULT_PROMPT, seed=42):
        if not self._warmed:
            started = time.perf_counter()
            dummy = audio = None
            stable = 0
            try:
                dummy = super().start_stream(image, prompt, seed)
                audio = LiveAudioFeatures(self)
                frames = self.cfg.frames_per_block * self.cfg.vae_stride[0]
                pcm = np.zeros(round(SAMPLE_RATE * frames / self.fps), dtype=np.float32)
                for index in range(40):
                    before = int(counters["stats"]["unique_graphs"])
                    video = dummy.render(audio.extract(pcm, frames))
                    if not torch.isfinite(video).all():
                        raise RuntimeError("Nonfinite warm-up output")
                    stable = stable + 1 if int(counters["stats"]["unique_graphs"]) == before else 0
                    logging.info("Disposable warm-up chunk %d; stable=%d", index + 1, stable)
                    if index >= 6 and stable >= 3:
                        break
                else:
                    raise RuntimeError("Renderer warm-up did not stabilize")
                self._warmed = True
                self.runtime_info["warmup_seconds"] = time.perf_counter() - started
                self.runtime_info["warmup_chunks"] = index + 1
            finally:
                if audio is not None:
                    audio.close()
                if dummy is not None:
                    dummy.close()
        return super().start_stream(image, prompt, seed)


def _async_muxer(*args, **kwargs):
    return async_mux.AsyncMux(_web_server.LiveMuxer(*args, **kwargs))


# avatar_api/rtx1.py reads `OptimizedAura` and `server.LiveMuxer` from this module.
OptimizedAura = StudentAcceptedAura
server = types.SimpleNamespace(LiveMuxer=_async_muxer, main=_web_server.main)
