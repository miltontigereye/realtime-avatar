"""AURA adapter for the shared research streaming API."""
import gc
import logging
import time

import torch
from aura.pipeline import Aura, DEFAULT_PROMPT
from aura.streaming_audio import LiveAudioFeatures, SAMPLE_RATE
from .media import LiveMuxer
from avatar_api.registry import MODELS

LOG = logging.getLogger("avatar.aura")

class AuraBackend:
    def __init__(self):
        self.model = None
        self.key = None

    def unload(self):
        self.model = None
        self.key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, session):
        key = (session.model, session.compile)
        if self.key != key:
            self.unload()
            session.emit({"type": "status", "state": "loading", "message": f"Loading {session.model}…"})
            if not torch.cuda.is_available():
                raise RuntimeError("A CUDA GPU is required for this demo")
            small_gpu = torch.cuda.get_device_properties(0).total_memory < 64 * 1024**3
            backend_model = MODELS[session.model].backend_model
            large = backend_model == "aura-5b"
            self.model = Aura(
                backend_model, compile=session.compile, offload_text_encoder=True,
                bf16_transformer=True, vae_decode_group=1 if large and small_gpu else None,
                offload_transformer_for_decode=large and small_gpu,
            )
            self.key = key
        return self.model

    @torch.no_grad()
    def run(self, session):
        video_session = audio_features = muxer = None
        try:
            if session.audio.cancelled:
                return
            aura = self.load(session)
            if session.audio.cancelled:
                return
            session.emit({"type": "status", "state": "preparing", "message": "Preparing your portrait…"})
            video_session = aura.start_stream(str(session.image), DEFAULT_PROMPT)
            audio_features = LiveAudioFeatures(aura)
            frames = aura.cfg.frames_per_block * aura.cfg.vae_stride[0]
            audio_samples = round(frames / aura.fps * SAMPLE_RATE)
            height = video_session.lat_h * aura.cfg.vae_stride[1]
            width = video_session.lat_w * aura.cfg.vae_stride[2]
            session.emit({
                "type": "ready", "fps": aura.fps, "width": width, "height": height,
                "chunk_seconds": frames / aura.fps, "sample_rate": SAMPLE_RATE,
            })
            while (samples := session.audio.read(audio_samples)) is not None:
                started = time.perf_counter()
                features = audio_features.extract(samples, frames)
                video = video_session.render(features)
                if session.audio.cancelled:
                    break
                if muxer is None:
                    muxer = LiveMuxer(session.directory / "stream.mp4", width, height, aura.fps, session.emit)
                muxer.push(video, samples, frames)
                elapsed = time.perf_counter() - started
                session.generated_seconds = video_session.index * frames / aura.fps
                session.emit({
                    "type": "chunk", "chunk": video_session.index,
                    "generation_fps": round(frames / elapsed, 2), "render_seconds": round(elapsed, 2),
                    "generated_seconds": session.generated_seconds,
                    "received_seconds": session.audio.received / SAMPLE_RATE,
                })
                LOG.info("%s %s chunk %d in %.2fs", session.id, session.model, video_session.index, elapsed)
            if muxer is not None:
                muxer.close(cancel=session.audio.cancelled)
                muxer = None
            if not session.audio.cancelled:
                session.complete = video_session.index > 0
                session.emit({
                    "type": "done", "download": f"/api/v1/sessions/{session.id}/video" if session.complete else None,
                    "generated_seconds": session.generated_seconds,
                })
        except Exception as error:
            LOG.exception("Stream %s failed", session.id)
            session.emit({"type": "error", "message": str(error).split("\n")[0]})
        finally:
            session.audio.finish()
            if muxer is not None:
                muxer.close(cancel=True)
            if audio_features is not None:
                audio_features.close()
            if video_session is not None:
                video_session.close()
            gc.collect()
            torch.cuda.empty_cache()

