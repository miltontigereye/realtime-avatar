"""Model registry and lazy backend dispatch; add research adapters here."""
import concurrent.futures
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class ModelSpec:
    id: str
    research: str
    backend_model: str
    name: str
    fps: int
    chunk_seconds: float
    compile: bool = False
    sample_rate: int = 24000
    generation_fps: float | None = None  # measured web-path generation speed of the deployed engine
    engine: str = ""

    def describe(self) -> dict:
        return {key: getattr(self, key) for key in (
            "id", "name", "fps", "chunk_seconds", "compile", "sample_rate", "generation_fps", "engine"
        )}


MODELS = {
    model.id: model for model in (
        ModelSpec("avatar-quality", "aura", "aura-5b", "AURA-5B", 25, 0.64,
                  generation_fps=32.7, engine="2-step student"),  # 2026-12-03 web path: 0.49 s per 16-frame chunk
    )
}


class Backend(Protocol):
    def run(self, session) -> None: ...
    def unload(self) -> None: ...


def aura_backend() -> Backend:
    source = Path(__file__).resolve().parents[1] / "research/aura"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from research.aura.web.backend import AuraBackend
    return AuraBackend()


BACKENDS = {"aura": aura_backend}


class ModelManager:
    def __init__(self):
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="avatar-gpu")
        self.backend = None
        self.research = None
        self.active = None
        self.sessions = {}

    @property
    def key(self):
        return getattr(self.backend, "key", None)

    @staticmethod
    def gpu_name() -> str:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA GPU unavailable"

    def run(self, session):
        research = MODELS[session.model].research
        try:
            if self.research != research:
                self.unload()
                self.backend = BACKENDS[research]()
                self.research = research
            self.backend.run(session)
        except Exception as error:
            session.emit({"type": "error", "message": str(error).split("\n")[0]})
            session.audio.finish()

    def unload(self):
        if self.backend is not None:
            self.backend.unload()
        self.backend = self.research = None
