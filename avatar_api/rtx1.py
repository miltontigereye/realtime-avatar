"""Serve the shared API using RTX 1's existing optimized inference implementation."""
import importlib.util
import os
import sys
from dataclasses import replace
from pathlib import Path

from . import registry


def configure_backend():
    source = Path(os.environ.get(
        "AVATAR_OPTIMIZED_SOURCE",
        "/workspace/avatar/research/aura/experiments/rtx1-5b-optimized-001/serve_optimized.py",
    )).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Optimized backend source is missing: {source}")
    # Import the deployed, validated inference snapshot before loading the common
    # adapter. Its module search path preserves the optimized pipeline and kernels.
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location("avatar_rtx1_optimized", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def backend_factory():
        adapter = registry.aura_backend()
        from research.aura.web import backend
        backend.Aura = module.OptimizedAura
        backend.LiveMuxer = module.server.LiveMuxer
        return adapter

    registry.BACKENDS["aura"] = backend_factory
    # This deployment manages compilation internally; no user compilation toggle.
    for model_id, model in tuple(registry.MODELS.items()):
        registry.MODELS[model_id] = replace(model, compile=False)
    return module


def main():
    configure_backend()
    from .server import main as serve
    serve()


if __name__ == "__main__":
    main()
