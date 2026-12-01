"""Compatibility entry point; the Aura demo uses the shared research API."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from avatar_api.server import AudioBuffer, create_app, main
from avatar_api.registry import ModelManager

if __name__ == "__main__":
    main()
