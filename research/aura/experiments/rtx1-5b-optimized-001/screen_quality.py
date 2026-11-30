"""Paired 5B decoder screen on identical generated latents; not timed throughput."""
import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from serve_optimized import OptimizedAura, ROOT
from aura.pipeline import DEFAULT_PROMPT
from aura.streaming_audio import LiveAudioFeatures
from web.media import LiveMuxer

OUT = ROOT / "runs/rtx1-5b-quality-20261124-01"
INPUTS = ROOT / "experiments/rtx1-quality-001/inputs"
CASES = [("existing", "portrait.jpg", "speech-24k.wav", 42),
         ("fashion", "fashion_blogger-face.jpg", "fashion_blogger-24k.wav", 7),
         ("grandmother", "kitchen_grandmother-face.jpg", "kitchen_grandmother-24k.wav", 123),
         ("producer", "music_producer-face.jpg", "music_producer-24k.wav", 2026)]


def read_audio(path):
    import wave
    with wave.open(str(path), "rb") as audio:
        assert audio.getframerate() == 24000 and audio.getnchannels() == 1 and audio.getsampwidth() == 2
        return np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768


def pixels(video):
    if video.shape[1] == 13:
        video = torch.cat((video[:, :1].expand(-1, 3, -1, -1), video), dim=1)
    return ((video.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0)


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False)
    model = OptimizedAura("aura-5b")
    # Warm up before installing the paired diagnostic decoder.
    model.start_stream(str(INPUTS / CASES[0][1])).close()
    light_decode = model.decode
    originals = {}

    def paired(latents, first):
        originals["video"] = model.wan_decode(latents, first)
        return light_decode(latents, first)

    model.decode = paired
    rows = []
    for name, portrait, speechfile, seed in CASES:
        folders = {v: OUT / name / v for v in ("native", "lighttae_v2")}
        for folder in folders.values():
            folder.mkdir(parents=True)
        speech = read_audio(INPUTS / speechfile)
        session = model.start_stream(str(INPUTS / portrait), DEFAULT_PROMPT, seed)
        ref = pixels(model.load_image(str(INPUTS / portrait))[0])[0].cpu().numpy()
        for folder in folders.values():
            Image.fromarray(ref).save(folder / "reference.png")
        audio = LiveAudioFeatures(model)
        muxers = {v: LiveMuxer(f / "output.mp4", 1280, 704, 25, lambda _: None) for v, f in folders.items()}
        sampled = {v: [] for v in folders}
        next_sample = 0
        try:
            for index in range(25):  # 400 frames / 25 FPS = 16 seconds.
                pcm = speech[np.arange(index * 15360, (index + 1) * 15360) % len(speech)].copy()
                video = session.render(audio.extract(pcm, 16))
                pair = {"native": originals.pop("video"), "lighttae_v2": video}
                ids = []
                while round(next_sample * 25 / 4) < (index + 1) * 16:
                    ids.append(round(next_sample * 25 / 4) - index * 16)
                    next_sample += 1
                for variant, frames in pair.items():
                    assert tuple(frames.shape) == (3, 13 if index == 0 else 16, 704, 1280)
                    assert torch.isfinite(frames).all()
                    muxers[variant].push(frames, pcm, 16)
                    sampled[variant].append(pixels(frames)[ids].cpu().numpy())
                print("QUALITY", name, index + 1, flush=True)
            for variant, muxer in muxers.items():
                muxer.close()
                np.savez_compressed(folders[variant] / "raw-samples.npz", frames=np.concatenate(sampled[variant]))
                (folders[variant] / "summary.json").write_text(json.dumps({
                    "case": name, "variant": variant, "seed": seed, "resolution": [1280, 704],
                    "fps": 25, "duration_seconds": 16, "sample_fps": 4,
                    "steps": list(model.cfg.denoising_steps), "paired_identical_latents": True,
                    "scope": "Decoder regression only; no claim of upstream full-pipeline equivalence."}, indent=2))
            muxers.clear()
            rows.append({"case": name, "completed": True})
            (OUT / "renders.json").write_text(json.dumps(rows, indent=2))
        finally:
            for muxer in muxers.values():
                muxer.close(cancel=True)
            audio.close()
            session.close()
            originals.clear()
            gc.collect()
            torch.cuda.empty_cache()
    files = [Path(__file__), Path(__file__).with_name("serve_optimized.py"),
             ROOT / "research_kernels/lightx2v-autoencoders-wan22/lighttaew2_2_v2.safetensors"]
    (OUT / "metadata.json").write_text(json.dumps({
        "runtime": model.runtime_info, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "cases": CASES,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "boundary": "Diagnostic paired decoding, not a throughput measurement."}, indent=2))
    (OUT / "COMPLETE").write_text("Four paired decoder screens rendered. Automated judging and human review separate.\n")
    print("QUALITY_RENDERS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
