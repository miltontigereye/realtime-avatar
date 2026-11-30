"""Fresh paired development screen, with a frozen baseline and no deployment."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import wave
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = HERE.parent
# Use the exact prepared-conditioning implementation of the deployed 1.3B profile.
sys.path[:0] = [str(EXP / "rtx1-sage-001"), str(EXP / "rtx1-conditioning-001"),
                str(EXP / "rtx1-taehv-001"), str(ROOT)]

import numpy as np
import torch
from PIL import Image
from aura.pipeline import Aura, AuraVideoSession, DEFAULT_PROMPT
from aura.streaming_audio import LiveAudioFeatures
from web.media import LiveMuxer
from rope_variants import install as install_rope
import taehv_decoder
from overlap import OverlapConfig, OverlapSession

CASES = [("existing", "portrait.jpg", "speech-24k.wav", 42),
         ("fashion", "fashion_blogger-face.jpg", "fashion_blogger-24k.wav", 7),
         ("grandmother", "kitchen_grandmother-face.jpg", "kitchen_grandmother-24k.wav", 123),
         ("producer", "music_producer-face.jpg", "music_producer-24k.wav", 2026)]
INPUTS = EXP / "rtx1-quality-001/inputs"


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_audio(path: Path) -> np.ndarray:
    with wave.open(str(path)) as audio:
        assert audio.getframerate() == 24000 and audio.getnchannels() == 1 and audio.getsampwidth() == 2
        return np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768


def pcm_at(speech: np.ndarray, start: int, count: int) -> np.ndarray:
    return speech[np.arange(start, start + count) % len(speech)].copy()


def pixels(video: torch.Tensor, frames: int) -> torch.Tensor:
    if video.shape[1] < frames:
        video = torch.cat([video[:, :1].expand(-1, frames - video.shape[1], -1, -1), video], dim=1)
    return ((video.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).contiguous()


@torch.no_grad()
def equivalence(aura, features: list[torch.Tensor], image: Path, out: Path) -> None:
    """No-overlap adapter must match the unchanged baseline through cache eviction."""
    native = AuraVideoSession(aura, str(image), DEFAULT_PROMPT, 42)
    saved = []
    for feat in features[:6]:
        saved.append(native.render(feat).cpu())
    native.close()
    control = OverlapSession(aura, str(image), DEFAULT_PROMPT, 42, OverlapConfig(stride=4))
    differences = []
    for feat, expected in zip(features[:6], saved):
        actual = control.render(feat).cpu()
        differences.append(float((actual - expected).abs().max()))
    control.close()
    dump(out / "equivalence.json", {"max_abs_difference_per_chunk": differences,
        "includes_eviction_and_bounded_rope": True, "passed": max(differences) == 0})
    if max(differences) != 0:
        raise RuntimeError("No-overlap control does not exactly match baseline")


@torch.no_grad()
def render(aura, case, variant: str, seconds: int, out: Path, features: list[torch.Tensor], speech: np.ndarray) -> None:
    name, portrait, _, seed = case
    folder = out / name / variant
    folder.mkdir(parents=True, exist_ok=False)
    image = INPUTS / portrait
    overlap = variant == "overlap_log"
    stride = 2 if overlap else 4
    session = OverlapSession(aura, str(image), DEFAULT_PROMPT, seed, OverlapConfig()) if overlap else AuraVideoSession(aura, str(image), DEFAULT_PROMPT, seed)
    Image.fromarray(pixels(aura.load_image(str(image))[0], 1)[0].cpu().numpy()).save(folder / "reference.png")
    muxer = LiveMuxer(folder / "output.mp4", 768, 512, 16, lambda _: None)
    rows, samples, trajectory = [], [], []
    previous_last = None
    try:
        for start in range(0, seconds * 4, stride):
            absolute_video_frame = start * 4
            block, offset = divmod(absolute_video_frame, 16)
            feat = features[block] if offset == 0 else torch.cat([features[block][..., offset:], features[block + 1][..., :offset]], dim=-1)
            pcm = pcm_at(speech, start * 6000, stride * 6000)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            video = session.render(feat)
            muxer.push(video, pcm, stride * 4)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            if not torch.isfinite(video).all():
                raise RuntimeError("Nonfinite output")
            pix = pixels(video, stride * 4)
            # All variants sampled at absolute 4 FPS, identical frame timestamps.
            samples.append(pix[::4].cpu().numpy())
            # Full-frame transition proxy; later face-only metrics distinguish freezing.
            full = pix.float()
            boundary = None if previous_last is None else float((full[0] - previous_last).abs().mean())
            internal = (full[1:] - full[:-1]).abs().mean(dim=(1, 2, 3))
            trajectory.append({"output_start_seconds": start / 4, "boundary_l1": boundary,
                               "interior_l1_mean": float(internal.mean()),
                               "at_canonical_second": start % 4 == 0})
            previous_last = full[-1].clone()
            rows.append({"start_latent_frame": start, "output_frames": stride * 4, "seconds": elapsed,
                         "cache_frames": len(session.cache.history) if overlap else None})
            print("RENDER", name, variant, start / 4, round(elapsed, 4), flush=True)
        muxer.close()
        muxer = None
        np.savez_compressed(folder / "raw-samples.npz", frames=np.concatenate(samples))
        interior = rows[4:]
        latency = np.array([r["seconds"] for r in interior])
        dump(folder / "summary.json", {"case": name, "variant": variant, "seed": seed,
             "resolution": [768, 512], "steps": list(aura.cfg.denoising_steps), "rendered_seconds": seconds,
             "sample_fps": 4, "rows": rows, "transitions": trajectory,
             "renderer_generation_fps": sum(r["output_frames"] for r in interior) / float(latency.sum()),
             "latency_seconds": {"mean": float(latency.mean()), "max": float(latency.max()),
                                  **{f"p{p}": float(np.percentile(latency, p)) for p in [50, 95, 99]}},
             "timing_boundary": "Render, decode and encoder submission; excludes precomputed identical audio features, setup, warmup, encoder drain, network and display",
             "audio_lookahead_relative_to_emitted_prefix_seconds_max": 1.0 if overlap else 0,
             "lookahead_note": "Overlap adds 0.5s model context; preserving one-second Mimi feature partitions adds up to another 0.5s. Buffered file experiment, not zero-lookahead streaming.",
             "adaptation": "StableAvatar log fusion of same-frame x0 at all steps except first; causal committed-prefix KV; two-point log weights equal linear weights" if overlap else "Unchanged AURA native four-step session"})
    finally:
        if muxer:
            muxer.close(cancel=True)
        session.close()


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=16)
    parser.add_argument("--cases", default="existing,fashion,grandmother,producer")
    args = parser.parse_args()
    if args.seconds < 8:
        parser.error("At least eight seconds required")
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "config.json", {"seconds": args.seconds, "cases": args.cases, "overlap": vars(OverlapConfig()),
         "scope": "Development pilot; no training, no Audio Native Guidance, no public deployment"})
    aura = Aura("aura-1.3b", compile=False, offload_text_encoder=True, bf16_transformer=True)
    aura.cfg = replace(aura.cfg, buckets={512 / 768: (512, 768)})
    aura.prepare_static, aura.gpu_pixels = True, True
    context = aura.text_encoder([DEFAULT_PROMPT], aura.text_device)
    aura.text_encoder = lambda prompts, device: context
    weights = ROOT / "research_kernels/lightx2v-autoencoders/lighttaew2_1_v2.safetensors"
    taehv_decoder.install(aura, weights=str(weights), raw=True)
    install_rope("fp32_inline")
    torch._dynamo.config.cache_size_limit = 64
    for i, block in enumerate(aura.model.blocks):
        aura.model.blocks[i] = torch.compile(block, dynamic=False, fullgraph=True, mode="max-autotune-no-cudagraphs")
    from huggingface_hub import hf_hub_download
    checkpoint = Path(hf_hub_download(aura.cfg.repo, aura.cfg.checkpoint, local_files_only=True))
    sources = [Path(__file__), HERE / "overlap.py", Path(sys.modules["aura.pipeline"].__file__),
               Path(sys.modules["aura.model"].__file__), Path(sys.modules["aura.kv_cache"].__file__),
               Path(sys.modules["aura.streaming_audio"].__file__), Path(taehv_decoder.__file__)]
    dump(args.out / "metadata.json", {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
         "cuda": torch.version.cuda, "dtype": "BF16 DiT; FP32 time/audio; FP16 LightTAE v2", "attention": "SDPA",
         "checkpoint_sha256": sha(checkpoint), "decoder_sha256": sha(weights),
         "source_sha256": {str(p): sha(p) for p in sources},
         "upstream_stableavatar": "38625187dc10913ba4facc32341a841ce0a8f29b; Algorithm 1, arXiv:2508.08248v1",
         "input_sha256": {str(INPUTS / p): sha(INPUTS / p) for case in CASES for p in case[1:3]},
         "human_review": False, "quality_scope": "Existing four development cases; not unseen identities or a publication benchmark"})
    for case in CASES:
        if case[0] not in args.cases.split(","):
            continue
        speech = read_audio(INPUTS / case[2])
        audio = LiveAudioFeatures(aura)
        features = []
        for i in range(args.seconds + 1):
            features.append(audio.extract(pcm_at(speech, i * 24000, 24000), 16).clone())
        audio.close()
        if case[0] == args.cases.split(",")[0]:
            equivalence(aura, features, INPUTS / case[1], args.out)
            # Warm new overlap cache shapes and the short-prefix decoder before measurements.
            warm = OverlapSession(aura, str(INPUTS / case[1]), DEFAULT_PROMPT, case[3], OverlapConfig())
            for start in range(0, 24, 2):
                block, offset = divmod(start * 4, 16)
                feat = features[block] if not offset else torch.cat([features[block][..., offset:], features[block + 1][..., :offset]], -1)
                warm.render(feat)
            warm.close()
        for variant in ("native", "overlap_log"):
            render(aura, case, variant, args.seconds, args.out, features, speech)
    (args.out / "RENDERS_COMPLETE").write_text("Automated judging and human review separate.\n")


if __name__ == "__main__":
    main()
