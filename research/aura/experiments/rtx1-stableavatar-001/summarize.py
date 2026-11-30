"""Regenerate the decision artifact from immutable render and judge outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load(path: Path):
    return json.loads(path.read_text())


def speed(summary: dict) -> dict:
    # Compare the SAME output interval after four seconds, regardless of stride.
    rows = [r for r in summary["rows"] if r["start_latent_frame"] >= 16]
    times = np.array([r["seconds"] for r in rows])
    frames = sum(r["output_frames"] for r in rows)
    deadlines = np.array([r["output_frames"] / 16 for r in rows])
    return {"output_interval_start_seconds": 4, "frames": frames, "calls": len(rows),
            "generation_fps": float(frames / times.sum()),
            "deadline_seconds_per_call": sorted(set(deadlines)),
            "deadline_misses": int((times > deadlines).sum()),
            "latency_seconds": {"mean": float(times.mean()), "max": float(times.max()),
                                **{f"p{p}": float(np.percentile(times, p)) for p in (50, 95, 99)}}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--short", type=Path, required=True)
    parser.add_argument("--long", type=Path, required=True)
    args = parser.parse_args()
    for folder in (args.short, args.long):
        if not (folder / "JUDGING_COMPLETE").exists():
            raise RuntimeError(f"Incomplete run: {folder}")
    quality = load(args.short / "quality-overlap_log.json")
    short_stability = load(args.short / "stability.json")["cases"]
    long_stability = load(args.long / "stability.json")["cases"]
    result = {"decision": "Do not promote this overlap configuration; no consistent quality/stability improvement and native playback deadline fails",
              "scope": "StableAvatar-inspired DWSW adaptation only. No trained audio adapter or Audio Native Guidance. Four 16s development cases and two 60s looped-audio drift screens, one seed each. No human A/V review or significance claim.",
              "short": {}, "long": {}, "inputs": {}}
    for row in quality["cases"]:
        name = row["case"]
        result["short"][name] = {
            "sync_confidence_baseline": row["syncnet"]["native"]["confidence"],
            "sync_confidence_candidate": row["syncnet"]["overlap_log"]["confidence"],
            "sync_confidence_delta": row["syncnet"]["overlap_log"]["confidence"] - row["syncnet"]["native"]["confidence"],
            "identity_delta": row["identity"]["mean_delta"],
            "failed_checks": [k for k, v in row["checks"].items() if not v],
            "stability": short_stability[name],
            "speed": {v: speed(load(args.short / name / v / "summary.json")) for v in ("native", "overlap_log")}}
    for name, row in long_stability.items():
        result["long"][name] = {"stability": row,
            "speed": {v: speed(load(args.long / name / v / "summary.json")) for v in ("native", "overlap_log")}}
    for folder in (args.short, args.long):
        for name in ("config.json", "metadata.json", "equivalence.json", "stability.json"):
            p = folder / name
            result["inputs"][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    destination = args.short / "comparison.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
