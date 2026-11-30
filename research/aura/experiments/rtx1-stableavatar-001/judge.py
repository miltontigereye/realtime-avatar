"""Established independent judges plus time-resolved identity/transition proxies."""
import argparse
import importlib.util
import json
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cases", default="existing,fashion,grandmother,producer")
    parser.add_argument("--stability-only", action="store_true")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent.parent / "rtx1-taehv-001/judge_lighttae.py"
    spec = importlib.util.spec_from_file_location("established_judge", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT, module.CANDIDATES = args.run, ["overlap_log"]
    module.POLICY["note"] = "Existing regression thresholds retained. DWSW intentionally changes motion; pixel PSNR is regression, not absolute quality. No human review or zero-lookahead claim."
    if not args.stability_only:
        module.main()
    # Independent per-frame face detections; never substitute a missed face into
    # the drift statistic. Report missingness alongside the conditional score.
    torch, np = module.torch, module.np
    detector = module.MTCNN(device="cpu", keep_all=True)
    identity = module.InceptionResnetV1(pretrained="vggface2").eval()
    output = {}
    with torch.no_grad():
        for case in args.cases.split(","):
            result = {}
            for variant in ("native", "overlap_log"):
                folder = args.run / case / variant
                frames = np.load(folder / "raw-samples.npz")["frames"]
                reference = np.array(module.Image.open(folder / "reference.png"))
                box = module.box(detector, reference)
                ref = identity(module.idcrop(reference, box)[None])
                crops, times = [], []
                for i, frame in enumerate(frames):
                    detected = module.box(detector, frame)
                    if detected is not None:
                        crops.append(module.idcrop(frame, detected))
                        times.append(i)
                embedding = torch.cat([identity(torch.stack(crops[i:i+16])) for i in range(0, len(crops), 16)])
                scores = (embedding * ref).sum(1).numpy()
                times = np.array(times)
                q = len(frames) // 4
                early, late = scores[times < q], scores[times >= len(frames) - q]
                summary = json.loads((folder / "summary.json").read_text())
                transitions = summary["transitions"]
                # Compare the same absolute one-second boundaries for both variants.
                boundaries = [r["boundary_l1"] for r in transitions if r["boundary_l1"] is not None and r["at_canonical_second"]]
                # Include newly introduced half-second seams, compared against
                # the baseline's SAME timestamps. Use equal compressed-video
                # preprocessing for both; these are motion proxies, not fidelity.
                raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(folder / "output.mp4"),
                    "-an", "-vf", "scale=192:128", "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "1", "pipe:1"])
                decoded = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 128, 192, 3).astype(np.float32)
                movement = np.abs(np.diff(decoded, axis=0)).mean(axis=(1, 2, 3))
                targets = np.arange(1, len(decoded))
                half = movement[targets % 8 == 0]
                interior = movement[targets % 8 != 0]
                result[variant] = {"detection_fraction": len(crops) / len(frames),
                    "identity_early_mean": float(early.mean()) if len(early) else None,
                    "identity_late_mean": float(late.mean()) if len(late) else None,
                    "identity_late_minus_early": float(late.mean() - early.mean()) if len(early) and len(late) else None,
                    "identity_scores": scores.tolist(), "sample_indices": times.tolist(),
                    "canonical_boundary_l1_mean": float(np.mean(boundaries)),
                    "all_half_second_boundary_l1_mean_compressed_downsampled": float(half.mean()),
                    "interior_l1_mean_compressed_downsampled": float(interior.mean()),
                    "half_second_seam_to_interior_ratio": float(half.mean() / max(interior.mean(), 1e-9)),
                    "interior_l1_mean": float(np.mean([r["interior_l1_mean"] for r in transitions])),
                    "renderer_generation_fps": summary["renderer_generation_fps"],
                    "latency_seconds": summary["latency_seconds"]}
                print("STABILITY", case, variant, {k: v for k, v in result[variant].items() if k not in ("identity_scores", "sample_indices")}, flush=True)
            output[case] = result
            (args.run / "stability.json").write_text(json.dumps({"cases": output,
                "scope": "Descriptive temporal and FaceNet proxies; lower pixel motion can mean freezing. No statistical or human quality superiority claim."}, indent=2))
    (args.run / "JUDGING_COMPLETE").write_text("Automated development screen complete; human A/V review still required.\n")


if __name__ == "__main__":
    main()
