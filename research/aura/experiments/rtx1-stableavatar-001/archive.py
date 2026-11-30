"""Archive executed sources and evaluation provenance without replacing results."""
import argparse
import hashlib
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    metadata = json.loads((args.run / "metadata.json").read_text())
    sources = {}
    for filename, expected in metadata["source_sha256"].items():
        p = Path(filename)
        if sha(p) != expected:
            raise RuntimeError(f"Executed source changed before archive: {p}")
        destination = args.run / "source/imported" / p.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, destination)
        sources[str(p)] = expected
    for p in [here / "judge.py", here / "summarize.py", here / "archive.py", here / "protocol.json",
              root / "experiments/rtx1-taehv-001/judge_lighttae.py",
              root / "experiments/rtx1-conditioning-001/rope_variants.py",
              root / "experiments/rtx1-sage-001/aura/configs.py", root / "web/media.py"]:
        destination = args.run / "source/additional" / p.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, destination)
        sources[str(p)] = sha(p)
    result = {"source_sha256": sources, "evaluation_python": sys.executable,
              "evaluation_packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
              "source_equivalence": "conditioning-001 and sage-001 model.py/pipeline.py were SHA-256 identical at execution",
              "attempts": "Initial short judge failed before evaluation in sage environment (missing cv2); judge-01.log retained. Valid short judge uses quality environment, judge-01b.log. Long render also passes six-chunk exact baseline equivalence.",
              "retention": "Raw sampled arrays remain on rtx1; matching JSON, videos and contact sheets copied locally. No public deployment."}
    destination = args.run / "evaluation-provenance.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
