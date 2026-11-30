"""Freeze imported sources, configuration, input fingerprints and judge versions."""
import argparse
import hashlib
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    meta = json.loads((args.run / 'metadata.json').read_text())
    sources = {}
    for name, expected in meta['source_sha256'].items():
        source = Path(name)
        if sha(source) != expected:
            raise RuntimeError(f'Executed source changed: {source}')
        destination = args.run / 'source/imported' / source.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        sources[name] = expected
    extras = [here / 'judge.py', here / 'summarize.py', here / 'archive.py', here / 'run.sh',
              here / 'test_backend.py', here / 'cpu-tests.json', here / 'sage_provenance.py',
              here / 'sage-package-provenance.json', here / 'upstream-source.json', root / 'experiments/rtx1-sage-001/build_sage.sh', here / 'checkpoint_provenance.py',
              root / 'experiments/rtx1-sage-001/aura/audio.py',
              root / 'research_kernels/taehv-011dfc2/taehv.py', root / 'experiments/rtx1-5b-optimized-001/judge_quality.py',
              root / 'experiments/rtx1-sage-001/aura/configs.py',
              root / 'experiments/rtx1-stableavatar-001/overlap.py']
    for source in extras:
        destination = args.run / 'source/additional' / source.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        sources[str(source)] = sha(source)
    destination = args.run / 'evaluation-provenance.json'
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps({'sources': sources, 'evaluation_python': sys.executable,
        'evaluation_packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
        'tests': 'Focused dispatch tests ran locally before execution; GPU kernel smoke and native-control checks are recorded separately.',
        'attempts': 'Run -01 stopped before measured renders because wrapping native attention failed exact control equality. Its sources and discrepancies are retained. The corrected dispatcher restores the original native function identity; -02 adds an uninstrumented native-repeat check.',
        'timing_context': 'CPU-only quality judging overlapped rendering on the host. No competing GPU inference was observed; idle public model remained resident. Host-side contention is not an isolated kernel measurement.',
        'retention': 'Raw sampled arrays retained on rtx1; source snapshots, JSON, videos and contact sheets copied locally.',
        'limitations': 'Four existing development cases, one seed each, no human A/V or held-out generalization claim. No layer/step skipping.'}, indent=2))


if __name__ == '__main__':
    main()
