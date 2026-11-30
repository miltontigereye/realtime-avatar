"""Use the existing independent, CPU-only four-case regression judges."""
import argparse
import importlib.util
import time
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    # The render process owns creation of its immutable run directory. Starting
    # the CPU judge early must never create that directory ahead of the renderer.
    while not (args.run / 'config.json').is_file():
        time.sleep(2)
    source = Path(__file__).resolve().parent.parent / 'rtx1-5b-optimized-001/judge_quality.py'
    spec = importlib.util.spec_from_file_location('existing_judge', source)
    judge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(judge)
    judge.OUT = args.run
    judge.CANDIDATES = ['sync_late', 'sync_adaptive']
    judge.POLICY['note'] = 'Fresh AURA-5B BF16 SDPA LightTAE control versus SyncCache-inspired four-step reuse; unchanged regression thresholds; no human review.'
    judge.main()
    (args.run / 'JUDGING_COMPLETE').write_text('Two candidates judged; no automatic deployment.\n')

if __name__ == '__main__':
    main()
