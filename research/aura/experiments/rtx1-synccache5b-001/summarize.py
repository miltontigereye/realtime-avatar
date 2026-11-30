"""Aggregate matched intervals; keep failed checks and measured reuse rates."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if not (args.run / 'JUDGING_COMPLETE').exists():
        raise RuntimeError('Evaluation incomplete')
    config = json.loads((args.run / 'config.json').read_text())
    result = {'scope': config['scope'], 'variants': {}, 'long_test_candidates': []}
    for variant in config['variants']:
        rows = []
        for case in config['cases']:
            summary = json.loads((args.run / case[0] / variant / 'summary.json').read_text())
            rows.extend(summary['rows'][config['warmup_chunks']:])
        times = np.array([r['seconds'] for r in rows])
        data = {'measured_calls': len(rows), 'measured_frames': 16 * len(rows),
                'generation_fps': float(16 * len(rows) / times.sum()),
                'latency_seconds': {'mean': float(times.mean()), 'max': float(times.max()),
                    **{f'p{p}': float(np.percentile(times, p)) for p in [50, 95, 99]}},
                'deadline_misses': int((times > config['output_frames_per_chunk'] / config['playback_fps']).sum()),
                'skipped_blocks': sum(r['skipped_visual_blocks'] for r in rows),
                'total_scheduled_visual_blocks': 120 * len(rows),
                'reuse_chunks': sum(r['skipped_visual_blocks'] > 0 for r in rows),
                'audio_calls_per_chunk': sorted(set(r['audio_calls'] for r in rows)),
                'stage_ms': {k: {'mean': float(np.mean([r['stage_ms'][k] for r in rows])),
                    **{f'p{p}': float(np.percentile([r['stage_ms'][k] for r in rows], p)) for p in [50, 95, 99]}}
                    for k in rows[0]['stage_ms']}}
        if variant != 'native':
            quality = json.loads((args.run / ('quality-' + variant + '.json')).read_text())
            data['automated_gate_passed'] = quality['automated_gate_passed']
            data['cases'] = {r['case']: {
                'sync_conf_delta': r['syncnet'][variant]['confidence'] - r['syncnet']['native']['confidence'],
                'identity_delta': r['identity']['mean_delta'],
                'mouth_psnr_db': r['fidelity']['mouth_psnr_db'], 'raw_psnr_db': r['fidelity']['raw_psnr_db'],
                'failed_checks': [k for k, v in r['checks'].items() if not v]}
                for r in quality['cases']}
        result['variants'][variant] = data
    baseline_fps = result['variants']['native']['generation_fps']
    for variant, data in result['variants'].items():
        data['throughput_change_percent'] = 100 * (data['generation_fps'] / baseline_fps - 1)
        if variant != 'native' and data['automated_gate_passed'] and data['generation_fps'] > baseline_fps:
            result['long_test_candidates'].append(variant)
    result['decision'] = 'Eligible for a separate sustained screen; do not deploy yet' if result['long_test_candidates'] else 'No candidate meets the predeclared quality-plus-speed requirement; retain baseline'
    destination = args.run / 'comparison.json'
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
