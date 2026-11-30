"""Record active frozen encoders and validate completed media, outside timing."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    assert (args.run / 'RENDERS_COMPLETE').is_file()
    destinations = [args.run / 'checkpoint-provenance.json', args.run / 'media-validation.json']
    if any(p.exists() for p in destinations):
        raise FileExistsError('Provenance/media validation already exists')
    meta = json.loads((args.run / 'metadata.json').read_text())
    cache = Path('/workspace/cache/huggingface/hub')
    def snapshot(repo):
        root = cache / ('models--' + repo.replace('/', '--'))
        revision = (root / 'refs/main').read_text().strip()
        return root / 'snapshots' / revision
    wan = snapshot(meta['model_config']['wan_repo'])
    audio = snapshot('jonatasgrosman/wav2vec2-large-xlsr-53-english')
    paths = [wan / meta['model_config']['vae']]
    paths += [p for p in audio.iterdir() if p.is_file()]
    record = {'dit_sha256': meta['checkpoint_sha256'], 'lighttae_sha256': meta['decoder_sha256'],
              'files_sha256': {str(p): sha(p) for p in paths},
              'text_transfer': json.loads(Path(__file__).with_name('text-transfer.json').read_text()),
              'saved_context_sha256': sha(args.run / 'text-context.pt')}
    checks = []
    for path in sorted(args.run.glob('*/*/output.mp4')):
        data = json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames',
                    '-show_streams','-show_format','-of','json',str(path)], text=True))
        video = next(s for s in data['streams'] if s['codec_type'] == 'video')
        row = {'path': str(path), 'video_frames': int(video['nb_read_frames']),
               'width': video['width'], 'height': video['height'], 'nominal_frame_rate': video['r_frame_rate'],
               'duration': data['format']['duration'], 'audio': any(s['codec_type'] == 'audio' for s in data['streams'])}
        assert (row['video_frames'],row['width'],row['height'],row['nominal_frame_rate'],row['audio']) == (400,1280,704,'25/1',True), row
        checks.append(row)
    assert len(checks) == 12
    destinations[0].write_text(json.dumps(record,indent=2))
    destinations[1].write_text(json.dumps({'files': checks, 'passed': True,
        'note': 'AAC priming adds approximately 43ms; exact frame count, geometry, nominal playback rate and audio checked.'},indent=2))
    print('PROVENANCE_AND_MEDIA_PASS',len(checks),flush=True)

if __name__ == '__main__':
    main()
