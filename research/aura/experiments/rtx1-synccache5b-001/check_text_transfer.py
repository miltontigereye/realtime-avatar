"""Verify cross-size reuse of the exact fixed default-prompt embedding."""
import hashlib
import json
from pathlib import Path

cache = Path('/workspace/cache/huggingface/hub')
roots = [next((cache / ('models--Wan-AI--' + repo) / 'snapshots').iterdir())
         for repo in ['Wan2.1-T2V-1.3B', 'Wan2.2-TI2V-5B']]
names = ['models_t5_umt5-xxl-enc-bf16.pth'] + [str(p.relative_to(roots[0])) for p in sorted((roots[0] / 'google').rglob('*')) if p.is_file()]
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
records = {}
for name in names:
    hashes = [sha(root / name) for root in roots]
    if hashes[0] != hashes[1]:
        raise RuntimeError('Text encoder/tokenizer mismatch: ' + name)
    records[name] = hashes[0]
context = Path('/workspace/avatar/research/aura/runs/rtx1-synccache-20261129-04/text-context.pt')
destination = Path(__file__).with_name('text-transfer.json')
if destination.exists():
    raise FileExistsError(destination)
destination.write_text(json.dumps({'source_context': str(context), 'source_sha256': sha(context),
    'identical_text_weights_and_tokenizer_sha256': records, 'roots': list(map(str, roots)),
    'scope': 'Same T5 implementation, default prompt, weights and tokenizer. Frozen context shared by all 5B variants; excludes CPU T5 setup from timing.'}, indent=2))
print('TEXT_TRANSFER_VERIFIED', flush=True)
