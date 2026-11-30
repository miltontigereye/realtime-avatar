"""Fingerprint the active pinned Sage implementation and compiled extensions."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sageattention
import torch

package = Path(sageattention.__file__).parent
files = [p for p in package.rglob('*') if p.is_file() and p.suffix in {'.py','.so'}]
destination = Path(__file__).with_name('sage-package-provenance.json')
if destination.exists():
    raise FileExistsError(destination)
destination.write_text(json.dumps({'package': str(package), 'sageattention': importlib.metadata.version('sageattention'),
    'torch': torch.__version__, 'cuda': torch.version.cuda,
    'files_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},
    'build_script': '/workspace/avatar/research/aura/experiments/rtx1-sage-001/build_sage.sh'},indent=2))
print('SAGE_FINGERPRINTED',len(files),flush=True)
