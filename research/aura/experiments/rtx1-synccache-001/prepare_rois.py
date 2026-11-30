"""Detect face ROIs once, outside the timed GPU inference path."""
import hashlib
import json
import os
from pathlib import Path
os.environ['TORCH_HOME'] = '/workspace/avatar/research/aura/experiments/rtx1-quality-001/weights'
import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN

torch.set_num_threads(2)
root = Path('/workspace/avatar/research/aura')
config = json.loads(Path(__file__).with_name('config.json').read_text())
detector = MTCNN(device='cpu', keep_all=True)
result = {}
for name, _, _, _ in config['cases']:
    path = root / 'runs/rtx1-stableavatar-20261129-01' / name / 'native/reference.png'
    image = Image.open(path)
    boxes, confidence = detector.detect(image)
    if boxes is None:
        raise RuntimeError(f'No reference face: {name}')
    index = int(np.argmax((boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1])))
    if confidence[index] < .9:
        raise RuntimeError(f'Uncertain reference face: {name}')
    result[name] = {'box_xyxy': boxes[index].tolist(), 'size': list(image.size),
                    'source': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'note': 'Reference-face ROI proxy, not a full human segmentation mask'}
destination = Path(__file__).with_name('rois.json')
if destination.exists():
    raise FileExistsError(destination)
destination.write_text(json.dumps(result, indent=2))
print('Prepared four face ROIs', flush=True)
