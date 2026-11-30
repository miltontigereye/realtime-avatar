"""Streaming correctness (chunked vs whole-video decode) and per-chunk decode time at 768x512."""
import json, time
from pathlib import Path
import torch
from taehv_decoder import TaehvDecode
OUT = Path('/workspace/avatar/research/aura/runs/rtx1-taehv-20261124-01'); OUT.mkdir(parents=True, exist_ok=False)
torch.manual_seed(0)
dec = TaehvDecode()
lat = torch.randn(16, 12, 64, 96, device='cuda')  # 3 chunks x 4 latent frames, 768x512
chunks = [dec(lat[:, i*4:(i+1)*4], first=(i == 0)) for i in range(3)]
streamed = torch.cat(chunks, dim=1)
whole = dec.taehv.decode_video(lat.permute(1, 0, 2, 3)[None].half(), parallel=True, show_progress_bar=False)[0].permute(1, 0, 2, 3).float() * 2 - 1
diff = (streamed - whole).abs()
res = {'frames_per_chunk': [c.shape[1] for c in chunks], 'shape': list(streamed.shape), 'whole_shape': list(whole.shape),
       'max_abs_streamed_vs_whole': float(diff.max()), 'mean_abs': float(diff.mean())}
times = []
for i in range(60):
    x = lat[:, (i % 3)*4:(i % 3)*4+4]
    torch.cuda.synchronize(); t = time.perf_counter(); dec(x, first=(i == 0)); torch.cuda.synchronize(); times.append(time.perf_counter() - t)
m = sorted(times[10:])
res['decode_ms'] = {'mean': 1000*sum(m)/len(m), 'p50': 1000*m[len(m)//2], 'p99': 1000*m[int(len(m)*0.99)-1], 'max': 1000*m[-1]}
(OUT / 'microbench.json').write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
