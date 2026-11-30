import json,time
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from torch.nn.functional import scaled_dot_product_attention as attention
out=[]
torch.manual_seed(42)
for length,keylength in [(7680,7680),(7680,19968),(7680,512),(1536,5)]:
 q=torch.randn(1,12,length,128,device='cuda',dtype=torch.bfloat16).transpose(1,2).contiguous().transpose(1,2)
 k=torch.randn(1,12,keylength,128,device='cuda',dtype=torch.bfloat16).transpose(1,2).contiguous().transpose(1,2)
 v=torch.randn_like(k)
 reference=None
 for backend in [SDPBackend.FLASH_ATTENTION,SDPBackend.CUDNN_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]:
  row={'query':length,'key':keylength,'backend':str(backend)}
  try:
   with torch.no_grad(),sdpa_kernel(backend):
    for _ in range(5): result=attention(q,k,v)
    torch.cuda.synchronize()
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(30):result=attention(q,k,v)
    end.record();end.synchronize()
    row['milliseconds']=start.elapsed_time(end)/30
    if reference is None:reference=result.clone()
    row['max_abs_difference']=(result-reference).abs().max().item()
    row['relative_l2']=((result-reference).float().norm()/reference.float().norm()).item()
  except Exception as e:row['error']=repr(e)
  out.append(row);print(row,flush=True)
Path('/workspace/avatar/research/aura/runs/rtx1-compiled-profile-20261123-01/attention-backends.json').write_text(json.dumps(out,indent=2))
