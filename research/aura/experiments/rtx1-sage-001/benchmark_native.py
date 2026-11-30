import json,time,hashlib,wave
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
import benchmark_sage as bench
from aura.pipeline import Aura
from stable_vae_cache import StableCacheDecoder
from rope_variants import install
from sage_backend import install as install_attention
from paced_check import paced_check
ROOT=Path.cwd();MAIN=Path('/workspace/avatar/research/aura');OUT=MAIN/'runs/rtx1-sage-native-20261123-01'
@torch.no_grad()
def main():
 OUT.mkdir(exist_ok=False);bench.OUT=OUT
 (OUT/'metadata.json').write_text(json.dumps({'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['benchmark_native.py','benchmark_sage.py','sage_backend.py','paced_check.py','aura/model.py','aura/pipeline.py']},'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'quality_gate':'Independent lip-sync/identity quality not established; default demo not changed.'},indent=2))
 with wave.open(str(ROOT/'demo/speech.wav'),'rb') as f:speech=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('<f4')/32768
 print('LOADING_NATIVE_TEST',flush=True)
 aura=Aura('aura-1.3b',compile=False,offload_text_encoder=True,bf16_transformer=True)
 aura.cfg=replace(aura.cfg,buckets={512/768:(512,768)});aura.prepare_static=True;aura.gpu_pixels=True
 install('fp32_inline')
 for i,block in enumerate(aura.model.blocks):aura.model.blocks[i]=torch.compile(block,dynamic=False,fullgraph=True,mode='max-autotune-no-cudagraphs')
 torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.decoder,torch.channels_last_3d)
 torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.conv2,torch.channels_last_3d)
 aura.vae.model.decoder=StableCacheDecoder(aura.vae.model.decoder,True,True)
 results=[]
 for name in ['native','sage_fp8_self']:
  torch._dynamo.reset();install_attention(name)
  settings={'vae_compiled':True,'attention':name,'scope':'DiT self-attention only','prepare_static':True,'gpu_pixels':True,'blocks_mode':'max-autotune-no-cudagraphs','blocks_dynamic':False,'resolution_variant':'native 768x512','independent_quality_gate_passed':False}
  result=bench.run_variant(aura,name,speech,settings);results.append(result)
  (OUT/'results.json').write_text(json.dumps({'runs':results,'quality_gate':'Pending independent identity/lip-sync checks'},indent=2))
 best=results[-1]
 if best['latency_seconds']['p99']<1:
  print('NATIVE_DEADLINE_SCREEN_PASSED_STARTING_PACED_CHECK',flush=True)
  paced_check(aura,MAIN/'runs/rtx1-sage-native-paced-20261123-01',settings)
 else:
  print('NATIVE_DEADLINE_SCREEN_NOT_PASSED',flush=True)
 comparisons=[]
 with np.load(OUT/'native/sampled-frames.npz') as base,np.load(OUT/'sage_fp8_self/sampled-frames.npz') as candidate:
  for key in base.files:
   diff=candidate[key].astype(np.float64)-base[key].astype(np.float64);mse=float((diff**2).mean())
   comparisons.append({'sample':key,'mae':float(abs(diff).mean()),'psnr_db':float(10*np.log10(4/mse)) if mse else None})
 (OUT/'comparison.json').write_text(json.dumps(comparisons,indent=2))
 print('NATIVE_TEST_COMPLETE',[(r['variant'],r['generation_fps']) for r in results],flush=True)
main()
