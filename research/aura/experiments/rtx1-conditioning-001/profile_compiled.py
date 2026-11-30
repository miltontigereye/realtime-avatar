import json, time, wave
from pathlib import Path
import numpy as np
import torch
from aura.pipeline import Aura, DEFAULT_PROMPT
from aura.streaming_audio import LiveAudioFeatures, SAMPLE_RATE
from stable_vae_cache import StableCacheDecoder
from rope_variants import install
ROOT=Path.cwd()
OUT=Path('/workspace/avatar/research/aura/runs/rtx1-compiled-profile-20261123-01')
OUT.mkdir(exist_ok=False)
@torch.no_grad()
def main():
 print('LOADING',flush=True)
 aura=Aura('aura-1.3b',compile=False,offload_text_encoder=True,bf16_transformer=True)
 install('fp32_inline')
 for i,b in enumerate(aura.model.blocks):aura.model.blocks[i]=torch.compile(b,dynamic=True)
 torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.decoder,torch.channels_last_3d)
 torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.conv2,torch.channels_last_3d)
 aura.vae.model.decoder=StableCacheDecoder(aura.vae.model.decoder,True,True)
 with wave.open(str(ROOT/'demo/speech.wav'),'rb') as f: speech=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('<f4')/32768
 session=aura.start_stream(str(ROOT/'demo/portrait.jpg'),DEFAULT_PROMPT)
 audio=LiveAudioFeatures(aura)
 rows=[]; times={}
 def timed(obj,name,label):
  original=getattr(obj,name)
  def call(*args,**kwargs):
   torch.cuda.synchronize();t=time.perf_counter();result=original(*args,**kwargs);torch.cuda.synchronize()
   times[label]=times.get(label,0)+time.perf_counter()-t
   return result
  setattr(obj,name,call)
 timed(aura.model,'forward','dit');timed(aura,'decode','vae');timed(aura.model,'encode_audio','audio_tokens')
 for i in range(10):
  pcm=speech[np.arange(i*24000,(i+1)*24000)%len(speech)].copy();times={}
  start=time.perf_counter();f=audio.extract(pcm,16);torch.cuda.synchronize();times['audio_features']=time.perf_counter()-start
  v=session.render(f)
  times['total']=time.perf_counter()-start;rows.append(times.copy());print(i,times,flush=True)
 (OUT/'stages.json').write_text(json.dumps(rows,indent=2))
 with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
  v=session.render(f)
 prof.export_chrome_trace(str(OUT/'trace.json'))
 (OUT/'kernels.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=35))
 print((OUT/'kernels.txt').read_text(),flush=True)
 audio.close();session.close()
main()
