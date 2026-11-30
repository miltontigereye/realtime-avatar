"""Launch the evidence-backed AURA 1.3B fast profile on the remote machine."""
import json
import time
from dataclasses import replace
from pathlib import Path
import torch
from aura.pipeline import Aura
from aura.streaming_audio import LiveAudioFeatures,SAMPLE_RATE
from torch._dynamo.utils import counters
import numpy as np
from stable_vae_cache import StableCacheDecoder
from rope_variants import install
from web import server

PROFILE=Path('/workspace/avatar/research/aura/runs/rtx1-realtime-20261123-01/results.json')

class FastAura(Aura):
 def __init__(self,name='aura-1.3b',**kwargs):
  if name!='aura-1.3b':raise ValueError('This fast profile supports AURA 1.3B; use the original server for 5B')
  report=json.loads(PROFILE.read_text())
  if not report['paced_render_gate_passed']:raise RuntimeError('The paced render gate has not passed')
  kwargs['compile']=False
  super().__init__(name,**kwargs)
  width,height=report['resolution']
  self.cfg=replace(self.cfg,buckets={height/width:(height,width)})
  install('fp32_inline')
  self.prepare_static=True;self.gpu_pixels=True
  torch.backends.cudnn.benchmark=False
  for i,block in enumerate(self.model.blocks):
   self.model.blocks[i]=torch.compile(block,dynamic=False,fullgraph=True,mode='max-autotune-no-cudagraphs')
  torch.nn.utils.convert_conv3d_weight_memory_format(self.vae.model.decoder,torch.channels_last_3d)
  torch.nn.utils.convert_conv3d_weight_memory_format(self.vae.model.conv2,torch.channels_last_3d)
  self.vae.model.decoder=StableCacheDecoder(self.vae.model.decoder,True,True)
  self._warmed=False
  self.runtime_info={'resolution':[width,height],'steps':list(self.cfg.denoising_steps),'playback_fps':16,'evidence':str(PROFILE),'profile':'max-autotune-no-cudagraphs','cold_start_requires_compilation':True}

 @torch.no_grad()
 def start_stream(self,image,prompt=None,seed=42):
  from aura.pipeline import DEFAULT_PROMPT
  prompt=DEFAULT_PROMPT if prompt is None else prompt
  if not self._warmed:
   started=time.perf_counter();dummy=None;audio=None;stable=0
   try:
    dummy=super().start_stream(image,prompt,seed)
    audio=LiveAudioFeatures(self)
    for index in range(30):
     before=int(counters['stats']['unique_graphs'])
     dummy.render(audio.extract(np.zeros(SAMPLE_RATE,dtype=np.float32),16))
     stable=stable+1 if int(counters['stats']['unique_graphs'])==before else 0
     if index>=5 and stable>=3:break
    else:raise RuntimeError('Renderer warmup did not stabilize')
    self._warmed=True
    self.runtime_info['warmup_seconds']=time.perf_counter()-started
   finally:
    if audio is not None:audio.close()
    if dummy is not None:dummy.close()
  return super().start_stream(image,prompt,seed)

if __name__=='__main__':
 server.Aura=FastAura
 server.main()
