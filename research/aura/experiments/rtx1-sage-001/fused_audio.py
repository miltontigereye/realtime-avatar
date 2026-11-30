import types
import torch
from torch import nn
from einops import rearrange

class FusedAudio(nn.Module):
 def __init__(self,norm,attention):
  super().__init__();self.norm=norm;self.attention=attention
 def forward(self,x,glob,local,split):
  t=local.shape[1]
  y=rearrange(x[:,:split], 'b (t n) c -> (b t) n c',t=t)
  y=self.norm(y,rearrange(glob,'b t n c -> (b t) n c')[:,0])
  y=self.attention(y,rearrange(local,'b t n c -> (b t) n c'))
  y=rearrange(y,'(b t) n c -> b (t n) c',t=t)
  return torch.cat([x[:,:split]+y,x[:,split:]],dim=1)

def install(model):
 modules=[]
 for norm,attn in zip(model.audio_injector.injector_adain_layers,model.audio_injector.injector):
  modules.append(torch.compile(FusedAudio(norm,attn),dynamic=False,fullgraph=True))
 def inject(self,idx,x,glob,local,split):return modules[self.inject_id[idx]](x,glob,local,split)
 model.inject_audio=types.MethodType(inject,model)
