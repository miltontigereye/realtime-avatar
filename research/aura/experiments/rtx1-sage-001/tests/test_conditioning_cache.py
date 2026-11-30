import unittest
from dataclasses import replace
import torch
from aura.configs import CONFIGS
from aura.model import AuraDiT
from aura.kv_cache import KVCache

@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class ConditioningCacheTest(unittest.TestCase):
 @torch.no_grad()
 def test_cached_matches_uncached_through_eviction_and_new_prompt(self):
  torch.manual_seed(41)
  cfg=replace(CONFIGS['aura-1.3b'],dim=24,ffn_dim=48,num_heads=3,num_layers=2,in_dim=4,audio_inject_layers=[])
  model=AuraDiT(cfg).cuda().eval()
  def cache():return KVCache(2,3,8,4,4,2,20,30,rope_max_block=4)
  ref=torch.randn(1,4,1,4,4,device='cuda')
  context=torch.randn(7,4096,device='cuda')
  prepared=model.prepare_conditioning(context,ref)
  a,b=cache(),cache()
  with torch.autocast('cuda',dtype=torch.bfloat16):
   for chunk in range(7):
    for i,t in enumerate(cfg.denoising_steps):
     x=torch.randn(4,4,4,4,device='cuda')
     timestep=torch.tensor([t],device='cuda')
     expected=model(x,timestep,context,ref,None,a)
     actual=model(x,timestep,context,ref,None,b,prepared=prepared[i])
     torch.testing.assert_close(actual,expected,atol=0.003,rtol=0.003)
    for ka,kb in zip(a.k,b.k):torch.testing.assert_close(ka,kb,atol=0.003,rtol=0.003)
    a.advance();b.advance()
  changed=model.prepare_conditioning(context+0.25,ref)
  self.assertFalse(torch.equal(changed[0][1],prepared[0][1]))
  self.assertNotEqual(changed[0][1].data_ptr(),prepared[0][1].data_ptr())
  # Fixed four-step storage and one KV projection per layer, shared by timesteps.
  self.assertEqual(len(prepared),4)
  self.assertIs(prepared[0][4],prepared[3][4])

if __name__=='__main__':unittest.main()
