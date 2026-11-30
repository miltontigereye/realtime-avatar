"""Validate the compiler guard against the unmodified cached resampler."""
import importlib.util
from pathlib import Path
import unittest
import torch
from aura.wan.vae2_1 import Resample

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('reference_vae2_1',ROOT/'reference_vae2_1.py')
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)

class VAECompileGuardTests(unittest.TestCase):
 def test_supported_cache_value_predicate(self):
  for value in [None,'Rep','other',torch.tensor(1.0),torch.zeros(1,4,2,4,4)]:
   original=(value=='Rep')
   guarded=isinstance(value,str) and value=='Rep'
   self.assertIsInstance(original,bool)
   self.assertEqual(guarded,original)
 def test_cached_resample_initial_and_steady_phases(self):
  torch.manual_seed(42)
  original=reference.Resample(4,mode='upsample3d').eval()
  guarded=Resample(4,mode='upsample3d').eval()
  guarded.load_state_dict(original.state_dict())
  old_cache=[None];new_cache=[None]
  with torch.no_grad():
   for frames in [1,3,4,4,4]:
    x=torch.randn(1,4,frames,4,4)
    old_idx=[0];new_idx=[0]
    expected=original(x.clone(),old_cache,old_idx)
    actual=guarded(x.clone(),new_cache,new_idx)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    self.assertEqual(new_idx,old_idx)
    if isinstance(old_cache[0],torch.Tensor):
     torch.testing.assert_close(new_cache[0],old_cache[0],rtol=0,atol=0)
    else:self.assertEqual(new_cache,old_cache)


class StableCacheLayoutTests(unittest.TestCase):
 def test_layout_conversion_preserves_cache_values_and_placeholders(self):
  from stable_vae_cache import normalize_cache
  for layout in [torch.contiguous_format,torch.channels_last_3d]:
   value=torch.randn(1,4,2,3,5).transpose(-1,-2)
   original=value.clone();cache=[None,'Rep',value];identity=id(cache)
   normalize_cache(cache,layout)
   self.assertEqual(id(cache),identity)
   self.assertIsNone(cache[0]);self.assertEqual(cache[1],'Rep')
   self.assertTrue(cache[2].is_contiguous(memory_format=layout))
   torch.testing.assert_close(cache[2],original,rtol=0,atol=0)
 def test_wrapped_streaming_resampler_matches_reference(self):
  from stable_vae_cache import StableCacheDecoder
  torch.manual_seed(123)
  old=reference.Resample(4,mode='upsample3d').eval()
  new=Resample(4,mode='upsample3d').eval();new.load_state_dict(old.state_dict())
  wrapped=StableCacheDecoder(new,False,False)
  old_cache=[None];new_cache=[None]
  with torch.no_grad():
   for frames in [1,3,4,4,4]:
    x=torch.randn(1,4,frames,4,4)
    expected=old(x.clone(),old_cache,[0]);actual=wrapped(x.clone(),new_cache,[0])
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    if isinstance(old_cache[0],torch.Tensor):torch.testing.assert_close(new_cache[0],old_cache[0],rtol=0,atol=0)
    else:self.assertEqual(new_cache,old_cache)
