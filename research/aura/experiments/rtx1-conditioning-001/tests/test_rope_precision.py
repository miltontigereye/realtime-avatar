import unittest
import torch
from rope_variants import ORIGINAL_APPLY,ORIGINAL_FREQS,fp32_inline,fp32_prepacked,real_fp32_freqs
from aura.model import rope_params

class RopePrecisionTests(unittest.TestCase):
 def test_positions_layout_and_error(self):
  torch.manual_seed(42)
  tables=torch.cat([rope_params(2048,16),rope_params(2048,8),rope_params(2048,8)],dim=1)
  for positions in [[0],[0,1,2,3,0],[1023,1024,2047]]:
   frequencies=ORIGINAL_FREQS(tables,positions,2,3)
   packed=real_fp32_freqs(tables,positions,2,3)
   torch.testing.assert_close(packed,torch.view_as_real(frequencies).float(),rtol=0,atol=0)
   for dtype in [torch.float32,torch.bfloat16]:
    x=torch.randn(1,len(positions)*6,3,32).to(dtype)
    expected=ORIGINAL_APPLY(x,frequencies)
    for actual in [fp32_inline(x,frequencies),fp32_prepacked(x,packed)]:
     self.assertEqual(actual.dtype,dtype);self.assertEqual(actual.shape,x.shape)
     torch.testing.assert_close(actual,expected,rtol=2e-6 if dtype==torch.float32 else 0.008,atol=1e-6 if dtype==torch.float32 else 0.0001)
 def test_identity_rotation(self):
  for dtype in [torch.float32,torch.bfloat16]:
   x=torch.randn(2,7,3,32).to(dtype);freq=torch.ones(1,7,1,16,dtype=torch.complex128)
   for actual in [fp32_inline(x,freq),fp32_prepacked(x,torch.view_as_real(freq).float())]:
    torch.testing.assert_close(actual,x,rtol=0,atol=0)
