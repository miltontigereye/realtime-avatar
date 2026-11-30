import unittest
from unittest.mock import patch
import torch
import sage_backend
from torch._subclasses.fake_tensor import FakeTensorMode

class SageDispatchTests(unittest.TestCase):
 def test_cross_and_audio_attention_remain_native(self):
  for shape in [(1,32,512,2,64),(4,32,5,2,64)]:
   b,qlen,klen,h,d=shape
   q=torch.randn(b,qlen,h,d);k=torch.randn(b,klen,h,d);v=torch.randn_like(k)
   expected=sage_backend.ORIGINAL_ATTENTION(q,k,v)
   with patch('sage_backend.int8_fp8',side_effect=AssertionError('must not quantize cross/audio attention')):
    torch.testing.assert_close(sage_backend.fp8_self_attention(q,k,v),expected,rtol=0,atol=0)
 def test_compiler_fake_preserves_shape_dtype_and_layout(self):
  with FakeTensorMode():
   q=torch.empty(1,5880,12,128,device='cuda',dtype=torch.bfloat16)
   k=torch.empty(1,15288,12,128,device='cuda',dtype=torch.bfloat16)
   for operation in [sage_backend.int8_fp8,sage_backend.int8_fp16]:
    out=operation(q,k,k)
    self.assertEqual(out.shape,q.shape);self.assertEqual(out.dtype,q.dtype);self.assertEqual(out.device,q.device);self.assertTrue(out.is_contiguous())
if __name__=='__main__':unittest.main()
