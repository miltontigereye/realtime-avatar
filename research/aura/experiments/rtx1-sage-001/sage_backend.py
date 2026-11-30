"""Isolated DiT self-attention experiment; VAE and cross/audio attention stay native."""
import torch
from aura import model
ORIGINAL_ATTENTION=model.attention

@torch.library.custom_op('aura_sage::int8_fp8',mutates_args=())
def int8_fp8(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor)->torch.Tensor:
 from sageattention import sageattn_qk_int8_pv_fp8_cuda
 return sageattn_qk_int8_pv_fp8_cuda(q,k,v,tensor_layout='NHD',is_causal=False,qk_quant_gran='per_warp',pv_accum_dtype='fp32+fp16').contiguous()
@int8_fp8.register_fake
def _(q,k,v):return torch.empty_like(q,memory_format=torch.contiguous_format)

@torch.library.custom_op('aura_sage::int8_fp16',mutates_args=())
def int8_fp16(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor)->torch.Tensor:
 from sageattention import sageattn_qk_int8_pv_fp16_cuda
 return sageattn_qk_int8_pv_fp16_cuda(q,k,v,tensor_layout='NHD',is_causal=False,qk_quant_gran='per_warp',pv_accum_dtype='fp32').contiguous()
@int8_fp16.register_fake
def _(q,k,v):return torch.empty_like(q,memory_format=torch.contiguous_format)

def fp8_self_attention(q,k,v):
 if q.shape[1]>=4096 and k.shape[1]>=q.shape[1]:
  return int8_fp8(q.to(torch.bfloat16),k.to(torch.bfloat16),v.to(torch.bfloat16))
 return ORIGINAL_ATTENTION(q,k,v)

def fp16_self_attention(q,k,v):
 if q.shape[1]>=4096 and k.shape[1]>=q.shape[1]:
  return int8_fp16(q.to(torch.bfloat16),k.to(torch.bfloat16),v.to(torch.bfloat16))
 return ORIGINAL_ATTENTION(q,k,v)

def install(name):
 model.attention={'native':ORIGINAL_ATTENTION,'sage_fp8_self':fp8_self_attention,'sage_fp16_self':fp16_self_attention}[name]
