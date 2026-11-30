"""Replace only 5B visual self-attention; preserve text/audio attention and K/V writes.

Uses the existing pinned SageAttention build and the same custom-op interface as
rtx1-sage-001. The mode specializes compiled graphs; no denoising work is skipped.
"""
from __future__ import annotations
import types
import torch

MODE = 'native'
EXPECTED_QUERY = 4400
COUNTS = {'fp16': 0, 'fp8': 0, 'audio': 0}
ORIGINAL_ATTENTION = None
MODEL_MODULE = None


def is_visual_self_attention(q_shape, k_shape):
    return (len(q_shape) == len(k_shape) == 4 and q_shape[0] == k_shape[0] == 1
            and q_shape[1] == EXPECTED_QUERY and k_shape[1] >= q_shape[1]
            and q_shape[2:] == k_shape[2:] == (24, 128))


@torch.library.custom_op('aura_sage5b::fp16', mutates_args=())
def fp16(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    from sageattention import sageattn_qk_int8_pv_fp16_cuda
    COUNTS['fp16'] += 1
    return sageattn_qk_int8_pv_fp16_cuda(q, k, v, tensor_layout='NHD',
        is_causal=False, qk_quant_gran='per_warp', pv_accum_dtype='fp32').contiguous()


@fp16.register_fake
def _(q, k, v):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


@torch.library.custom_op('aura_sage5b::fp8', mutates_args=())
def fp8(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    from sageattention import sageattn_qk_int8_pv_fp8_cuda
    COUNTS['fp8'] += 1
    return sageattn_qk_int8_pv_fp8_cuda(q, k, v, tensor_layout='NHD',
        is_causal=False, qk_quant_gran='per_warp', pv_accum_dtype='fp32+fp16').contiguous()


@fp8.register_fake
def _(q, k, v):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def attention(q, k, v):
    if is_visual_self_attention(q.shape, k.shape):
        if MODE == 'fp16':
            return fp16(q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16))
        if MODE == 'fp8':
            return fp8(q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16))
    return ORIGINAL_ATTENTION(q, k, v)


def configure(mode):
    global MODE
    if mode not in {'native', 'fp16', 'fp8'}:
        raise ValueError('Unknown attention mode')
    MODE = mode
    if MODEL_MODULE is not None:
        # Keep native runs on the original function and compiled graph. Merely
        # wrapping an unchanged SDPA call can change compiler graph selection.
        MODEL_MODULE.attention = ORIGINAL_ATTENTION if mode == 'native' else attention
    reset_counts()


def reset_counts():
    for key in COUNTS:
        COUNTS[key] = 0


def install(dit, config):
    global ORIGINAL_ATTENTION, EXPECTED_QUERY, MODEL_MODULE
    from aura import model
    if ORIGINAL_ATTENTION is not None:
        raise RuntimeError('Backend already installed')
    if dit.cfg.dim != 3072 or dit.cfg.num_heads != 24 or dit.cfg.num_layers != 30:
        raise ValueError('This dispatcher is validated for released 5B geometry only')
    width, height = config['resolution']
    stride_h = dit.cfg.vae_stride[1] * dit.cfg.patch_size[1]
    stride_w = dit.cfg.vae_stride[2] * dit.cfg.patch_size[2]
    if width % stride_w or height % stride_h:
        raise ValueError('Resolution must align to latent patches')
    EXPECTED_QUERY = (dit.cfg.frames_per_block + 1) * (height // stride_h) * (width // stride_w)
    ORIGINAL_ATTENTION = model.attention
    MODEL_MODULE = model
    original_inject = dit.inject_audio
    def inject(self, *args, **kwargs):
        COUNTS['audio'] += 1
        return original_inject(*args, **kwargs)
    dit.inject_audio = types.MethodType(inject, dit)


@torch.no_grad()
def smoke_check():
    generator = torch.Generator(device='cuda').manual_seed(91)
    q = torch.randn(1, 256, 24, 128, device='cuda', dtype=torch.bfloat16, generator=generator)
    k = torch.randn(1, 512, 24, 128, device='cuda', dtype=torch.bfloat16, generator=generator)
    v = torch.randn(1, 512, 24, 128, device='cuda', dtype=torch.bfloat16, generator=generator)
    expected = ORIGINAL_ATTENTION(q,k,v)
    rows = {}
    for mode, fn in [('fp16',fp16),('fp8',fp8)]:
        actual = fn(q,k,v)
        assert actual.shape == q.shape and actual.dtype == q.dtype and actual.is_contiguous()
        assert torch.isfinite(actual).all()
        rows[mode] = {'max_abs': float((actual.float()-expected.float()).abs().max()),
            'relative_l2': float((actual.float()-expected.float()).norm()/expected.float().norm()),
            'finite': True, 'shape': list(actual.shape), 'dtype': str(actual.dtype)}
    return {'scope': 'Small kernel geometry diagnostic, not speed or end-to-end fidelity', 'variants': rows}
