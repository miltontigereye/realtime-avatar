"""Force native cuDNN BF16 for visual self-attention only; unchanged cache writes."""
import types

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

MODE = 'native'
EXPECTED_QUERY = 4400
COUNTS = {'cudnn': 0, 'audio': 0}
ORIGINAL_ATTENTION = None
MODEL_MODULE = None


@torch.library.custom_op('aura_bf16_cudnn::attention', mutates_args=())
def cudnn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    COUNTS['cudnn'] += 1
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                             v.transpose(1, 2)).transpose(1, 2).contiguous()


@cudnn.register_fake
def _(q, k, v):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def attention(q, k, v):
    if q.shape[1] == EXPECTED_QUERY and k.shape[1] >= EXPECTED_QUERY:
        return cudnn(q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16))
    return ORIGINAL_ATTENTION(q, k, v)


def reset_counts():
    for key in COUNTS:
        COUNTS[key] = 0


def configure(mode):
    global MODE
    if mode not in {'native', 'cudnn'}:
        raise ValueError(mode)
    MODE = mode
    if MODEL_MODULE is not None:
        MODEL_MODULE.attention = ORIGINAL_ATTENTION if mode == 'native' else attention
    reset_counts()


def install(dit, config):
    global ORIGINAL_ATTENTION, MODEL_MODULE, EXPECTED_QUERY
    from aura import model
    if ORIGINAL_ATTENTION is not None:
        raise RuntimeError('Already installed')
    if (dit.cfg.dim, dit.cfg.num_heads, dit.cfg.num_layers) != (3072, 24, 30):
        raise ValueError('Released 5B geometry required')
    width, height = config['resolution']
    sh = dit.cfg.vae_stride[1] * dit.cfg.patch_size[1]
    sw = dit.cfg.vae_stride[2] * dit.cfg.patch_size[2]
    if height % sh or width % sw:
        raise ValueError('Unaligned resolution')
    EXPECTED_QUERY = (dit.cfg.frames_per_block + 1) * (height // sh) * (width // sw)
    ORIGINAL_ATTENTION, MODEL_MODULE = model.attention, model
    original = dit.inject_audio
    def inject(self, *args, **kwargs):
        COUNTS['audio'] += 1
        return original(*args, **kwargs)
    dit.inject_audio = types.MethodType(inject, dit)


@torch.no_grad()
def smoke_check():
    q = torch.randn(1, 256, 24, 128, device='cuda', dtype=torch.bfloat16)
    k, v = [torch.randn(1, 512, 24, 128, device='cuda', dtype=torch.bfloat16) for _ in range(2)]
    expected = ORIGINAL_ATTENTION(q, k, v)
    value = cudnn(q, k, v)
    assert value.shape == q.shape and value.dtype == q.dtype and value.is_contiguous()
    assert torch.isfinite(value).all()
    return {'max_abs': float((value.float() - expected.float()).abs().max()),
            'relative_l2': float((value.float() - expected.float()).norm() / expected.float().norm()),
            'scope': 'Synthetic correctness diagnostic; no avatar quality claim'}
