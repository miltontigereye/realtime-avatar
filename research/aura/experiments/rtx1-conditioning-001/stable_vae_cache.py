"""Canonicalize causal feature-cache strides outside the compiled decoder."""
import torch
from torch import nn

def normalize_cache(cache, memory_format):
    if cache is None:
        return
    for index, value in enumerate(cache):
        if isinstance(value, torch.Tensor):
            if value.ndim != 5:
                raise ValueError(f'Expected a five-dimensional VAE cache, got {value.shape}')
            cache[index] = value.contiguous(memory_format=memory_format)

class StableCacheDecoder(nn.Module):
    def __init__(self, decoder, compile_decoder, channels_last):
        super().__init__()
        self.memory_format = torch.channels_last_3d if channels_last else torch.contiguous_format
        self.decoder = torch.compile(decoder, dynamic=False, fullgraph=True) if compile_decoder else decoder

    def forward(self, x, feat_cache=None, feat_idx=None):
        if feat_idx is None:
            feat_idx = [0]
        normalize_cache(feat_cache, self.memory_format)
        output = self.decoder(x, feat_cache=feat_cache, feat_idx=feat_idx)
        normalize_cache(feat_cache, self.memory_format)
        return output
