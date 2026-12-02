"""A7: exact self-attention KV-path variants for AURA-5B (absolute RoPE positions).

Modes (installed on the deployed prepared-conditioning ``aura`` package):

- ``native``: unchanged block. Every self-attention call rotates the whole valid cache
  plus the reference tokens (``rope_apply(k, freqs_k)``) and concatenates them.
- ``write_rope``: keys are rotated once, when written. The cache stores rotated keys, so a
  call rotates only the current block and the reference tokens (the same positions as the
  queries). Exact only when cached positions never move, so it requires
  ``cfg.rope_reindex == False`` (AURA-5B). AURA-1.3B's bounded re-indexing would need a
  per-chunk delta rotation and is out of scope here.
- ``write_rope_tail``: ``write_rope`` plus a cache with ``ref_tokens`` spare rows. The
  rotated reference keys/values are written right after the valid cache, so attention reads
  one contiguous view ``[:end + ref]`` instead of materialising ``torch.cat`` every call. Key
  order is unchanged ([cache, reference]), so the attention inputs are identical.

Nothing here changes weights, precision, attention backend or schedule.
"""
from __future__ import annotations

import types

import torch

MODES = ('native', 'write_rope', 'write_rope_tail')


def _block_forward(mode: str):
    from aura import model as M

    def forward(self, x, e, split, context, cache, freqs_q, freqs_k):
        with torch.autocast('cuda', dtype=torch.float32):
            e = [u.squeeze(1) for u in (self.modulation.unsqueeze(2) + e).chunk(6, dim=1)]
        y = M.modulate(self.norm1(x).float(), e[0], e[1], split)
        q, k, v = self.self_attn.project(y, y)  # [1, L, heads, head_dim]
        k_cache, v_cache, start, end = cache
        # Current-block keys and the reference keys sit at exactly the query positions.
        q = M.rope_apply(q, freqs_q)
        k = M.rope_apply(k, freqs_q)
        k_cache[:, start:end] = k[:, :split]
        v_cache[:, start:end] = v[:, :split]
        if mode == 'write_rope':
            k = torch.cat([k_cache[:, :end], k[:, split:]], dim=1)
            v = torch.cat([v_cache[:, :end], v[:, split:]], dim=1)
        else:  # write_rope_tail: spare rows after the valid cache hold the reference tokens
            ref = k.shape[1] - split
            k_cache[:, end:end + ref] = k[:, split:]
            v_cache[:, end:end + ref] = v[:, split:]
            k = k_cache[:, :end + ref]
            v = v_cache[:, :end + ref]
        y = M.attention(q, k, v).type_as(q)
        y = self.self_attn.o(y.flatten(2))
        with torch.autocast('cuda', dtype=torch.float32):
            x = x + M.gate(y, e[2], split)
        x = x + self.cross_attn(self.norm3(x), context)
        y = self.ffn(M.modulate(self.norm2(x).float(), e[3], e[4], split))
        with torch.autocast('cuda', dtype=torch.float32):
            x = x + M.gate(y, e[5], split)
        return x

    return forward


def tail_cache_class(ref_tokens: int):
    """KVCache with ``ref_tokens`` spare rows after the slots; slot/eviction semantics unchanged."""
    from aura.kv_cache import KVCache

    class TailKVCache(KVCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            shape = list(self.k[0].shape)
            self.slot_tokens = shape[1]
            shape[1] += ref_tokens
            dtype, device = self.k[0].dtype, self.k[0].device
            n = len(self.k)
            self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n)]
            self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n)]

        @torch.no_grad()
        def advance(self):
            # Same shift as KVCache.advance, restricted to the slot rows.
            self.block_idx += 1
            if self.block_idx >= self.num_slots:
                b, n = self.block_tokens, self.slot_tokens
                for t in self.k + self.v:
                    t[:, b:n - b] = t[:, 2 * b:n].clone()

    return TailKVCache


def install(dit, mode: str, ref_tokens: int | None = None):
    """Patch every block of ``dit`` (before torch.compile). Returns a KVCache class to use."""
    from aura.kv_cache import KVCache
    if mode not in MODES:
        raise ValueError(mode)
    if mode == 'native':
        return KVCache
    if dit.cfg.rope_reindex:
        raise ValueError('write-time RoPE is exact only with absolute positions (rope_reindex=False)')
    forward = _block_forward(mode)
    for block in dit.blocks:
        block.forward = types.MethodType(forward, block)
    if mode == 'write_rope_tail':
        if not ref_tokens:
            raise ValueError('write_rope_tail needs ref_tokens (tokens of the reference frame)')
        return tail_cache_class(ref_tokens)
    return KVCache
