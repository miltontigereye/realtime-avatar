"""Buffered AURA adaptation of StableAvatar Algorithm 1, not a full reproduction.

Fuse SAME-TIMESTAMP overlapping x0 predictions with log weights at each denoising
step except the first. Four-frame model windows advance two latent frames.
Only the committed prefix enters KV history; an uncommitted tail never does.
This changes AURA's context layout and adds 0.5 s audio lookahead at 16 FPS.
The trained audio adapter and Audio Native Guidance are NOT implemented here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class OverlapConfig:
    window: int = 4
    stride: int = 2
    anchor: int = 4
    recent: int = 4
    max_position: int = 16

    def __post_init__(self) -> None:
        if self.window != 4 or self.stride not in (2, 4):
            raise ValueError("Only AURA four-frame windows with stride 2 or 4 are validated")
        if self.anchor != 4 or self.recent != 4 or self.max_position != 16:
            raise ValueError("Context geometry is fixed to the 1.3B baseline")


def logarithmic_weights(length: int, device: torch.device) -> torch.Tensor:
    if length < 2:
        raise ValueError("Overlap must contain at least two latent frames")
    return torch.log1p(torch.linspace(0, 1, length, device=device) * math.expm1(1)).view(1, length, 1, 1)


class FrameCache:
    """Fixed storage: four anchor + four recent + four current latent frames.

    Positions are unrotated in storage, matching AURA. Commit retains only frames
    before the next window, so overlapping current frames are never duplicated.
    """

    def __init__(self, cfg, tokens: int, device, policy: OverlapConfig):
        self.policy = policy
        self.tokens = tokens
        self.start = 0
        self.history: list[int] = []
        shape = (1, 12 * tokens, cfg.num_heads, cfg.dim // cfg.num_heads)
        self.k = [torch.zeros(shape, device=device, dtype=torch.bfloat16) for _ in range(cfg.num_layers)]
        self.v = [torch.zeros_like(t) for t in self.k]

    def slot(self) -> tuple[int, int]:
        begin = len(self.history) * self.tokens
        return begin, begin + self.policy.window * self.tokens

    def query_frame_indices(self) -> list[int]:
        start = min(self.start, self.policy.max_position)
        return list(range(start, start + self.policy.window)) + [30]

    def key_frame_indices(self) -> list[int]:
        shift = max(0, self.start - self.policy.max_position)
        past = [f if f < self.policy.anchor else f - shift for f in self.history]
        return past + self.query_frame_indices()

    @torch.no_grad()
    def advance(self) -> None:
        p = self.policy
        frames = self.history + list(range(self.start, self.start + p.stride))
        next_start = self.start + p.stride
        keep = [i for i, f in enumerate(frames) if f < p.anchor or f >= next_start - p.recent]
        indices = torch.cat([torch.arange(i * self.tokens, (i + 1) * self.tokens, device=self.k[0].device) for i in keep])
        for tensor in self.k + self.v:
            tensor[:, :len(indices)].copy_(tensor.index_select(1, indices))
        self.history = [frames[i] for i in keep]
        self.start = next_start


class CanonicalNoise:
    """Same random tensors as baseline seed+block, sliced at absolute timestamps.

    Retains at most two canonical blocks, independent of stream duration.
    """

    def __init__(self, seed: int, shape: tuple[int, ...], device, stages: int):
        self.seed, self.shape, self.device, self.stages = seed, shape, device, stages
        self.blocks: dict[int, list[torch.Tensor]] = {}

    def get(self, start: int, stage: int) -> torch.Tensor:
        first, last = start // 4, (start + 3) // 4
        for block in list(self.blocks):
            if block < first:
                del self.blocks[block]
        for block in range(first, last + 1):
            if block not in self.blocks:
                gen = torch.Generator(self.device).manual_seed(self.seed + block)
                self.blocks[block] = [torch.randn(self.shape, dtype=torch.bfloat16 if i == 0 else torch.float32,
                                                 device=self.device, generator=gen) for i in range(self.stages)]
        if first == last:
            return self.blocks[first][stage]
        offset = start % 4
        return torch.cat([self.blocks[first][stage][:, offset:], self.blocks[last][stage][:, :offset]], dim=1)


class OverlapSession:
    def __init__(self, aura, image: str, prompt: str, seed: int, policy: OverlapConfig):
        from aura.pipeline import AuraVideoSession
        self.base = AuraVideoSession(aura, image, prompt, seed)
        self.aura, self.policy = aura, policy
        base, cfg = self.base, aura.cfg
        tokens = (base.lat_h // 2) * (base.lat_w // 2)
        base.kv_cache = None
        self.cache = FrameCache(cfg, tokens, aura.device, policy)
        self.noise = CanonicalNoise(seed, (cfg.in_dim, 4, base.lat_h, base.lat_w), aura.device, len(cfg.denoising_steps))
        self.tails: dict[int, torch.Tensor] = {}
        self.weights = logarithmic_weights(4 - policy.stride, aura.device) if policy.stride < 4 else None

    @torch.no_grad()
    def render(self, features: torch.Tensor) -> torch.Tensor:
        if self.base.closed:
            raise RuntimeError("Session closed")
        aura, cfg, base = self.aura, self.aura.cfg, self.base
        if tuple(features.shape) != (1, cfg.num_audio_layers, cfg.audio_dim, 16):
            raise ValueError("Exactly one 16-frame audio window is required")
        overlap, start = 4 - self.policy.stride, self.cache.start
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.noise.get(start, 0)
            audio = aura.model.encode_audio(features.to(aura.device, torch.bfloat16))
            for i, t in enumerate(cfg.denoising_steps):
                timestep = torch.full((1,), t, dtype=torch.long, device=aura.device)
                velocity = aura.model(x, timestep, base.context, base.ref_latent, audio, self.cache,
                                      prepared=None if base.prepared is None else base.prepared[i])
                x0 = (x.double() - aura.schedule.sigma(t) * velocity.double()).float()
                # StableAvatar Algorithm 1 skips fusion at the first denoising step.
                if overlap:
                    tail = x0[:, -overlap:].clone()
                    if start and i > 0:
                        x0[:, :overlap] = self.weights * x0[:, :overlap] + (1 - self.weights) * self.tails[i]
                    self.tails[i] = tail
                if i + 1 < len(cfg.denoising_steps):
                    sigma = aura.schedule.sigma(cfg.denoising_steps[i + 1])
                    x = (1 - sigma) * x0 + sigma * self.noise.get(start, i + 1)
            self.cache.advance()
            video = aura.decode(x0[:, :self.policy.stride], first=base.index == 0)
            torch.cuda.synchronize()
            base.index += 1
            return video

    def close(self) -> None:
        self.base.close()
        self.cache = self.noise = None
        self.tails.clear()
