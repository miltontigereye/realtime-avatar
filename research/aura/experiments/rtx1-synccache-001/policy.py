"""SyncCache-inspired within-chunk visual reuse for four-step streaming AURA.

Source: https://arxiv.org/html/2606.30849v1 (SAP and modality decoupling).
Adaptation: per-visual-block residuals, face ROI rather than a human detector,
deferred current-slot K/V writes until the mandatory full final pass. No DP selection,
cross-chunk reuse, skipped audio injection, or changed sampling schedule.
"""
from __future__ import annotations

from dataclasses import dataclass
import types

import torch
from torch import nn


@dataclass(frozen=True)
class Policy:
    mode: str
    layers: tuple[int, ...] = ()
    eligible_steps: tuple[int, ...] = (2,)
    threshold: float = 0.0
    omega: float = 2.0

    def __post_init__(self) -> None:
        if self.mode not in {"off", "probe", "verify", "fixed", "adaptive"}:
            raise ValueError("Unsupported policy")
        if self.eligible_steps != (2,):
            raise ValueError("Pilot only supports reuse at the third of four steps")
        if any(i < 1 or i >= 30 for i in self.layers):
            raise ValueError("First block must always be computed; valid layers are 1..29")
        if self.threshold < 0 or self.omega < 0:
            raise ValueError("Negative threshold/weight")


class Controller:
    def __init__(self, timesteps=(1000, 745, 498, 255)):
        if tuple(timesteps) != (1000, 745, 498, 255):
            raise ValueError("Policy is calibrated only for the released four-step schedule")
        self.timesteps = tuple(timesteps)
        self.policy = Policy("off")
        self.previous = None
        self.weights = None
        self.reset_stream()

    def reset_stream(self) -> None:
        self.generation = getattr(self, "generation", 0) + 1
        self.step = -1
        self.chunk = -1
        self.skip = False
        self.error = None
        self.previous_valid = False
        self.skipped_blocks = self.audio_calls = 0
        self.verify_max = 0.0
        self.dirty_layers: set[int] = set()

    def configure(self, policy: Policy, weights: torch.Tensor | None = None) -> None:
        self.policy = policy
        self.weights = weights
        self.reset_stream()

    def begin_step(self, timestep: int) -> None:
        expected = (self.step + 1) % 4
        if timestep != self.timesteps[expected]:
            raise RuntimeError("Unexpected timestep; incompatible residuals must not be reused")
        self.step = expected
        if self.step == 0:
            if self.dirty_layers:
                raise RuntimeError("Uncommitted K/V slots; final full pass was not completed")
            self.generation += 1
            self.chunk += 1
            self.previous_valid = False
            self.skipped_blocks = self.audio_calls = 0
            self.error = None
        self.skip = self.policy.mode == "fixed" and self.step in self.policy.eligible_steps

    def observe(self, output: torch.Tensor, split: int) -> None:
        if self.policy.mode not in {"probe", "adaptive"}:
            return
        p = output[:, :split].detach()
        if self.step == 1:
            if self.previous is None or self.previous.shape != p.shape:
                self.previous = torch.empty_like(p)
            self.previous.copy_(p)
            self.previous_valid = True
        elif self.step == 2:
            if not self.previous_valid or self.weights is None or self.weights.shape[1] != split:
                raise RuntimeError("Missing current-chunk probe or invalid ROI")
            weighted_difference = ((p - self.previous).abs() * self.weights).sum()
            denominator = (self.previous.abs() * self.weights).sum().clamp_min(1e-12)
            # Scalar host decision synchronizes the GPU; its cost is included in timing.
            self.error = float((weighted_difference / denominator).item())
            self.skip = self.policy.mode == "adaptive" and self.error <= self.policy.threshold


class KVRefresh(nn.Module):
    """Exact current-token K/V projection and write, without attention or FFN."""
    def __init__(self, block):
        super().__init__()
        self.norm1 = block.norm1
        self.modulation = block.modulation
        self.self_attn = block.self_attn

    def forward(self, x, e, split, cache):
        with torch.autocast("cuda", dtype=torch.float32):
            modulation = [u.squeeze(1) for u in (self.modulation.unsqueeze(2) + e).chunk(6, dim=1)]
        y = self.norm1(x).float()
        y = torch.cat([y[:, :split] * (1 + modulation[1][:, :1]) + modulation[0][:, :1],
                       y[:, split:] * (1 + modulation[1][:, 1:2]) + modulation[0][:, 1:2]], dim=1)
        _, k, v = self.self_attn.project(y, y)
        kc, vc, start, end = cache
        kc[:, start:end] = k[:, :split]
        vc[:, start:end] = v[:, :split]


class CachedBlock(nn.Module):
    def __init__(self, inner, index: int, controller: Controller, compile_refresh: bool = True):
        super().__init__()
        self.inner = inner
        self.index, self.controller = index, controller
        refresh = KVRefresh(getattr(inner, "_orig_mod", inner))
        self.refresh = refresh  # Eager diagnostic only; production keeps native K/V writes.
        self.register_buffer("residual", None, persistent=False)
        self.valid_generation = -1

    @property
    def cross_attn(self):
        # AURA prepares session-owned immutable text K/V through this interface.
        return self.inner.cross_attn

    def forward(self, x, e, split, context, cache, fq, fk):
        c, p = self.controller, self.controller.policy
        selected = self.index in p.layers
        if selected and c.skip:
            if self.residual is None or self.valid_generation != c.generation:
                raise RuntimeError("Missing current-chunk visual residual")
            # This AURA baseline shares current K/V slots across denoising steps.
            # A skipped block performs no attention read. Its final full pass
            # overwrites the current slot before attention and before advance().
            c.dirty_layers.add(self.index)
            c.skipped_blocks += 1
            return x + self.residual
        if selected and p.mode == 'verify' and c.step == 3:
            start, end = cache[2:]
            cache[0][:, start:end].fill_(float('nan'))
            cache[1][:, start:end].fill_(float('nan'))
        output = self.inner(x, e, split, context, cache, fq, fk)
        c.dirty_layers.discard(self.index)
        if self.index == 0:
            c.observe(output, split)
        if selected and p.mode in {"fixed", "adaptive"} and c.step == 1:
            if self.residual is None:
                self.residual = torch.empty_like(output)
            if self.residual.shape != output.shape:
                raise RuntimeError("Shape changed; create a fresh cache installation")
            torch.sub(output, x, out=self.residual)
            self.valid_generation = c.generation
        if selected and p.mode == "verify" and c.step == 3:
            start, end = cache[2:]
            if not (torch.isfinite(cache[0][:, start:end]).all() and torch.isfinite(cache[1][:, start:end]).all()):
                raise RuntimeError("Final full block did not replace invalid current slots")
        return output


def install(model, timesteps) -> Controller:
    controller = Controller(timesteps)
    for i, block in enumerate(model.blocks):
        model.blocks[i] = CachedBlock(block, i, controller)
    original_forward = model.forward
    original_inject = model.inject_audio

    def forward(self, x, t, *args, **kwargs):
        controller.begin_step(int(t.item()))
        result = original_forward(x, t, *args, **kwargs)
        if controller.step == 3 and controller.audio_calls != 4 * len(self.inject_id):
            raise RuntimeError("Audio injection was skipped")
        if controller.step == 3 and controller.dirty_layers:
            raise RuntimeError("Final K/V slots are invalid; refusing to advance history")
        return result

    def inject(self, *args, **kwargs):
        controller.audio_calls += 1
        return original_inject(*args, **kwargs)

    model.forward = types.MethodType(forward, model)
    model.inject_audio = types.MethodType(inject, model)
    return controller
