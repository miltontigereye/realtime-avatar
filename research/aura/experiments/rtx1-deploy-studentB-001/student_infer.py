"""Inference-side loading of an rtx3-student-lora-001 checkpoint into the released renderer.

- LoRA wrappers on every block's self-attention q/k/v/o, active only while ``Flag.on`` (the
  student's later two-step chunks). With ``Flag.on`` False the wrapped model is the released one.
- Student timestep deltas are added to the prepared conditioning of timesteps 1000 and 255 for
  later chunks only; the first chunk keeps the released four steps and no LoRA, as in training.
Parameter order matches ``train_student.Student``: for block i, q, k, v, o -> lora index 4*i + j.
"""
from __future__ import annotations


import torch
import torch.nn as nn

STUDENT_STEPS = (1000, 255)


class Flag:
    on = False


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, A: torch.Tensor, B: torch.Tensor, scale: float):
        super().__init__()
        self.base = base
        self.register_buffer('A', A.to(base.weight.device, torch.bfloat16))
        self.register_buffer('B', B.to(base.weight.device, torch.bfloat16))
        self.scale = scale

    def forward(self, x):
        y = self.base(x)
        if Flag.on:
            y = y + ((x @ self.A.to(x.dtype).T) @ self.B.to(x.dtype).T * self.scale).to(y.dtype)
        return y


def load(path, device):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    return ckpt['student'], ckpt['config'], ckpt['step']


def install_lora(dit, state: dict, rank: int, alpha: float) -> int:
    n = 0
    for i, block in enumerate(dit.blocks):
        for j, name in enumerate(('q', 'k', 'v', 'o')):
            k = 4 * i + j
            wrapped = LoRALinear(getattr(block.self_attn, name), state[f'lora.{k}.A'], state[f'lora.{k}.B'], alpha / rank)
            setattr(block.self_attn, name, wrapped)
            n += 1
    assert f'lora.{n}.A' not in state, 'checkpoint has more LoRA modules than the model'
    return n


def install_render(session_cls, policy, state: dict, native, device, student_mode: str = 'two'):
    """Wrap (outermost) the policy-wrapped render: later chunks of ``student_mode`` use the student."""
    d_mod = state['d_mod'].to(device, torch.float32)
    d_head = state['d_head'].to(device, torch.float32)
    inner = session_cls.render

    def render(session, features):
        if policy.mode != student_mode or session.index == 0:
            Flag.on = False
            return inner(session, features)
        old = session.prepared
        new = list(old)
        for s, t in enumerate(STUDENT_STEPS):
            i = tuple(native).index(t)
            ref, ctx, e, e0, kv = old[i]
            delta = torch.stack([d_mod[s], torch.zeros_like(d_mod[s])], dim=1)[None]
            new[i] = (ref, ctx, e + d_head[s][None], e0 + delta, kv)
        session.prepared = new
        Flag.on = True
        try:
            return inner(session, features)
        finally:
            session.prepared = old
            Flag.on = False

    session_cls.render = render
    return {'d_mod_abs_max': float(d_mod.abs().max()), 'd_head_abs_max': float(d_head.abs().max())}
