from types import SimpleNamespace
import pytest
import torch
from torch import nn
from policy import CachedBlock, Controller, KVRefresh, Policy


class Projection(nn.Module):
    def project(self, x, context):
        return x, 2 * x, 3 * x


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.Identity()
        self.modulation = nn.Parameter(torch.zeros(1, 6, 2))
        self.self_attn = Projection()
        self.cross_attn = nn.Identity()
        self.calls = 0

    def forward(self, x, e, split, context, cache, *args):
        self.calls += 1
        KVRefresh(self)(x, e, split, cache)
        return x + 1


def tensors():
    x = torch.arange(8, dtype=torch.float32).view(1, 4, 2)
    e = torch.zeros(1, 6, 2, 2)
    return x, e, (torch.zeros(1, 6, 2), torch.zeros(1, 6, 2), 2, 4)


@torch.no_grad()
def test_deferred_slots_final_refresh_and_bounded_buffer():
    controller = Controller()
    controller.configure(Policy("fixed", (1,)))
    inner = ToyBlock()
    wrapper = CachedBlock(inner, 1, controller, compile_refresh=False)
    x, e, cache = tensors()
    pointer = None
    for _ in range(20):
        for i, t in enumerate(controller.timesteps):
            controller.begin_step(t)
            value = x + i
            actual = wrapper(value, e, 2, None, cache, None, None)
            assert torch.equal(actual, value + 1)
            if i == 2:
                assert controller.dirty_layers == {1}
                assert torch.equal(cache[0][:, 2:4], 2 * (x + 1)[:, :2])
                assert torch.equal(cache[1][:, 2:4], 3 * (x + 1)[:, :2])
                assert torch.count_nonzero(cache[0][:, :2]) == 0
                pointer = wrapper.residual.data_ptr() if pointer is None else pointer
                assert pointer == wrapper.residual.data_ptr()
            if i == 3:
                assert not controller.dirty_layers
                assert torch.equal(cache[0][:, 2:4], 2 * value[:, :2])
    assert inner.calls == 60


def test_weighted_probe_protects_roi():
    c = Controller()
    weights = torch.tensor([3., 1.]).view(1, 2, 1)
    for changed, expected in [(0, False), (1, True)]:
        c.configure(Policy("adaptive", (1,), threshold=0.5), weights)
        c.begin_step(1000)
        c.begin_step(745)
        c.observe(torch.ones(1, 2, 1), 2)
        c.begin_step(498)
        current = torch.ones(1, 2, 1)
        current[:, changed] += 1
        c.observe(current, 2)
        assert c.skip == expected


def test_prepared_conditioning_interface_is_preserved():
    inner = ToyBlock()
    wrapper = CachedBlock(inner, 1, Controller(), False)
    assert wrapper.cross_attn is inner.cross_attn


def test_unfinished_final_pass_cannot_start_new_chunk():
    c = Controller()
    for t in (1000, 745, 498):
        c.begin_step(t)
    c.dirty_layers.add(1)
    c.begin_step(255)
    with pytest.raises(RuntimeError, match='Uncommitted K/V slots'):
        c.begin_step(1000)


@torch.no_grad()
def test_no_stale_or_missing_residual():
    c = Controller()
    c.configure(Policy("fixed", (1,)))
    wrapper = CachedBlock(ToyBlock(), 1, c, False)
    x, e, cache = tensors()
    c.begin_step(1000)
    c.begin_step(745)
    c.begin_step(498)
    with pytest.raises(RuntimeError, match="Missing current-chunk"):
        wrapper(x, e, 2, None, cache, None, None)
    c.reset_stream()
    with pytest.raises(RuntimeError, match="Unexpected timestep"):
        c.begin_step(498)
    with pytest.raises(ValueError):
        Policy("fixed", (0,))
    with pytest.raises(ValueError):
        Policy("fixed", (1,), eligible_steps=(3,))
