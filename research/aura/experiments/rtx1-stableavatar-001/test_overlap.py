"""Correctness checks for timestamp alignment, bounded state and baseline noise."""
from types import SimpleNamespace
import torch
from overlap import CanonicalNoise, FrameCache, OverlapConfig, logarithmic_weights


def test_noise_matches_native_and_overlap():
    noise = CanonicalNoise(42, (2, 4, 2, 2), "cpu", 4)
    gen = torch.Generator().manual_seed(42)
    expected = [torch.randn((2, 4, 2, 2), dtype=torch.bfloat16 if i == 0 else torch.float32, generator=gen) for i in range(4)]
    for i in range(4):
        assert torch.equal(noise.get(0, i), expected[i])
        assert torch.equal(noise.get(2, i)[:, :2], expected[i][:, 2:])
    for start in range(4, 200, 2):
        noise.get(start, 0)
        assert len(noise.blocks) <= 2


def test_frame_cache_commit_eviction_and_positions():
    cache = FrameCache(SimpleNamespace(num_heads=1, dim=2, num_layers=1), 1, "cpu", OverlapConfig())
    for start in range(0, 200, 2):
        assert cache.start == start
        assert len(cache.history) == len(set(cache.history))
        assert all(f < start for f in cache.history)
        assert len(cache.history) <= 8
        assert cache.key_frame_indices()[-5:] == cache.query_frame_indices()
        assert max(cache.query_frame_indices()[:-1]) <= 19
        begin, end = cache.slot()
        for array in cache.k + cache.v:
            array[:, begin:end] = torch.arange(start, start + 4).view(1, 4, 1, 1)
        cache.advance()
        assert cache.k[0][0, :len(cache.history), 0, 0].tolist() == cache.history
        assert all(f < cache.start for f in cache.history)


def test_weights_and_validation():
    weights = logarithmic_weights(3, torch.device("cpu")).flatten()
    assert weights[0] == 0 and torch.isclose(weights[-1], torch.tensor(1.0))
    assert 0.5 < weights[1] < 1
    try:
        OverlapConfig(stride=3)
        raise AssertionError("Invalid stride accepted")
    except ValueError:
        pass
