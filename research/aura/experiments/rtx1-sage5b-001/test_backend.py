"""Dispatch guard tests; real-kernel smoke and full control equality run on rtx1."""
import pytest
import backend


def test_native_geometry_and_bounded_history_are_selected():
    q=(1,4400,24,128)
    assert backend.is_visual_self_attention(q,q)
    assert backend.is_visual_self_attention(q,(1,11440,24,128))


def test_text_audio_and_other_shapes_stay_native():
    q=(1,4400,24,128)
    assert not backend.is_visual_self_attention(q,(1,512,24,128))
    assert not backend.is_visual_self_attention((4,880,24,128),(4,5,24,128))
    assert not backend.is_visual_self_attention((1,4400,12,128),(1,4400,12,128))
    assert not backend.is_visual_self_attention((2,4400,24,128),(2,4400,24,128))


def test_modes_and_counters_reset_without_residual_state():
    for mode in ['native','fp16','fp8']:
        backend.COUNTS['audio']=44
        backend.configure(mode)
        assert backend.MODE == mode and all(x == 0 for x in backend.COUNTS.values())
    with pytest.raises(ValueError):
        backend.configure('skip')


def test_native_restores_original_function_identity(monkeypatch):
    from types import SimpleNamespace
    original = lambda q,k,v: q
    module = SimpleNamespace(attention=original)
    monkeypatch.setattr(backend, 'ORIGINAL_ATTENTION', original)
    monkeypatch.setattr(backend, 'MODEL_MODULE', module)
    backend.configure('fp16')
    assert module.attention is backend.attention
    backend.configure('native')
    assert module.attention is original
