"""Fused windowed atom attention on MPS matches the einsum path of AttentionPairBias."""

import pytest
import torch

from boltz.model.layers import mps_atom_attention
from boltz.model.layers.attentionv2 import AttentionPairBias

pytestmark = [
    pytest.mark.mps,
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS"),
]


def _run(layer, s, z, mask, k_in, monkeypatch, flag):
    monkeypatch.setenv(mps_atom_attention.ENV_VAR, flag)
    with torch.no_grad():
        return layer(s=s, z=z, mask=mask, k_in=k_in)


@pytest.mark.parametrize("nw", [3, 31])
def test_matches_einsum_path(nw, monkeypatch):
    torch.manual_seed(0)
    layer = AttentionPairBias(c_s=128, num_heads=4, compute_pair_bias=False).to("mps")
    s = torch.randn(nw, 32, 128, device="mps")
    k_in = torch.randn(nw, 128, 128, device="mps")
    z = torch.randn(nw, 32, 128, 4, device="mps")
    mask = (torch.rand(nw, 128, device="mps") > 0.2).float()
    mask[0] = 0  # fully padded window
    calls = []
    orig = mps_atom_attention.atom_attention
    monkeypatch.setattr(mps_atom_attention, "atom_attention", lambda *a: calls.append(1) or orig(*a))
    fused = _run(layer, s, z, mask, k_in, monkeypatch, "1")
    assert calls
    ref = _run(layer, s, z, mask, k_in, monkeypatch, "0")
    assert len(calls) == 1
    torch.testing.assert_close(fused, ref, rtol=0, atol=1e-5)


def test_not_used_for_self_attention(monkeypatch):
    layer = AttentionPairBias(c_s=128, num_heads=4, compute_pair_bias=False).to("mps")
    s = torch.randn(2, 32, 128, device="mps")
    monkeypatch.setattr(mps_atom_attention, "atom_attention", lambda *a: pytest.fail("used"))
    _run(layer, s, torch.randn(2, 32, 32, 4, device="mps"), torch.ones(2, 32, device="mps"), s, monkeypatch, "1")
