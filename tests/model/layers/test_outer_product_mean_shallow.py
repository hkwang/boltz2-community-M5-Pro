"""The shallow-MSA outer product mean matches the dense and chunked paths."""

import pytest
import torch

import boltz.model.layers.outer_product_mean as opm


@pytest.mark.parametrize("depth", [1, 4, 32])
@pytest.mark.parametrize("chunk_size", [None, 4])
def test_shallow_matches_dense(depth, chunk_size, monkeypatch):
    torch.manual_seed(0)
    layer = opm.OuterProductMean(64, 32, 128).eval()
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0, 0.05)
    m = torch.randn(1, depth, 37, 64)
    mask = (torch.rand(1, depth, 37) > 0.2).float()
    with torch.no_grad():
        fast = layer(m, mask, chunk_size)
        monkeypatch.setattr(opm, "SHALLOW_MSA_MAX_DEPTH", -1)
        ref = layer(m, mask, chunk_size)
    torch.testing.assert_close(fast, ref, rtol=1e-5, atol=1e-6)


def test_deep_msa_uses_dense_path(monkeypatch):
    layer = opm.OuterProductMean(16, 8, 16).eval()
    called = []
    monkeypatch.setattr(layer, "_shallow_forward", lambda *a: called.append(1))
    with torch.no_grad():
        layer(torch.randn(1, opm.SHALLOW_MSA_MAX_DEPTH + 1, 5, 16), torch.ones(1, opm.SHALLOW_MSA_MAX_DEPTH + 1, 5))
    assert not called
