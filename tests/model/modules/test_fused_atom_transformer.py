"""Fused MPS inference path of AtomTransformer (enabled with BOLTZ_FUSED_DENOISER) matches the layer loop."""

from functools import partial

import pytest
import torch

from boltz.model.layers import fused_diffusion_transformer as fdt
from boltz.model.modules.encodersv2 import get_indexing_matrix, single_to_keys
from boltz.model.modules.transformersv2 import AtomTransformer

pytestmark = [
    pytest.mark.mps,
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS"),
]


@pytest.mark.parametrize("n_atoms", [128, 320])
def test_fused_atom_transformer_matches_layers(n_atoms, monkeypatch):
    torch.manual_seed(0)
    W, H, D, heads, depth = 32, 128, 128, 4, 3
    m = AtomTransformer(attn_window_queries=W, attn_window_keys=H, dim=D, dim_single_cond=D, depth=depth, heads=heads)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.05)
    m = m.to("mps").eval()
    K = n_atoms // W
    idx = get_indexing_matrix(K, W, H, "mps")
    to_keys = partial(single_to_keys, indexing_matrix=idx, W=W, H=H)
    q = torch.randn(1, n_atoms, D, device="mps")
    c = torch.randn(1, n_atoms, D, device="mps")
    bias = torch.randn(1, K, W, H, depth * heads, device="mps")
    mask = (torch.rand(1, n_atoms, device="mps") > 0.2).float()
    with torch.no_grad():
        monkeypatch.delenv(fdt.ENV_VAR, raising=False)
        ref = m(q=q, c=c, bias=bias, to_keys=to_keys, mask=mask)
        monkeypatch.setenv(fdt.ENV_VAR, "fp32")
        assert fdt.atom_fused_ok(q, None, 1)
        out = m(q=q, c=c, bias=bias, to_keys=to_keys, mask=mask)
        out2 = m(q=q, c=c, bias=bias, to_keys=to_keys, mask=mask)  # cached attention bias
    scale = ref.abs().max()
    assert ((out - ref).abs().max() / scale).item() < 1e-5
    assert torch.equal(out, out2)
