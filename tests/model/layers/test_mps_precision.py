"""BOLTZ_MPS_TRIANGLE_PRECISION=fp16: fp16 projections and fp32 contractions in a bf16 trunk."""

import pytest
import torch

from boltz.model.layers import mps_precision
from boltz.model.layers.triangular_attention.attention import TriangleAttention
from boltz.model.layers.triangular_mult import (
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)

pytestmark = [
    pytest.mark.mps,
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS"),
]


def _build(cls, flag, monkeypatch):
    if flag:
        monkeypatch.setenv(mps_precision.ENV_VAR, "fp16")
    else:
        monkeypatch.delenv(mps_precision.ENV_VAR, raising=False)
    torch.manual_seed(0)
    if cls is TriangleAttention:
        m = TriangleAttention(128, 32, 4)
    else:
        m = cls(128)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.1)
    return m.to("mps").eval()


def _call(m, x, mask):
    return m(x, mask=mask) if isinstance(m, TriangleAttention) else m(x, mask)


@pytest.mark.parametrize(
    "cls", [TriangleMultiplicationOutgoing, TriangleMultiplicationIncoming, TriangleAttention]
)
def test_fp16_triangle_projections_track_fp32(cls, monkeypatch):
    torch.manual_seed(1)
    x = torch.randn(1, 64, 64, 128, device="mps") * 3
    mask = torch.ones(1, 64, 64, device="mps")
    mask[:, -5:] = 0
    plain, flagged = _build(cls, False, monkeypatch), _build(cls, True, monkeypatch)
    with torch.no_grad():
        ref = _call(plain, x, mask).float()
        # Without autocast the flag changes nothing.
        torch.testing.assert_close(_call(flagged, x, mask), _call(plain, x, mask), rtol=0, atol=0)
        with torch.autocast("mps", dtype=torch.bfloat16):
            bf16 = _call(plain, x, mask).float()
            mixed = _call(flagged, x, mask)
    assert mixed.dtype == torch.float32
    err = lambda y: ((y - ref).norm() / ref.norm()).item()  # noqa: E731
    assert err(mixed) < err(bf16) / 4, (err(mixed), err(bf16))


def test_bad_setting_rejected(monkeypatch):
    monkeypatch.setenv(mps_precision.ENV_VAR, "fp8")
    with pytest.raises(ValueError, match="fp16"):
        TriangleMultiplicationOutgoing(16)
