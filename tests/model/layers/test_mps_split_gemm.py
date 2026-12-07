"""BOLTZ_MPS_SPLIT_GEMM=1: fp32-accurate split-fp16 tensor-op paths on MPS match fp64 like fp32 does."""

import pytest
import torch
import torch.nn.functional as F

from boltz.model.layers import mps_split_gemm
from boltz.model.layers.transition import Transition
from boltz.model.layers.triangular_attention.attention import (
    TriangleAttentionEndingNode,
    TriangleAttentionStartingNode,
)
from boltz.model.layers.triangular_mult import (
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)

pytestmark = [
    pytest.mark.mps,
    pytest.mark.skipif(
        not torch.backends.mps.is_available() or not mps_split_gemm.available(),
        reason="needs MPS with Metal tensor ops",
    ),
]


def _randomize(m):
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, 0.1)
    return m


def _rel(a, b):
    return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()


def _check(m, args, monkeypatch, tol=4e-6):
    """Split path vs fp32 MPS path vs fp32 CPU (fp64 is not available for every module)."""
    m = m.to("mps").eval()
    with torch.no_grad():
        monkeypatch.setenv(mps_split_gemm.ENV_VAR, "0")
        ref = m(*args)
        monkeypatch.setenv(mps_split_gemm.ENV_VAR, "1")
        out = m(*args)
        cpu = m.cpu()(*[a.cpu() if torch.is_tensor(a) else a for a in args])
    assert out.shape == ref.shape and out.dtype == torch.float32
    e_split, e_fp32 = _rel(out.cpu(), cpu), _rel(ref.cpu(), cpu)
    assert e_split < tol, (e_split, e_fp32)
    assert e_split < 4 * e_fp32 + 1e-7, (e_split, e_fp32)


@pytest.mark.parametrize("n", [37, 70])
def test_transition(n, monkeypatch):
    m = _randomize(Transition(128, 512))
    x = torch.randn(1, n, n, 128, device="mps")
    _check(m, (x,), monkeypatch)


@pytest.mark.parametrize("cls", [TriangleMultiplicationOutgoing, TriangleMultiplicationIncoming])
@pytest.mark.parametrize("n", [37, 70])
def test_triangle_mult(cls, n, monkeypatch):
    m = _randomize(cls(128))
    x = torch.randn(1, n, n, 128, device="mps")
    mask = (torch.rand(1, n, n, device="mps") > 0.1).float()
    _check(m, (x, mask), monkeypatch)


@pytest.mark.parametrize("cls", [TriangleAttentionStartingNode, TriangleAttentionEndingNode])
@pytest.mark.parametrize("n", [37, 70])
def test_triangle_attention(cls, n, monkeypatch):
    m = _randomize(cls(128, 32, 4, inf=1e9))
    x = torch.randn(1, n, n, 128, device="mps")
    mask = (torch.rand(1, n, n, device="mps") > 0.1).float()
    _check(m, (x, mask), monkeypatch)


def test_linear_and_weight_cache():
    torch.manual_seed(0)
    x = torch.randn(53, 96, device="mps")
    w = torch.randn(200, 96, device="mps")
    b = torch.randn(200, device="mps")
    ref = F.linear(x.cpu().double(), w.cpu().double(), b.cpu().double())
    assert _rel(mps_split_gemm.linear(x, w, b).cpu(), ref) < 1e-6
    first = mps_split_gemm.split_weight(w)
    assert mps_split_gemm.split_weight(w) is first
    with torch.no_grad():
        w.mul_(2.0)  # in-place update bumps the version: cache must refresh
    assert mps_split_gemm.split_weight(w) is not first
    assert _rel(mps_split_gemm.linear(x, w, b).cpu(), F.linear(x.cpu().double(), w.cpu().double(), b.cpu().double())) < 1e-6


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv(mps_split_gemm.ENV_VAR, raising=False)
    assert not mps_split_gemm.enabled()


def test_grad_mode_uses_stock_path(monkeypatch):
    monkeypatch.setenv(mps_split_gemm.ENV_VAR, "1")
    m = _randomize(Transition(128, 512)).to("mps")
    x = torch.randn(1, 9, 9, 128, device="mps", requires_grad=True)
    m(x).sum().backward()  # the split kernels have no autograd; grad mode must bypass them
    assert x.grad is not None
