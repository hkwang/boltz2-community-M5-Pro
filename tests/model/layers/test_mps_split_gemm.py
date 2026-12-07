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


@pytest.mark.parametrize("seq", [True, False])
def test_pairformer_layer_fused_residuals(seq, monkeypatch):
    from boltz.model.layers.pairformer import PairformerLayer, PairformerNoSeqLayer

    torch.manual_seed(0)
    n = 45
    layer = PairformerLayer(64, 128, 4) if seq else PairformerNoSeqLayer(128)
    layer = _randomize(layer).to("mps").eval()
    z = torch.randn(1, n, n, 128, device="mps")
    pair_mask = (torch.rand(1, n, n, device="mps") > 0.1).float()
    with torch.no_grad():
        outs = {}
        for flag in ("0", "1"):
            monkeypatch.setenv(mps_split_gemm.ENV_VAR, flag)
            torch.mps.manual_seed(1)
            if seq:
                s = torch.randn(1, n, 64, device="mps")
                outs[flag] = layer(s, z, torch.ones(1, n, device="mps"), pair_mask)[1]
            else:
                outs[flag] = layer(z, pair_mask)
            outs[flag + "rng"] = torch.rand(4, device="mps")  # same RNG consumption on both paths
    assert _rel(outs["1"].cpu(), outs["0"].cpu()) < 2e-5
    assert torch.equal(outs["0rng"], outs["1rng"])


@pytest.mark.parametrize("which", ["transition", "mul_out", "mul_in", "att_start", "att_end"])
def test_single_product_mode_close_to_fp32(which, monkeypatch):
    """BOLTZ_MPS_SPLIT_TERMS=1 (fp16 operands, fp32 accumulation): fp16-level agreement, no lo reads."""
    n = 50
    mods = {
        "transition": lambda: Transition(128, 512),
        "mul_out": lambda: TriangleMultiplicationOutgoing(128),
        "mul_in": lambda: TriangleMultiplicationIncoming(128),
        "att_start": lambda: TriangleAttentionStartingNode(128, 32, 4, inf=1e9),
        "att_end": lambda: TriangleAttentionEndingNode(128, 32, 4, inf=1e9),
    }
    m = _randomize(mods[which]()).to("mps").eval()
    x = torch.randn(1, n, n, 128, device="mps")
    mask = (torch.rand(1, n, n, device="mps") > 0.1).float()
    args = (x,) if which == "transition" else (x, mask)
    with torch.no_grad():
        monkeypatch.setenv(mps_split_gemm.ENV_VAR, "0")
        ref = m(*args)
        monkeypatch.setenv(mps_split_gemm.ENV_VAR, "1")
        monkeypatch.setenv(mps_split_gemm.TERMS_ENV_VAR, "1")
        out = m(*args)
    err = _rel(out.cpu(), ref.cpu())
    assert 1e-6 < err < 5e-3, err  # visibly reduced precision, but fp16-level


def test_attention_half_inputs(monkeypatch):
    """fp16 q/k/v/g into the attention core: never by default in fp32-accurate mode, default with TERMS=1,
    and close to the fp32-input path (the fp16 GEMM operands dominate the error)."""
    monkeypatch.delenv(mps_split_gemm.ATTN_HALF_ENV_VAR, raising=False)
    monkeypatch.delenv(mps_split_gemm.TERMS_ENV_VAR, raising=False)
    assert mps_split_gemm._attn_half() == ""
    monkeypatch.setenv(mps_split_gemm.TERMS_ENV_VAR, "1")
    assert mps_split_gemm._attn_half() == "f32"
    n = 50
    m = _randomize(TriangleAttentionStartingNode(128, 32, 4, inf=1e9)).to("mps").eval()
    x = torch.randn(1, n, n, 128, device="mps")
    mask = (torch.rand(1, n, n, device="mps") > 0.1).float()
    monkeypatch.setenv(mps_split_gemm.ENV_VAR, "1")
    with torch.no_grad():
        outs = {}
        for v in ("0", "1", "f16"):
            monkeypatch.setenv(mps_split_gemm.ATTN_HALF_ENV_VAR, v)
            outs[v] = m(x, mask).cpu()
    assert not torch.equal(outs["0"], outs["1"])
    assert _rel(outs["1"], outs["0"]) < 2e-3
    assert _rel(outs["f16"], outs["0"]) < 4e-3


@pytest.mark.parametrize("n", [37, 70])
def test_pair_bias_ln_proj(n, monkeypatch):
    """AttentionPairBias.proj_z (LayerNorm + head projection) fused into one fp32 kernel."""
    from boltz.model.layers.attentionv2 import AttentionPairBias

    m = _randomize(AttentionPairBias(c_s=64, c_z=128, num_heads=16)).to("mps").eval()
    z = torch.randn(1, n, n, 128, device="mps")
    with torch.no_grad():
        monkeypatch.setenv(mps_split_gemm.ENV_VAR, "0")
        ref = m._pair_bias(z)
        monkeypatch.setenv(mps_split_gemm.ENV_VAR, "1")
        assert mps_split_gemm.ln_proj_ok(z, 16)
        out = m._pair_bias(z)
        cpu = m.cpu().proj_z(z.cpu())
    assert out.shape == ref.shape == (1, 16, n, n)
    e_fused, e_fp32 = _rel(out.cpu(), cpu), _rel(ref.cpu(), cpu)
    assert e_fused < 4e-6 and e_fused < 4 * e_fp32 + 1e-7, (e_fused, e_fp32)


@pytest.mark.parametrize("cls", [TriangleAttentionStartingNode, TriangleAttentionEndingNode])
@pytest.mark.parametrize("n", [37, 70])
def test_triangle_attention_tensor_op_core(cls, n, monkeypatch):
    """Single-product mode: the tensor-op attention core (BOLTZ_MPS_ATTN_TC) is as accurate as the simdgroup one."""
    m = _randomize(cls(128, 32, 4, inf=1e9)).to("mps").eval()
    x = torch.randn(1, n, n, 128, device="mps")
    mask = (torch.rand(1, n, n, device="mps") > 0.1).float()
    monkeypatch.setenv(mps_split_gemm.ENV_VAR, "1")
    monkeypatch.setenv(mps_split_gemm.TERMS_ENV_VAR, "1")
    with torch.no_grad():
        cpu = m.cpu()(x.cpu(), mask.cpu())
        m.to("mps")
        errs = {}
        for tc in ("0", "1"):
            monkeypatch.setenv(mps_split_gemm.ATTN_TC_ENV_VAR, tc)
            errs[tc] = _rel(m(x, mask).cpu(), cpu)
        with torch.inference_mode():  # inference tensors carry no version counter
            assert _rel(m(x.clone(), mask.clone()).cpu(), cpu) == pytest.approx(errs["1"], rel=1e-3)
    assert errs["1"] < 2e-3 and errs["1"] < 1.5 * errs["0"], errs


@pytest.mark.parametrize("n", [37, 130])
def test_token_attention_tensor_op(n):
    """fp16 token attention on tensor ops matches the simdgroup kernel's accuracy against an fp32 reference."""
    from boltz.model.layers.triangular_attention import mps_kernel as K

    torch.manual_seed(0)
    H, dh = 16, 48
    qkvg = (torch.randn(1, n, 4, H, dh, device="mps") * 0.5).half()
    q, k, v, g = (qkvg[:, :, i] for i in range(4))
    bias = torch.randn(1, 1, H, n, n, device="mps")
    maskb = -1e9 * (torch.rand(1, n, device="mps") < 0.1).float()
    tb, mb = K.prep_token_bias(bias, maskb)
    assert mps_split_gemm.token_attention_ct_ok(torch.float16, dh, tb[0])
    out = mps_split_gemm.token_attention_ct(q, k, v, g, mb, tb[0])
    old = K.token_attention(q, k, v, g, mb, tb[0])
    qf, kf, vf, gf = (x.float() for x in (q, k, v, g))
    s = torch.einsum("bihd,bjhd->bhij", qf, kf) + bias[0] + maskb[:, None, None, :]
    ref = torch.einsum("bhij,bjhd->bihd", s.softmax(-1), vf) * torch.sigmoid(gf)
    e_new, e_old = _rel(out.float().cpu(), ref.cpu()), _rel(old.float().cpu(), ref.cpu())
    assert out.shape == old.shape and out.dtype == torch.float16
    assert e_new < 1e-3 and e_new < 1.5 * e_old + 1e-5, (e_new, e_old)
