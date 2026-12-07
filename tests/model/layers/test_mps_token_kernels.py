"""Metal kernels behind the fused diffusion token transformer on MPS."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")

DEV = "mps"


@pytest.mark.parametrize("N", [7, 135, 274])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_token_attention(N, dtype):  # noqa: N803
    from boltz.model.layers.triangular_attention import mps_kernel as K

    torch.manual_seed(0)
    B, H, D, L = 1, 16, 48, 2
    x = (torch.randn(B, N, 4, H, D, device=DEV) * 0.5).to(dtype)
    bias = torch.randn(L, B, H, N, N, device=DEV)
    mask = torch.ones(B, N, device=DEV)
    mask[:, -2:] = 0
    mbias = (1 - mask) * -1e6
    tb, mb = K.prep_token_bias(bias, mbias)
    out = K.token_attention(x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3], mb, tb[1])
    q, k, v, g = (x[:, :, j].float().transpose(1, 2) for j in range(4))
    scores = q @ k.transpose(-1, -2) + bias[1] + mbias[:, None, None, :]
    ref = (torch.sigmoid(g) * (scores.softmax(-1) @ v)).transpose(1, 2)
    tol = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1e-2}[dtype]
    torch.testing.assert_close(out.float(), ref, atol=tol, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rowwise(dtype):
    from boltz.model.layers import mps_rowwise as R

    torch.manual_seed(0)
    B, N, L, D = 1, 135, 3, 768
    mod = torch.randn(B, N, L, 4, D, device=DEV)
    gates = torch.randn(B, N, L, 2, D, device=DEV)
    a = torch.randn(B, N, D, device=DEV) * 3 + 1
    tol = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 1e-2}[dtype]

    ref = mod[:, :, 1, 1] + mod[:, :, 1, 0] * F.layer_norm(a, (D,), eps=1e-5)
    out = R.ln_mod(a, mod[:, :, 1, 1], mod[:, :, 1, 0], 1e-5, dtype)
    torch.testing.assert_close(out.float(), ref.to(dtype).float(), atol=tol * ref.abs().max().item(), rtol=0)

    y = torch.randn(B, N, D, device=DEV, dtype=dtype)
    a_ref = torch.addcmul(a, gates[:, :, 2, 1], y.float())
    ref = mod[:, :, 2, 3] + mod[:, :, 2, 2] * F.layer_norm(a_ref, (D,), eps=1e-5)
    a2 = a.clone()
    out = R.resid_ln_mod(a2, gates[:, :, 2, 1], y, mod[:, :, 2, 3], mod[:, :, 2, 2], 1e-5)
    torch.testing.assert_close(a2, a_ref, atol=1e-5, rtol=0)
    torch.testing.assert_close(out.float(), ref.to(dtype).float(), atol=tol * ref.abs().max().item(), rtol=0)

    h = torch.randn(B, N, 3 * 64, device=DEV, dtype=dtype)
    ref = h[..., :64] * F.silu(h[..., 64:128]) * h[..., 128:]
    torch.testing.assert_close(R.swiglu(h).float(), ref.float(), atol=tol * 10, rtol=tol)



@pytest.mark.parametrize("cond", [torch.float16, torch.float32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_rowwise_raw_conditioning_is_bitwise(dtype, cond):
    """Pre-sigmoid gate/scale with in-kernel sigmoid == torch.sigmoid(x.float()) inputs, bit for bit."""
    from boltz.model.layers import mps_rowwise as R

    torch.manual_seed(0)
    B, N, L, D = 1, 135, 3, 768
    mod = (torch.randn(B, N, L, 4, D, device=DEV) * 4).to(cond)
    gates = (torch.randn(B, N, L, 2, D, device=DEV) * 4).to(cond)
    a = torch.randn(B, N, D, device=DEV) * 3 + 1
    modf, gatesf = mod.float(), torch.sigmoid(gates.float())
    scales = torch.sigmoid(modf[:, :, :, 0::2]).contiguous()

    ref = R.ln_mod(a, modf[:, :, 1, 1], scales[:, :, 1, 0], 1e-5, dtype)
    out = R.ln_mod(a, mod[:, :, 1, 1], mod[:, :, 1, 0], 1e-5, dtype, raw=True)
    assert torch.equal(out, ref)

    y = torch.randn(B, N, D, device=DEV, dtype=dtype)
    a_ref, a_raw = a.clone(), a.clone()
    ref = R.resid_ln_mod(a_ref, gatesf[:, :, 2, 1], y, modf[:, :, 2, 3], scales[:, :, 2, 1], 1e-5)
    out = R.resid_ln_mod(a_raw, gates[:, :, 2, 1], y, mod[:, :, 2, 3], mod[:, :, 2, 2], 1e-5, raw=True)
    assert torch.equal(a_raw, a_ref)
    assert torch.equal(out, ref)

@pytest.mark.parametrize("M", [7, 135, 274])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_tensor_gemm(M, dtype):  # noqa: N803
    from boltz.model.layers import mps_gemm as G

    if not G.available():
        pytest.skip("Metal tensor ops unavailable")
    torch.manual_seed(0)
    rel = {torch.float16: 2e-3, torch.bfloat16: 1e-2}[dtype]
    x = torch.randn(1, M, 768, device=DEV, dtype=dtype)
    w = torch.randn(3072, 768, device=DEV, dtype=dtype) * 0.03
    b = torch.randn(3072, device=DEV, dtype=dtype)
    ref = F.linear(x.float(), w.float(), b.float())
    torch.testing.assert_close(G.linear(x, w, b).float(), ref, atol=rel * ref.abs().max().item(), rtol=0)

    gates = torch.randn(1, M, 3, 2, 768, device=DEV)
    w2 = torch.randn(768, 1536, device=DEV, dtype=dtype) * 0.03
    u = torch.randn(1, M, 1536, device=DEV, dtype=dtype)
    a = torch.randn(1, M, 768, device=DEV)
    a_ref = torch.addcmul(a, gates[:, :, 1, 0], F.linear(u.float(), w2.float()))
    G.linear_residual(u, w2, a, gates[:, :, 1, 0])
    torch.testing.assert_close(a, a_ref, atol=rel * a_ref.abs().max().item(), rtol=0)

    w3 = torch.randn(3 * 1536, 768, device=DEV, dtype=dtype) * 0.03
    h = F.linear(x.float(), w3.float())
    ref = h[..., :1536] * F.silu(h[..., 1536:3072]) * h[..., 3072:]
    got = G.linear_swiglu(x, w3).float()
    torch.testing.assert_close(got, ref, atol=4 * rel * ref.abs().max().item(), rtol=0)


@pytest.mark.parametrize("gemm", ["0", "1"])
@pytest.mark.parametrize("dtype_name", ["fp32", "fp16"])
def test_fused_transformer_matches_module(dtype_name, gemm, monkeypatch):
    """The Metal layer loop computes the eager DiffusionTransformer's function."""
    from boltz.model.layers import fused_diffusion_transformer as fdt
    from boltz.model.modules.transformersv2 import DiffusionTransformer

    torch.manual_seed(0)
    D, H, L, N = 768, 16, 3, 40
    m = DiffusionTransformer(depth=L, heads=H, dim=D, dim_single_cond=D).to(DEV).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.03)
    a = torch.randn(1, N, D, device=DEV)
    s = torch.randn(1, N, D, device=DEV)
    bias = torch.randn(1, N, N, H * L, device=DEV)
    mask = torch.ones(1, N, device=DEV)
    mask[:, -3:] = 0
    with torch.no_grad():
        monkeypatch.setenv(fdt.ENV_VAR, "off")
        ref = m(a, s=s, bias=bias, mask=mask)
        monkeypatch.setenv(fdt.ENV_VAR, dtype_name)
        monkeypatch.setenv(fdt.GEMM_ENV_VAR, gemm)
        fdt._cache.clear()
        out = m(a, s=s, bias=bias, mask=mask)
    tol = 1e-3 if dtype_name == "fp32" else 5e-2
    torch.testing.assert_close(out, ref, atol=tol * ref.abs().max().item(), rtol=0)
