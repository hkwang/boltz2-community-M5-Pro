"""Correctness of tri_attention_fused against boltz's reference _attention.

Run:  python tests/model/layers/test_mps_tri_attention.py
(or with pytest). Exits non-zero on failure.

Inputs are built exactly like TriangleAttention.forward / Attention._prep_qkv build them:
  q, k, v   : [B, I, J, H, D] -> .transpose(-2, -3)  (non-contiguous views), q *= 1/sqrt(D)
  tri_bias  : permute_final_dims(linear(x), (2, 0, 1)).unsqueeze(-4)  (non-contiguous [B,1,H,J,J])
  mask_bias : 1e9 * (mask - 1)[..., :, None, None, :]
q.k ~ N(0, 1), tri_bias ~ N(0, 2^2), v ~ N(0, 1).
Mask cases:
  pad      : last p tokens are padding (pair mask = tok[i] * tok[j]) -> fully-masked i rows + masked keys
  block    : pad + a whole run of keys (spanning several key tiles) masked for every i
  firstblk : keys 0..39 masked (online softmax starts on all -1e9 blocks), plus pad
  ending   : 'ending node' layout (x and mask transposed before the call), pad mask
fp32: kernel(fp32) vs reference _attention(fp32).
bf16: kernel(bf16) vs reference _attention in fp32 on the same bf16-rounded inputs ("exact" answer);
      the stock bf16 path (_attention on bf16 tensors) vs the same answer is reported for scale.
"""
from __future__ import annotations

import math
import os
import sys

import torch

import pytest

if not torch.backends.mps.is_available():
    pytest.skip("requires Apple Silicon with MPS", allow_module_level=True)

from boltz.model.layers.triangular_attention.mps_kernel import tri_attention_fused  # noqa: E402

from boltz.model.layers.triangular_attention.primitives import _attention  # noqa: E402

DEV = "mps"
H, D = 4, 32
NS = [37, 135, 273, 384, 517]
INF = 1e9

# tolerances (max abs error; outputs are O(1))
TOL = {torch.float32: 2e-5, torch.bfloat16: 6e-2}


def make_inputs(N, case, seed=0, B=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g).to(DEV)
    q = rn(B, N, N, H, D)
    k = rn(B, N, N, H, D)
    v = rn(B, N, N, H, D)
    tri_lin = 2.0 * rn(B, N, N, H)  # the output of TriangleAttention.linear, [B, I, J, H]

    tok = torch.ones(B, N, device=DEV)
    p = max(1, N // 12)
    tok[:, -p:] = 0
    mask = tok[:, :, None] * tok[:, None, :]  # [B, I, J]
    if case == "block":
        mask[:, :, N // 4 : N // 4 + 40] = 0
    elif case == "firstblk":
        mask[:, :, :40] = 0
    if case == "ending":
        # TriangleAttention with starting=False transposes x and mask before everything
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        tri_lin = tri_lin.transpose(1, 2)
        mask = mask.transpose(-1, -2)

    q = q.transpose(-2, -3) / math.sqrt(D)  # [B, I, H, J, D] view
    k = k.transpose(-2, -3)
    v = v.transpose(-2, -3)
    tri_bias = tri_lin.permute(0, 3, 1, 2).unsqueeze(-4)  # [B, 1, H, J, J] view
    mask_bias = (INF * (mask - 1))[..., :, None, None, :]  # [B, I, 1, 1, J]
    return q, k, v, mask_bias, tri_bias


def errs(o, r):
    o = o.float()
    r = r.float()
    d = (o - r).abs()
    max_abs = d.max().item()
    rel_max = max_abs / r.abs().max().item()
    rel_fro = (d.norm() / r.norm()).item()
    elem_rel = (d / r.abs().clamp_min(0.1)).max().item()
    return max_abs, rel_max, rel_fro, elem_rel


def run_case(N, case, dt):
    q, k, v, mb, tb = make_inputs(N, case)
    if dt == torch.float32:
        ref = _attention(q, k, v, [mb, tb])
        out = tri_attention_fused(q, k, v, mb, tb)
        stock = None
    else:
        qh, kh, vh, mbh, tbh = (t.to(dt) for t in (q, k, v, mb, tb))
        ref = _attention(qh.float(), kh.float(), vh.float(), [mbh.float(), tbh.float()])
        out = tri_attention_fused(qh, kh, vh, mbh, tbh)
        stock = _attention(qh, kh, vh, [mbh, tbh])
    torch.mps.synchronize()
    assert out.shape == ref.shape and out.dtype == dt
    e = errs(out, ref)
    # error restricted to fully masked (padding) i rows, where the softmax degenerates
    p = max(1, N // 12)
    if case == "ending":
        e_pad = None
    else:
        e_pad = (out[:, -p:].float() - ref[:, -p:].float()).abs().max().item()
    es = errs(stock, ref) if stock is not None else None
    # contiguous-output variant gives the same numbers
    if N == 135 and case == "pad":
        out2 = tri_attention_fused(*(t.to(dt) for t in (q, k, v, mb, tb)), out_layout="hj")
        assert out2.is_contiguous() and torch.equal(out2, out.contiguous())
    return e, e_pad, es


def main():
    torch.manual_seed(0)
    fails = []
    print(f"{'N':>4} {'case':>8} {'dtype':>9} | {'max_abs':>9} {'max_abs/max|r|':>14} {'rel_fro':>9} "
          f"{'elem_rel':>9} | {'pad_rows':>9} | stock-bf16 max_abs")
    for dt in (torch.float32, torch.bfloat16):
        for N in NS:
            for case in ("pad", "block", "firstblk", "ending"):
                (ma, rm, rf, er), ep, es = run_case(N, case, dt)
                ok = ma <= TOL[dt] and math.isfinite(ma)
                if not ok:
                    fails.append((N, case, dt, ma))
                eps = f"{ep:9.2e}" if ep is not None else f"{'-':>9}"
                ess = f"{es[0]:9.2e}" if es is not None else "-"
                print(f"{N:4d} {case:>8} {str(dt)[6:]:>9} | {ma:9.2e} {rm:14.2e} {rf:9.2e} {er:9.2e} | {eps} | {ess}"
                      + ("" if ok else "   <-- FAIL"))
    # fp32: who is closer to the truth? float64 CPU reference on a subset of (valid) i rows
    print("\nfp32 vs float64 CPU reference (every 7th valid i row):")
    for N in (273, 517):
        q, k, v, mb, tb = make_inputs(N, "pad")
        out = tri_attention_fused(q, k, v, mb, tb)
        ref = _attention(q, k, v, [mb, tb])
        idx = torch.arange(0, N - max(1, N // 12), 7)
        sl = lambda t: t[:, idx].cpu().double()
        r64 = _attention(sl(q), sl(k), sl(v), [sl(mb), tb.cpu().double()])
        print(f"  N={N}: kernel max_abs {(sl(out) - r64).abs().max().item():.2e}   "
              f"stock fp32 _attention max_abs {(sl(ref) - r64).abs().max().item():.2e}")
    if fails:
        print("FAILURES:", fails)
        sys.exit(1)
    print("all passed")


def test_tri_attn_metal():
    for dt in (torch.float32, torch.bfloat16):
        for N in NS:
            for case in ("pad", "block", "firstblk", "ending"):
                (ma, *_), _, _ = run_case(N, case, dt)
                assert ma <= TOL[dt], (N, case, dt, ma)


if __name__ == "__main__":
    main()


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("n", [37, 200])
def test_triangle_attention_module_dispatch(starting, n, monkeypatch):
    """TriangleAttention with the Metal kernel matches the PyTorch path (chunked and unchunked)."""
    from boltz.model.layers.triangular_attention.attention import (
        TriangleAttentionEndingNode,
        TriangleAttentionStartingNode,
    )

    torch.manual_seed(0)
    cls = TriangleAttentionStartingNode if starting else TriangleAttentionEndingNode
    mod = cls(128, 32, 4, inf=1e9).to(DEV).eval()
    with torch.no_grad():
        for p in mod.parameters():
            p.normal_(0, 0.1)
    x = torch.randn(1, n, n, 128, device=DEV)
    tok = torch.ones(1, n, device=DEV)
    tok[:, -3:] = 0
    mask = tok[:, :, None] * tok[:, None, :]
    for chunk in (None, 512, 64):
        with torch.no_grad():
            monkeypatch.setenv("BOLTZ_MPS_TRIATTN_KERNEL", "0")
            ref = mod(x, mask=mask, chunk_size=chunk)
            monkeypatch.setenv("BOLTZ_MPS_TRIATTN_KERNEL", "1")
            out = mod(x, mask=mask, chunk_size=chunk)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
