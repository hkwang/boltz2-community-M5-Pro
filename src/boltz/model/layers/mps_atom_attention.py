"""Fused windowed atom attention for MPS (fp32).

Replaces the einsum -> scale/bias/mask -> softmax -> einsum -> gate chain of
``AttentionPairBias`` for the atom transformer's windowed attention (32
queries x 128 keys per window, head_dim 32) with one Metal kernel. One
threadgroup handles one (window, head); each simdgroup owns 8 queries,
computes its 8 x J logits with 8x8 fp32 simdgroup matrices, applies the
same elementwise chain as the reference in the same order, and multiplies
the softmax by V. All arithmetic stays fp32.

On by default on MPS (bitwise identical to the einsum path on the
benchmark targets); ``BOLTZ_MPS_ATOM_ATTN=0`` disables it.
"""

import os

import torch

ENV_VAR = "BOLTZ_MPS_ATOM_ATTN"

_SRC = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
// P: 0 Q, 1 J, 2 H, 3..5 q(b,i,h), 6..8 k(b,j,h), 9..11 v(b,j,h), 12..15 bias(b,h,i,j),
//    16..17 mask(b,j), 18..20 g(b,i,h); out is contiguous (b, i, h, 32)
kernel void atom_attn(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                      device const float* v [[buffer(2)]], device const float* bias [[buffer(3)]],
                      device const float* mask [[buffer(4)]], device const float* g [[buffer(5)]],
                      device float* out [[buffer(6)]], constant long* P [[buffer(7)]],
                      constant float& inf [[buffer(8)]],
                      uint3 tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const int Q = (int)P[0], J = (int)P[1], H = (int)P[2];
    const int h = tg.y, b = tg.z, i0 = tg.x * 32 + sg * 8;
    if (i0 >= Q) return;
    threadgroup float S[4][8 * 128];
    threadgroup float* Ss = S[sg];
    device const float* qb = q + b * P[3] + i0 * P[4] + h * P[5];
    device const float* kb = k + b * P[6] + h * P[8];
    device const float* vb = v + b * P[9] + h * P[11];
    simdgroup_float8x8 Qf[4];
    for (int c = 0; c < 4; ++c) simdgroup_load(Qf[c], qb + c * 8, P[4]);
    for (int t = 0; t < J / 8; ++t) {
        simdgroup_float8x8 acc(0.0f);
        for (int c = 0; c < 4; ++c) {
            simdgroup_float8x8 Kt;
            simdgroup_load(Kt, kb + t * 8 * P[7] + c * 8, P[7], ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, Qf[c], Kt, acc);
        }
        simdgroup_store(acc, Ss + t * 8, 128);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = sqrt(32.0f);
    device const float* mb = mask + b * P[16];
    float mterm[4];
    for (int u = 0; u < 4; ++u) {
        const int j = lane + 32 * u;
        mterm[u] = j < J ? (1.0f - mb[j * P[17]]) * -inf : 0.0f;
    }
    for (int r = 0; r < 8; ++r) {
        device const float* br = bias + b * P[12] + h * P[13] + (i0 + r) * P[14];
        float s[4], mx = -INFINITY;
        for (int u = 0; u < 4; ++u) {
            const int j = lane + 32 * u;
            s[u] = j < J ? (Ss[r * 128 + j] / scale + br[j * P[15]]) + mterm[u] : -INFINITY;
            mx = max(mx, s[u]);
        }
        mx = simd_max(mx);
        float sum = 0.0f;
        for (int u = 0; u < 4; ++u) { s[u] = exp(s[u] - mx); sum += s[u]; }
        const float il = 1.0f / simd_sum(sum);
        for (int u = 0; u < 4; ++u) {
            const int j = lane + 32 * u;
            if (j < J) Ss[r * 128 + j] = s[u] * il;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 O[4];
    for (int c = 0; c < 4; ++c) O[c] = simdgroup_float8x8(0.0f);
    for (int t = 0; t < J / 8; ++t) {
        simdgroup_float8x8 Pf;
        simdgroup_load(Pf, Ss + t * 8, 128);
        for (int c = 0; c < 4; ++c) {
            simdgroup_float8x8 Vt;
            simdgroup_load(Vt, vb + t * 8 * P[10] + c * 8, P[10]);
            simdgroup_multiply_accumulate(O[c], Pf, Vt, O[c]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = 0; c < 4; ++c) simdgroup_store(O[c], Ss + c * 8, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = lane; e < 8 * 32; e += 32) {
        const int r = e / 32, d = e % 32;
        out[((long)(b * Q + i0 + r) * H + h) * 32 + d] =
            g[b * P[18] + (i0 + r) * P[19] + h * P[20] + d] * Ss[r * 32 + d];
    }
}
"""

_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(_SRC)
    return _LIB


def enabled() -> bool:
    return os.environ.get(ENV_VAR, "1") != "0"


def eligible(q, k, v, bias, mask, g) -> bool:
    """q, g: (B, Q, H, 32); k, v: (B, J, H, 32); bias: (B, H, Q, J); mask: (B, J)."""
    if q.device.type != "mps" or torch.is_grad_enabled():
        return False
    ts = (q, k, v, bias, mask, g)
    if any(t.dtype != torch.float32 for t in ts):
        return False
    B, Q, H, D = q.shape
    J = k.shape[1]
    return (
        D == 32
        and Q % 8 == 0
        and J % 8 == 0
        and 0 < J <= 128
        and tuple(k.shape) == (B, J, H, D)
        and tuple(v.shape) == (B, J, H, D)
        and tuple(g.shape) == (B, Q, H, D)
        and tuple(bias.shape) == (B, H, Q, J)
        and tuple(mask.shape) == (B, J)
        and all(t.stride(-1) == 1 for t in (q, k, v, g))
    )


def atom_attention(q, k, v, bias, mask, g, inf: float):
    """Return ``g * softmax(q k^T / sqrt(32) + bias + (1 - mask) * -inf) v`` as (B, Q, H, 32)."""
    B, Q, H, _ = q.shape
    J = k.shape[1]
    out = torch.empty((B, Q, H, 32), device=q.device, dtype=torch.float32)
    P = [
        Q, J, H,
        *q.stride()[:3], *k.stride()[:3], *v.stride()[:3],
        *bias.stride(), *mask.stride(), *g.stride()[:3],
    ]
    _lib().atom_attn(
        q, k, v, bias, mask, g, out, P, float(inf),
        threads=((Q + 31) // 32 * 128, H, B), group_size=(128, 1, 1),
    )
    return out
