"""Fused row-wise Metal kernels for the diffusion token transformer on MPS.

Each kernel replaces a chain of 3-5 small PyTorch ops (and their launches) in the
fused token-transformer layer loop; one threadgroup handles one token row.

- ``ln_mod``:        out = shift + scale * LayerNorm(a)                    (AdaLN, no affine)
- ``resid_ln_mod``:  a += gate * y  (in place), out = shift + scale * LayerNorm(a)
- ``swiglu``:        out = h[:, :F] * silu(h[:, F:2F]) * h[:, 2F:]

``a`` (the residual stream) is fp32. ``gate``, ``shift`` and ``scale`` are either fp32, or fp16
"raw" conditioning (the fp16 matmul outputs; sigmoid of gate and scale is applied in-kernel); ``y``/``h``
and the outputs use the matmul dtype (fp32, fp16 or bf16). Reductions are fp32.
"""

from __future__ import annotations

import torch

_SRC = r"""
#include <metal_stdlib>
using namespace metal;

constant constexpr int TG = 256;

inline float tg_sum(float v, threadgroup float* sh, ushort tid, ushort sg, ushort lane) {
    v = simd_sum(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = (lane < TG / 32) ? sh[lane] : 0.0f;
    t = simd_sum(t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// P: 0 D, 1 eps-bits(unused), 2 a row stride, 3 shift row stride, 4 scale row stride,
//    5 gate row stride, 6 y row stride, 7 out row stride
// SIG = false: gate/shift/scale (type C) are used as given. SIG = true ("raw" conditioning): they
// are the matmul outputs (fp16 or fp32) and gate/scale get sigmoid applied here: 1/(1+exp(-x)) on
// the fp32 value, bitwise equal to torch.sigmoid(x.float()) on MPS for every fp16 and fp32 x.
template <typename C, bool SIG> inline float cond_sig(C v) {
    const float x = float(v);
    return SIG ? 1.0f / (1.0f + exp(-x)) : x;
}

template <typename T, bool RESID, typename C, bool SIG>
kernel void ln_mod(device float* a [[buffer(0)]],
                   device const C* gate [[buffer(1)]],
                   device const T* y [[buffer(2)]],
                   device const C* shift [[buffer(3)]],
                   device const C* scale [[buffer(4)]],
                   device T* out [[buffer(5)]],
                   constant long* P [[buffer(6)]],
                   constant float& eps [[buffer(7)]],
                   uint row [[threadgroup_position_in_grid]],
                   ushort tid [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float sh[TG / 32];
    const int D = (int)P[0];
    constexpr int MAXE = 4;  // D <= TG * MAXE
    device float* ar = a + row * P[2];
    float x[MAXE];
    float s = 0.0f;
#pragma unroll
    for (int e = 0; e < MAXE; ++e) {
        int c = tid + e * TG;
        float v = 0.0f;
        if (c < D) {
            v = ar[c];
            if (RESID) {
                v += cond_sig<C, SIG>(gate[row * P[5] + c]) * float(y[row * P[6] + c]);
                ar[c] = v;
            }
        }
        x[e] = v;
        s += v;
    }
    const float mean = tg_sum(s, sh, tid, sg, lane) / D;
    float q = 0.0f;
#pragma unroll
    for (int e = 0; e < MAXE; ++e) {
        int c = tid + e * TG;
        if (c < D) { float d = x[e] - mean; q += d * d; }
    }
    const float rstd = rsqrt(tg_sum(q, sh, tid, sg, lane) / D + eps);
#pragma unroll
    for (int e = 0; e < MAXE; ++e) {
        int c = tid + e * TG;
        if (c < D) out[row * P[7] + c] = T(fma(cond_sig<C, SIG>(scale[row * P[4] + c]), (x[e] - mean) * rstd, float(shift[row * P[3] + c])));
    }
}

// P: 0 F (inner), 1 h row stride, 2 out row stride
template <typename T>
kernel void swiglu(device const T* h [[buffer(0)]],
                   device T* out [[buffer(1)]],
                   constant long* P [[buffer(2)]],
                   uint2 gid [[thread_position_in_grid]])
{
    const int F = (int)P[0];
    const int c = gid.x;
    if (c >= F) return;
    device const T* hr = h + gid.y * P[1];
    float g = float(hr[F + c]);
    out[gid.y * P[2] + c] = T(float(hr[c]) * (g / (1.0f + exp(-g))) * float(hr[2 * F + c]));
}

#define INST(TN, T) \
template [[host_name("ln_mod_" TN)]] kernel void ln_mod<T, false, float, false>(device float*, device const float*, device const T*, device const float*, device const float*, device T*, constant long*, constant float&, uint, ushort, ushort, ushort); \
template [[host_name("resid_ln_mod_" TN)]] kernel void ln_mod<T, true, float, false>(device float*, device const float*, device const T*, device const float*, device const float*, device T*, constant long*, constant float&, uint, ushort, ushort, ushort); \
template [[host_name("ln_mod_raw_" TN)]] kernel void ln_mod<T, false, half, true>(device float*, device const half*, device const T*, device const half*, device const half*, device T*, constant long*, constant float&, uint, ushort, ushort, ushort); \
template [[host_name("resid_ln_mod_raw_" TN)]] kernel void ln_mod<T, true, half, true>(device float*, device const half*, device const T*, device const half*, device const half*, device T*, constant long*, constant float&, uint, ushort, ushort, ushort); \
template [[host_name("ln_mod_raw32_" TN)]] kernel void ln_mod<T, false, float, true>(device float*, device const float*, device const T*, device const float*, device const float*, device T*, constant long*, constant float&, uint, ushort, ushort, ushort); \
template [[host_name("resid_ln_mod_raw32_" TN)]] kernel void ln_mod<T, true, float, true>(device float*, device const float*, device const T*, device const float*, device const float*, device T*, constant long*, constant float&, uint, ushort, ushort, ushort); \
template [[host_name("swiglu_" TN)]] kernel void swiglu<T>(device const T*, device T*, constant long*, uint2);

INST("f32", float)
INST("f16", half)
INST("bf16", bfloat)
"""

_LIB = None
_DT = {torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16"}


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(_SRC)
    return _LIB


def supported(dim: int, dtype: torch.dtype) -> bool:
    return dim <= 1024 and dtype in _DT


def _rows(t: torch.Tensor) -> tuple[int, int]:
    """(number of rows, row stride) of a [..., D] view whose leading dims collapse to one."""
    rows = t[..., 0].numel()
    if t.stride(-1) != 1:
        raise ValueError("last dim must be contiguous")
    lead = t.shape[:-1]
    stride = t.stride(-2) if t.dim() > 1 else t.shape[-1]
    # leading dims must collapse with a single stride
    expect = stride
    for size, st in zip(reversed(lead), reversed(t.stride()[:-1])):
        if size != 1 and st != expect:
            raise ValueError("leading dims do not collapse")
        expect = st * size
    return rows, stride


def _launch(a, gate, y, shift, scale, eps, out_dtype, resid, raw=False):  # noqa: ANN001, ANN202
    D = a.shape[-1]
    rows, sa = _rows(a)
    out = torch.empty(a.shape, device=a.device, dtype=out_dtype)
    _, ss = _rows(shift)
    _, sc = _rows(scale)
    sg = _rows(gate)[1] if resid else 0
    sy = _rows(y)[1] if resid else 0
    P = [D, 0, sa, ss, sc, sg, sy, D]
    cdt = shift.dtype
    if cdt == torch.float16:
        raw = True  # fp16 conditioning is always raw (pre-sigmoid)
    if cdt not in (torch.float16, torch.float32) or scale.dtype != cdt or (resid and gate.dtype != cdt):
        raise ValueError("gate, shift and scale must all be fp32, or all fp16 (raw)")
    tag = ("raw_" if cdt == torch.float16 else "raw32_") if raw else ""
    name = ("resid_ln_mod_" if resid else "ln_mod_") + tag + _DT[out_dtype]
    getattr(_lib(), name)(
        a, gate if resid else shift, y if resid else out, shift, scale, out, P, float(eps),
        threads=(rows * 256, 1, 1), group_size=(256, 1, 1),
    )
    return out


def ln_mod(a, shift, scale, eps, out_dtype, raw=False):  # noqa: ANN001, ANN201
    """shift + scale * LayerNorm(a) (no affine), written in out_dtype.

    raw: ``scale`` is pre-sigmoid (implied for fp16 conditioning).
    """
    return _launch(a, None, None, shift, scale, eps, out_dtype, False, raw)


def resid_ln_mod(a, gate, y, shift, scale, eps, raw=False):  # noqa: ANN001, ANN201
    """a += gate * y in place; returns shift + scale * LayerNorm(a) in y's dtype.

    raw: ``gate`` and ``scale`` are pre-sigmoid (implied for fp16 conditioning).
    """
    return _launch(a, gate, y, shift, scale, eps, y.dtype, True, raw)


def swiglu(h):  # noqa: ANN001, ANN201
    """h[..., :F] * silu(h[..., F:2F]) * h[..., 2F:] for h = [..., 3F]."""
    F = h.shape[-1] // 3
    rows, sh = _rows(h)
    out = torch.empty((*h.shape[:-1], F), device=h.device, dtype=h.dtype)
    getattr(_lib(), f"swiglu_{_DT[h.dtype]}")(
        h, out, [F, sh, F], threads=(F, rows, 1), group_size=(min(F, 256), 1, 1)
    )
    return out
