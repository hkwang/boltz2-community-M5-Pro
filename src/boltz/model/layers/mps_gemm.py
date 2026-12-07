"""Metal 4 tensor-op GEMMs (Apple GPU neural accelerators) with fused epilogues, for MPS.

All kernels compute Y = X @ W^T for row-major X [M, K] and W [N, K] (PyTorch Linear
layout) with MetalPerformancePrimitives ``matmul2d`` and fp32 accumulation, then apply
an epilogue on the fp32 tile before writing it:

- ``linear(x, w, bias=None)``         -> X W^T (+ bias), in x's dtype
- ``linear_residual(x, w, a, gate)``  -> a += gate * (X W^T)   (a, gate fp32; in place)
- ``linear_swiglu(x, w1, w2, w3)``    -> (X W1^T) * silu(X W2^T) * (X W3^T)

Issuing these through ``torch.mps.compile_shader`` (like the other custom kernels in the
fused token transformer) instead of interleaving them with PyTorch's own matmuls avoids
a per-transition cost between the two kinds of GPU work.
"""

from __future__ import annotations

import torch

_SRC = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

using ext2 = dextents<int32_t, 2>;

template <typename T>
inline tensor<device T, ext2, tensor_inline> mat(device T* p, int inner, int outer) {
    return tensor<device T, ext2, tensor_inline>(p, ext2(inner, outer));
}

// P: 0 M, 1 N, 2 K, 3 a row stride, 4 has_bias, 5 gate row stride
template <typename T, int BM, int BN, int NSG, int EPI>
kernel void gemm(device T* X [[buffer(0)]],
                 device T* W [[buffer(1)]],
                 device T* Y [[buffer(2)]],
                 device const T* bias [[buffer(3)]],
                 device float* A [[buffer(4)]],
                 device const float* G [[buffer(5)]],
                 constant long* P [[buffer(6)]],
                 uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = (int)P[0], N = (int)P[1], K = (int)P[2];
    auto tX = mat(X, K, M);
    auto tW = mat(W, K, N);
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    const int m0 = tgid.y * BM, n0 = tgid.x * BN;
    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto c = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, c);
    if (EPI == 0) {          // Y = XW^T (+ bias); converted in registers, written with the tensor-op store
        const bool hb = P[4] != 0;
        auto h = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), T>();
#pragma unroll
        for (uint16_t i = 0; i < c.get_capacity(); ++i) {
            if (c.is_valid_element(i)) {
                float v = c[i];
                if (hb) {
                    const int n = n0 + c.get_multidimensional_index(i)[0];
                    v += n < N ? float(bias[n]) : 0.0f;
                }
                h[i] = T(v);
            }
        }
        h.store(mat(Y, N, M).slice(n0, m0));
    } else {                 // A += G * (XW^T); A is a contiguous [M, N] fp32 view (row stride N)
        const long sg = P[5];
        auto tA = tensor<device float, ext2, tensor_inline>(A, ext2(N, M));
        auto r = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
        r.load(tA.slice(n0, m0));
#pragma unroll
        for (uint16_t i = 0; i < c.get_capacity(); ++i) {
            if (c.is_valid_element(i)) {
                auto idx = c.get_multidimensional_index(i);
                const int n = n0 + idx[0], m = m0 + idx[1];
                if (n < N && m < M) r[i] = fma(G[(long)m * sg + n], c[i], r[i]);
            }
        }
        r.store(tA.slice(n0, m0));
    }
}

// Y = (X W1^T) * silu(X W2^T) * (X W3^T); W = [W1; W2; W3] with N rows each. P: 0 M, 1 N, 2 K
template <typename T, int BM, int BN, int NSG>
kernel void gemm_swiglu(device T* X [[buffer(0)]],
                        device T* W [[buffer(1)]],
                        device T* Y [[buffer(2)]],
                        constant long* P [[buffer(3)]],
                        uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = (int)P[0], N = (int)P[1], K = (int)P[2];
    auto tX = mat(X, K, M);
    auto tW = mat(W, K, 3 * N);
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    const int m0 = tgid.y * BM, n0 = tgid.x * BN;
    auto mX = tX.slice(0, m0);
    auto w1 = tW.slice(0, n0);
    auto w2 = tW.slice(0, N + n0);
    auto w3 = tW.slice(0, 2 * N + n0);
    auto c1 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(w1), float>();
    auto c2 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(w1), float>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(w1), float>();
    op.run(mX, w1, c1);
    op.run(mX, w2, c2);
    op.run(mX, w3, c3);
    auto y = op.template get_destination_cooperative_tensor<decltype(mX), decltype(w1), T>();
#pragma unroll
    for (uint16_t i = 0; i < c1.get_capacity(); ++i) {
        if (c1.is_valid_element(i)) {
            // round each projection to T first, like the unfused PyTorch path
            const float h1 = float(T(c1[i])), h2 = float(T(c2[i])), h3 = float(T(c3[i]));
            y[i] = T(h1 * (h2 / (1.0f + exp(-h2))) * h3);
        }
    }
    y.store(mat(Y, N, M).slice(n0, m0));
}

#define INST(TN, T, BM, BN, NSG) \
template [[host_name("gemm_" TN "_" #BM "_" #BN "_" #NSG "_0")]] kernel void gemm<T, BM, BN, NSG, 0>(device T*, device T*, device T*, device const T*, device float*, device const float*, constant long*, uint2); \
template [[host_name("gemm_" TN "_" #BM "_" #BN "_" #NSG "_1")]] kernel void gemm<T, BM, BN, NSG, 1>(device T*, device T*, device T*, device const T*, device float*, device const float*, constant long*, uint2); \
template [[host_name("gemm_swiglu_" TN "_" #BM "_" #BN "_" #NSG)]] kernel void gemm_swiglu<T, BM, BN, NSG>(device T*, device T*, device T*, constant long*, uint2);

INST("f16", half, 64, 64, 4)
INST("f16", half, 64, 128, 4)
INST("f16", half, 64, 32, 4)
INST("f16", half, 32, 64, 4)
INST("f16", half, 32, 128, 4)
INST("bf16", bfloat, 64, 64, 4)
INST("bf16", bfloat, 64, 32, 4)
"""

_LIB = None
_DT = {torch.float16: "f16", torch.bfloat16: "bf16"}
CFG = {"linear": (64, 64), "residual": (64, 32), "swiglu": (64, 32)}


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(_SRC)
    return _LIB


def available() -> bool:
    """True if this machine's Metal compiler accepts the tensor-op kernels."""
    try:
        _lib()
    except Exception:  # noqa: BLE001
        return False
    return True


def supported(dtype: torch.dtype) -> bool:
    return dtype in _DT


def _grid(M, N, bm, bn):  # noqa: ANN001, ANN202, N803
    return dict(threads=(((N + bn - 1) // bn) * 128, (M + bm - 1) // bm, 1), group_size=(128, 1, 1))


def _x2d(x):  # noqa: ANN001, ANN202
    x2 = x.reshape(-1, x.shape[-1])
    return x2 if x2.is_contiguous() else x2.contiguous()


def linear(x, w, bias=None, cfg=None):  # noqa: ANN001, ANN201
    x2 = _x2d(x)
    M, K = x2.shape
    N = w.shape[0]
    bm, bn = cfg or CFG["linear"]
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    dummy = y.new_empty((1,), dtype=torch.float32)
    getattr(_lib(), f"gemm_{_DT[x.dtype]}_{bm}_{bn}_4_0")(
        x2, w, y, bias if bias is not None else y, dummy, dummy, [M, N, K, 0, int(bias is not None), 0],
        **_grid(M, N, bm, bn),
    )
    return y.view(*x.shape[:-1], N)


def linear_residual(x, w, a, gate, cfg=None):  # noqa: ANN001, ANN201
    """a += gate * (x @ w^T), in place on the fp32 residual stream ``a``."""
    x2 = _x2d(x)
    M, K = x2.shape
    N = w.shape[0]
    a2 = a.view(-1, N)  # residual stream: must be row-collapsible (it is contiguous)
    if a2.stride(0) != N:
        raise ValueError("residual stream must be a contiguous [M, N] view")
    g2 = gate.reshape(-1, N)  # a strided view when the leading dims collapse, else a copy
    if a2.stride(1) != 1 or g2.stride(1) != 1:
        raise ValueError("last dim must be contiguous")
    bm, bn = cfg or CFG["residual"]
    getattr(_lib(), f"gemm_{_DT[x.dtype]}_{bm}_{bn}_4_1")(
        x2, w, x2, x2, a2, g2, [M, N, K, a2.stride(0), 0, g2.stride(0)], **_grid(M, N, bm, bn)
    )
    return a


def linear_swiglu(x, w, cfg=None):  # noqa: ANN001, ANN201
    """For w = [W1; W2; W3] ([3F, K]): (x W1^T) * silu(x W2^T) * (x W3^T)."""
    x2 = _x2d(x)
    M, K = x2.shape
    N = w.shape[0] // 3
    bm, bn = cfg or CFG["swiglu"]
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    getattr(_lib(), f"gemm_swiglu_{_DT[x.dtype]}_{bm}_{bn}_4")(x2, w, y, [M, N, K], **_grid(M, N, bm, bn))
    return y.view(*x.shape[:-1], N)
