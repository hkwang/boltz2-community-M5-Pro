"""fp32-accurate GEMMs from fp16 Metal tensor ops ("split fp16"), for MPS.

Each fp32 operand v is stored as two fp16 halves, hi = fp16(v) and lo = fp16(v - hi)
(~22 significant bits). A product is accumulated in fp32 as hi*hi + hi*lo + lo*hi with
Metal 4 tensor ops (MetalPerformancePrimitives matmul2d); the dropped lo*lo term is
~2^-22 relative. Measured max relative error vs fp64 is 2-6e-7, below MPS's own fp32
matmul (4-9e-7), at fp16 tensor-op throughput (3 products).

Producers write their outputs already split, so no separate split pass is needed:

- ``ln_split``       LayerNorm (affine) of fp32 rows -> (hi, lo)
- ``split``          fp32 -> (hi, lo)
- ``gemm``           (hi, lo) x W^T -> fp32 [+ bias]
- ``gemm_swiglu``    (hi, lo) x [W1; W2]^T -> silu(h1) * h2 as (hi, lo)

Weights are split once and cached per (tensor, version).
"""

from __future__ import annotations

import math
import os
import weakref

import torch

ENV_VAR = "BOLTZ_MPS_SPLIT_GEMM"
# Experimental: BOLTZ_MPS_SPLIT_TERMS=1 keeps only hi*hi (fp16 operands, fp32 accumulation) -- NOT fp32-accurate.
TERMS_ENV_VAR = "BOLTZ_MPS_SPLIT_TERMS"


def _p(params: list) -> list:
    """Kernel parameter array; slot 7 selects 3 products (fp32-accurate) or 1 (fp16 operands)."""
    three = os.environ.get(TERMS_ENV_VAR, "3").strip() != "1"
    return list(params) + [0] * (7 - len(params)) + [int(three)]

_SRC = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using ext2 = dextents<int32_t, 2>;

inline tensor<device half, ext2, tensor_inline> mat(device half* p, int inner, int outer) {
    return tensor<device half, ext2, tensor_inline>(p, ext2(inner, outer));
}

kernel void split16(device const float* x [[buffer(0)]], device half* hi [[buffer(1)]],
                    device half* lo [[buffer(2)]], constant long& n [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float v = x[i]; half h = half(v); hi[i] = h; lo[i] = half(v - float(h));
}

// LayerNorm over rows of D <= 4 * 32 * NSGL (one threadgroup of 32*NSGL threads per row).
constant constexpr int LN_TG = 128;
kernel void ln_split(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                     device const float* b [[buffer(2)]], device half* hi [[buffer(3)]],
                     device half* lo [[buffer(4)]], constant long* P [[buffer(5)]],
                     constant float& eps [[buffer(6)]],
                     uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[LN_TG / 32];
    // P: 0 D, 1 stride of a, 2 stride of b, 3 Nb; row = a * Nb + b
    const int D = (int)P[0];
    const long a = row / P[3], bb = row - a * P[3];
    device const float* xr = x + a * P[1] + bb * P[2];
    float v[4]; float s = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) { int c = tid + e * LN_TG; v[e] = c < D ? xr[c] : 0.0f; s += v[e]; }
    s = simd_sum(s); if (lane == 0) sh[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = lane < LN_TG / 32 ? sh[lane] : 0.0f; const float mean = simd_sum(t) / D;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) { int c = tid + e * LN_TG; if (c < D) { float d = v[e] - mean; q += d * d; } }
    q = simd_sum(q); if (lane == 0) sh[sg] = q; threadgroup_barrier(mem_flags::mem_threadgroup);
    t = lane < LN_TG / 32 ? sh[lane] : 0.0f; const float rstd = rsqrt(simd_sum(t) / D + eps);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        int c = tid + e * LN_TG;
        if (c < D) {
            float y = (v[e] - mean) * rstd * w[c] + b[c];
            half h = half(y); long o = (long)row * D + c; hi[o] = h; if (P[7]) lo[o] = half(y - float(h));
        }
    }
}


// LayerNorm for D == 128: one simdgroup per row (4 floats per lane), 8 rows per threadgroup. P as ln_split.
kernel void ln_split128(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                        device const float* b [[buffer(2)]], device half* hi [[buffer(3)]],
                        device half* lo [[buffer(4)]], constant long* P [[buffer(5)]],
                        constant float& eps [[buffer(6)]],
                        uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const long row = (long)tg * 8 + sg;
    const long R = P[3] * P[4];
    if (row >= R) return;
    const long a = row / P[3], bb = row - a * P[3];
    const float4 v = *(device const float4*)(x + a * P[1] + bb * P[2] + lane * 4);
    const float mean = simd_sum(v.x + v.y + v.z + v.w) * (1.0f / 128.0f);
    const float4 d = v - mean;
    const float rstd = rsqrt(simd_sum(dot(d, d)) * (1.0f / 128.0f) + eps);
    const float4 y = d * rstd * *(device const float4*)(w + lane * 4) + *(device const float4*)(b + lane * 4);
    const half4 h = half4(y);
    *(device half4*)(hi + row * 128 + lane * 4) = h;
    if (P[7]) *(device half4*)(lo + row * 128 + lane * 4) = half4(y - float4(h));
}

// ln_split128 plus the 4-head triangle bias from the fp32 normalized row: tb[h][a][b] = log2(e) * (y . Wt[h]),
// written into the key-padded [4][A][Jp] layout of the attention kernel. P as ln_split128 with P[5] = Jp.
kernel void ln_split128_tri(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                            device const float* b [[buffer(2)]], device half* hi [[buffer(3)]],
                            device half* lo [[buffer(4)]], constant long* P [[buffer(5)]],
                            constant float& eps [[buffer(6)]], device const float* wt [[buffer(7)]],
                            device float* tb [[buffer(8)]],
                            uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    const long row = (long)tg * 8 + sg;
    const long R = P[3] * P[4];
    if (row >= R) return;
    const long a = row / P[3], bb = row - a * P[3];
    const float4 v = *(device const float4*)(x + a * P[1] + bb * P[2] + lane * 4);
    const float mean = simd_sum(v.x + v.y + v.z + v.w) * (1.0f / 128.0f);
    const float4 d = v - mean;
    const float rstd = rsqrt(simd_sum(dot(d, d)) * (1.0f / 128.0f) + eps);
    const float4 y = d * rstd * *(device const float4*)(w + lane * 4) + *(device const float4*)(b + lane * 4);
    const half4 h = half4(y);
    *(device half4*)(hi + row * 128 + lane * 4) = h;
    if (P[7]) *(device half4*)(lo + row * 128 + lane * 4) = half4(y - float4(h));
    float t[4];
    for (int k = 0; k < 4; ++k) t[k] = simd_sum(dot(y, *(device const float4*)(wt + k * 128 + lane * 4)));
    if (lane < 4) tb[((long)lane * P[4] + a) * P[5] + bb] = t[lane] * 1.4426950408889634f;
}

// Pair-bias projection: out[h][row] = LN(x[row]) . Wp[h] for h < H (fp32 throughout; no normalized rows are
// written). Rows as in ln_split128 (P: 0 D=128, 1 a stride, 2 b stride, 3 B, 4 A, 5 H).
kernel void ln_proj128(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                       device const float* b [[buffer(2)]], device const float* wp [[buffer(3)]],
                       device float* out [[buffer(4)]], constant long* P [[buffer(5)]], constant float& eps [[buffer(6)]],
                       uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const long row = (long)tg * 8 + sg;
    const long R = P[3] * P[4];
    if (row >= R) return;
    const long a = row / P[3], bb = row - a * P[3];
    const float4 v = *(device const float4*)(x + a * P[1] + bb * P[2] + lane * 4);
    const float mean = simd_sum(v.x + v.y + v.z + v.w) * (1.0f / 128.0f);
    const float4 d = v - mean;
    const float rstd = rsqrt(simd_sum(dot(d, d)) * (1.0f / 128.0f) + eps);
    const float4 y = d * rstd * *(device const float4*)(w + lane * 4) + *(device const float4*)(b + lane * 4);
    const int H = (int)P[5];
    float mine = 0.0f;
    for (int h = 0; h < H; ++h) {
        const float t = simd_sum(dot(y, *(device const float4*)(wp + h * 128 + lane * 4)));
        if (lane == h) mine = t;
    }
    if (lane < H) out[(long)lane * R + row] = mine;
}

// Y[M, N] = X W^T (+ bias), X and W split. P: 0 M, 1 N, 2 K, 3 has_bias, 4 T (row transpose, 0 = off), 5 add residual Rz
template <int BM, int BN>
kernel void gemm_split(device half* Xh [[buffer(0)]], device half* Xl [[buffer(1)]],
                       device half* Wh [[buffer(2)]], device half* Wl [[buffer(3)]],
                       device float* Y [[buffer(4)]], device const float* bias [[buffer(5)]],
                       constant long* P [[buffer(6)]], device const float* Rz [[buffer(7)]],
                       uint2 tgid [[threadgroup_position_in_grid]]) {
    const int M = (int)P[0], N = (int)P[1], K = (int)P[2];
    auto tXh = mat(Xh, K, M); auto tXl = mat(Xl, K, M); auto tWh = mat(Wh, K, N); auto tWl = mat(Wl, K, N);
    constexpr auto d = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    const int m0 = tgid.y * BM, n0 = tgid.x * BN;
    auto xh = tXh.slice(0, m0); auto xl = tXl.slice(0, m0); auto wh = tWh.slice(0, n0); auto wl = tWl.slice(0, n0);
    auto c = op.template get_destination_cooperative_tensor<decltype(xh), decltype(wh), float>();
#pragma unroll
    for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0.0f;
    if (P[7]) { op.run(xl, wh, c); op.run(xh, wl, c); } op.run(xh, wh, c);
    const bool hb = P[3] != 0;
    if (P[4] == 0) {  // plain row order: epilogue in registers, then the tensor-op store (faster than scalar stores)
        if (hb) {
#pragma unroll
            for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) {
                const int n = n0 + c.get_multidimensional_index(i)[0];
                c[i] += n < N ? bias[n] : 0.0f;
            }
        }
        if (P[5]) {  // Rz + (XW^T + bias), as in the scalar epilogue
            auto r = op.template get_destination_cooperative_tensor<decltype(xh), decltype(wh), float>();
            r.load(tensor<device float, ext2, tensor_inline>((device float*)Rz, ext2(N, M)).slice(n0, m0));
#pragma unroll
            for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = r[i] + c[i];
        }
        c.store(tensor<device float, ext2, tensor_inline>(Y, ext2(N, M)).slice(n0, m0));
        return;
    }
#pragma unroll
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            const int n = n0 + idx[0], m = m0 + idx[1];
            if (n < N && m < M) {
                const long T = P[4];  // >0: rows are (a, b) of a T x T grid, write row (b, a)
                const long mo = T > 0 ? (long)(m % T) * T + m / T : (long)m;
                const float y = c[i] + (hb ? bias[n] : 0.0f);
                Y[mo * N + n] = P[5] ? Rz[mo * N + n] + y : y;
            }
        }
    }
}

// Y[M, N] = X W^T as fp16 (plain row order, no bias/residual). P as gemm_split.
template <int BM, int BN>
kernel void gemm_split_h(device half* Xh [[buffer(0)]], device half* Xl [[buffer(1)]],
                         device half* Wh [[buffer(2)]], device half* Wl [[buffer(3)]],
                         device half* Y [[buffer(4)]], constant long* P [[buffer(5)]],
                         uint2 tgid [[threadgroup_position_in_grid]]) {
    const int M = (int)P[0], N = (int)P[1], K = (int)P[2];
    auto tXh = mat(Xh, K, M); auto tXl = mat(Xl, K, M); auto tWh = mat(Wh, K, N); auto tWl = mat(Wl, K, N);
    constexpr auto d = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    const int m0 = tgid.y * BM, n0 = tgid.x * BN;
    auto xh = tXh.slice(0, m0); auto xl = tXl.slice(0, m0); auto wh = tWh.slice(0, n0); auto wl = tWl.slice(0, n0);
    auto c = op.template get_destination_cooperative_tensor<decltype(xh), decltype(wh), float>();
#pragma unroll
    for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0.0f;
    if (P[7]) { op.run(xl, wh, c); op.run(xh, wl, c); } op.run(xh, wh, c);
    auto y = op.template get_destination_cooperative_tensor<decltype(xh), decltype(wh), half>();
#pragma unroll
    for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) y[i] = half(c[i]);
    y.store(mat(Y, N, M).slice(n0, m0));
}
template [[host_name("gemm_split_h_64_64")]] kernel void gemm_split_h<64, 64>(device half*, device half*, device half*, device half*, device half*, constant long*, uint2);
template [[host_name("gemm_split_h_32_128")]] kernel void gemm_split_h<32, 128>(device half*, device half*, device half*, device half*, device half*, constant long*, uint2);

// H[M, F] = silu(X W1^T) * (X W2^T) with W = [W1; W2] ([2F, K]); output split. P: 0 M, 1 F, 2 K
template <int BM, int BN>
kernel void gemm_swiglu_split(device half* Xh [[buffer(0)]], device half* Xl [[buffer(1)]],
                              device half* Wh [[buffer(2)]], device half* Wl [[buffer(3)]],
                              device half* Hh [[buffer(4)]], device half* Hl [[buffer(5)]],
                              constant long* P [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    const int M = (int)P[0], F = (int)P[1], K = (int)P[2];
    auto tXh = mat(Xh, K, M); auto tXl = mat(Xl, K, M); auto tWh = mat(Wh, K, 2 * F); auto tWl = mat(Wl, K, 2 * F);
    constexpr auto d = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    const int m0 = tgid.y * BM, n0 = tgid.x * BN;
    auto xh = tXh.slice(0, m0); auto xl = tXl.slice(0, m0);
    auto w1h = tWh.slice(0, n0); auto w1l = tWl.slice(0, n0);
    auto w2h = tWh.slice(0, F + n0); auto w2l = tWl.slice(0, F + n0);
    auto c1 = op.template get_destination_cooperative_tensor<decltype(xh), decltype(w1h), float>();
    auto c2 = op.template get_destination_cooperative_tensor<decltype(xh), decltype(w1h), float>();
#pragma unroll
    for (uint16_t i = 0; i < c1.get_capacity(); ++i) if (c1.is_valid_element(i)) { c1[i] = 0.0f; c2[i] = 0.0f; }
    if (P[7]) { op.run(xl, w1h, c1); op.run(xh, w1l, c1); op.run(xl, w2h, c2); op.run(xh, w2l, c2); }
    op.run(xh, w1h, c1); op.run(xh, w2h, c2);
    auto yh = op.template get_destination_cooperative_tensor<decltype(xh), decltype(w1h), half>();
    auto yl = op.template get_destination_cooperative_tensor<decltype(xh), decltype(w1h), half>();
#pragma unroll
    for (uint16_t i = 0; i < c1.get_capacity(); ++i) {
        if (c1.is_valid_element(i)) {
            const float a = c1[i];
            const float y = (a / (1.0f + exp(-a))) * c2[i];
            const half h = half(y); yh[i] = h; yl[i] = half(y - float(h));
        }
    }
    yh.store(mat(Hh, F, M).slice(n0, m0));
    if (P[7]) yl.store(mat(Hl, F, M).slice(n0, m0));
}


// ---- triangle multiplication (fp32-accurate, split fp16) ----
// gate_in_cm: G[n, m] = (W_p[n] . x[m]) * sigmoid(W_g[n] . x[m]) * mask[m], n < F, written channel-major
// (n outer, m inner) as split halves. W = [W_p; W_g] is [2F, K]. P: 0 M(rows), 1 F, 2 K
template <int BW, int BX>
kernel void gate_in_cm(device half* Xh [[buffer(0)]], device half* Xl [[buffer(1)]],
                       device half* Wh [[buffer(2)]], device half* Wl [[buffer(3)]],
                       device half* Gh [[buffer(4)]], device half* Gl [[buffer(5)]],
                       device const float* mask [[buffer(6)]], constant long* P [[buffer(7)]],
                       uint2 tgid [[threadgroup_position_in_grid]]) {
    const int M = (int)P[0], F = (int)P[1], K = (int)P[2];
    auto tXh = mat(Xh, K, M); auto tXl = mat(Xl, K, M); auto tWh = mat(Wh, K, 2 * F); auto tWl = mat(Wl, K, 2 * F);
    constexpr auto d = matmul2d_descriptor(BW, BX, static_cast<int>(dynamic_extent), false, true, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    const int x0 = tgid.x * BX, w0 = tgid.y * BW;
    auto xh = tXh.slice(0, x0); auto xl = tXl.slice(0, x0);
    auto wph = tWh.slice(0, w0); auto wpl = tWl.slice(0, w0);
    auto wgh = tWh.slice(0, F + w0); auto wgl = tWl.slice(0, F + w0);
    auto cp = op.template get_destination_cooperative_tensor<decltype(wph), decltype(xh), float>();
    auto cg = op.template get_destination_cooperative_tensor<decltype(wph), decltype(xh), float>();
#pragma unroll
    for (uint16_t i = 0; i < cp.get_capacity(); ++i) if (cp.is_valid_element(i)) { cp[i] = 0.0f; cg[i] = 0.0f; }
    if (P[7]) { op.run(wpl, xh, cp); op.run(wph, xl, cp); op.run(wgl, xh, cg); op.run(wgh, xl, cg); }
    op.run(wph, xh, cp); op.run(wgh, xh, cg);
    auto yh = op.template get_destination_cooperative_tensor<decltype(wph), decltype(xh), half>();
    auto yl = op.template get_destination_cooperative_tensor<decltype(wph), decltype(xh), half>();
#pragma unroll
    for (uint16_t i = 0; i < cp.get_capacity(); ++i) {
        if (cp.is_valid_element(i)) {
            const int m = x0 + cp.get_multidimensional_index(i)[0];
            const float y = cp[i] * (1.0f / (1.0f + exp(-cg[i]))) * (m < M ? mask[m] : 0.0f);
            const half h = half(y); yh[i] = h; yl[i] = half(y - float(h));
        }
    }
    yh.store(mat(Gh, M, F).slice(x0, w0));
    if (P[7]) yl.store(mat(Gl, M, F).slice(x0, w0));
}

// contract: for channel c (grid z), C[c][i*N + j] = sum_k A_c . B_c with A = G[c], B = G[D + c] ([N*N] each).
// outgoing (TL=false, TR=true): A[i][k], B[j][k]. incoming (TL=true, TR=false): A[k][i], B[k][j]. P: 0 N, 1 D
template <bool TL, bool TR, int BI, int BJ>
kernel void tri_contract(device half* Gh [[buffer(0)]], device half* Gl [[buffer(1)]],
                         device float* C [[buffer(2)]], constant long* P [[buffer(3)]],
                         uint3 tgid [[threadgroup_position_in_grid]]) {
    const int N = (int)P[0], D = (int)P[1];
    const long NN = (long)N * N;
    device half* ah = Gh + tgid.z * NN; device half* al = Gl + tgid.z * NN;
    device half* bh = Gh + (D + tgid.z) * NN; device half* bl = Gl + (D + tgid.z) * NN;
    auto tAh = mat(ah, N, N); auto tAl = mat(al, N, N); auto tBh = mat(bh, N, N); auto tBl = mat(bl, N, N);
    constexpr auto d = matmul2d_descriptor(BI, BJ, static_cast<int>(dynamic_extent), TL, TR, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    const int i0 = tgid.y * BI, j0 = tgid.x * BJ;
    auto a_h = TL ? tAh.slice(i0, 0) : tAh.slice(0, i0); auto a_l = TL ? tAl.slice(i0, 0) : tAl.slice(0, i0);
    auto b_h = TR ? tBh.slice(0, j0) : tBh.slice(j0, 0); auto b_l = TR ? tBl.slice(0, j0) : tBl.slice(j0, 0);
    auto c = op.template get_destination_cooperative_tensor<decltype(a_h), decltype(b_h), float>();
#pragma unroll
    for (uint16_t i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0.0f;
    if (P[7]) { op.run(a_l, b_h, c); op.run(a_h, b_l, c); } op.run(a_h, b_h, c);
    // tensor-op store of the row-major [i][j] tile (bitwise equal to scalar stores, faster)
    c.store(tensor<device float, ext2, tensor_inline>(C + tgid.z * NN, ext2(N, N)).slice(j0, i0));
}
#define TC_INST(BI, BJ) \
template [[host_name("tri_contract_out_" #BI "_" #BJ)]] kernel void tri_contract<false, true, BI, BJ>(device half*, device half*, device float*, constant long*, uint3); \
template [[host_name("tri_contract_in_" #BI "_" #BJ)]] kernel void tri_contract<true, false, BI, BJ>(device half*, device half*, device float*, constant long*, uint3);
TC_INST(64, 64)
TC_INST(32, 128)

// LayerNorm of a channel-major fp32 [128][R] into row-major split [R][128]; 32 rows per threadgroup of 128.
kernel void ln_cm_split(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                        device const float* b [[buffer(2)]], device half* hi [[buffer(3)]],
                        device half* lo [[buffer(4)]], constant long* P [[buffer(5)]], constant float& eps [[buffer(6)]],
                        uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[128][33];
    const long R = P[0];
    const long r0 = (long)tg * 32;
    for (int e = 0; e < 32; ++e) {
        int idx = e * 128 + tid, c = idx >> 5, r = idx & 31;
        sh[c][r] = (r0 + r < R) ? x[(long)c * R + r0 + r] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int r = tid >> 2, q = tid & 3;
    float s = 0.0f;
    for (int c = q * 32; c < q * 32 + 32; ++c) s += sh[c][r];
    s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2);
    const float mean = s / 128.0f;
    float v = 0.0f;
    for (int c = q * 32; c < q * 32 + 32; ++c) { float d = sh[c][r] - mean; v += d * d; }
    v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2);
    const float rstd = rsqrt(v / 128.0f + eps);
    for (int c = q * 32; c < q * 32 + 32; ++c) sh[c][r] = (sh[c][r] - mean) * rstd;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = 0; e < 32; ++e) {
        int idx = e * 128 + tid, rr = idx >> 7, c = idx & 127;
        if (r0 + rr < R) {
            float y = sh[c][rr] * w[c] + b[c];
            half h = half(y); long o = (r0 + rr) * 128 + c; hi[o] = h; if (P[7]) lo[o] = half(y - float(h));
        }
    }
}

// gate_out: Y[m, n] = (A[m] . Wp[n]) * sigmoid(X[m] . Wg[n]); A, X split [M, K]; W = [Wp; Wg] ([2N, K]).
// P: 0 M, 1 N, 2 K, 3 add residual Rz
template <int BM, int BN>
kernel void gate_out(device half* Ah [[buffer(0)]], device half* Al [[buffer(1)]],
                     device half* Xh [[buffer(2)]], device half* Xl [[buffer(3)]],
                     device half* Wh [[buffer(4)]], device half* Wl [[buffer(5)]],
                     device float* Y [[buffer(6)]], constant long* P [[buffer(7)]],
                     device const float* Rz [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    const int M = (int)P[0], N = (int)P[1], K = (int)P[2];
    auto tAh = mat(Ah, K, M); auto tAl = mat(Al, K, M); auto tXh = mat(Xh, K, M); auto tXl = mat(Xl, K, M);
    auto tWh = mat(Wh, K, 2 * N); auto tWl = mat(Wl, K, 2 * N);
    constexpr auto d = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    const int m0 = tgid.y * BM, n0 = tgid.x * BN;
    auto ah = tAh.slice(0, m0); auto al = tAl.slice(0, m0); auto xh = tXh.slice(0, m0); auto xl = tXl.slice(0, m0);
    auto wph = tWh.slice(0, n0); auto wpl = tWl.slice(0, n0); auto wgh = tWh.slice(0, N + n0); auto wgl = tWl.slice(0, N + n0);
    auto cp = op.template get_destination_cooperative_tensor<decltype(ah), decltype(wph), float>();
    auto cg = op.template get_destination_cooperative_tensor<decltype(ah), decltype(wph), float>();
#pragma unroll
    for (uint16_t i = 0; i < cp.get_capacity(); ++i) if (cp.is_valid_element(i)) { cp[i] = 0.0f; cg[i] = 0.0f; }
    if (P[7]) { op.run(al, wph, cp); op.run(ah, wpl, cp); op.run(xl, wgh, cg); op.run(xh, wgl, cg); }
    op.run(ah, wph, cp); op.run(xh, wgh, cg);
#pragma unroll
    for (uint16_t i = 0; i < cp.get_capacity(); ++i)
        if (cp.is_valid_element(i)) cp[i] *= 1.0f / (1.0f + exp(-cg[i]));
    if (P[3]) {  // residual: reuse cg as the residual tile
        cg.load(tensor<device float, ext2, tensor_inline>((device float*)Rz, ext2(N, M)).slice(n0, m0));
#pragma unroll
        for (uint16_t i = 0; i < cp.get_capacity(); ++i) if (cp.is_valid_element(i)) cp[i] += cg[i];
    }
    cp.store(tensor<device float, ext2, tensor_inline>(Y, ext2(N, M)).slice(n0, m0));
}
template [[host_name("gate_in_cm_64_64")]] kernel void gate_in_cm<64, 64>(device half*, device half*, device half*, device half*, device half*, device half*, device const float*, constant long*, uint2);
template [[host_name("gate_in_cm_32_128")]] kernel void gate_in_cm<32, 128>(device half*, device half*, device half*, device half*, device half*, device half*, device const float*, constant long*, uint2);
template [[host_name("gate_out_64_64")]] kernel void gate_out<64, 64>(device half*, device half*, device half*, device half*, device half*, device half*, device float*, constant long*, device const float*, uint2);
template [[host_name("gate_out_32_128")]] kernel void gate_out<32, 128>(device half*, device half*, device half*, device half*, device half*, device half*, device float*, constant long*, device const float*, uint2);


// H = O * sigmoid(G) as split halves; O [R, C] contiguous, G rows with stride gs. P: 0 R, 1 C, 2 gs
kernel void gate_split(device const float* O [[buffer(0)]], device const float* G [[buffer(1)]],
                       device half* hi [[buffer(2)]], device half* lo [[buffer(3)]], constant long* P [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    const long C = P[1];
    if ((long)i >= P[0] * C) return;
    const long r = i / C, c = i - r * C;
    const float y = O[i] * (1.0f / (1.0f + exp(-G[r * P[2] + c])));
    half h = half(y); hi[i] = h; lo[i] = half(y - float(h));
}

#define INST(BM, BN) \
template [[host_name("gemm_split_" #BM "_" #BN)]] kernel void gemm_split<BM, BN>(device half*, device half*, device half*, device half*, device float*, device const float*, constant long*, device const float*, uint2); \
template [[host_name("gemm_swiglu_split_" #BM "_" #BN)]] kernel void gemm_swiglu_split<BM, BN>(device half*, device half*, device half*, device half*, device half*, device half*, constant long*, uint2);
INST(64, 64)
INST(64, 32)
INST(32, 64)
INST(128, 64)
INST(32, 128)

// ---------------------------------------------------------------------------------------------
// Triangle attention core on tensor ops, all intermediates in cooperative tensors (one simdgroup
// per 16 queries of one (b, i, h) row): S = Q K^T (fp16 operands, fp32 accumulate), log2-domain
// biases + online softmax in fp32 on the cooperative tensor (reduce_rows), P as fp16 left input,
// O += P V (fp32). Output sigmoid(g) * O as split fp16 (hi, optional lo), like tri_attn_gsplit.
// q,k,v,g: half [.., J, 32]; P (int64): 0 J, 1 H, 2 TJ, 3 I, 4..7 q strides (b,i,h,j), 8..11 k,
// 12..15 v, 16..19 out, 20..23 g, 24 write lo. tb: fp32 [B,H,J,TJ], mb: fp32 [B,I,TJ] (x log2 e);
// TJ % 32 == 0 and mb padded with -1e30 past J (no key bounds checks in the loop).
// ---------------------------------------------------------------------------------------------
constant constexpr int TC_BQ = 16, TC_BK = 32, TC_NSG = 4;
template <int TC_DH>
kernel void tri_attn_ct(device half* q [[buffer(0)]], device half* k [[buffer(1)]], device half* v [[buffer(2)]],
                        device const float* mb [[buffer(3)]], device const float* tb [[buffer(4)]],
                        device half* out [[buffer(5)]], constant long* P [[buffer(6)]], device half* g [[buffer(7)]],
                        device half* olo [[buffer(8)]],
                        uint3 tgp [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using ext1 = dextents<int32_t, 1>;
    threadgroup float xfer[TC_NSG][TC_BQ];
    const int J = (int)P[0], H = (int)P[1], TJ = (int)P[2], I = (int)P[3];
    const int ih = tgp.y, i = ih / H, h = ih - i * H, b = tgp.z;
    const int q0 = (tgp.x * TC_NSG + sg) * TC_BQ;
    if (q0 >= J) return;
    auto tQ = tensor<device half, ext2, tensor_inline>(q + b * P[4] + i * P[5] + h * P[6], ext2(TC_DH, J),
                                                       array<int32_t, 2>{1, (int)P[7]});
    auto tK = tensor<device half, ext2, tensor_inline>(k + b * P[8] + i * P[9] + h * P[10], ext2(TC_DH, J),
                                                       array<int32_t, 2>{1, (int)P[11]});
    auto tV = tensor<device half, ext2, tensor_inline>(v + b * P[12] + i * P[13] + h * P[14], ext2(TC_DH, J),
                                                       array<int32_t, 2>{1, (int)P[15]});
    constexpr auto dS = matmul2d_descriptor(TC_BQ, TC_BK, TC_DH, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(TC_BQ, TC_DH, TC_BK, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    auto qs = tQ.slice(0, q0);
    auto ks0 = tK.slice(0, 0);
    auto vs0 = tV.slice(0, 0);
    using PinT = decltype(opO.template get_left_input_cooperative_tensor<half, half, float>());
    auto cO = opO.template get_destination_cooperative_tensor<PinT, decltype(vs0), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cO.get_capacity(); ++e) if (cO.is_valid_element(e)) cO[e] = 0.0f;
    auto mI = opS.template get_row_reduction_destination_cooperative_tensor<decltype(qs), decltype(ks0), float>();
    auto lI = opS.template get_row_reduction_destination_cooperative_tensor<decltype(qs), decltype(ks0), float>();
    #pragma unroll
    for (uint16_t e = 0; e < mI.get_capacity(); ++e) if (mI.is_valid_element(e)) { mI[e] = -1.0e30f; lI[e] = 0.0f; }
    device float* mrow = (device float*)mb + ((long)b * I + i) * TJ;
    device float* trow = (device float*)tb + ((long)b * H + h) * (long)J * TJ + (long)q0 * TJ;
    threadgroup float* xf = xfer[sg];
    for (int k0 = 0; k0 < J; k0 += TC_BK) {
        auto ks = tK.slice(0, k0);
        auto cS = opS.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        opS.run(qs, ks, cS);
        auto cB = opS.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        cB.load(tensor<device float, ext2, tensor_inline>(trow + k0, ext2(TJ - k0, J - q0), array<int32_t, 2>{1, TJ}));
        auto cM = opS.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        cM.load(tensor<device float, ext2, tensor_inline>(mrow + k0, ext2(TJ - k0, J - q0), array<int32_t, 2>{1, 0}));
        #pragma unroll
        for (uint16_t e = 0; e < cS.get_capacity(); ++e)
            if (cS.is_valid_element(e)) cS[e] = fma(cS[e], 1.4426950408889634f, cM[e]) + cB[e];
        auto rmax = opS.template get_row_reduction_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        reduce_rows(cS, rmax, reduction_operation::max, -1.0e30f);
        auto fac = opS.template get_row_reduction_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        #pragma unroll
        for (uint16_t e = 0; e < rmax.get_capacity(); ++e) {
            if (rmax.is_valid_element(e)) {
                const float mn = max(mI[e], rmax[e]);
                fac[e] = exp2(mI[e] - mn);
                mI[e] = mn;
            }
        }
        auto cP = opS.template get_destination_cooperative_tensor<decltype(qs), decltype(ks), half>();
        #pragma unroll
        for (uint16_t e = 0; e < cS.get_capacity(); ++e) {
            if (cS.is_valid_element(e)) {
                const float p = exp2(cS[e] - *mI.map_iterator(cS.get_iterator(e)));
                cS[e] = p;
                cP[e] = half(p);
            }
        }
        auto rsum = opS.template get_row_reduction_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
        reduce_rows(cS, rsum, reduction_operation::sum, 0.0f);
        #pragma unroll
        for (uint16_t e = 0; e < lI.get_capacity(); ++e) if (lI.is_valid_element(e)) lI[e] = lI[e] * fac[e] + rsum[e];
        fac.store(tensor<threadgroup float, ext1, tensor_inline>(xf, ext1(TC_BQ)));  // row factor -> O layout
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t e = 0; e < cO.get_capacity(); ++e)
            if (cO.is_valid_element(e)) cO[e] *= xf[cO.get_multidimensional_index(e)[1]];
        auto pin = opO.template get_left_input_cooperative_tensor<half, half, float>(cP);
        auto vs = tV.slice(0, k0);
        opO.run(pin, vs, cO);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    lI.store(tensor<threadgroup float, ext1, tensor_inline>(xf, ext1(TC_BQ)));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const long ob = b * P[16] + i * P[17] + h * P[18], gb = b * P[20] + i * P[21] + h * P[22];
    #pragma unroll
    for (uint16_t e = 0; e < cO.get_capacity(); ++e) {
        if (cO.is_valid_element(e)) {
            auto idx = cO.get_multidimensional_index(e);
            const int d = idx[0], m = idx[1], qq = q0 + m;
            if (qq < J) {
                float o = cO[e] / xf[m];
                o /= 1.0f + exp(-float(g[gb + (long)qq * P[23] + d]));
                const long off = ob + (long)qq * P[19] + d;
                const half hv = half(o);
                out[off] = hv;
                if (P[24]) olo[off] = half(o - float(hv));
            }
        }
    }
}


#define TC_INST_ATT(NAME, DH) template [[host_name(NAME)]] kernel void tri_attn_ct<DH>( \
    device half*, device half*, device half*, device const float*, device const float*, device half*, \
    constant long*, device half*, device half*, uint3, ushort);
TC_INST_ATT("tri_attn_ct", 32)
TC_INST_ATT("tok_attn_ct_48", 48)

"""

_LIB = None
# Tiles (rows x cols per threadgroup, 4 simdgroups). Single-product mode uses 32 x 128: 10-30% faster on the
# pair-stack shapes and bitwise identical to 64 x 64 there (bench/kernels/split/sweep_split_tiles.py). The
# 3-product (fp32-accurate) mode keeps 64 x 64: other tiles change some results in the last fp32 bit.
CFG = {"gemm": (64, 64), "swiglu": (64, 64), "gemm_h": (64, 64), "gate_in": (64, 64), "gate_out": (64, 64), "contract": (64, 64)}
CFG_SINGLE = {k: (32, 128) for k in CFG}


def _cfg(kind: str) -> tuple:
    return (CFG_SINGLE if _p([])[7] == 0 else CFG)[kind]


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(_SRC)
    return _LIB


_OK = None


def available() -> bool:
    global _OK
    if _OK is None:
        try:
            _lib()
            _OK = True
        except Exception:  # noqa: BLE001
            _OK = False
    return _OK


def enabled() -> bool:
    return os.environ.get(ENV_VAR, "0").strip().lower() in ("1", "on", "true") and available()


def split(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    hi = torch.empty(x.shape, device=x.device, dtype=torch.float16)
    lo = torch.empty_like(hi)
    n = x.numel()
    _lib().split16(x, hi, lo, n, threads=(n, 1, 1), group_size=(256, 1, 1))
    return hi, lo


_WCACHE: dict = {}  # id(weight) -> (weakref, version, (hi, lo)); tensors cannot be dict keys


def split_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a (parameter) weight once per version."""
    try:
        version = w._version
    except RuntimeError:  # inference tensors have no version counter (never updated in place here)
        version = -1
    hit = _WCACHE.get(id(w))
    if hit is not None and hit[0]() is w and hit[1] == version:
        return hit[2]
    pair = split(w.detach())
    key = id(w)
    _WCACHE[key] = (weakref.ref(w, lambda _r, k=key: _WCACHE.pop(k, None)), version, pair)
    return pair


def ln_split_tri(x3: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, wt: torch.Tensor, jp: int):
    """ln_split of fp32 [A, B, 128] plus the triangle bias log2(e) * LN(x) Wt^T ([4, 128] fp32 weight) as the
    key-padded fp32 [1, 4, A, jp] tensor that tri_attention_gated_split takes as tri_bias_prepped."""
    A, Bn, D = x3.shape
    R = A * Bn
    hi = torch.empty((R, D), device=x3.device, dtype=torch.float16)
    lo = torch.empty_like(hi)
    tb = torch.zeros((1, 4, A, jp), device=x3.device, dtype=torch.float32)
    _lib().ln_split128_tri(x3, weight, bias, hi, lo, _p([D, x3.stride(0), x3.stride(1), Bn, A, jp]), float(eps),
                           wt, tb, threads=(((R + 7) // 8) * 256, 1, 1), group_size=(256, 1, 1))
    return hi, lo, tb


def ln_proj_heads(z: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, wp: torch.Tensor):
    """fp32 [1, A, B, 128] -> [1, H, A, B]: LayerNorm (affine) then a bias-free projection to H <= 32 heads,
    in one pass over z (the pair-bias ``proj_z`` of AttentionPairBias)."""
    _, A, Bn, D = z.shape
    H = wp.shape[0]
    x3 = z[0]
    out = torch.empty((1, H, A, Bn), device=z.device, dtype=torch.float32)
    _lib().ln_proj128(x3, weight, bias, wp, out, [D, x3.stride(0), x3.stride(1), Bn, A, H], float(eps),
                      threads=(((A * Bn + 7) // 8) * 256, 1, 1), group_size=(256, 1, 1))
    return out


LN_PROJ_ENV_VAR = "BOLTZ_MPS_LN_PROJ"  # fused pair-bias LayerNorm + head projection (default on)


def ln_proj_ok(z: torch.Tensor, H: int) -> bool:
    if os.environ.get(LN_PROJ_ENV_VAR, "1").strip().lower() in ("0", "off", "false"):
        return False
    return (z.dim() == 4 and z.shape[0] == 1 and z.dtype == torch.float32 and z.device.type == "mps"
            and H <= 32 and _ln128_ok(z[0]))


def _ln128_ok(x3: torch.Tensor) -> bool:
    return (x3.shape[-1] == 128 and x3.stride(-1) == 1 and x3.stride(0) % 4 == 0 and x3.stride(1) % 4 == 0
            and x3.storage_offset() % 4 == 0)


def ln_split(x2: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float):
    """LayerNorm rows of fp32 [R, D] or [A, B, D] (unit stride on D, D <= 512) into row-major (hi, lo)."""
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    if x2.dim() == 2:
        x2 = x2.unsqueeze(0)
    A, Bn, D = x2.shape
    R = A * Bn
    hi = torch.empty((R, D), device=x2.device, dtype=torch.float16)
    lo = torch.empty_like(hi)
    if D == 128 and x2.stride(0) % 4 == 0 and x2.stride(1) % 4 == 0 and x2.storage_offset() % 4 == 0:
        _lib().ln_split128(x2, weight, bias, hi, lo, _p([D, x2.stride(0), x2.stride(1), Bn, A]), float(eps),
                           threads=(((R + 7) // 8) * 256, 1, 1), group_size=(256, 1, 1))
    else:
        _lib().ln_split(x2, weight, bias, hi, lo, _p([D, x2.stride(0), x2.stride(1), Bn]), float(eps),
                        threads=(R * 128, 1, 1), group_size=(128, 1, 1))
    return hi, lo


def _grid(M, N, bm, bn):  # noqa: ANN001, ANN202, N803
    return dict(threads=(((N + bn - 1) // bn) * 128, (M + bm - 1) // bm, 1), group_size=(128, 1, 1))


def gemm(xs, ws, bias=None, cfg=None, row_transpose=0, residual=None):  # noqa: ANN001, ANN201
    """fp32 [M, N] = (residual +) X W^T (+ bias). row_transpose=T > 0: rows are a T x T grid written transposed.

    residual: contiguous fp32 [M, N] (in output row order) added in the epilogue.
    """
    xh, xl = xs
    wh, wl = ws
    M, K = xh.shape
    N = wh.shape[0]
    bm, bn = cfg or _cfg("gemm")
    y = torch.empty((M, N), device=xh.device, dtype=torch.float32)
    getattr(_lib(), f"gemm_split_{bm}_{bn}")(
        xh, xl, wh, wl, y, bias if bias is not None else y,
        _p([M, N, K, int(bias is not None), int(row_transpose), int(residual is not None)]),
        residual if residual is not None else y, **_grid(M, N, bm, bn)
    )
    return y


def gemm_h(xs, ws):  # noqa: ANN001, ANN201
    """fp16 [M, N] = X W^T (split operands, fp32 accumulation, one final rounding to fp16)."""
    xh, xl = xs
    wh, wl = ws
    M, K = xh.shape
    N = wh.shape[0]
    y = torch.empty((M, N), device=xh.device, dtype=torch.float16)
    bm, bn = _cfg("gemm_h")
    getattr(_lib(), f"gemm_split_h_{bm}_{bn}")(xh, xl, wh, wl, y, _p([M, N, K]), **_grid(M, N, bm, bn))
    return y


# fp16 q/k/v/g into the triangle attention core (softmax and accumulation stay fp32). Default on only in
# single-product mode (BOLTZ_MPS_SPLIT_TERMS=1), whose fp16 GEMM operands already dominate the error
# (5.98e-4 -> 6.06e-4 rel at N=274); BOLTZ_MPS_ATTN_HALF=0 turns it off, =f16 also uses fp16 simdgroup matrices.
ATTN_HALF_ENV_VAR = "BOLTZ_MPS_ATTN_HALF"


def _attn_half() -> str:
    """'' (off), 'f32' (fp16 inputs, fp32 simdgroup matrices) or 'f16' (fp16 matrices too)."""
    default = "f32" if _p([])[7] == 0 else "0"
    v = os.environ.get(ATTN_HALF_ENV_VAR, default).strip().lower()
    return {"1": "f32", "f32": "f32", "f16": "f16"}.get(v, "")


# Triangle attention core on tensor ops with cooperative-tensor softmax (tri_attn_ct; fp16 S/P operands,
# fp32 softmax and accumulation). Only with fp16 attention inputs (_attn_half() == "f32"); default on there,
# BOLTZ_MPS_ATTN_TC=0 turns it off.
ATTN_TC_ENV_VAR = "BOLTZ_MPS_ATTN_TC"
_MASK_CACHE: list = [None, {}]  # [weakref to the last pair mask, {(starting, inf, tj, version): mask bias}]


def _attn_tc() -> bool:
    return os.environ.get(ATTN_TC_ENV_VAR, "1").strip().lower() not in ("0", "off", "false")


def _tc_mask_bias(mask: torch.Tensor, starting: bool, inf: float, tj: int) -> torch.Tensor:
    """fp32 [B, I, tj] = log2(e) * inf * (mask - 1) in the attention's row/key order, -1e30 past J.

    The pair mask is the same tensor for every pairformer layer, so the last one's biases are cached.
    """
    ref = _MASK_CACHE[0]
    if ref is None or ref() is not mask:
        _MASK_CACHE[0], _MASK_CACHE[1] = weakref.ref(mask), {}
    key = (starting, float(inf), tj, -1 if mask.is_inference() else mask._version)
    hit = _MASK_CACHE[1].get(key)
    if hit is not None:
        return hit
    mv = mask if starting else mask.transpose(-1, -2)
    B, I, J = mv.shape
    mb = torch.full((B, I, tj), -1.0e30, device=mask.device, dtype=torch.float32)
    mb[..., :J] = (mv.float() - 1.0) * (inf * 1.4426950408889634)
    _MASK_CACHE[1][key] = mb
    return mb


def tri_attention_ct(q, k, v, g, mb, tb, transpose_out=False, write_lo=False):  # noqa: ANN001, ANN201
    """sigmoid(g) * attention for fp16 q/k/v/g [B, I, H, J, 32] as split fp16 (hi, lo) [B, I, J, H*32]."""
    B, I, H, J, D = q.shape
    TJ = tb.shape[-1]
    assert D == 32 and TJ % 32 == 0 and TJ >= J and mb.shape == (B, I, TJ) and tb.shape == (B, H, J, TJ)
    hi = torch.empty((B, I, J, H, D), device=q.device, dtype=torch.float16)
    lo = torch.empty_like(hi) if write_lo else hi
    hv = (hi.transpose(1, 2) if transpose_out else hi).transpose(-2, -3)
    s4 = lambda t: list(t.stride()[:4])  # noqa: E731
    P = [J, H, TJ, I] + s4(q) + s4(k) + s4(v) + s4(hv) + s4(g) + [int(write_lo)]
    per = 16 * 4
    _lib().tri_attn_ct(q, k, v, mb, tb, hi, P, g, lo, threads=(((J + per - 1) // per) * 128, I * H, B),
                       group_size=(128, 1, 1))
    return hi.view(B, I, J, H * D), lo.view(B, I, J, H * D)


TOK_TC_ENV_VAR = "BOLTZ_MPS_TOK_TC"  # tensor-op token attention for fp16 q/k/v/g (default on)


def token_attention_ct_ok(dtype: torch.dtype, head_dim: int, tb: torch.Tensor) -> bool:
    return (dtype == torch.float16 and head_dim == 48 and tb.device.type == "mps" and tb.shape[-1] % 32 == 0
            and os.environ.get(TOK_TC_ENV_VAR, "1").strip().lower() not in ("0", "off", "false") and available())


def token_attention_ct(q, k, v, g, mb, tb):  # noqa: ANN001, ANN201
    """mps_kernel.token_attention for fp16 [B, N, H, 48] q/k/v/g on tensor ops (mb padded with -1e30 past N)."""
    B, N, H, D = q.shape
    Np = tb.shape[-1]
    out = torch.empty((B, N, H, D), device=q.device, dtype=torch.float16)
    s4 = lambda t: [t.stride(0), 0, t.stride(2), t.stride(1)]  # noqa: E731  (b, i, h, j)
    P = [N, H, Np, 1] + s4(q) + s4(k) + s4(v) + s4(out) + s4(g) + [0]
    _lib().tok_attn_ct_48(q, k, v, mb, tb, out, P, g, out, threads=(((N + 63) // 64) * 128, H, B),
                          group_size=(128, 1, 1))
    return out


def gemm_swiglu(xs, ws, cfg=None):  # noqa: ANN001, ANN201
    xh, xl = xs
    wh, wl = ws
    M, K = xh.shape
    F = wh.shape[0] // 2
    bm, bn = cfg or _cfg("swiglu")
    hh = torch.empty((M, F), device=xh.device, dtype=torch.float16)
    hl = torch.empty_like(hh)
    getattr(_lib(), f"gemm_swiglu_split_{bm}_{bn}")(xh, xl, wh, wl, hh, hl, _p([M, F, K]), **_grid(M, F, bm, bn))
    return hh, hl


@torch.compiler.disable
def transition(x, norm_w, norm_b, eps, w12, w3):  # noqa: ANN001, ANN201
    """Boltz Transition: fc3(silu(fc1(LN(x))) * fc2(LN(x))) with split-fp16 GEMMs; fp32 in/out."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    xs = ln_split(x2, norm_w, norm_b, eps)
    hs = gemm_swiglu(xs, split_weight(w12))
    y = gemm(hs, split_weight(w3))
    return y.view(*shape[:-1], w3.shape[0])


def _split_cat(module, names):  # noqa: ANN001, ANN202
    """Split-cached concatenation of a module's Linear weights, keyed on their versions."""
    ws = [getattr(module, n).weight for n in names]
    key = tuple(w._version for w in ws) + tuple(id(w) for w in ws)
    cache = module.__dict__.setdefault("_split_cat_cache", {})
    hit = cache.get(names)
    if hit is None or hit[0] != key:
        hit = (key, split(torch.cat([w.detach() for w in ws], 0)))
        cache[names] = hit
    return hit[1]


@torch.compiler.disable
def triangle_mult(module, x, mask, outgoing: bool, residual: bool = False):  # noqa: ANN001, ANN201
    """Boltz triangle multiplication (B=1, D=128), fp32-accurate via split-fp16 tensor ops.

    residual=True returns x + update (the Pairformer residual step) from the output epilogue.
    """
    B, N, N2, D = x.shape
    assert B == 1 and N == N2 and D == 128
    R = N * N
    x2 = x.reshape(R, D)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    lib = _lib()
    xs = ln_split(x2, module.norm_in.weight, module.norm_in.bias, module.norm_in.eps)
    win = _split_cat(module, ("p_in", "g_in"))
    F = 2 * D
    gh = torch.empty((F, R), device=x.device, dtype=torch.float16)
    gl = torch.empty_like(gh)
    m = mask.reshape(R).to(torch.float32).contiguous()
    bw, bx = _cfg("gate_in")
    getattr(lib, f"gate_in_cm_{bw}_{bx}")(xs[0], xs[1], win[0], win[1], gh, gl, m, _p([R, F, D]),
                                          threads=(((R + bx - 1) // bx) * 128, (F + bw - 1) // bw, 1), group_size=(128, 1, 1))
    c = torch.empty((D, R), device=x.device, dtype=torch.float32)
    bi, bj = _cfg("contract")
    fn = getattr(lib, f"tri_contract_{'out' if outgoing else 'in'}_{bi}_{bj}")
    fn(gh, gl, c, _p([N, D]), threads=(((N + bj - 1) // bj) * 128, (N + bi - 1) // bi, D), group_size=(128, 1, 1))
    hs_h = torch.empty((R, D), device=x.device, dtype=torch.float16)
    hs_l = torch.empty_like(hs_h)
    lib.ln_cm_split(c, module.norm_out.weight, module.norm_out.bias, hs_h, hs_l, _p([R]), float(module.norm_out.eps),
                    threads=(((R + 31) // 32) * 128, 1, 1), group_size=(128, 1, 1))
    wout = _split_cat(module, ("p_out", "g_out"))
    y = torch.empty((R, D), device=x.device, dtype=torch.float32)
    bm, bn = _cfg("gate_out")
    getattr(lib, f"gate_out_{bm}_{bn}")(hs_h, hs_l, xs[0], xs[1], wout[0], wout[1], y, _p([R, D, D, int(residual)]),
                                        x2 if residual else y, **_grid(R, D, bm, bn))
    return y.view(B, N, N, D)


@torch.compiler.disable
def triangle_attention(module, x, mask, residual: bool = False):  # noqa: ANN001, ANN201
    """Boltz TriangleAttention (B=1, C=128, 4 heads x 32) with split-fp16 projections; fp32 core kernel."""
    from boltz.model.layers.triangular_attention import mps_kernel

    B, N, _, C = x.shape
    R = N * N
    mha = module.mha
    H, Dh = mha.no_heads, mha.c_hidden
    if mask is None:
        mask = x.new_ones(x.shape[:-1])
    xv, mv = (x, mask) if module.starting else (x.transpose(-2, -3), mask.transpose(-1, -2))
    ln = module.layer_norm
    key = ("tri_att",) + tuple(
        (id(w), w._version)
        for w in (mha.linear_q.weight, mha.linear_k.weight, mha.linear_v.weight, mha.linear_g.weight, module.linear.weight)
    )
    hit = module.__dict__.get("_split_att_cache")
    if hit is None or hit[0] != key:
        wqkvg = [mha.linear_q.weight / math.sqrt(Dh), mha.linear_k.weight, mha.linear_v.weight, mha.linear_g.weight]
        w = torch.cat([*wqkvg, module.linear.weight], 0).detach()
        hit = (key, split(w), split(mha.linear_o.weight.detach()), split(torch.cat(wqkvg, 0).detach()),
               module.linear.weight.detach().float().contiguous())
        module.__dict__["_split_att_cache"] = hit
    _, win, wo, win4, wtri = hit
    HD = H * Dh
    x3 = xv[0]
    half_mt = _attn_half() if H == 4 and _ln128_ok(x3) else ""
    tc = half_mt == "f32" and Dh == 32 and _attn_tc()
    if H == 4 and _ln128_ok(x3):  # triangle bias from the LayerNorm kernel; q/k/v/g GEMM exactly 4 * 128 wide
        jp = (N + 31) // 32 * 32 if tc else mps_kernel.key_pad(N)
        xh, xl, tb = ln_split_tri(x3, ln.weight, ln.bias, ln.eps, wtri, jp)
        y = gemm_h((xh, xl), win4) if half_mt else gemm((xh, xl), win4)  # [R, 4 * HD]
        tri_bias, tb_prepped = None, tb
    else:
        xs = ln_split(x3, ln.weight, ln.bias, ln.eps)
        y = gemm(xs, win)  # [R, 4 * HD + H]
        tri_bias, tb_prepped = y.view(B, N, N, -1)[..., 4 * HD:].permute(0, 3, 1, 2).unsqueeze(1), None
    y5 = y.view(B, N, N, -1)
    q, k, v, g = (y5[..., i * HD:(i + 1) * HD].unflatten(-1, (H, Dh)).transpose(-2, -3) for i in range(4))
    if tc:
        mb = _tc_mask_bias(mask, module.starting, module.inf, tb_prepped.shape[-1])
        hh, hl = tri_attention_ct(q, k, v, g, mb, tb_prepped, transpose_out=not module.starting,
                                  write_lo=_p([])[7] == 1)
    else:
        mask_bias = module.inf * (mv[..., :, None, None, :] - 1)
        hh, hl = mps_kernel.tri_attention_gated_split(
            q, k, v, g, mask_bias, tri_bias, transpose_out=not module.starting, write_lo=_p([])[7] == 1,
            tri_bias_prepped=tb_prepped, half_mt=half_mt or "f32",
        )
    hh, hl = hh.view(R, HD), hl.view(R, HD)
    res = None
    if residual:
        res = x.reshape(R, C)
        if not res.is_contiguous():
            res = res.contiguous()
    out = gemm((hh, hl), wo, residual=res)
    return out.view(B, N, N, C)


def linear(x: torch.Tensor, w: torch.Tensor, b=None) -> torch.Tensor:  # noqa: ANN001
    """fp32-accurate F.linear(x, w, b) for fp32 MPS tensors (weights split once and cached)."""
    shape = x.shape
    y = gemm(split(x.reshape(-1, shape[-1])), split_weight(w), b)
    return y.view(*shape[:-1], w.shape[0])
