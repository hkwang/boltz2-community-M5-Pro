"""Fused triangle attention for Apple-Silicon GPUs (MPS), via torch.mps.compile_shader.

Drop-in for boltz.model.layers.triangular_attention.primitives._attention(q, k, v, [mask_bias, tri_bias])
on MPS. Enabled by default on MPS (it matches the PyTorch path to ~1e-7 in fp32);
set BOLTZ_MPS_TRIATTN_KERNEL=0 to use the PyTorch path instead.

    out[b,i,h,q,:] = softmax_k( (q.k + mask_bias[b,i,0,0,k]) + tri_bias[b,0,h,q,k] ) @ v

Design (see experiments/ for the variants that lost):
  * grid = (ceil(J / BQ) query blocks, I*H, B); one threadgroup = NSG simdgroups, each simdgroup owns
    8 query rows (BQ = 8*NSG; default NSG=4 -> 32 queries, 128 threads).
  * Q tile staged once through threadgroup memory into 4 simdgroup 8x8 fragments (D=32).
  * Keys streamed in blocks of BK=16: K (stored transposed, [d][key]) and V ([key][d]) tiles in
    threadgroup memory, filled with 16-byte vector loads straight from the strided (non-contiguous)
    [B,I,H,J,D] views. The next block's K/V, tri-bias and mask values are prefetched into registers
    before the current block is computed (software pipelining).
  * S = Q K^T and O += P V with simdgroup_multiply_accumulate (fp32 accumulators). Online softmax on the
    fragments directly (lane layout of simdgroup_matrix::thread_elements(), row reductions via two
    simd_shuffle_xor), exp2 with log2(e) folded into the biases.
  * Biases: a tiny prep kernel writes tri_bias as fp32 [B,H,J,Jp] and mask_bias as fp32 [B,I,Jp]
    (padded key stride, pre-multiplied by log2 e). tri_bias is shared by every i so it stays
    cache-resident; each lane reads its two adjacent scores' bias values with one 8-byte load.
  * Output written directly in [B,I,J,H,D] memory order and returned as a [B,I,H,J,D] view (exactly what
    Attention.forward does next: o.transpose(-2,-3)); pass out_layout="hj" for a contiguous result.
  * Inputs fp32 / fp16 / bf16; for half types the matrix ops run in the input type, softmax statistics
    and all accumulation are fp32.
"""
from __future__ import annotations

import os

import torch

D_HEAD = 32
_LOG2E = 1.4426950408889634

_SRC = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define NEG_BIG (-1.0e30f)

// ---------------------------------------------------------------------------------------------
// Bias prep: out[((b*H2 + h)*R + r)*Jp + c] = c < J ? scale * src[b*sb + h*sh + r*sr + c*sc] : 0
// params: 0 J, 1 Jp, 2 H2, 3 R, 4 sb, 5 sh, 6 sr, 7 sc
// ---------------------------------------------------------------------------------------------
template <typename T>
kernel void bias_prep(device const T* src [[buffer(0)]],
                      device float* dst [[buffer(1)]],
                      constant long* P [[buffer(2)]],
                      constant float& scale [[buffer(3)]],
                      uint3 gid [[thread_position_in_grid]])
{
    const int J = (int)P[0], Jp = (int)P[1], H2 = (int)P[2], R = (int)P[3];
    const int c = gid.x, r = gid.y;
    if (c >= Jp || r >= H2 * R) return;
    const int h = r / R, rr = r - h * R;
    const long b = gid.z;
    float x = 0.0f;
    if (c < J) x = scale * float(src[b * P[4] + h * P[5] + rr * P[6] + c * P[7]]);
    dst[((b * H2 + h) * R + rr) * (long)Jp + c] = x;
}
template [[host_name("bias_prep_f32")]] kernel void bias_prep<float>(device const float*, device float*, constant long*, constant float&, uint3);
template [[host_name("bias_prep_f16")]] kernel void bias_prep<half>(device const half*, device float*, constant long*, constant float&, uint3);
template [[host_name("bias_prep_bf16")]] kernel void bias_prep<bfloat>(device const bfloat*, device float*, constant long*, constant float&, uint3);

// ---------------------------------------------------------------------------------------------
// Main kernel.
// P (int64): 0 J, 1 H, 2 TJ (padded key stride of tri/mask), 3 I,
//            4..7 q strides (b,i,h,j), 8..11 k, 12..15 v, 16..19 out   [unit stride on d]
// tb: fp32 [B,H,J,TJ] (x log2 e), mb: fp32 [B,I,TJ] (x log2 e)
// ---------------------------------------------------------------------------------------------
template <typename T, typename MT, int NSG, int BK, bool DB, int D = 32, bool GATE = false, bool SPLIT = false>
kernel void tri_attn(
    device const T* q [[buffer(0)]],
    device const T* k [[buffer(1)]],
    device const T* v [[buffer(2)]],
    device const float* mb [[buffer(3)]],
    device const float* tb [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant long* P [[buffer(6)]],
    device const T* g [[buffer(7)]],
    device half* olo [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort tid [[thread_index_in_threadgroup]])
{
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int NC = D / 8;                 // 8-wide column fragments per head
    constexpr int NT = NSG * 32;
    constexpr int BQ = NSG * 8;
    constexpr int PAD = 16 / sizeof(MT);
    constexpr int LD = D + PAD;               // V tile  [key][d]
    constexpr int LDT = BK + PAD;             // K tile  [d][key]  (transposed)
    constexpr int NKT = BK / 8;
    constexpr int KSZ = D * LDT;
    constexpr int KVSZ = KSZ + BK * LD;
    constexpr int NBUF = DB ? 2 : 1;
    constexpr int SMEM = (BQ * LD > NBUF * KVSZ) ? BQ * LD : NBUF * KVSZ;
    constexpr int NV4 = BK * D / 4;           // 4-vectors per K (or V) tile
    constexpr int NPT = (NV4 + NT - 1) / NT;  // 4-vectors per thread per tile

    threadgroup MT smem[SMEM];

    const int J = (int)P[0];
    const int H = (int)P[1];
    const int TJ = (int)P[2];
    const int I = (int)P[3];
    const int ih = tgp.y;
    const int i = ih / H;
    const int h = ih - i * H;
    const int b = tgp.z;
    const int q0 = tgp.x * BQ;
    const int r0 = q0 + sg * 8;               // first query row of this simdgroup

    device const T* qp = q + b * P[4] + i * P[5] + h * P[6];
    device const T* kp = k + b * P[8] + i * P[9] + h * P[10];
    device const T* vp = v + b * P[12] + i * P[13] + h * P[14];
    device T* op = out + b * P[16] + i * P[17] + h * P[18];
    device const float* mp = mb + ((long)b * I + i) * TJ;
    device const float* tp = tb + ((long)b * H + h) * (long)J * TJ;
    const int sqj = (int)P[7], skj = (int)P[11], svj = (int)P[15], soj = (int)P[19];

    // ---- Q tile -> fragments (rows past J are clamped; their results are never stored) ----
    for (int e = tid; e < BQ * D / 4; e += NT) {
        int r = e / (D / 4), c = (e % (D / 4)) * 4;
        int qr = min(q0 + r, J - 1);
        vec<T, 4> x = *(device const vec<T, 4>*)(qp + qr * sqj + c);
#pragma unroll
        for (int u = 0; u < 4; ++u) smem[r * LD + c + u] = MT(x[u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // simdgroup 8x8 fragment layout: lane holds elements (fm, fn) and (fm, fn+1)
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;

    simdgroup_matrix<MT, 8, 8> Qf[NC];
    simdgroup_float8x8 O[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        simdgroup_load(Qf[c], smem + (sg * 8) * LD + c * 8, LD);
        O[c] = simdgroup_float8x8(0.0f);
    }
    float m_i = NEG_BIG, l_i = 0.0f;
    const int row = r0 + fm;
    device const float* trow = tp + min(row, J - 1) * TJ + fn;

    // ---- register prefetch of the next key block ----
    vec<T, 4> xk[NPT], xv[NPT];
    float2 tv[NKT], mc[NKT];
    auto fetch = [&](int kb) {
#pragma unroll
        for (int n = 0; n < NPT; ++n) {
            int e = tid + n * NT;
            if (NV4 % NT == 0 || e < NV4) {
                int r = e / (D / 4), c = (e % (D / 4)) * 4;
                int kr = min(kb + r, J - 1);       // clamped keys get score NEG_BIG below
                xk[n] = *(device const vec<T, 4>*)(kp + kr * skj + c);
                xv[n] = *(device const vec<T, 4>*)(vp + kr * svj + c);
            }
        }
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) {
            tv[kt] = *(device const float2*)(trow + kb + kt * 8);
            mc[kt] = *(device const float2*)(mp + kb + kt * 8 + fn);
        }
    };
    auto stash = [&](threadgroup MT* buf) {
        threadgroup MT* Ks = buf;
        threadgroup MT* Vs = buf + KSZ;
#pragma unroll
        for (int n = 0; n < NPT; ++n) {
            int e = tid + n * NT;
            if (NV4 % NT == 0 || e < NV4) {
                int r = e / (D / 4), c = (e % (D / 4)) * 4;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    Ks[(c + u) * LDT + r] = MT(xk[n][u]);
                    Vs[r * LD + c + u] = MT(xv[n][u]);
                }
            }
        }
    };

    fetch(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);   // Q staging area is reused for K/V
    stash(smem);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int it = 0;
    for (int k0 = 0; k0 < J; k0 += BK, ++it) {
        threadgroup MT* buf = smem + (DB ? (it & 1) * KVSZ : 0);
        threadgroup MT* Ks = buf;
        threadgroup MT* Vs = buf + KSZ;
        const bool full = (k0 + BK) <= J;
        float2 tcur[NKT], mcur[NKT];
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt) { tcur[kt] = tv[kt]; mcur[kt] = mc[kt]; }
        const bool more = (k0 + BK) < J;
        if (more) fetch(k0 + BK);

        {   // (skipping idle simdgroups / tail tiles with branches measured slower; not done)
            simdgroup_float8x8 S[NKT];
#pragma unroll
            for (int kt = 0; kt < NKT; ++kt) {
                S[kt] = simdgroup_float8x8(0.0f);
                {
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        simdgroup_matrix<MT, 8, 8> Kt;
                        simdgroup_load(Kt, Ks + c * 8 * LDT + kt * 8, LDT);
                        simdgroup_multiply_accumulate(S[kt], Qf[c], Kt, S[kt]);
                    }
                }
            }
            float rmax = NEG_BIG;
#pragma unroll
            for (int kt = 0; kt < NKT; ++kt) {
                thread auto& e = S[kt].thread_elements();
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    // log2(e) * ((qk + mask) + tri), with the biases pre-scaled by log2(e)
                    float s = fma(e[jj], LOG2E, mcur[kt][jj]) + tcur[kt][jj];
                    if (!full && (k0 + kt * 8 + fn + jj) >= J) s = NEG_BIG;
                    e[jj] = s;
                    rmax = max(rmax, s);
                }
            }
            rmax = max(rmax, simd_shuffle_xor(rmax, 1));
            rmax = max(rmax, simd_shuffle_xor(rmax, 8));
            const float m_new = max(m_i, rmax);
            const float fac = exp2(m_i - m_new);
            float rsum = 0.0f;
            simdgroup_matrix<MT, 8, 8> Pm[NKT];
#pragma unroll
            for (int kt = 0; kt < NKT; ++kt) {
                thread auto& e = S[kt].thread_elements();
                thread auto& pe = Pm[kt].thread_elements();
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    float p = exp2(e[jj] - m_new);
                    rsum += p;
                    pe[jj] = MT(p);
                }
            }
            rsum += simd_shuffle_xor(rsum, 1);
            rsum += simd_shuffle_xor(rsum, 8);
            l_i = l_i * fac + rsum;
            m_i = m_new;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                thread auto& oe = O[c].thread_elements();
                oe[0] *= fac;
                oe[1] *= fac;
            }
#pragma unroll
            for (int kt = 0; kt < NKT; ++kt) {
                {
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        simdgroup_matrix<MT, 8, 8> Vt;
                        simdgroup_load(Vt, Vs + kt * 8 * LD + c * 8, LD);
                        simdgroup_multiply_accumulate(O[c], Pm[kt], Vt, O[c]);
                    }
                }
            }
        }
        if (DB) {
            if (more) stash(smem + ((it + 1) & 1) * KVSZ);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (more) {
                stash(smem);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (row < J) {
        const float inv = 1.0f / l_i;
        device T* orow = op + row * soj + fn;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            thread auto& oe = O[c].thread_elements();
            float o0 = oe[0] * inv, o1 = oe[1] * inv;
            if (GATE) {  // out *= sigmoid(g), g strided like q: P[20..23] (b,i,h,j)
                device const T* gp = g + b * P[20] + i * P[21] + h * P[22] + row * P[23] + fn + c * 8;
                o0 /= 1.0f + exp(-float(gp[0]));
                o1 /= 1.0f + exp(-float(gp[1]));
            }
            if (SPLIT) {  // fp32-accurate split-fp16 output: hi into out (as half, same element strides), lo into olo
                const long off = (orow - out) + c * 8;
                const half h0 = half(o0), h1 = half(o1);
                *(device half2*)((device half*)out + off) = half2(h0, h1);
                if (P[24]) *(device half2*)(olo + off) = half2(half(o0 - float(h0)), half(o1 - float(h1)));
            } else {
                *(device vec<T, 2>*)(orow + c * 8) = vec<T, 2>(T(o0), T(o1));
            }
        }
    }
}

#define INST(TN, T, MTN, MT, NSG, BK, DB) \
template [[host_name("tri_attn_" TN "_" MTN "_" #NSG "_" #BK "_" #DB)]] \
kernel void tri_attn<T, MT, NSG, BK, DB>( \
    device const T*, device const T*, device const T*, device const float*, device const float*, \
    device T*, constant long*, device const T*, device half*, uint3, ushort, ushort, ushort);

// Token (single-row) attention with head dim 48 and a fused sigmoid output gate.
#define INST_TOK(TN, T, MTN, MT, D) INST_TOKC(TN, T, MTN, MT, D, 4, 16) INST_TOKC(TN, T, MTN, MT, D, 2, 16) \
    INST_TOKC(TN, T, MTN, MT, D, 1, 16) INST_TOKC(TN, T, MTN, MT, D, 2, 32) INST_TOKC(TN, T, MTN, MT, D, 4, 32)
#define INST_TOKC(TN, T, MTN, MT, D, NSG, BK) \
template [[host_name("tok_attn_" TN "_" MTN "_" #D "_" #NSG "_" #BK)]] \
kernel void tri_attn<T, MT, NSG, BK, false, D, true>( \
    device const T*, device const T*, device const T*, device const float*, device const float*, \
    device T*, constant long*, device const T*, device half*, uint3, ushort, ushort, ushort);

#define INST_CFGS(TN, T, MTN, MT) \
INST(TN, T, MTN, MT, 4, 16, 0) \
INST(TN, T, MTN, MT, 4, 16, 1) \
INST(TN, T, MTN, MT, 2, 16, 0) \
INST(TN, T, MTN, MT, 8, 16, 0) \
INST(TN, T, MTN, MT, 4, 8, 0) \
INST(TN, T, MTN, MT, 4, 32, 0)

INST_CFGS("f32", float, "f32", float)
INST_CFGS("bf16", bfloat, "bf16", bfloat)
INST_CFGS("f16", half, "f16", half)
INST("bf16", bfloat, "f32", float, 4, 16, 0)
INST("f16", half, "f32", float, 4, 16, 0)
INST_TOK("f16", half, "f32", float, 48)
INST_TOK("f16", half, "f16", half, 48)
INST_TOK("f32", float, "f32", float, 48)
INST_TOK("bf16", bfloat, "f32", float, 48)
// Triangle attention with fused sigmoid gate and split-fp16 output (for the split-GEMM output projection)
template [[host_name("tri_attn_gsplit_f32")]] kernel void tri_attn<float, float, 4, 16, false, 32, true, true>(
    device const float*, device const float*, device const float*, device const float*, device const float*,
    device float*, constant long*, device const float*, device half*, uint3, ushort, ushort, ushort);
// fp16 q/k/v/g inputs (BOLTZ_MPS_ATTN_HALF): fp32 or fp16 simdgroup matrices, fp32 softmax and accumulation
template [[host_name("tri_attn_gsplit_f16_f32")]] kernel void tri_attn<half, float, 4, 16, false, 32, true, true>(
    device const half*, device const half*, device const half*, device const float*, device const float*,
    device half*, constant long*, device const half*, device half*, uint3, ushort, ushort, ushort);
template [[host_name("tri_attn_gsplit_f16_f16")]] kernel void tri_attn<half, half, 4, 16, false, 32, true, true>(
    device const half*, device const half*, device const half*, device const float*, device const float*,
    device half*, constant long*, device const half*, device half*, uint3, ushort, ushort, ushort);
"""

_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(_SRC)
    return _LIB


_DT = {torch.float32: "f32", torch.bfloat16: "bf16", torch.float16: "f16"}

# (matrix dtype, simdgroups per threadgroup, key block, double-buffer)
DEFAULT_CFG = {
    torch.float32: ("f32", 4, 16, 0),
    torch.bfloat16: ("bf16", 4, 16, 0),
    torch.float16: ("f16", 4, 16, 0),
}


def _qkv_ok(t):
    # unit stride on D and 16-byte aligned rows (the kernel uses 4-wide vector loads)
    st = t.stride()
    return st[-1] == 1 and all(s % 4 == 0 for s in st[:-1]) and t.storage_offset() % 4 == 0


def _prep_bias(src, B, H2, R, J, Jp, strides, device):
    """fp32 [B, H2, R, Jp] = log2(e) * src (strided view), zero padded on the key axis."""
    if src.dtype not in _DT:
        src = src.float()
    dst = torch.empty((B, H2, R, Jp), device=device, dtype=torch.float32)
    P = [J, Jp, H2, R] + list(strides)
    getattr(_lib(), f"bias_prep_{_DT[src.dtype]}")(
        src, dst, P, _LOG2E, threads=(Jp, H2 * R, B), group_size=(min(Jp, 256), 1, 1)
    )
    return dst


def tri_attention_fused(q, k, v, mask_bias, tri_bias, cfg=None, out_layout="jh"):
    """Drop-in for _attention(q, k, v, [mask_bias, tri_bias]).

    q, k, v  : [B, I, H, J, D] with D == 32; any strides with unit stride on D (otherwise copied).
    mask_bias: broadcastable to [B, I, 1, 1, J]   (e.g. 1e9 * (mask - 1))
    tri_bias : broadcastable to [B, 1, H, J, J]
    Returns [B, I, H, J, D] in q.dtype (fp32 / fp16 / bf16; softmax and accumulation in fp32).

    out_layout="jh" (default) returns a [B,I,H,J,D] *view* of a contiguous [B,I,J,H,D] buffer (what
    Attention.forward wants next); out_layout="hj" returns a contiguous [B,I,H,J,D] tensor.
    """
    B, I, H, J, D = q.shape
    if D != D_HEAD:
        raise ValueError(f"kernel is specialised for head dim {D_HEAD}, got {D}")
    if q.device.type != "mps":
        raise ValueError("tri_attention_fused needs MPS tensors")
    dt = q.dtype
    if dt not in _DT:
        raise TypeError(f"unsupported dtype {dt}")
    mt, nsg, bk, db = cfg or DEFAULT_CFG[dt]
    q, k, v = (t if (t.dtype == dt and _qkv_ok(t)) else t.to(dt).contiguous() for t in (q, k, v))

    Jp = (J + bk - 1) // bk * bk
    tbx = tri_bias.expand(B, 1, H, J, J)
    tb = _prep_bias(tbx, B, H, J, J, Jp, (tbx.stride(0), tbx.stride(2), tbx.stride(3), tbx.stride(4)), q.device)
    mbx = mask_bias.expand(B, I, 1, 1, J)
    mb = _prep_bias(mbx, B, 1, I, J, Jp, (mbx.stride(0), 0, mbx.stride(1), mbx.stride(4)), q.device)

    if out_layout == "jh":
        out = torch.empty((B, I, J, H, D), device=q.device, dtype=dt).transpose(-2, -3)
    elif out_layout == "hj":
        out = torch.empty((B, I, H, J, D), device=q.device, dtype=dt)
    else:
        raise ValueError(out_layout)
    s4 = lambda t: list(t.stride()[:4])
    P = [J, H, Jp, I] + s4(q) + s4(k) + s4(v) + s4(out)
    bq = nsg * 8
    nqb = (J + bq - 1) // bq
    fn = getattr(_lib(), f"tri_attn_{_DT[dt]}_{mt}_{nsg}_{bk}_{int(db)}")
    fn(q, k, v, mb, tb, out, P, q, out, threads=(nqb * nsg * 32, I * H, B), group_size=(nsg * 32, 1, 1))
    return out


def key_pad(J: int) -> int:
    """Key length the fp32 triangle kernel pads biases to."""
    bk = DEFAULT_CFG[torch.float32][2]
    return (J + bk - 1) // bk * bk


def tri_attention_gated_split(q, k, v, g, mask_bias, tri_bias, transpose_out=False, write_lo=True,
                              tri_bias_prepped=None, half_mt="f32"):
    """fp32 sigmoid(g) * attention, returned as split fp16 (hi, lo), each a contiguous [B, I, J, H*D] buffer.

    q, k, v, g: fp32 [B, I, H, J, D] views (unit stride on D); biases as in tri_attention_fused.
    transpose_out: write the result in [B, J, I, H*D] order instead (I == J).
    q, k, v, g may also be fp16 (simdgroup matrices in half_mt: "f32" or "f16"; softmax and accumulation fp32).
    tri_bias_prepped: instead of tri_bias, a contiguous fp32 [B, H, J, key_pad(J)] tensor already scaled
    by log2(e) and zero padded on the key axis.
    """
    B, I, H, J, D = q.shape
    mt, nsg, bk, db = DEFAULT_CFG[torch.float32]
    Jp = key_pad(J)
    if tri_bias_prepped is not None:
        tb = tri_bias_prepped
        assert tb.shape == (B, H, J, Jp) and tb.is_contiguous() and tb.dtype == torch.float32
    else:
        tbx = tri_bias.expand(B, 1, H, J, J)
        tb = _prep_bias(tbx, B, H, J, J, Jp, (tbx.stride(0), tbx.stride(2), tbx.stride(3), tbx.stride(4)), q.device)
    mbx = mask_bias.expand(B, I, 1, 1, J)
    mb = _prep_bias(mbx, B, 1, I, J, Jp, (mbx.stride(0), 0, mbx.stride(1), mbx.stride(4)), q.device)
    hi = torch.empty((B, I, J, H, D), device=q.device, dtype=torch.float16)
    lo = torch.empty_like(hi)
    hv = (hi.transpose(1, 2) if transpose_out else hi).transpose(-2, -3)
    s4 = lambda t: list(t.stride()[:4])
    P = [J, H, Jp, I] + s4(q) + s4(k) + s4(v) + s4(hv) + s4(g) + [int(write_lo)]
    nqb = (J + nsg * 8 - 1) // (nsg * 8)
    fn = _lib().tri_attn_gsplit_f32 if q.dtype == torch.float32 else getattr(_lib(), f"tri_attn_gsplit_f16_{half_mt}")
    fn(q, k, v, mb, tb, hi, P, g, lo,
                               threads=(nqb * nsg * 32, I * H, B), group_size=(nsg * 32, 1, 1))
    return hi.view(B, I, J, H * D), lo.view(B, I, J, H * D)


def prep_token_bias(bias, mask_bias, block=32):
    """Timestep-invariant inputs of token_attention, built once per sampling run.

    bias:      [L, B, H, N, N] per-layer pair bias (any float dtype / strides)
    mask_bias: [B, N] additive key mask (e.g. -inf * (1 - mask))
    Returns (tb fp32 [L, B, H, N, Np], mb fp32 [B, 1, Np]), x log2(e), keys padded to Np (tb 0, mb -1e30).
    """
    L, B, H, N, _ = bias.shape
    Np = (N + block - 1) // block * block
    tb = bias.new_zeros((L, B, H, N, Np), dtype=torch.float32)
    tb[..., :N] = bias.float() * _LOG2E
    # keys past N: -1e30 (the tensor-op kernel relies on it; the simdgroup kernel masks them itself)
    mb = mask_bias.new_full((B, 1, Np), -1.0e30, dtype=torch.float32)
    mb[:, 0, :N] = mask_bias.float() * _LOG2E
    return tb.contiguous(), mb


TOKEN_CFG = (4, 16)  # (simdgroups per threadgroup, key block); tb must be padded to the key block


def token_attention(q, k, v, g, mb, tb, mt=None, cfg=None):
    """sigmoid(g) * softmax(q.k^T + mask + bias) v for one transformer layer, as one kernel.

    q, k, v, g: [B, N, H, D] views (unit stride on D, e.g. slices of a fused qkvg projection);
    the attention scale must already be folded into q. mb, tb: one layer of prep_token_bias.
    Returns a contiguous [B, N, H, D] tensor in q's dtype (fp32 softmax and accumulation).
    """
    B, N, H, D = q.shape
    dt = q.dtype
    if mt is None:
        mt = "f32" if dt != torch.float16 else "f32"
    Np = tb.shape[-1]
    out = torch.empty((B, N, H, D), device=q.device, dtype=dt)
    s4 = lambda t: [t.stride(0), 0, t.stride(2), t.stride(1)]  # (b, i, h, j)
    P = [N, H, Np, 1] + s4(q) + s4(k) + s4(v) + s4(out) + s4(g)
    nsg, bk = cfg or TOKEN_CFG
    if Np % bk:
        raise ValueError(f"bias key padding {Np} is not a multiple of the key block {bk}")
    nqb = (N + 8 * nsg - 1) // (8 * nsg)
    fn = getattr(_lib(), f"tok_attn_{_DT[dt]}_{mt}_{D}_{nsg}_{bk}")
    fn(q, k, v, mb, tb, out, P, g, out, threads=(nqb * nsg * 32, H, B), group_size=(nsg * 32, 1, 1))
    return out


ENV_VAR = "BOLTZ_MPS_TRIATTN_KERNEL"


def as_kernel_args(query, key, value, biases):  # noqa: ANN001, ANN201
    """(q, k, v, mask_bias, tri_bias) in the kernel's 5-D form, or None if unsupported.

    The chunked triangle-attention path flattens the batch dims, so q/k/v may be
    [B*I, H, J, D] with mask_bias [B*I, 1, 1, J] and a tri_bias [B*I, H, J, J]
    that is broadcast (stride 0) over the flattened dim.
    """
    if os.environ.get(ENV_VAR, "1").strip().lower() in ("0", "off", "false"):
        return None
    if (
        query.device.type != "mps"
        or len(biases) != 2
        or query.shape[-1] != D_HEAD
        or query.dtype not in _DT
    ):
        return None
    mask_bias, tri_bias = biases
    if query.dim() == 5:
        return query, key, value, mask_bias, tri_bias
    if query.dim() != 4 or mask_bias.dim() != 4 or tri_bias.dim() != 4:
        return None
    if tri_bias.shape[0] != 1 and tri_bias.stride(0) != 0:
        return None  # tri_bias differs along the flattened dim
    return (
        query.unsqueeze(0),
        key.unsqueeze(0),
        value.unsqueeze(0),
        mask_bias.unsqueeze(0),
        tri_bias[:1].unsqueeze(0),
    )


# Opaque to torch.compile: the compiled pairformer graph calls the kernel as one op.
@torch.library.custom_op("boltz::mps_tri_attention", mutates_args=())
def mps_tri_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask_bias: torch.Tensor, tri_bias: torch.Tensor
) -> torch.Tensor:
    return tri_attention_fused(q, k, v, mask_bias, tri_bias)


@mps_tri_attention.register_fake
def _(q, k, v, mask_bias, tri_bias):  # noqa: ANN001, ANN202
    B, I, H, J, D = q.shape
    return q.new_empty((B, I, J, H, D)).transpose(-2, -3)
