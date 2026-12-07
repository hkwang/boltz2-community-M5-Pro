"""Batched 3x3 SVD on the GPU for MPS (``BOLTZ_MPS_GPU_SVD=1``).

``torch.linalg.svd`` falls back to the CPU on MPS, which synchronizes with the device. The diffusion
sampler aligns the noisy coordinates to the denoised ones (a 3x3 SVD) every step, so each step
waits for the GPU and the GPU then idles while the next step is enqueued. This kernel computes the
SVD on the GPU with one-sided (Hestenes) Jacobi rotations in fp32, one thread per matrix, and
returns ``(U, S, Vh)`` in ``torch.linalg.svd``'s convention (singular values descending). Results
agree with LAPACK to fp32 rounding; the rotation built from them in ``weighted_rigid_align`` is
unique up to that rounding.
"""

from __future__ import annotations

import os

import torch

ENV_VAR = "BOLTZ_MPS_GPU_SVD"

_SRC = r"""
#include <metal_stdlib>
using namespace metal;

kernel void svd3(device const float* A [[buffer(0)]], device float* U [[buffer(1)]],
                 device float* S [[buffer(2)]], device float* Vh [[buffer(3)]],
                 constant uint& n [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    float a[3][3], v[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) { a[i][j] = A[gid * 9 + i * 3 + j]; v[i][j] = (i == j) ? 1.0f : 0.0f; }
    // one-sided Jacobi: orthogonalize the columns of a; v accumulates the right rotations
    for (int sweep = 0; sweep < 12; ++sweep) {
        float off = 0.0f;
        for (int p = 0; p < 2; ++p) {
            for (int q = p + 1; q < 3; ++q) {
                float alpha = 0.0f, beta = 0.0f, gamma = 0.0f;
                for (int i = 0; i < 3; ++i) {
                    alpha += a[i][p] * a[i][p];
                    beta += a[i][q] * a[i][q];
                    gamma += a[i][p] * a[i][q];
                }
                if (gamma == 0.0f) continue;
                off = max(off, fabs(gamma) / sqrt(alpha * beta + 1e-38f));
                const float zeta = (beta - alpha) / (2.0f * gamma);
                const float t = copysign(1.0f, zeta) / (fabs(zeta) + sqrt(1.0f + zeta * zeta));
                const float c = rsqrt(1.0f + t * t), s = c * t;
                for (int i = 0; i < 3; ++i) {
                    const float x = a[i][p], y = a[i][q];
                    a[i][p] = c * x - s * y; a[i][q] = s * x + c * y;
                    const float vx = v[i][p], vy = v[i][q];
                    v[i][p] = c * vx - s * vy; v[i][q] = s * vx + c * vy;
                }
            }
        }
        if (off < 1e-7f) break;
    }
    float sv[3];
    for (int j = 0; j < 3; ++j) sv[j] = sqrt(a[0][j] * a[0][j] + a[1][j] * a[1][j] + a[2][j] * a[2][j]);
    int ord[3] = {0, 1, 2};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2 - i; ++j)
            if (sv[ord[j]] < sv[ord[j + 1]]) { int t = ord[j]; ord[j] = ord[j + 1]; ord[j + 1] = t; }
    float u[3][3];
    for (int k = 0; k < 3; ++k) {
        const int j = ord[k];
        const float inv = sv[j] > 0.0f ? 1.0f / sv[j] : 0.0f;
        for (int i = 0; i < 3; ++i) u[i][k] = a[i][j] * inv;
    }
    // a zero singular value leaves its left vector undefined: complete U to an orthonormal basis
    if (sv[ord[2]] == 0.0f) {
        const float3 c0 = float3(u[0][0], u[1][0], u[2][0]), c1 = float3(u[0][1], u[1][1], u[2][1]);
        const float3 c2 = normalize(cross(c0, c1));
        u[0][2] = c2.x; u[1][2] = c2.y; u[2][2] = c2.z;
    }
    for (int k = 0; k < 3; ++k) {
        const int j = ord[k];
        S[gid * 3 + k] = sv[j];
        for (int i = 0; i < 3; ++i) {
            U[gid * 9 + i * 3 + k] = u[i][k];
            Vh[gid * 9 + k * 3 + i] = v[i][j];
        }
    }
}
"""

_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(_SRC)
    return _LIB


def enabled(x: torch.Tensor) -> bool:
    return (
        x.is_mps
        and x.dtype == torch.float32
        and x.shape[-2:] == (3, 3)
        and os.environ.get(ENV_VAR, "0").strip().lower() in ("1", "on", "true")
    )


def svd3(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched SVD of fp32 [..., 3, 3] MPS matrices without a host sync: (U, S, Vh)."""
    batch = a.shape[:-2]
    a2 = a.reshape(-1, 3, 3).contiguous()
    n = a2.shape[0]
    u = torch.empty_like(a2)
    vh = torch.empty_like(a2)
    s = torch.empty((n, 3), device=a.device, dtype=a.dtype)
    _lib().svd3(a2, u, s, vh, n, threads=(n, 1, 1), group_size=(min(n, 64), 1, 1))
    return u.view(*batch, 3, 3), s.view(*batch, 3), vh.view(*batch, 3, 3)
