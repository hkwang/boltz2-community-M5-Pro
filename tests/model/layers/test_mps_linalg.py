"""BOLTZ_MPS_GPU_SVD=1: batched 3x3 SVD on the GPU agrees with torch.linalg.svd."""

import pytest
import torch

from boltz.model.layers import mps_linalg
from boltz.model.loss.diffusionv2 import weighted_rigid_align

pytestmark = [
    pytest.mark.mps,
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS"),
]


def test_svd3_matches_lapack():
    torch.manual_seed(0)
    a = torch.randn(257, 3, 3, dtype=torch.float64)
    a[0] = torch.diag(torch.tensor([3.0, 2.0, 1.0], dtype=torch.float64))  # already diagonal
    a[1, :, 2] = a[1, :, 0] + a[1, :, 1]  # rank 2
    a[2] = torch.outer(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([0.5, -1.0, 2.0])).double()  # rank 1
    u, s, vh = mps_linalg.svd3(a.float().to("mps"))
    u, s, vh = u.cpu().double(), s.cpu().double(), vh.cpu().double()
    _, s_ref, _ = torch.linalg.svd(a)
    assert torch.allclose(s, s_ref, atol=2e-6 * s_ref[:, :1].max())
    rec = u @ torch.diag_embed(s) @ vh
    assert (rec - a).abs().max() < 2e-6 * a.abs().max()
    eye = torch.eye(3, dtype=torch.float64)
    assert (vh @ vh.mT - eye).abs().max() < 1e-6
    assert (u[3:] @ u[3:].mT - eye).abs().max() < 1e-6


def test_rigid_align_gpu_svd(monkeypatch):
    torch.manual_seed(1)
    x = torch.randn(2, 500, 3, device="mps") * 10
    R, _ = torch.linalg.qr(torch.randn(2, 3, 3))
    y = x @ R.to("mps").mT + torch.randn(2, 500, 3, device="mps") * 0.5
    w = torch.ones(2, 500, device="mps")
    monkeypatch.delenv(mps_linalg.ENV_VAR, raising=False)
    ref = weighted_rigid_align(x, y, w, w)
    monkeypatch.setenv(mps_linalg.ENV_VAR, "1")
    deferred = []
    out = weighted_rigid_align(x, y, w, w, deferred_warnings=deferred)
    assert (out - ref).abs().max().item() < 1e-4
    assert len(deferred) == 2 and not any(bool(f) for _, f in deferred)
