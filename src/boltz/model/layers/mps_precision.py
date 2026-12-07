"""Triangle-op precision inside a bf16-autocast trunk on MPS.

With BOLTZ_MPS_PRECISION=bf16-mixed, the pair representation entering the triangle
multiplication and triangle attention updates is rounded to bf16 (7 mantissa bits). On
some single-sequence inputs that leaves the trunk on a knife edge: l0092_gal folds into a
wrong structure (7.6 A Ca RMSD) for most tiny perturbations, while the fp32 trunk never
does. BOLTZ_MPS_TRIANGLE_PRECISION=fp16 runs the triangle updates' projections with fp16
autocast (10 mantissa bits) on fp32 inputs and their contractions (the triangle einsum and
the attention core) in fp32, which keeps the fold robust (6/6 perturbed runs) at close to
bf16 speed. Everything else in the trunk stays bf16.

The setting is read when the model is built and only applies on MPS while bf16 autocast is
active, so fp32 runs and autocast-disabled regions are unchanged.
"""

from __future__ import annotations

import functools
import os

import torch

ENV_VAR = "BOLTZ_MPS_TRIANGLE_PRECISION"


def triangle_fp16_requested() -> bool:
    value = os.environ.get(ENV_VAR, "").strip().lower()
    if value in ("", "0", "off", "bf16", "default"):
        return False
    if value == "fp16":
        return True
    msg = f"{ENV_VAR} must be 'fp16' or unset, got {value!r}"
    raise ValueError(msg)


def active(module: torch.nn.Module, x: torch.Tensor) -> bool:
    """True if ``module`` (built with the setting on) should use fp16 projections now."""
    return (
        getattr(module, "_mps_triangle_fp16", False)
        and x.device.type == "mps"
        and torch.is_autocast_enabled("mps")
        and torch.get_autocast_dtype("mps") == torch.bfloat16
    )


def fp32_core(module: torch.nn.Module, x: torch.Tensor) -> bool:
    """True inside a triangle update running with fp16 projections: contract in fp32."""
    return (
        getattr(module, "_mps_triangle_fp16", False)
        and x.device.type == "mps"
        and torch.is_autocast_enabled("mps")
    )


def fp16_projections(forward):  # noqa: ANN001, ANN201
    """Run a triangle update's forward under fp16 autocast with fp32 inputs and output."""

    @functools.wraps(forward)
    def wrapped(self, x, *args, **kwargs):  # noqa: ANN001, ANN202
        if not active(self, x):
            return forward(self, x, *args, **kwargs)
        with torch.autocast("mps", dtype=torch.float16):
            out = forward(self, x.float(), *args, **kwargs)
        return out.float()

    return wrapped
