import warnings
from typing import Optional

import torch
from torch import Tensor, nn

from boltz.model.layers import flashpairformer
from boltz.model.layers import initialize as init
from boltz.model.layers import mps_precision, mps_split_gemm


@torch.compiler.disable
def kernel_triangular_mult(
    x,
    direction,
    mask,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    g_in_weight,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    g_out_weight,
    eps,
):
    from cuequivariance_torch.primitives.triangle import triangle_multiplicative_update
    return triangle_multiplicative_update(
        x,
        direction=direction,
        mask=mask,
        norm_in_weight=norm_in_weight,
        norm_in_bias=norm_in_bias,
        p_in_weight=p_in_weight,
        g_in_weight=g_in_weight,
        norm_out_weight=norm_out_weight,
        norm_out_bias=norm_out_bias,
        p_out_weight=p_out_weight,
        g_out_weight=g_out_weight,
        eps=eps,
    )


# The cuequivariance triangle multiplication op is shared by both incoming and
# outgoing layers. Once it fails, skip both kernel paths for the rest of the
# process to avoid repeatedly raising and warning on the same unavailable op.
_kernel_failure = {"reason": None}


def _is_recoverable_kernel_error(error: Exception) -> bool:
    if isinstance(error, ImportError):
        return True
    msg = str(error)
    return (
        "triangle_multiplicative_update" in msg
        and (
            "Failed to import Triton-based component" in msg
            or "Not Supported" in msg
        )
    )


def _kernel_or_none(**kwargs: object) -> Optional[Tensor]:
    out = flashpairformer.triangle_multiplication(**kwargs)
    if out is not None:
        return out
    if _kernel_failure["reason"] is not None:
        return None
    try:
        return kernel_triangular_mult(**kwargs)
    except Exception as error:  # noqa: BLE001
        if not _is_recoverable_kernel_error(error):
            raise
        _kernel_failure["reason"] = str(error)
        warnings.warn(
            "Triangle multiplication kernels are unavailable; falling back to "
            f"the PyTorch implementation. Kernel error: {_kernel_failure['reason']}",
            RuntimeWarning,
            stacklevel=3,
        )
        return None


def _split_ok(x: Tensor) -> bool:
    return (
        x.is_mps
        and x.dtype == torch.float32
        and x.dim() == 4
        and x.shape[0] == 1
        and x.shape[-1] == 128
        and not torch.is_autocast_enabled("mps")
        and not torch.is_grad_enabled()
        and mps_split_gemm.enabled()
    )


class TriangleMultiplicationOutgoing(nn.Module):
    """TriangleMultiplicationOutgoing."""

    def __init__(self, dim: int = 128) -> None:
        """Initialize the TriangularUpdate module.

        Parameters
        ----------
        dim: int
            The dimension of the input, default 128

        """
        super().__init__()

        self.norm_in = nn.LayerNorm(dim, eps=1e-5)
        self.p_in = nn.Linear(dim, 2 * dim, bias=False)
        self.g_in = nn.Linear(dim, 2 * dim, bias=False)

        self.norm_out = nn.LayerNorm(dim)
        self.p_out = nn.Linear(dim, dim, bias=False)
        self.g_out = nn.Linear(dim, dim, bias=False)

        init.bias_init_one_(self.norm_in.weight)
        init.bias_init_zero_(self.norm_in.bias)

        init.lecun_normal_init_(self.p_in.weight)
        init.gating_init_(self.g_in.weight)

        init.bias_init_one_(self.norm_out.weight)
        init.bias_init_zero_(self.norm_out.bias)

        init.final_init_(self.p_out.weight)
        init.gating_init_(self.g_out.weight)
        self._mps_triangle_fp16 = mps_precision.triangle_fp16_requested()

    @mps_precision.fp16_projections
    def forward(self, x: Tensor, mask: Tensor, use_kernels: bool = False) -> Tensor:
        """Perform a forward pass.

        Parameters
        ----------
        x: torch.Tensor
            The input data of shape (B, N, N, D)
        mask: torch.Tensor
            The input mask of shape (B, N, N)
        use_kernels: bool
            Whether to use the kernel

        Returns
        -------
        x: torch.Tensor
            The output data of shape (B, N, N, D)

        """
        if use_kernels:
            kernel_out = _kernel_or_none(
                x=x,
                direction="outgoing",
                mask=mask,
                norm_in_weight=self.norm_in.weight,
                norm_in_bias=self.norm_in.bias,
                p_in_weight=self.p_in.weight,
                g_in_weight=self.g_in.weight,
                norm_out_weight=self.norm_out.weight,
                norm_out_bias=self.norm_out.bias,
                p_out_weight=self.p_out.weight,
                g_out_weight=self.g_out.weight,
                eps=1e-5,
            )
            if kernel_out is not None:
                return kernel_out

        if _split_ok(x):
            return mps_split_gemm.triangle_mult(self, x, mask, outgoing=True)

        # Input gating: D -> D
        x = self.norm_in(x)
        x_in = x
        x = self.p_in(x) * self.g_in(x).sigmoid()

        # Apply mask
        x = x * mask.unsqueeze(-1)

        # Split input and cast to float
        a, b = torch.chunk(x.float(), 2, dim=-1)

        # Triangular projection
        if mps_precision.fp32_core(self, a):
            with torch.autocast("mps", enabled=False):
                x = torch.einsum("bikd,bjkd->bijd", a, b)
        else:
            x = torch.einsum("bikd,bjkd->bijd", a, b)

        # Output gating
        x = self.p_out(self.norm_out(x)) * self.g_out(x_in).sigmoid()

        return x


class TriangleMultiplicationIncoming(nn.Module):
    """TriangleMultiplicationIncoming."""

    def __init__(self, dim: int = 128) -> None:
        """Initialize the TriangularUpdate module.

        Parameters
        ----------
        dim: int
            The dimension of the input, default 128

        """
        super().__init__()

        self.norm_in = nn.LayerNorm(dim, eps=1e-5)
        self.p_in = nn.Linear(dim, 2 * dim, bias=False)
        self.g_in = nn.Linear(dim, 2 * dim, bias=False)

        self.norm_out = nn.LayerNorm(dim)
        self.p_out = nn.Linear(dim, dim, bias=False)
        self.g_out = nn.Linear(dim, dim, bias=False)

        init.bias_init_one_(self.norm_in.weight)
        init.bias_init_zero_(self.norm_in.bias)

        init.lecun_normal_init_(self.p_in.weight)
        init.gating_init_(self.g_in.weight)

        init.bias_init_one_(self.norm_out.weight)
        init.bias_init_zero_(self.norm_out.bias)

        init.final_init_(self.p_out.weight)
        init.gating_init_(self.g_out.weight)
        self._mps_triangle_fp16 = mps_precision.triangle_fp16_requested()

    @mps_precision.fp16_projections
    def forward(self, x: Tensor, mask: Tensor, use_kernels: bool = False) -> Tensor:
        """Perform a forward pass.

        Parameters
        ----------
        x: torch.Tensor
            The input data of shape (B, N, N, D)
        mask: torch.Tensor
            The input mask of shape (B, N, N)
        use_kernels: bool
            Whether to use the kernel

        Returns
        -------
        x: torch.Tensor
            The output data of shape (B, N, N, D)

        """
        if use_kernels:
            kernel_out = _kernel_or_none(
                x=x,
                direction="incoming",
                mask=mask,
                norm_in_weight=self.norm_in.weight,
                norm_in_bias=self.norm_in.bias,
                p_in_weight=self.p_in.weight,
                g_in_weight=self.g_in.weight,
                norm_out_weight=self.norm_out.weight,
                norm_out_bias=self.norm_out.bias,
                p_out_weight=self.p_out.weight,
                g_out_weight=self.g_out.weight,
                eps=1e-5,
            )
            if kernel_out is not None:
                return kernel_out

        if _split_ok(x):
            return mps_split_gemm.triangle_mult(self, x, mask, outgoing=False)

        # Input gating: D -> D
        x = self.norm_in(x)
        x_in = x
        x = self.p_in(x) * self.g_in(x).sigmoid()

        # Apply mask
        x = x * mask.unsqueeze(-1)

        # Split input and cast to float
        a, b = torch.chunk(x.float(), 2, dim=-1)

        # Triangular projection
        if mps_precision.fp32_core(self, a):
            with torch.autocast("mps", enabled=False):
                x = torch.einsum("bkid,bkjd->bijd", a, b)
        else:
            x = torch.einsum("bkid,bkjd->bijd", a, b)

        # Output gating
        x = self.p_out(self.norm_out(x)) * self.g_out(x_in).sigmoid()

        return x
