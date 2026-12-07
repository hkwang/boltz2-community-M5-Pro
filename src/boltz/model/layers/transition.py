from typing import Optional

import torch
from torch import Tensor, nn

import boltz.model.layers.initialize as init
from boltz.model.layers import mps_split_gemm, msa_inference


class Transition(nn.Module):
    """Perform a two-layer MLP."""

    def __init__(
        self,
        dim: int = 128,
        hidden: int = 512,
        out_dim: Optional[int] = None,
    ) -> None:
        """Initialize the TransitionUpdate module.

        Parameters
        ----------
        dim: int
            The dimension of the input, default 128
        hidden: int
            The dimension of the hidden, default 512
        out_dim: Optional[int]
            The dimension of the output, default None

        """
        super().__init__()
        if out_dim is None:
            out_dim = dim

        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(dim, hidden, bias=False)
        self.fc3 = nn.Linear(hidden, out_dim, bias=False)
        self.silu = nn.SiLU()
        self.hidden = hidden

        init.bias_init_one_(self.norm.weight)
        init.bias_init_zero_(self.norm.bias)

        init.lecun_normal_init_(self.fc1.weight)
        init.lecun_normal_init_(self.fc2.weight)
        init.final_init_(self.fc3.weight)

    def forward(self, x: Tensor, chunk_size: int = None) -> Tensor:
        """Perform a forward pass.

        Parameters
        ----------
        x: torch.Tensor
            The input data of shape (..., D)

        Returns
        -------
        x: torch.Tensor
            The output data of shape (..., D)

        """
        if (
            not self.training
            and x.is_mps
            and x.dtype == torch.float32
            and x.shape[-1] <= 512
            and not torch.is_autocast_enabled("mps")
            and not torch.is_grad_enabled()
            and mps_split_gemm.enabled()
        ):
            return self._mps_split_forward(x)

        x = self.norm(x)

        if chunk_size is None or self.training:
            x = self.silu(self.fc1(x)) * self.fc2(x)
            x = self.fc3(x)
            return x
        else:
            # Compute in chunks
            x = msa_inference.cast_activation(x)
            for i in range(0, self.hidden, chunk_size):
                fc1_slice = self.fc1.weight[i : i + chunk_size, :]
                fc2_slice = self.fc2.weight[i : i + chunk_size, :]
                fc3_slice = self.fc3.weight[:, i : i + chunk_size]
                x_chunk = self.silu((x @ fc1_slice.T)) * (x @ fc2_slice.T)
                if i == 0:
                    x_out = x_chunk @ fc3_slice.T
                else:
                    x_out = x_out + x_chunk @ fc3_slice.T
            return x_out

    @torch.compiler.disable
    def _mps_split_forward(self, x: Tensor, residual: bool = False) -> Tensor:
        """fp32-accurate MPS path: fused LN, split-fp16 GEMMs with a SwiGLU epilogue."""
        key = (self.fc1.weight._version, self.fc2.weight._version, self.fc3.weight._version)
        cached = getattr(self, "_split_cache", None)
        if cached is None or cached[0] != key:
            w12 = torch.cat([self.fc1.weight, self.fc2.weight], 0).detach()
            cached = (key, mps_split_gemm.split(w12), mps_split_gemm.split(self.fc3.weight.detach()))
            self._split_cache = cached
        _, w12s, w3s = cached
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        xs = mps_split_gemm.ln_split(x2, self.norm.weight, self.norm.bias, self.norm.eps)
        hs = mps_split_gemm.gemm_swiglu(xs, w12s)
        y = mps_split_gemm.gemm(hs, w3s, residual=x2 if residual else None)
        return y.view(*shape[:-1], y.shape[-1])
