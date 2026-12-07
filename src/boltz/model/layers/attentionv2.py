from typing import Optional

import torch
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from torch import Tensor, nn

import boltz.model.layers.initialize as init
from boltz.model.layers import mps_atom_attention, mps_split_gemm


class AttentionPairBias(nn.Module):
    """Attention pair bias layer."""

    def __init__(
        self,
        c_s: int,
        c_z: Optional[int] = None,
        num_heads: Optional[int] = None,
        inf: float = 1e6,
        compute_pair_bias: bool = True,
    ) -> None:
        """Initialize the attention pair bias layer.

        Parameters
        ----------
        c_s : int
            The input sequence dimension.
        c_z : int
            The input pairwise dimension.
        num_heads : int
            The number of heads.
        inf : float, optional
            The inf value, by default 1e6

        """
        super().__init__()

        assert c_s % num_heads == 0

        self.c_s = c_s
        self.num_heads = num_heads
        self.head_dim = c_s // num_heads
        self.inf = inf

        self.proj_q = nn.Linear(c_s, c_s)
        self.proj_k = nn.Linear(c_s, c_s, bias=False)
        self.proj_v = nn.Linear(c_s, c_s, bias=False)
        self.proj_g = nn.Linear(c_s, c_s, bias=False)

        self.compute_pair_bias = compute_pair_bias
        if compute_pair_bias:
            self.proj_z = nn.Sequential(
                nn.LayerNorm(c_z),
                nn.Linear(c_z, num_heads, bias=False),
                Rearrange("b ... h -> b h ..."),
            )
        else:
            self.proj_z = Rearrange("b ... h -> b h ...")

        self.proj_o = nn.Linear(c_s, c_s, bias=False)
        init.final_init_(self.proj_o.weight)

    def _pair_bias(self, z: Tensor) -> Tensor:
        """proj_z(z); on MPS with split GEMMs, LayerNorm + head projection in one fp32 kernel."""
        if (
            self.compute_pair_bias
            and z.device.type == "mps"
            and not torch.is_grad_enabled()
            and mps_split_gemm.enabled()
            and mps_split_gemm.ln_proj_ok(z, self.num_heads)
            and self.proj_z[1].weight.dtype == torch.float32
        ):
            norm, lin = self.proj_z[0], self.proj_z[1]
            return mps_split_gemm.ln_proj_heads(z, norm.weight, norm.bias, norm.eps, lin.weight)
        return self.proj_z(z)

    def forward(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        k_in: Tensor,
        multiplicity: int = 1,
        use_flash_attn: bool = False,
    ) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        s : torch.Tensor
            The input sequence tensor (B, S, D)
        z : torch.Tensor
            The input pairwise tensor or bias (B, N, N, D)
        mask : torch.Tensor
            The pairwise mask tensor (B, N, N)

        Returns
        -------
        torch.Tensor
            The output sequence tensor.

        """
        B = s.shape[0]

        # Compute projections
        q = self.proj_q(s).view(B, -1, self.num_heads, self.head_dim)
        k = self.proj_k(k_in).view(B, -1, self.num_heads, self.head_dim)
        v = self.proj_v(k_in).view(B, -1, self.num_heads, self.head_dim)

        bias = self._pair_bias(z)
        bias = (bias if multiplicity == 1 else bias.repeat_interleave(multiplicity, 0))

        g = self.proj_g(s).sigmoid()

        if use_flash_attn:
            # PyTorch SDPA path: uses FlashAttention-2 / memory-efficient attn
            # automatically on supported hardware; O(N) memory vs O(N²).
            # q/k/v are (B, N, H, D) → transpose to (B, H, N, D) for SDPA.
            q_s = q.transpose(1, 2)
            k_s = k.transpose(1, 2)
            v_s = v.transpose(1, 2)
            # Build additive bias: pair bias + padding mask
            attn_bias = bias + (1.0 - mask[:, None, None].to(bias.dtype)) * -self.inf
            o = F.scaled_dot_product_attention(
                q_s, k_s, v_s,
                attn_mask=attn_bias,
                scale=self.head_dim ** -0.5,
            )
            o = o.transpose(1, 2)
        elif (
            k_in is not s
            and mps_atom_attention.enabled()
            and mps_atom_attention.eligible(
                q, k, v, bias, mask, g.view(B, -1, self.num_heads, self.head_dim)
            )
        ):
            # Windowed atom attention: fused kernel computes g * attention.
            o = mps_atom_attention.atom_attention(
                q, k, v, bias, mask,
                g.view(B, -1, self.num_heads, self.head_dim), self.inf,
            )
            return self.proj_o(o.reshape(B, -1, self.c_s))
        else:
            with torch.autocast(q.device.type, enabled=False):
                # Compute attention weights
                attn = torch.einsum("bihd,bjhd->bhij", q.float(), k.float())
                attn = attn / (self.head_dim**0.5) + bias.float()
                attn = attn + (1 - mask[:, None, None].float()) * -self.inf
                attn = attn.softmax(dim=-1)

                # Compute output
                o = torch.einsum("bhij,bjhd->bihd", attn, v.float()).to(v.dtype)
        o = o.reshape(B, -1, self.c_s)
        o = self.proj_o(g * o)

        return o
