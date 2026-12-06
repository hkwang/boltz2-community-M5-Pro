import torch
from torch import Tensor, nn

import boltz.model.layers.initialize as init
from boltz.model.layers import msa_inference


# For shallow MSAs (e.g. single-sequence inputs) it is cheaper to fold proj_o
# into one side before contracting over (sequence, channel): ~0.69 vs
# ~0.15 GFLOP per sequence plus a fixed ~20 GFLOP projection at 274 tokens,
# and no [N, N, c_hidden**2] intermediate. The crossover is near 37 sequences.
SHALLOW_MSA_MAX_DEPTH = 32


class OuterProductMean(nn.Module):
    """Outer product mean layer."""

    def __init__(self, c_in: int, c_hidden: int, c_out: int) -> None:
        """Initialize the outer product mean layer.

        Parameters
        ----------
        c_in : int
            The input dimension.
        c_hidden : int
            The hidden dimension.
        c_out : int
            The output dimension.

        """
        super().__init__()
        self.c_hidden = c_hidden
        self.norm = nn.LayerNorm(c_in)
        self.proj_a = nn.Linear(c_in, c_hidden, bias=False)
        self.proj_b = nn.Linear(c_in, c_hidden, bias=False)
        self.proj_o = nn.Linear(c_hidden * c_hidden, c_out)
        init.final_init_(self.proj_o.weight)
        init.final_init_(self.proj_o.bias)

    def forward(self, m: Tensor, mask: Tensor, chunk_size: int = None) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        m : torch.Tensor
            The sequence tensor (B, S, N, c_in).
        mask : torch.Tensor
            The mask tensor (B, S, N).

        Returns
        -------
        torch.Tensor
            The output tensor (B, N, N, c_out).

        """
        # Expand mask
        raw_mask = mask
        mask = mask.unsqueeze(-1).to(m)

        # Compute projections
        m = self.norm(m)
        reuse = (
            chunk_size is not None and not self.training and msa_inference.enabled(m)
        )
        projected_m = msa_inference.cast_activation(m) if reuse else m
        a = self.proj_a(projected_m) * mask
        b = self.proj_b(projected_m) * mask
        del projected_m

        if not self.training and a.shape[1] <= SHALLOW_MSA_MAX_DEPTH:
            return self._shallow_forward(a, b, raw_mask, m.dtype)

        # Compute outer product mean
        if chunk_size is not None and not self.training:
            out_dtype = m.dtype
            del m
            # Compute pairwise mask
            num_mask = msa_inference.mask_counts(raw_mask, mask)
            a_cast = msa_inference.cast_activation(a)
            a_was_cast = a_cast is not a
            del a
            b_cast = msa_inference.cast_activation(b)
            del b

            # Compute squentially in chunks
            for i in range(0, self.c_hidden, chunk_size):
                a_chunk = a_cast[:, :, :, i : i + chunk_size]
                if a_was_cast:
                    # Match autocast's contiguous cast of each original slice.
                    # bf16 inputs reuse work without casting; keep their layout.
                    a_chunk = a_chunk.contiguous()
                sliced_weight_proj_o = self.proj_o.weight[
                    :, i * self.c_hidden : (i + chunk_size) * self.c_hidden
                ]

                z = torch.einsum("bsic,bsjd->bijcd", a_chunk, b_cast)
                if reuse:
                    divided = torch.empty(
                        z.shape, dtype=torch.result_type(z, num_mask), device=z.device
                    )
                    torch.div(z, num_mask.unsqueeze(-1), out=divided)
                    z = divided.reshape(*divided.shape[:3], -1)
                    del divided
                else:
                    z = z.reshape(*z.shape[:3], -1)
                    z = z / num_mask

                # Project to output
                if i == 0:
                    z_out = z.to(out_dtype) @ sliced_weight_proj_o.T
                else:
                    z_out = z_out + z.to(out_dtype) @ sliced_weight_proj_o.T
                del z

            z_out = z_out + self.proj_o.bias  # add bias
            return z_out
        else:
            mask = mask[:, :, None, :] * mask[:, :, :, None]
            num_mask = mask.sum(1).clamp(min=1)
            z = torch.einsum("bsic,bsjd->bijcd", a.float(), b.float())
            z = z.reshape(*z.shape[:3], -1)
            z = z / num_mask

            # Project to output
            z = self.proj_o(z.to(m))
            return z

    def _shallow_forward(
        self, a: Tensor, b: Tensor, raw_mask: Tensor, out_dtype: torch.dtype
    ) -> Tensor:
        """Reassociated outer product mean for few MSA rows (inference only).

        out[i,j,e] = (sum_{s,c} a[s,i,c] * sum_d W[e,c,d] b[s,j,d]) / n[i,j] + bias,
        the same function as the dense path up to floating-point reassociation.
        """
        B, S, N, C = a.shape
        E = self.proj_o.out_features
        with torch.autocast(a.device.type, enabled=False):
            a = a.float()
            w = self.proj_o.weight.float().view(E, C, C)  # [e, c, d]
            bw = torch.einsum("bsjd,ecd->bscje", b.float(), w)  # [B, S, C, N, E]
            out = torch.bmm(
                a.permute(0, 2, 1, 3).reshape(B, N, S * C),
                bw.reshape(B, S * C, N * E),
            ).view(B, N, N, E)
            mask = raw_mask.float()
            num = torch.einsum("bsi,bsj->bij", mask, mask).clamp(min=1)
            out = out / num.unsqueeze(-1) + self.proj_o.bias.float()
        return out.to(out_dtype)
