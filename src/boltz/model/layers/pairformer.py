import os
from typing import Optional

import torch
from torch import Tensor, nn

from boltz.data import const
from boltz.model.layers import mps_split_gemm
from boltz.model.layers.attentionv2 import AttentionPairBias
from boltz.model.layers.dropout import get_dropout_mask
from boltz.model.layers.transition import Transition
from boltz.model.layers.triangular_attention.attention import (
    TriangleAttentionEndingNode,
    TriangleAttentionStartingNode,
)
from boltz.model.layers.triangular_mult import (
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)


COMPILE_ENV_VAR = "BOLTZ_MPS_COMPILE"
_compiled_forwards: dict = {}


def compiled_layer_forward(layer_cls: type, device: torch.device):
    """A torch.compile'd ``layer_cls.forward`` shared by all its instances, or None.

    Experimental, opt-in with BOLTZ_MPS_COMPILE=1 on MPS (inference only).
    Parameters are graph inputs, so one compiled graph serves every layer of
    the same class and shapes; Inductor fuses the elementwise-heavy triangle
    updates into Metal kernels. Metal allows 31 buffer arguments per kernel,
    so fusion is capped below that.
    """
    if device.type != "mps":
        return None
    if os.environ.get(COMPILE_ENV_VAR, "0").strip().lower() not in ("1", "true", "on"):
        return None
    fn = _compiled_forwards.get(layer_cls)
    if fn is None:
        fn = torch.compile(
            layer_cls.forward,
            dynamic=False,
            options={"max_fusion_unique_io_buffers": 24},
        )
        _compiled_forwards[layer_cls] = fn
    return fn



def _split_pair_stack_ok(layer: nn.Module, z: Tensor, other_kernels: bool) -> bool:
    """Eval-mode fp32 MPS pair stack served by the split-fp16 kernels (BOLTZ_MPS_SPLIT_GEMM=1)."""
    return (
        not other_kernels
        and not layer.training
        and z.is_mps
        and z.dtype == torch.float32
        and z.dim() == 4
        and z.shape[0] == 1
        and z.shape[-1] == 128
        and layer.tri_att_start.mha.c_hidden == 32
        and not torch.is_autocast_enabled("mps")
        and not torch.is_grad_enabled()
        and mps_split_gemm.enabled()
    )


def _split_pair_stack(layer: nn.Module, z: Tensor, pair_mask: Tensor) -> Tensor:
    """The pair stack with each residual update fused into its output projection.

    Eval-mode dropout masks are all ones; they are still drawn so the RNG stream matches the stock path.
    """
    get_dropout_mask(layer.dropout, z, layer.training)
    z = mps_split_gemm.triangle_mult(layer.tri_mul_out, z, pair_mask, outgoing=True, residual=True)
    get_dropout_mask(layer.dropout, z, layer.training)
    z = mps_split_gemm.triangle_mult(layer.tri_mul_in, z, pair_mask, outgoing=False, residual=True)
    get_dropout_mask(layer.dropout, z, layer.training)
    z = mps_split_gemm.triangle_attention(layer.tri_att_start, z, pair_mask, residual=True)
    get_dropout_mask(layer.dropout, z, layer.training, columnwise=True)
    z = mps_split_gemm.triangle_attention(layer.tri_att_end, z, pair_mask, residual=True)
    return layer.transition_z._mps_split_forward(z, residual=True)

class PairformerLayer(nn.Module):
    """Pairformer module."""

    def __init__(
        self,
        token_s: int,
        token_z: int,
        num_heads: int = 16,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.dropout = dropout
        self.num_heads = num_heads
        self.post_layer_norm = post_layer_norm

        self.pre_norm_s = nn.LayerNorm(token_s)
        self.attention = AttentionPairBias(token_s, token_z, num_heads)

        self.tri_mul_out = TriangleMultiplicationOutgoing(token_z)
        self.tri_mul_in = TriangleMultiplicationIncoming(token_z)

        self.tri_att_start = TriangleAttentionStartingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )
        self.tri_att_end = TriangleAttentionEndingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )

        self.transition_s = Transition(token_s, token_s * 4)
        self.transition_z = Transition(token_z, token_z * 4)

        self.s_post_norm = (
            nn.LayerNorm(token_s) if self.post_layer_norm else nn.Identity()
        )

    def _pair_stack(
        self,
        z: Tensor,
        pair_mask: Tensor,
        chunk_size_tri_attn: Optional[int],
        use_kernels: bool,
        use_cuequiv_mul: bool,
        use_cuequiv_attn: bool,
        use_flash_attn: bool,
    ) -> Tensor:
        # Compute pairwise stack
        dropout = get_dropout_mask(self.dropout, z, self.training)
        z = z + dropout * self.tri_mul_out(
            z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels
        )

        dropout = get_dropout_mask(self.dropout, z, self.training)
        z = z + dropout * self.tri_mul_in(
            z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels
        )

        dropout = get_dropout_mask(self.dropout, z, self.training)
        z = z + dropout * self.tri_att_start(
            z,
            mask=pair_mask,
            chunk_size=chunk_size_tri_attn,
            use_kernels=use_cuequiv_attn or use_kernels,
            use_flash_attn=use_flash_attn,
        )

        dropout = get_dropout_mask(self.dropout, z, self.training, columnwise=True)
        z = z + dropout * self.tri_att_end(
            z,
            mask=pair_mask,
            chunk_size=chunk_size_tri_attn,
            use_kernels=use_cuequiv_attn or use_kernels,
            use_flash_attn=use_flash_attn,
        )

        z = z + self.transition_z(z)
        return z

    def forward(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        pair_mask: Tensor,
        chunk_size_tri_attn: Optional[int] = None,
        use_kernels: bool = False,
        use_cuequiv_mul: bool = False,
        use_cuequiv_attn: bool = False,
        use_flash_attn: bool = False,
    ) -> tuple[Tensor, Tensor]:
        # Compute pairwise stack
        if _split_pair_stack_ok(self, z, use_kernels or use_cuequiv_mul or use_cuequiv_attn or use_flash_attn):
            z = _split_pair_stack(self, z, pair_mask)
        else:
            z = self._pair_stack(
                z, pair_mask, chunk_size_tri_attn, use_kernels, use_cuequiv_mul, use_cuequiv_attn, use_flash_attn
            )

        # Compute sequence stack
        if use_flash_attn:
            # SDPA operates in the model's native dtype (bf16/fp16); no forced
            # float32 cast required — FlashAttention handles numerics internally.
            s_normed = self.pre_norm_s(s)
            s = s + self.attention(
                s=s_normed, z=z, mask=mask, k_in=s_normed, use_flash_attn=True
            )
            s = s + self.transition_s(s)
            s = self.s_post_norm(s)
        else:
            with torch.autocast(s.device.type, enabled=False):
                s_normed = self.pre_norm_s(s.float())
                s = s.float() + self.attention(
                    s=s_normed, z=z.float(), mask=mask.float(), k_in=s_normed
                )
                s = s + self.transition_s(s)
                s = self.s_post_norm(s)

        return s, z


class PairformerModule(nn.Module):
    """Pairformer module."""

    def __init__(
        self,
        token_s: int,
        token_z: int,
        num_blocks: int,
        num_heads: int = 16,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
        activation_checkpointing: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.num_heads = num_heads
        self.post_layer_norm = post_layer_norm
        self.activation_checkpointing = activation_checkpointing

        self.layers = nn.ModuleList()
        for _ in range(num_blocks):
            self.layers.append(
                PairformerLayer(
                    token_s,
                    token_z,
                    num_heads,
                    dropout,
                    pairwise_head_width,
                    pairwise_num_heads,
                    post_layer_norm,
                ),
            )

    def forward(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        pair_mask: Tensor,
        use_kernels: bool = False,
        use_flash_attn: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Perform the forward pass.

        Parameters
        ----------
        s : Tensor
            The sequence stack.
        z : Tensor
            The pairwise stack.
        mask : Tensor
            The mask.
        pair_mask : Tensor
            The pairwise mask.
        use_kernels : bool
            Whether to use cuequivariance kernels.
        use_flash_attn : bool
            Whether to use PyTorch SDPA (FlashAttention-2) backend.

        """
        if not self.training:
            if z.shape[1] > const.chunk_size_threshold:
                chunk_size_tri_attn = 128
            else:
                chunk_size_tri_attn = 512
        else:
            chunk_size_tri_attn = None

        compiled = None
        if not self.training and not torch.is_grad_enabled():
            compiled = compiled_layer_forward(PairformerLayer, z.device)
        for layer in self.layers:
            if self.activation_checkpointing and self.training:
                s, z = torch.utils.checkpoint.checkpoint(
                    layer,
                    s,
                    z,
                    mask,
                    pair_mask,
                    chunk_size_tri_attn,
                    use_kernels,
                    False,  # use_cuequiv_mul
                    False,  # use_cuequiv_attn
                    use_flash_attn,
                )
            elif compiled is not None:
                s, z = compiled(
                    layer, s, z, mask, pair_mask, chunk_size_tri_attn,
                    use_kernels, False, False, use_flash_attn,
                )
            else:
                s, z = layer(
                    s, z, mask, pair_mask, chunk_size_tri_attn,
                    use_kernels, False, False, use_flash_attn,
                )
        return s, z


class PairformerNoSeqLayer(nn.Module):
    """Pairformer module without sequence track."""

    def __init__(
        self,
        token_z: int,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.dropout = dropout
        self.post_layer_norm = post_layer_norm

        self.tri_mul_out = TriangleMultiplicationOutgoing(token_z)
        self.tri_mul_in = TriangleMultiplicationIncoming(token_z)

        self.tri_att_start = TriangleAttentionStartingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )
        self.tri_att_end = TriangleAttentionEndingNode(
            token_z, pairwise_head_width, pairwise_num_heads, inf=1e9
        )

        self.transition_z = Transition(token_z, token_z * 4)

    def _pair_stack(
        self,
        z: Tensor,
        pair_mask: Tensor,
        chunk_size_tri_attn: Optional[int],
        use_kernels: bool,
        use_cuequiv_mul: bool,
        use_cuequiv_attn: bool,
        use_flash_attn: bool,
    ) -> Tensor:
        # Compute pairwise stack
        dropout = get_dropout_mask(self.dropout, z, self.training)
        z = z + dropout * self.tri_mul_out(
            z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels
        )

        dropout = get_dropout_mask(self.dropout, z, self.training)
        z = z + dropout * self.tri_mul_in(
            z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels
        )

        dropout = get_dropout_mask(self.dropout, z, self.training)
        z = z + dropout * self.tri_att_start(
            z,
            mask=pair_mask,
            chunk_size=chunk_size_tri_attn,
            use_kernels=use_cuequiv_attn or use_kernels,
            use_flash_attn=use_flash_attn,
        )

        dropout = get_dropout_mask(self.dropout, z, self.training, columnwise=True)
        z = z + dropout * self.tri_att_end(
            z,
            mask=pair_mask,
            chunk_size=chunk_size_tri_attn,
            use_kernels=use_cuequiv_attn or use_kernels,
            use_flash_attn=use_flash_attn,
        )

        z = z + self.transition_z(z)
        return z

    def forward(
        self,
        z: Tensor,
        pair_mask: Tensor,
        chunk_size_tri_attn: Optional[int] = None,
        use_kernels: bool = False,
        use_cuequiv_mul: bool = False,
        use_cuequiv_attn: bool = False,
        use_flash_attn: bool = False,
    ) -> Tensor:
        # Compute pairwise stack
        if _split_pair_stack_ok(self, z, use_kernels or use_cuequiv_mul or use_cuequiv_attn or use_flash_attn):
            z = _split_pair_stack(self, z, pair_mask)
        else:
            z = self._pair_stack(
                z, pair_mask, chunk_size_tri_attn, use_kernels, use_cuequiv_mul, use_cuequiv_attn, use_flash_attn
            )
        return z


class PairformerNoSeqModule(nn.Module):
    """Pairformer module without sequence track."""

    def __init__(
        self,
        token_z: int,
        num_blocks: int,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
        activation_checkpointing: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.token_z = token_z
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.post_layer_norm = post_layer_norm
        self.activation_checkpointing = activation_checkpointing

        self.layers = nn.ModuleList()
        for i in range(num_blocks):
            self.layers.append(
                PairformerNoSeqLayer(
                    token_z,
                    dropout,
                    pairwise_head_width,
                    pairwise_num_heads,
                    post_layer_norm,
                ),
            )

    def forward(
        self,
        z: Tensor,
        pair_mask: Tensor,
        use_kernels: bool = False,
        use_flash_attn: bool = False,
    ) -> Tensor:
        if not self.training:
            if z.shape[1] > const.chunk_size_threshold:
                chunk_size_tri_attn = 128
            else:
                chunk_size_tri_attn = 512
        else:
            chunk_size_tri_attn = None

        for layer in self.layers:
            if self.activation_checkpointing and self.training:
                z = torch.utils.checkpoint.checkpoint(
                    layer,
                    z,
                    pair_mask,
                    chunk_size_tri_attn,
                    use_kernels,
                    False,  # use_cuequiv_mul
                    False,  # use_cuequiv_attn
                    use_flash_attn,
                )
            else:
                z = layer(
                    z,
                    pair_mask,
                    chunk_size_tri_attn,
                    use_kernels,
                    False,  # use_cuequiv_mul
                    False,  # use_cuequiv_attn
                    use_flash_attn,
                )
        return z
