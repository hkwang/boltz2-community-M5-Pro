"""Fused inference path for Boltz-2's diffusion token transformer.

The diffusion sampler calls the 24-layer token transformer once per step
(200 steps by default) on only a few hundred tokens, so on Apple GPUs the
eager module is bound by launching ~100 small kernels per layer and by fp32
matmul throughput. This path computes the same function with far fewer
kernels:

- Every layer's single-conditioning projections (both AdaLN scale/bias pairs
  and both output gates) depend only on ``s``, which is shared by all layers
  within a step. They become two matmuls per step for all layers: one on
  ``LayerNorm(s)`` with each layer's LayerNorm weight folded into its
  projection, one on raw ``s`` for the gates.
- q/k/v/g are one matmul; the SwiGLU gate and ``a_to_b`` projections are one
  matmul.
- The pair bias plus key mask is laid out per layer once per sampling
  invocation (it is timestep-invariant) and fused into the score matmul with
  ``baddbmm``.
- AdaLN modulation and gated residual updates are single ``addcmul`` calls.

Attention scores and softmax stay in fp32. Optionally (``matmul_dtype``) the
large projection matmuls run in fp16/bf16 with the residual stream kept in fp32.
The result matches the eager module up to floating-point reassociation.
"""

from __future__ import annotations

import os
import weakref
from typing import Optional

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

ENV_VAR = "BOLTZ_FUSED_DENOISER"  # off | fp32 | fp16 | bf16
_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def requested_dtype(device: torch.device) -> Optional[torch.dtype]:
    """Matmul dtype for the fused path, or None when it is disabled.

    Defaults to off. ``BOLTZ_FUSED_DENOISER=fp32`` (exact up to
    reassociation), ``fp16`` or ``bf16`` enables it.
    """
    value = os.environ.get(ENV_VAR, "off").strip().lower()
    if value in ("", "off", "0", "false"):
        return None
    if value not in _DTYPES:
        msg = f"{ENV_VAR}={value!r} must be one of off, fp32, fp16, bf16"
        raise ValueError(msg)
    return _DTYPES[value]


class FusedTokenTransformer:
    """Inference-only fused weights for one DiffusionTransformer."""

    def __init__(self, transformer, matmul_dtype: torch.dtype) -> None:  # noqa: ANN001
        layers = transformer.layers
        first = layers[0]
        attn = first.pair_bias_attn
        self.num_layers = len(layers)
        self.dim = attn.c_s
        self.heads = attn.num_heads
        self.head_dim = attn.head_dim
        self.inf = attn.inf
        self.a_eps = first.adaln.a_norm.eps
        self.s_eps = first.adaln.s_norm.eps
        self.inner = first.transition.a_to_b.out_features
        self.mm_dtype = matmul_dtype
        self._bias_key = None
        self._bias = None

        wn, bn, wr, br = [], [], [], []
        self.w_qkvg, self.b_qkvg, self.w_o, self.w_h, self.w_out = [], [], [], [], []
        with torch.no_grad():
            for layer in layers:
                ad, tad = layer.adaln, layer.transition.adaln
                for norm_lin, lin, has_bias in (
                    (ad.s_norm, ad.s_scale, True),
                    (ad.s_norm, ad.s_bias, False),
                    (tad.s_norm, tad.s_scale, True),
                    (tad.s_norm, tad.s_bias, False),
                ):
                    wn.append(lin.weight * norm_lin.weight[None, :])
                    bn.append(lin.bias if has_bias else torch.zeros_like(lin.weight[:, 0]))
                for gate in (layer.output_projection[0], layer.transition.output_projection[0]):
                    wr.append(gate.weight)
                    br.append(gate.bias)
                a = layer.pair_bias_attn
                self.w_qkvg.append(self._mm(torch.cat([a.proj_q.weight, a.proj_k.weight, a.proj_v.weight, a.proj_g.weight])))
                zeros = torch.zeros_like(a.proj_q.bias)
                self.b_qkvg.append(self._mm(torch.cat([a.proj_q.bias, zeros, zeros, zeros])))
                self.w_o.append(self._mm(a.proj_o.weight))
                tr = layer.transition
                self.w_h.append(self._mm(torch.cat([tr.swish_gate[0].weight, tr.a_to_b.weight])))
                self.w_out.append(self._mm(tr.b_to_a.weight))
            self.w_sn = self._mm(torch.cat(wn))
            self.b_sn = self._mm(torch.cat(bn))
            self.w_sr = self._mm(torch.cat(wr))
            self.b_sr = self._mm(torch.cat(br))

    def _mm(self, t: Tensor) -> Tensor:
        return t.detach().to(self.mm_dtype).contiguous()

    def _lin(self, x: Tensor, w: Tensor, b: Optional[Tensor] = None) -> Tensor:
        return F.linear(x.to(self.mm_dtype), w, b)

    def _bias_mask(self, bias: Tensor, mask: Tensor) -> Tensor:
        """[L, B*H, N, N] fp32 pair bias + key mask, built once per bias tensor."""
        # Keyed on the bias tensor object: within one sampling invocation the
        # sampler passes the same token_trans_bias every step, together with a
        # key mask derived from the same features (re-made by .float() each
        # call, so it cannot be the key). Inference tensors have no version
        # counter; a weak reference avoids matching a reused address.
        key = self._bias_key
        if key is None or key() is not bias or self._bias.shape[-1] != mask.shape[-1]:
            B, N, M, D = bias.shape
            L, H = self.num_layers, self.heads
            b = bias.float().view(B, N, M, L, H).permute(3, 0, 4, 1, 2)
            b = b + ((1 - mask.float()) * -self.inf)[None, :, None, None, :]
            self._bias = b.reshape(L, B * H, N, M).contiguous()
            self._bias_key = weakref.ref(bias)
        return self._bias

    def __call__(self, a: Tensor, s: Tensor, bias: Tensor, mask: Tensor) -> Tensor:
        B, N, D = a.shape
        L, H, dh = self.num_layers, self.heads, self.head_dim
        bm = self._bias_mask(bias, mask)
        a = a.float()
        s = s.float()
        sn = F.layer_norm(s, (D,), eps=self.s_eps)
        mod = self._lin(sn, self.w_sn, self.b_sn).float().view(B, N, L, 4, D)
        gates = torch.sigmoid(self._lin(s, self.w_sr, self.b_sr).float()).view(B, N, L, 2, D)
        scales = torch.sigmoid(mod[:, :, :, 0::2])  # attn AdaLN scale, transition AdaLN scale
        scale_h = 1.0 / (dh**0.5)
        inner = self.inner
        for i in range(L):
            x = F.layer_norm(a, (D,), eps=self.a_eps)
            b = torch.addcmul(mod[:, :, i, 1], scales[:, :, i, 0], x)
            qkvg = self._lin(b, self.w_qkvg[i], self.b_qkvg[i]).float().view(B, N, 4, H, dh)
            q = qkvg[:, :, 0].transpose(1, 2).reshape(B * H, N, dh)
            k = qkvg[:, :, 1].transpose(1, 2).reshape(B * H, N, dh)
            v = qkvg[:, :, 2].transpose(1, 2).reshape(B * H, N, dh)
            scores = torch.baddbmm(bm[i], q, k.transpose(1, 2), alpha=scale_h)
            o = torch.bmm(scores.softmax(dim=-1), v).view(B, H, N, dh).transpose(1, 2).reshape(B, N, D)
            o = torch.sigmoid(qkvg[:, :, 3].reshape(B, N, D)) * o
            a = torch.addcmul(a, gates[:, :, i, 0], self._lin(o, self.w_o[i]).float())
            x = F.layer_norm(a, (D,), eps=self.a_eps)
            b = torch.addcmul(mod[:, :, i, 3], scales[:, :, i, 1], x)
            h = self._lin(b, self.w_h[i])
            u = h[..., :inner] * F.silu(h[..., inner : 2 * inner]) * h[..., 2 * inner :]
            a = torch.addcmul(a, gates[:, :, i, 1], self._lin(u, self.w_out[i]).float())
        return a


_cache: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def fused_for(transformer, matmul_dtype: torch.dtype) -> FusedTokenTransformer:  # noqa: ANN001
    """Fused weights for ``transformer``, built once per module and dtype."""
    per = _cache.setdefault(transformer, {})
    if matmul_dtype not in per:
        per[matmul_dtype] = FusedTokenTransformer(transformer, matmul_dtype)
    return per[matmul_dtype]
