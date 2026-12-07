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
COMPILE_ENV_VAR = "BOLTZ_FUSED_DENOISER_COMPILE"  # experimental: torch.compile the layer loop
ATTN_KERNEL_ENV_VAR = "BOLTZ_MPS_TOKEN_ATTN_KERNEL"  # MPS Metal attention kernel (default on)
GEMM_ENV_VAR = "BOLTZ_MPS_TENSOR_GEMM"  # Metal tensor-op GEMMs in the fused loop (opt-in: =1)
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
        self._bias_n = None
        self._compiled = None
        w_dev = first.pair_bias_attn.proj_q.weight.device
        # One Metal kernel per layer for attention (MPS, head dim 48): the 1/sqrt(d)
        # scale is folded into the q projection and the bias is prepped once per run.
        self.attn_kernel = (
            w_dev.type == "mps"
            and self.head_dim == 48
            and os.environ.get(ATTN_KERNEL_ENV_VAR, "1").strip().lower() not in ("0", "off", "false")
        )
        q_scale = self.head_dim**-0.5 if self.attn_kernel else 1.0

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
                self.w_qkvg.append(
                    self._mm(torch.cat([a.proj_q.weight * q_scale, a.proj_k.weight, a.proj_v.weight, a.proj_g.weight]))
                )
                zeros = torch.zeros_like(a.proj_q.bias)
                self.b_qkvg.append(self._mm(torch.cat([a.proj_q.bias * q_scale, zeros, zeros, zeros])))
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
        if key is None or key() is not bias or self._bias_n != mask.shape[-1]:
            B, N, M, D = bias.shape
            L, H = self.num_layers, self.heads
            b = bias.float().view(B, N, M, L, H).permute(3, 0, 4, 1, 2)
            key_mask = (1 - mask.float()) * -self.inf
            if self.attn_kernel:
                from boltz.model.layers.triangular_attention.mps_kernel import prep_token_bias

                self._bias = prep_token_bias(b, key_mask)
            else:
                b = b + key_mask[None, :, None, None, :]
                self._bias = b.reshape(L, B * H, N, M).contiguous()
            self._bias_key = weakref.ref(bias)
            self._bias_n = mask.shape[-1]
        return self._bias

    def __call__(self, a: Tensor, s: Tensor, bias: Tensor, mask: Tensor) -> Tensor:
        bm = self._bias_mask(bias, mask)
        if self._compiled is not None:
            return self._compiled(self._weights(), a, s, bm)
        if self.attn_kernel:
            return _layers_metal(self._meta(), self._weights(), a, s, bm)
        return _layers(self._meta(), self._weights(), a, s, bm)

    def _meta(self) -> tuple:
        return (
            self.num_layers, self.heads, self.head_dim, self.a_eps, self.s_eps, self.inner, self.mm_dtype,
            self.attn_kernel,
        )

    def _weights(self) -> tuple:
        return (self.w_sn, self.b_sn, self.w_sr, self.b_sr, self.w_qkvg, self.b_qkvg, self.w_o, self.w_h, self.w_out)

    def enable_compile(self) -> None:
        """torch.compile the layer loop (static shapes; MPS Metal buffer cap)."""
        meta = self._meta()
        fn = torch.compile(
            lambda w, a, s, bm: _layers(meta, w, a, s, bm),
            dynamic=False,
            options={"max_fusion_unique_io_buffers": 24},
        )
        self._compiled = fn


def _layers(meta: tuple, w: tuple, a: Tensor, s: Tensor, bm: Tensor) -> Tensor:
    L, H, dh, a_eps, s_eps, inner, mm, attn_kernel = meta
    w_sn, b_sn, w_sr, b_sr, w_qkvg, b_qkvg, w_o, w_h, w_out = w
    B, N, D = a.shape

    def lin(x: Tensor, wt: Tensor, bias: Optional[Tensor] = None) -> Tensor:
        return F.linear(x.to(mm), wt, bias)

    a = a.float()
    s = s.float()
    sn = F.layer_norm(s, (D,), eps=s_eps)
    mod = lin(sn, w_sn, b_sn).float().view(B, N, L, 4, D)
    gates = torch.sigmoid(lin(s, w_sr, b_sr).float()).view(B, N, L, 2, D)
    scales = torch.sigmoid(mod[:, :, :, 0::2])  # attn AdaLN scale, transition AdaLN scale
    for i in range(L):
        x = F.layer_norm(a, (D,), eps=a_eps)
        b = torch.addcmul(mod[:, :, i, 1], scales[:, :, i, 0], x)
        if attn_kernel:
            qkvg = lin(b, w_qkvg[i], b_qkvg[i]).view(B, N, 4, H, dh)
            tb, mb = bm
            o = _token_attention(qkvg[:, :, 0], qkvg[:, :, 1], qkvg[:, :, 2], qkvg[:, :, 3], mb, tb[i])
            a = torch.addcmul(a, gates[:, :, i, 0], lin(o.view(B, N, D), w_o[i]).float())
        else:
            qkvg = lin(b, w_qkvg[i], b_qkvg[i]).float().view(B, N, 4, H, dh)
            a = _attention_block(a, qkvg, bm[i], gates[:, :, i, 0], w_o[i], lin, B, N, D, H, dh)
        x = F.layer_norm(a, (D,), eps=a_eps)
        b = torch.addcmul(mod[:, :, i, 3], scales[:, :, i, 1], x)
        h = lin(b, w_h[i])
        u = h[..., :inner] * F.silu(h[..., inner : 2 * inner]) * h[..., 2 * inner :]
        a = torch.addcmul(a, gates[:, :, i, 1], lin(u, w_out[i]).float())
    return a


def _layers_metal(meta: tuple, w: tuple, a: Tensor, s: Tensor, bm: tuple) -> Tensor:
    """The layer loop as Metal kernels (MPS).

    Per layer: qkvg projection, fused attention (+ output gate), output projection with
    the gated residual update fused in, LayerNorm + AdaLN, SwiGLU transition projection
    (three matmuls + activation in one kernel), output projection + residual, LayerNorm +
    AdaLN for the next layer. With fp16/bf16 matmuls every step is a compile_shader kernel
    (Metal tensor-op GEMMs); with fp32 the projections use PyTorch matmuls.
    """
    from boltz.model.layers import mps_gemm
    from boltz.model.layers.mps_rowwise import ln_mod, resid_ln_mod, swiglu
    from boltz.model.layers.triangular_attention.mps_kernel import token_attention

    L, H, dh, a_eps, s_eps, inner, mm, _ = meta
    w_sn, b_sn, w_sr, b_sr, w_qkvg, b_qkvg, w_o, w_h, w_out = w
    B, N, D = a.shape
    tb, mb = bm
    gemm = mps_gemm.supported(mm) and _gemm_ok()
    F_linear = F.linear
    if mm == torch.float32:
        from boltz.model.layers import mps_split_gemm

        if mps_split_gemm.enabled():
            F_linear = mps_split_gemm.linear  # fp32-accurate split-fp16 tensor-op GEMMs
    a = a.float().contiguous().clone()
    s = s.float()
    sn = F.layer_norm(s, (D,), eps=s_eps)
    mod = F_linear(sn.to(mm), w_sn, b_sn).float().view(B, N, L, 4, D)
    gates = torch.sigmoid(F_linear(s.to(mm), w_sr, b_sr).float()).view(B, N, L, 2, D)
    scales = torch.sigmoid(mod[:, :, :, 0::2]).contiguous()  # [B, N, L, 2, D]
    x = ln_mod(a, mod[:, :, 0, 1], scales[:, :, 0, 0], a_eps, mm)
    for i in range(L):
        if gemm:
            qkvg = mps_gemm.linear(x, w_qkvg[i], b_qkvg[i]).view(B, N, 4, H, dh)
        else:
            qkvg = F_linear(x, w_qkvg[i], b_qkvg[i]).view(B, N, 4, H, dh)
        o = token_attention(qkvg[:, :, 0], qkvg[:, :, 1], qkvg[:, :, 2], qkvg[:, :, 3], mb, tb[i]).view(B, N, D)
        if gemm:
            mps_gemm.linear_residual(o, w_o[i], a, gates[:, :, i, 0])
            x = ln_mod(a, mod[:, :, i, 3], scales[:, :, i, 1], a_eps, mm)
            mps_gemm.linear_residual(mps_gemm.linear_swiglu(x, w_h[i]), w_out[i], a, gates[:, :, i, 1])
            if i + 1 < L:
                x = ln_mod(a, mod[:, :, i + 1, 1], scales[:, :, i + 1, 0], a_eps, mm)
            continue
        y = F_linear(o, w_o[i])
        x = resid_ln_mod(a, gates[:, :, i, 0], y, mod[:, :, i, 3], scales[:, :, i, 1], a_eps)
        y = F_linear(swiglu(F_linear(x, w_h[i])), w_out[i])
        if i + 1 < L:
            x = resid_ln_mod(a, gates[:, :, i, 1], y, mod[:, :, i + 1, 1], scales[:, :, i + 1, 0], a_eps)
        else:
            a = torch.addcmul(a, gates[:, :, i, 1], y.float())
    return a


_GEMM_OK = None


def _gemm_ok() -> bool:
    """Metal tensor-op GEMMs: opt-in (not yet faster than MPS matmuls), and only if this OS can compile them."""
    global _GEMM_OK
    if os.environ.get(GEMM_ENV_VAR, "0").strip().lower() not in ("1", "on", "true"):
        return False
    if _GEMM_OK is None:
        from boltz.model.layers import mps_gemm

        _GEMM_OK = mps_gemm.available()
    return _GEMM_OK


def _token_attention(q, k, v, g, mb, tb):  # noqa: ANN001, ANN202
    from boltz.model.layers.triangular_attention.mps_kernel import token_attention

    return token_attention(q, k, v, g, mb, tb)


def _attention_block(a, qkvg, bm, gate, w_o, lin, B, N, D, H, dh):  # noqa: ANN001, ANN202, N803
    """Gated pair-bias attention + residual update with PyTorch ops (fp32 scores)."""
    q = qkvg[:, :, 0].transpose(1, 2).reshape(B * H, N, dh)
    k = qkvg[:, :, 1].transpose(1, 2).reshape(B * H, N, dh)
    v = qkvg[:, :, 2].transpose(1, 2).reshape(B * H, N, dh)
    scores = torch.baddbmm(bm, q, k.transpose(1, 2), alpha=1.0 / (dh**0.5))
    o = torch.bmm(scores.softmax(dim=-1), v).view(B, H, N, dh).transpose(1, 2).reshape(B, N, D)
    o = torch.sigmoid(qkvg[:, :, 3].reshape(B, N, D)) * o
    return torch.addcmul(a, gate, lin(o, w_o).float())


_cache: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def fused_for(transformer, matmul_dtype: torch.dtype) -> FusedTokenTransformer:  # noqa: ANN001
    """Fused weights for ``transformer``, built once per module and dtype."""
    per = _cache.setdefault(transformer, {})
    if matmul_dtype not in per:
        fused = FusedTokenTransformer(transformer, matmul_dtype)
        if os.environ.get(COMPILE_ENV_VAR, "0").strip().lower() in ("1", "true", "on"):
            fused.enable_compile()
        per[matmul_dtype] = fused
    return per[matmul_dtype]


# ---------------------------------------------------------------------------------------------
# Atom transformer (windowed attention) for inference on MPS: fewer, larger launches.
# ---------------------------------------------------------------------------------------------
_atom_cache: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def atom_fused_ok(a: Tensor, conditioning_cache, multiplicity: int) -> bool:  # noqa: ANN001
    """Fused atom-transformer path: MPS inference, opt-in together with the fused denoiser."""
    return (
        a.is_mps
        and a.dtype == torch.float32
        and multiplicity == 1
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("mps")
        and requested_dtype(a.device) is not None
    )


def _atom_weights(dt) -> dict:  # noqa: ANN001
    """Concatenated fp32 weights of every layer, built once per transformer."""
    hit = _atom_cache.get(dt)
    if hit is not None:
        return hit
    qkvg, bqkvg, wo, wh, wout = [], [], [], [], []
    with torch.no_grad():
        for layer in dt.layers:
            a = layer.pair_bias_attn
            qkvg.append(torch.cat([a.proj_q.weight, a.proj_k.weight, a.proj_v.weight, a.proj_g.weight]).contiguous())
            z = torch.zeros_like(a.proj_q.bias)
            bqkvg.append(torch.cat([a.proj_q.bias, z, z, z]).contiguous())
            wo.append(a.proj_o.weight)
            tr = layer.transition
            wh.append(torch.cat([tr.swish_gate[0].weight, tr.a_to_b.weight]).contiguous())
            wout.append(tr.b_to_a.weight)
    hit = {"qkvg": qkvg, "bqkvg": bqkvg, "wo": wo, "wh": wh, "wout": wout, "bias_key": None, "bias": None}
    _atom_cache[dt] = hit
    return hit


def atom_transformer_forward(atom_tr, q: Tensor, c: Tensor, bias: Tensor, mask: Tensor, to_keys, cache) -> Tensor:  # noqa: ANN001
    """AtomTransformer.forward for inference (multiplicity 1, conditioning cache), fp32 throughout.

    Same math as the layer-by-layer path: keys/values are projected per atom and then mapped into the
    key windows (to_keys is an exact one-hot map), all four projections run as one GEMM, the
    windowed attention runs as one SDPA call per layer, and AdaLN/residual/SwiGLU use the fused row kernels.
    """
    from boltz.model.layers.mps_rowwise import ln_mod, resid_ln_mod, swiglu

    W, Hk = atom_tr.attn_window_queries, atom_tr.attn_window_keys
    dt = atom_tr.diffusion_transformer
    layers = dt.layers
    L = len(layers)
    B, N, D = q.shape
    NW = N // W
    heads = layers[0].pair_bias_attn.num_heads
    hd = D // heads
    w = _atom_weights(dt)

    # timestep-invariant per call: additive attention bias (pair bias + key mask) for every layer
    # Keyed on the conditioning tensor the bias views come from: it lives for one sampling run, and the atom
    # mask belongs to the same prediction (a fresh repeat of it is passed every step, so it cannot be the key).
    root = bias._base if bias._base is not None else bias
    key = w["bias_key"]
    if key is None or key() is not root:
        kmask = to_keys(mask.float().view(B, N, 1)).view(B * NW, Hk)
        neg = (1 - kmask)[:, None, None, :] * -layers[0].pair_bias_attn.inf  # [B*NW, 1, 1, Hk]
        pb = bias.view(B * NW, W, Hk, L, heads).permute(3, 0, 4, 1, 2)  # [L, B*NW, heads, W, Hk]
        w["bias"] = (pb + neg[None]).contiguous()
        w["bias_key"] = weakref.ref(root)
    attn_bias = w["bias"]

    cw = c.view(B * NW, W, -1)
    a = q.view(B * NW, W, D).contiguous().clone()
    eps = layers[0].adaln.a_norm.eps
    def modulation(adaln):  # noqa: ANN001, ANN202
        if cache is not None:
            return cache.modulation(adaln, cw)
        n = adaln.s_norm(cw)
        return torch.sigmoid(adaln.s_scale(n)), adaln.s_bias(n)

    def gate_of(proj):  # noqa: ANN001, ANN202
        return cache.gate(proj, cw) if cache is not None else proj(cw)

    mods = [modulation(layer.adaln) for layer in layers]  # (scale, shift)
    tmods = [modulation(layer.transition.adaln) for layer in layers]
    x = ln_mod(a, mods[0][1], mods[0][0], eps, torch.float32)
    for i, layer in enumerate(layers):
        qkvg = F.linear(x, w["qkvg"][i], w["bqkvg"][i])  # [B*NW, W, 4D]
        # window gather of the per-atom k/v (to_keys is an exact one-hot map; as a matmul it beats gather on MPS)
        kv = to_keys(qkvg[..., D:3 * D].reshape(B, N, 2 * D)).view(B * NW, Hk, 2, heads, hd)
        qh = qkvg[..., :D].view(B * NW, W, heads, hd).transpose(1, 2)
        o = F.scaled_dot_product_attention(
            qh, kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2), attn_mask=attn_bias[i], scale=hd**-0.5
        )
        o = o.transpose(1, 2).reshape(B * NW, W, D)
        y = F.linear(torch.sigmoid(qkvg[..., 3 * D:]) * o, w["wo"][i])
        gate = gate_of(layer.output_projection)
        x = resid_ln_mod(a, gate, y, tmods[i][1], tmods[i][0], eps)
        y = F.linear(swiglu(F.linear(x, w["wh"][i])), w["wout"][i])
        gate = gate_of(layer.transition.output_projection)
        if i + 1 < L:
            x = resid_ln_mod(a, gate, y, mods[i + 1][1], mods[i + 1][0], eps)
        else:
            a = torch.addcmul(a, gate, y)
    return a.view(B, N, D)
