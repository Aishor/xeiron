# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
gemma_fusion.py
===============================================================================
Fusion de los kernels elementwise del bloque decoder de Gemma 4 (HF `modeling_gemma4_unified`).
En el decode (T=1) esos kernels pequenos (~3300 por token, ~5 ms de ~20) pesan tanto como la atencion: cada RMSNorm de HF son ~8 kernels
(float, pow, mean, add, pow, mul, mul, to), el RoPE ~6, la suma residual y el `layer_scalar` otros tantos.

Kernels (un programa por fila, todo en fp32 dentro y redondeo a bf16 donde el original redondea):
  _rmsnorm_kernel      : y = rmsnorm(x) * w  [+ residual]  [* escalar]       (normas sandwich, v_norm sin peso, norma final)
  _rmsnorm_rope_kernel : q/k_norm + RoPE (rotate_half) escritos ya en layout [B, H, T, D] (sustituye norm + rope + transpose)
  _gelu_mul_kernel     : gelu_tanh(gate) * up                                  (MLP)

`instalar()` sustituye los forward de Gemma4UnifiedRMSNorm / TextAttention / TextMLP / TextDecoderLayer; `desinstalar()` los restaura.
Opt-out global: XEIRON_SIN_FUSION=1. Las capas con KV compartido (no usadas en el 12B) y las entradas en CPU usan el forward original.
===============================================================================
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_ORIG: dict = {}


@triton.jit
def _rmsnorm_kernel(X, W, R, S, Y, D, eps, HAS_W: tl.constexpr, HAS_R: tl.constexpr, HAS_S: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    x = tl.load(X + row * D + offs, mask=m, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / D
    y = x * tl.rsqrt(ms + eps)
    if HAS_W:
        y = y * tl.load(W + offs, mask=m, other=0.0).to(tl.float32)
    y = y.to(X.dtype.element_ty).to(tl.float32)                  # type_as(hidden_states)
    if HAS_R:
        r = tl.load(R + row * D + offs, mask=m, other=0.0).to(tl.float32)
        y = (r + y).to(X.dtype.element_ty).to(tl.float32)        # residual + hidden (bf16)
    if HAS_S:
        y = y * tl.load(S).to(tl.float32)                         # hidden *= layer_scalar
    tl.store(Y + row * D + offs, y.to(X.dtype.element_ty), mask=m)


@triton.jit
def _rmsnorm_rope_kernel(X, W, COS, SIN, Y, H, T, D, HALF, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)                       # fila de la entrada [B, T, H, D] aplanada: (b*T + t)*H + h
    h = row % H
    bt = row // H
    t = bt % T
    b = bt // T
    offs = tl.arange(0, BLOCK)
    m = offs < HALF
    x1 = tl.load(X + row * D + offs, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(X + row * D + HALF + offs, mask=m, other=0.0).to(tl.float32)
    ms = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
    inv = tl.rsqrt(ms + eps)
    w1 = tl.load(W + offs, mask=m, other=0.0).to(tl.float32)
    w2 = tl.load(W + HALF + offs, mask=m, other=0.0).to(tl.float32)
    n1 = (x1 * inv * w1).to(X.dtype.element_ty).to(tl.float32)
    n2 = (x2 * inv * w2).to(X.dtype.element_ty).to(tl.float32)
    c1 = tl.load(COS + bt * D + offs, mask=m, other=0.0).to(tl.float32)
    c2 = tl.load(COS + bt * D + HALF + offs, mask=m, other=0.0).to(tl.float32)
    s1 = tl.load(SIN + bt * D + offs, mask=m, other=0.0).to(tl.float32)
    s2 = tl.load(SIN + bt * D + HALF + offs, mask=m, other=0.0).to(tl.float32)
    o1 = n1 * c1 - n2 * s1                       # rotate_half(x) = cat(-x2, x1)
    o2 = n2 * c2 + n1 * s2
    base = ((b * H + h) * T + t) * D
    tl.store(Y + base + offs, o1.to(X.dtype.element_ty), mask=m)
    tl.store(Y + base + HALF + offs, o2.to(X.dtype.element_ty), mask=m)


@triton.jit
def _gelu_mul_kernel(G, U, Y, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    g = tl.load(G + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(U + offs, mask=m, other=0.0).to(tl.float32)
    z = 0.7978845608028654 * (g + 0.044715 * g * g * g)
    t = 1.0 - 2.0 / (tl.exp(2.0 * z) + 1.0)      # tanh
    a = (0.5 * g * (1.0 + t)).to(G.dtype.element_ty).to(tl.float32)   # la activacion se redondea a bf16 antes de multiplicar
    tl.store(Y + offs, (a * u).to(G.dtype.element_ty), mask=m)


def rmsnorm_fusionado(x: torch.Tensor, peso, eps: float, residual=None, escalar=None) -> torch.Tensor:
    D = x.shape[-1]
    xc = x.contiguous()
    y = torch.empty_like(xc)
    rows = xc.numel() // D
    r = residual.contiguous() if residual is not None else xc
    _rmsnorm_kernel[(rows,)](xc, peso if peso is not None else xc, r, escalar if escalar is not None else xc, y, D, eps,
                             HAS_W=peso is not None, HAS_R=residual is not None, HAS_S=escalar is not None,
                             BLOCK=triton.next_power_of_2(D), num_warps=4 if D <= 1024 else 8)
    return y.view(x.shape)


def rmsnorm_rope_fusionado(x: torch.Tensor, peso: torch.Tensor, eps: float, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, T, H, D] -> [B, H, T, D] con norma y RoPE aplicados."""
    B, T, H, D = x.shape
    xc = x.contiguous()
    y = torch.empty(B, H, T, D, device=x.device, dtype=x.dtype)
    half = D // 2
    _rmsnorm_rope_kernel[(B * T * H,)](xc, peso, cos.contiguous(), sin.contiguous(), y, H, T, D, half, eps,
                                       BLOCK=triton.next_power_of_2(half), num_warps=4)
    return y


def gelu_mul_fusionado(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g, u = gate.contiguous(), up.contiguous()
    y = torch.empty_like(g)
    n = g.numel()
    _gelu_mul_kernel[(triton.cdiv(n, 1024),)](g, u, y, n, BLOCK=1024)
    return y


def activa() -> bool:
    """True si la fusion esta instalada (la cache en anillo de las capas deslizantes depende de ella)."""
    return bool(_ORIG)


def instalar() -> bool:
    """Sustituye los forward de Gemma 4 por las versiones fusionadas. Devuelve False si no aplica (opt-out o transformers sin Gemma 4)."""
    if os.environ.get("XEIRON_SIN_FUSION"):
        return False
    try:
        from transformers.models.gemma4_unified import modeling_gemma4_unified as M
    except Exception:
        return False
    if _ORIG:
        return True
    _ORIG.update(norm=M.Gemma4UnifiedRMSNorm.forward, attn=M.Gemma4UnifiedTextAttention.forward,
                 mlp=M.Gemma4UnifiedTextMLP.forward, capa=M.Gemma4UnifiedTextDecoderLayer.forward)

    def norm_fwd(self, hidden_states):
        if not hidden_states.is_cuda:
            return _ORIG["norm"](self, hidden_states)
        return rmsnorm_fusionado(hidden_states, self.weight if self.with_scale else None, self.eps)

    def mlp_fwd(self, x):
        if not x.is_cuda:
            return _ORIG["mlp"](self, x)
        return self.down_proj(gelu_mul_fusionado(self.gate_proj(x), self.up_proj(x)))

    def attn_fwd(self, hidden_states, position_embeddings, attention_mask, shared_kv_states, past_key_values=None, **kwargs):
        if self.is_kv_shared_layer or not hidden_states.is_cuda:
            return _ORIG["attn"](self, hidden_states, position_embeddings, attention_mask, shared_kv_states, past_key_values, **kwargs)
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings
        q = self.q_proj(hidden_states).view(hidden_shape)
        query_states = rmsnorm_rope_fusionado(q, self.q_norm.weight, self.q_norm.eps, cos, sin)
        k = self.k_proj(hidden_states).view(hidden_shape)
        v = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else k
        key_states = rmsnorm_rope_fusionado(k, self.k_norm.weight, self.k_norm.eps, cos, sin)
        value_states = rmsnorm_fusionado(v, None, self.v_norm.eps).transpose(1, 2)
        capa = past_key_values.layers[self.layer_idx] if past_key_values is not None else None
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
        if self.store_full_length_kv:
            shared_kv_states[self.layer_type] = key_states, value_states
        if capa is not None and getattr(capa, "verificando", False):
            # bloque de verificacion especulativa (T = K+1 consultas, mascara causal por fila, anillo con holgura): atencion_multi.py
            from nucleo.transformer.Code_Triton.atencion_multi import atencion_multi
            T = query_states.shape[2]
            o = atencion_multi(query_states[0].transpose(0, 1), capa.keys, capa.values, capa.pos_ext.to(torch.int32), self.scaling,
                               ring=bool(getattr(capa, "anillo", False)), ventana=int(getattr(capa, "ventana", 0)))
            return self.o_proj(o.reshape(1, T, -1)), None
        if (capa is not None and query_states.shape[2] == 1 and not os.environ.get("XEIRON_SIN_ATENCION_TRITON")
                and getattr(capa, "is_initialized", False) and key_states.shape[2] == capa.keys.shape[2]):
            from nucleo.transformer.Code_Triton.atencion_decode import atencion_decode, aplicable
            pid = kwargs.get("position_ids")
            if getattr(capa, "anillo", False):
                ok = capa.max_cache_len == capa.ventana           # anillo sin holgura: todos los huecos escritos son validos
                n = capa.cumulative_length.clamp(max=capa.max_cache_len).to(torch.int32).reshape(1) if ok else None
            else:
                ok = pid is not None                              # capa global: posiciones 0..pos
                n = (pid.reshape(-1)[-1:] + 1).to(torch.int32) if ok else None
            if ok and aplicable(query_states, key_states):
                o = atencion_decode(query_states, key_states, value_states, n, self.scaling)
                return self.o_proj(o.transpose(1, 2).reshape(*input_shape, -1).contiguous()), None
        if capa is not None and getattr(capa, "anillo", False) and query_states.shape[2] == 1:
            # decode sobre el anillo: todos los huecos escritos son validos (las ultimas `ventana` posiciones); mascara en tensor
            mascara = capa.mascara_decode()
            o = torch.nn.functional.scaled_dot_product_attention(query_states, key_states, value_states, attn_mask=mascara,
                                                                 scale=self.scaling, enable_gqa=True)
            return self.o_proj(o.transpose(1, 2).reshape(*input_shape, -1).contiguous()), None
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, M.eager_attention_forward)
        attn_output, attn_weights = attention_interface(
            self, query_states, key_states, value_states, attention_mask,
            dropout=self.attention_dropout if self.training else 0.0, scaling=self.scaling,
            sliding_window=self.sliding_window, **kwargs)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights

    def capa_fwd(self, hidden_states, shared_kv_states=None, position_embeddings=None, attention_mask=None,
                 position_ids=None, past_key_values=None, **kwargs):
        if not hidden_states.is_cuda:
            return _ORIG["capa"](self, hidden_states, shared_kv_states, position_embeddings, attention_mask,
                                 position_ids, past_key_values, **kwargs)
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h, _ = self.self_attn(hidden_states=h, position_embeddings=position_embeddings, attention_mask=attention_mask,
                              shared_kv_states=shared_kv_states, position_ids=position_ids,
                              past_key_values=past_key_values, **kwargs)
        n = self.post_attention_layernorm
        h = rmsnorm_fusionado(h, n.weight, n.eps, residual=residual)          # norma + residual
        residual = h
        h = self.pre_feedforward_layernorm(h)
        h = self.mlp(h)
        n = self.post_feedforward_layernorm
        return rmsnorm_fusionado(h, n.weight, n.eps, residual=residual, escalar=self.layer_scalar)   # norma + residual + layer_scalar

    M.Gemma4UnifiedRMSNorm.forward = norm_fwd
    M.Gemma4UnifiedTextMLP.forward = mlp_fwd
    M.Gemma4UnifiedTextAttention.forward = attn_fwd
    M.Gemma4UnifiedTextDecoderLayer.forward = capa_fwd
    return True


def desinstalar() -> None:
    if not _ORIG:
        return
    from transformers.models.gemma4_unified import modeling_gemma4_unified as M
    M.Gemma4UnifiedRMSNorm.forward = _ORIG["norm"]
    M.Gemma4UnifiedTextAttention.forward = _ORIG["attn"]
    M.Gemma4UnifiedTextMLP.forward = _ORIG["mlp"]
    M.Gemma4UnifiedTextDecoderLayer.forward = _ORIG["capa"]
    _ORIG.clear()
