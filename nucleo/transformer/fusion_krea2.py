# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
fusion_krea2.py
===============================================================================
Kernels Triton que fusionan las operaciones pequenas del bloque de Krea 2 (diffusers Krea2Transformer2DModel; Turbo y Raw comparten
arquitectura).

  mod_norm      h = (1 + temb[b,ks] + T[ks]) * rmsnorm32(x)*(1+w) + (temb[b,kh] + T[kh])   (norm1/norm2 + modulacion; T = scale_shift_table)
  gate_res      x = x + (temb[b,kg] + T[kg]) * y                                          (pregate/postgate + residual)
  qk_norm_rope  rope_entrelazado(rmsnorm32(q)*(1+w))                                       (norm_q / norm_k + rotary, pares (2j, 2j+1))
  sig_mul       h * sigmoid(gate)                                                          (puerta de salida de la atencion)
  silu_mul      silu(a) * b                                                                (Krea2SwiGLU)

Calculo en fp32 con los mismos redondeos a bf16 que la referencia en los puntos donde la referencia vuelve a bf16 (salida de la norma).
Activar: XEIRON_FUSION=1 (por defecto), lo llama image_inference_engine. Si un kernel falla, se avisa y se vuelve al forward original.
===============================================================================
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _mod_norm_kernel(X, W, TEMB, TAB, OUT, D, S, stride_x, stride_tb, eps, KS: tl.constexpr, KH: tl.constexpr,
                     BLOCK: tl.constexpr):
    fila = tl.program_id(0)
    b = fila // S
    c = tl.arange(0, BLOCK)
    m = c < D
    x = tl.load(X + fila * stride_x + c, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    y = (x * r * (1.0 + tl.load(W + c, mask=m, other=0.0).to(tl.float32))).to(OUT.dtype.element_ty).to(tl.float32)
    sc = tl.load(TEMB + b * stride_tb + KS * D + c, mask=m, other=0.0).to(tl.float32) + tl.load(TAB + KS * D + c, mask=m, other=0.0).to(tl.float32)
    sh = tl.load(TEMB + b * stride_tb + KH * D + c, mask=m, other=0.0).to(tl.float32) + tl.load(TAB + KH * D + c, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + fila * D + c, ((1.0 + sc) * y + sh).to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _gate_res_kernel(X, Y, TEMB, TAB, OUT, D, S, stride_x, stride_y, stride_tb, KG: tl.constexpr, BLOCK: tl.constexpr):
    fila = tl.program_id(0)
    b = fila // S
    c = tl.arange(0, BLOCK)
    m = c < D
    g = tl.load(TEMB + b * stride_tb + KG * D + c, mask=m, other=0.0).to(tl.float32) + tl.load(TAB + KG * D + c, mask=m, other=0.0).to(tl.float32)
    y = tl.load(Y + fila * stride_y + c, mask=m, other=0.0).to(tl.float32)
    x = tl.load(X + fila * stride_x + c, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + fila * D + c, (x + g * y).to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _qk_norm_rope_kernel(X, W, COS, SIN, OUT, H, S, stride_xt, eps, D: tl.constexpr, HAS_ROPE: tl.constexpr):
    # fila = (token, cabeza); X [B*S, H*D] contiguo por cabeza; pares entrelazados (2j, 2j+1); COS/SIN [S, D] fp32
    pid = tl.program_id(0)
    t = pid // H
    h = pid % H
    j = tl.arange(0, D // 2)
    base = X + t * stride_xt + h * D
    re = tl.load(base + 2 * j).to(tl.float32)
    im = tl.load(base + 2 * j + 1).to(tl.float32)
    r = tl.rsqrt((tl.sum(re * re, axis=0) + tl.sum(im * im, axis=0)) / D + eps)
    re = (re * r * (1.0 + tl.load(W + 2 * j).to(tl.float32))).to(OUT.dtype.element_ty).to(tl.float32)
    im = (im * r * (1.0 + tl.load(W + 2 * j + 1).to(tl.float32))).to(OUT.dtype.element_ty).to(tl.float32)
    if HAS_ROPE:
        s = t % S
        c0 = tl.load(COS + s * D + 2 * j)
        c1 = tl.load(COS + s * D + 2 * j + 1)
        s0 = tl.load(SIN + s * D + 2 * j)
        s1 = tl.load(SIN + s * D + 2 * j + 1)
        re, im = re * c0 - im * s0, im * c1 + re * s1
    o = OUT + pid * D
    tl.store(o + 2 * j, re.to(OUT.dtype.element_ty))
    tl.store(o + 2 * j + 1, im.to(OUT.dtype.element_ty))


@triton.jit
def _sig_mul_kernel(A, G, OUT, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    a = tl.load(A + i, mask=m, other=0.0).to(tl.float32)
    g = tl.load(G + i, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + i, (a * tl.sigmoid(g)).to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _silu_mul_kernel(A, B, OUT, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    a = tl.load(A + i, mask=m, other=0.0).to(tl.float32)
    b = tl.load(B + i, mask=m, other=0.0).to(tl.float32)
    sa = (a * tl.sigmoid(a)).to(OUT.dtype.element_ty).to(tl.float32)
    tl.store(OUT + i, (sa * b).to(OUT.dtype.element_ty), mask=m)


def _filas(x):
    D = x.shape[-1]
    x2 = x.reshape(-1, D)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    return x2, D


def _temb2(temb):
    t = temb.reshape(temb.shape[0], -1)
    return t if t.stride(-1) == 1 else t.contiguous()


def mod_norm(x, norm, temb, tab, ks, kh):
    x2, D = _filas(x)
    t = _temb2(temb)
    out = torch.empty((x2.shape[0], D), dtype=x.dtype, device=x.device)
    _mod_norm_kernel[(x2.shape[0],)](x2, norm.weight, t, tab, out, D, x.shape[1], x2.stride(0), t.stride(0), norm.eps,
                                     KS=ks, KH=kh, BLOCK=triton.next_power_of_2(D), num_warps=8)
    return out.view(x.shape)


def gate_res(x, y, temb, tab, kg):
    x2, D = _filas(x)
    y2, _ = _filas(y)
    t = _temb2(temb)
    out = torch.empty_like(x2)
    _gate_res_kernel[(x2.shape[0],)](x2, y2, t, tab, out, D, x.shape[1], x2.stride(0), y2.stride(0), t.stride(0), KG=kg,
                                     BLOCK=triton.next_power_of_2(D), num_warps=8)
    return out.view(x.shape)


def qk_norm_rope(x, heads, norm, rope):
    """x [B, S, H*D] (salida de to_q/to_k) -> [B, S, H, D]."""
    B, S = x.shape[0], x.shape[1]
    D = norm.weight.shape[0]
    x2 = x.reshape(B * S, heads * D)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    out = torch.empty((B, S, heads, D), dtype=x.dtype, device=x.device)
    if rope is not None:
        cos, sin = rope
        cos = cos.float().contiguous()
        sin = sin.float().contiguous()
    else:
        cos = sin = x2
    _qk_norm_rope_kernel[(B * S * heads,)](x2, norm.weight, cos, sin, out, heads, S, x2.stride(0), norm.eps, D=D,
                                           HAS_ROPE=rope is not None, num_warps=1)
    return out


def _elem(kernel, a, b):
    a, b = a.contiguous(), b.contiguous()
    out = torch.empty_like(a)
    n = a.numel()
    kernel[(triton.cdiv(n, 4096),)](a, b, out, n, BLOCK=4096, num_warps=8)
    return out


# ---- parches sobre diffusers ----------------------------------------------------------------------------------------------------
def _block_forward(self, hidden_states, temb, image_rotary_emb, attention_mask=None):
    tab = self.scale_shift_table
    if tab.dtype != torch.float32 or not tab.is_contiguous():
        tab = tab.float().contiguous()
    h = mod_norm(hidden_states, self.norm1, temb, tab, 0, 1)
    attn_out = self.attn(h, attention_mask=attention_mask, image_rotary_emb=image_rotary_emb)
    x = gate_res(hidden_states, attn_out, temb, tab, 2)
    h = mod_norm(x, self.norm2, temb, tab, 3, 4)
    return gate_res(x, self.ff(h), temb, tab, 5)


def _attn_call(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    query = qk_norm_rope(attn.to_q(hidden_states), attn.num_heads, attn.norm_q, image_rotary_emb)
    key = qk_norm_rope(attn.to_k(hidden_states), attn.num_kv_heads, attn.norm_k, image_rotary_emb)
    value = attn.to_v(hidden_states).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
    gate = attn.to_gate(hidden_states)
    out = dispatch_attention_fn(query, key, value, attn_mask=attention_mask, enable_gqa=attn.num_heads != attn.num_kv_heads,
                                backend=self._attention_backend, parallel_config=self._parallel_config)
    out = _elem(_sig_mul_kernel, out.flatten(2, 3), gate)
    return attn.to_out[0](out)


def _ff_forward(self, hidden_states):
    return self.down(_elem(_silu_mul_kernel, self.gate(hidden_states), self.up(hidden_states)))


_ACTIVO = False
_ORIG = {}


def _seguro(nombre, rapido, i_tensor):
    def f(self, *a, **k):
        x = a[i_tensor] if len(a) > i_tensor else None
        if _ACTIVO and torch.is_tensor(x) and x.is_cuda:
            try:
                return rapido(self, *a, **k)
            except Exception as e:  # noqa: BLE001
                print(f"  [WARN] fusion Krea2 desactivada ({nombre}): {e}")
                desactivar()
        return _ORIG[nombre](self, *a, **k)
    return f


def activar(forzar: bool = False) -> bool:
    global _ACTIVO
    if _ACTIVO or (not forzar and os.environ.get("XEIRON_FUSION", "1") == "0"):
        return _ACTIVO
    from diffusers.models.transformers import transformer_krea2 as kr
    _ORIG.update(bloque=kr.Krea2TransformerBlock.forward, atencion=kr.Krea2AttnProcessor.__call__, ffn=kr.Krea2SwiGLU.forward)
    kr.Krea2TransformerBlock.forward = _seguro("bloque", _block_forward, 0)
    kr.Krea2AttnProcessor.__call__ = _seguro("atencion", _attn_call, 1)
    kr.Krea2SwiGLU.forward = _seguro("ffn", _ff_forward, 0)
    _ACTIVO = True
    return True


def desactivar() -> None:
    global _ACTIVO
    if not _ORIG:
        return
    from diffusers.models.transformers import transformer_krea2 as kr
    kr.Krea2TransformerBlock.forward = _ORIG["bloque"]
    kr.Krea2AttnProcessor.__call__ = _ORIG["atencion"]
    kr.Krea2SwiGLU.forward = _ORIG["ffn"]
    _ACTIVO = False
