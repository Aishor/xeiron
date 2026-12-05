# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
fusion_z_image.py
===============================================================================
Kernels Triton que fusionan las operaciones pequenas del bloque de Z-Image (Turbo y Base).

Perfil de partida (Base 4b, CFG, 1024x1024, GEMM int8 + atencion cuDNN; 2026-11-02): ~30 % del tiempo de GPU en ~7300 kernels
elementwise/reduccion por cada 4 pasos (RMSNorm de diffusers = 6-8 kernels por llamada, adaLN 1+scale y tanh, silu*x3, norma q/k + RoPE
en complejos fp32). Aqui cada grupo es UN kernel:

  rms_mod        h = rmsnorm(x) * w * (1 + scale[b])                  (attention_norm1 / ffn_norm1 + modulacion)
  rms_gate_res   x = x + tanh(gate[b]) * rmsnorm(y) * w               (attention_norm2 / ffn_norm2 + gate + residual)
  silu_mul       silu(a) * b                                          (FeedForward)
  qk_norm_rope   rope(rmsnorm(q) * w)                                 (norm_q / norm_k + rotary, en sitio de destino)

Calculo en fp32 y un solo redondeo a bf16 al final (diffusers redondea a bf16 en cada paso intermedio): la diferencia es ruido de redondeo.
Activar: XEIRON_FUSION=1 y llamar a activar() antes de generar (lo hace image_inference_engine). Solo cubre la ruta normal (sin
noise_mask, la de omni/edicion): esa sigue con el forward original.
===============================================================================
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit
def _rms_mod_kernel(X, W, SCALE, OUT, D, S, stride_x, stride_s, eps, HAS_SCALE: tl.constexpr, BLOCK: tl.constexpr):
    fila = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    x = tl.load(X + fila * stride_x + cols, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    y = x * r * w
    if HAS_SCALE:
        b = fila // S
        y = y * (1.0 + tl.load(SCALE + b * stride_s + cols, mask=m, other=0.0).to(tl.float32))
    tl.store(OUT + fila * D + cols, y.to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _rms_gate_res_kernel(X, Y, W, GATE, OUT, D, S, stride_x, stride_y, stride_g, eps, HAS_GATE: tl.constexpr, BLOCK: tl.constexpr):
    fila = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    y = tl.load(Y + fila * stride_y + cols, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(y * y, axis=0) / D + eps)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    v = y * r * w
    if HAS_GATE:
        b = fila // S
        v = v * _tanh(tl.load(GATE + b * stride_g + cols, mask=m, other=0.0).to(tl.float32))
    x = tl.load(X + fila * stride_x + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + fila * D + cols, (x + v).to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _silu_mul_kernel(A, B, OUT, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    a = tl.load(A + i, mask=m, other=0.0).to(tl.float32)
    b = tl.load(B + i, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + i, (a * tl.sigmoid(a) * b).to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _qk_norm_rope_kernel(X, W, FR, OUT, H, S, stride_xt, stride_xh, stride_fb, stride_fs, eps, HAS_ROPE: tl.constexpr,
                         HALF: tl.constexpr):
    # una fila = (token, cabeza); X es [B*S, H, D] (vista de la salida de to_q/to_k), D = 2*HALF; pares (re, im) consecutivos
    pid = tl.program_id(0)
    t = pid // H
    h = pid % H
    j = tl.arange(0, HALF)
    base = X + t * stride_xt + h * stride_xh
    re = tl.load(base + 2 * j).to(tl.float32)
    im = tl.load(base + 2 * j + 1).to(tl.float32)
    r = tl.rsqrt((tl.sum(re * re, axis=0) + tl.sum(im * im, axis=0)) / (2 * HALF) + eps)
    re = re * r * tl.load(W + 2 * j).to(tl.float32)
    im = im * r * tl.load(W + 2 * j + 1).to(tl.float32)
    # la referencia redondea a bf16 tras la norma (salida de RMSNorm) antes del rotary
    re = re.to(OUT.dtype.element_ty).to(tl.float32)
    im = im.to(OUT.dtype.element_ty).to(tl.float32)
    if HAS_ROPE:
        b = t // S
        s = t % S
        f = FR + b * stride_fb + s * stride_fs
        c = tl.load(f + 2 * j)
        sn = tl.load(f + 2 * j + 1)
        re, im = re * c - im * sn, re * sn + im * c
    o = OUT + pid * (2 * HALF)
    tl.store(o + 2 * j, re.to(OUT.dtype.element_ty))
    tl.store(o + 2 * j + 1, im.to(OUT.dtype.element_ty))


def _filas(x):
    D = x.shape[-1]
    x2 = x.reshape(-1, D)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    return x2, D


def rms_mod(x, w, scale, eps):
    """rmsnorm(x)*w*(1+scale); x [B,S,D], scale [B,D] (o None)."""
    x2, D = _filas(x)
    out = torch.empty((x2.shape[0], D), dtype=x.dtype, device=x.device)
    S = x.shape[1] if x.dim() == 3 else x2.shape[0]
    _rms_mod_kernel[(x2.shape[0],)](x2, w, scale if scale is not None else x2, out, D, S, x2.stride(0),
                                    scale.stride(0) if scale is not None else 0, eps, HAS_SCALE=scale is not None,
                                    BLOCK=triton.next_power_of_2(D), num_warps=8)
    return out.view(x.shape)


def rms_gate_res(x, y, w, gate, eps):
    """x + tanh(gate)*rmsnorm(y)*w; x, y [B,S,D], gate [B,D] (o None = sin gate)."""
    x2, D = _filas(x)
    y2, _ = _filas(y)
    out = torch.empty_like(x2)
    S = x.shape[1] if x.dim() == 3 else x2.shape[0]
    _rms_gate_res_kernel[(x2.shape[0],)](x2, y2, w, gate if gate is not None else x2, out, D, S, x2.stride(0), y2.stride(0),
                                         gate.stride(0) if gate is not None else 0, eps, HAS_GATE=gate is not None,
                                         BLOCK=triton.next_power_of_2(D), num_warps=8)
    return out.view(x.shape)


def silu_mul(a, b):
    a, b = a.contiguous(), b.contiguous()
    out = torch.empty_like(a)
    n = a.numel()
    _silu_mul_kernel[(triton.cdiv(n, 4096),)](a, b, out, n, BLOCK=4096, num_warps=8)
    return out


def qk_norm_rope(x, w, eps, freqs_cis):
    """x [B,S,H*D] (salida de to_q/to_k) -> [B,S,H,D] normalizado por cabeza y rotado. freqs_cis [B,S,D/2] complejo (o None)."""
    B, S = x.shape[0], x.shape[1]
    D = w.shape[0]
    H = x.shape[-1] // D
    x3 = x.reshape(B * S, H, D)
    if x3.stride(-1) != 1:
        x3 = x3.contiguous()
    out = torch.empty((B, S, H, D), dtype=x.dtype, device=x.device)
    if freqs_cis is not None:
        fr = torch.view_as_real(freqs_cis)
        if fr.dtype != torch.float32:
            fr = fr.float()
        if fr.shape[0] != B:
            fr = fr.expand(B, *fr.shape[1:])
        sfb, sfs = fr.stride(0), fr.stride(1)
    else:
        fr, sfb, sfs = x3, 0, 0
    _qk_norm_rope_kernel[(B * S * H,)](x3, w, fr, out, H, S, x3.stride(0), x3.stride(1), sfb, sfs, eps,
                                       HAS_ROPE=freqs_cis is not None, HALF=D // 2, num_warps=1)
    return out


# ---- parches sobre diffusers --------------------------------------------------------------------------------------------------
def _block_forward(self, x, attn_mask, freqs_cis, adaln_input=None, noise_mask=None, adaln_noisy=None, adaln_clean=None):
    if noise_mask is not None or not x.is_cuda:
        return self._forward_original(x, attn_mask, freqs_cis, adaln_input, noise_mask, adaln_noisy, adaln_clean)
    n1, n2, f1, f2 = self.attention_norm1, self.attention_norm2, self.ffn_norm1, self.ffn_norm2
    if self.modulation:
        mod = self.adaLN_modulation(adaln_input)
        scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=1)
    else:
        scale_msa = gate_msa = scale_mlp = gate_mlp = None
    h = rms_mod(x, n1.weight, scale_msa, n1.eps)
    attn_out = self.attention(h, attention_mask=attn_mask, freqs_cis=freqs_cis)
    x = rms_gate_res(x, attn_out, n2.weight, gate_msa, n2.eps)
    h = rms_mod(x, f1.weight, scale_mlp, f1.eps)
    x = rms_gate_res(x, self.feed_forward(h), f2.weight, gate_mlp, f2.eps)
    return x


def _ff_forward(self, x):
    if not x.is_cuda:
        return self._forward_original(x)
    return self.w2(silu_mul(self.w1(x), self.w3(x)))


def _attn_call(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, freqs_cis=None):
    if attn.norm_q is None or attn.norm_k is None or not hidden_states.is_cuda:
        return self._call_original(attn, hidden_states, encoder_hidden_states, attention_mask, freqs_cis)
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    query = qk_norm_rope(attn.to_q(hidden_states), attn.norm_q.weight, attn.norm_q.eps, freqs_cis)
    key = qk_norm_rope(attn.to_k(hidden_states), attn.norm_k.weight, attn.norm_k.eps, freqs_cis)
    value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
    if attention_mask is not None and attention_mask.ndim == 2:
        attention_mask = attention_mask[:, None, None, :]
    out = dispatch_attention_fn(query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
                                backend=self._attention_backend, parallel_config=self._parallel_config)
    out = attn.to_out[0](out.flatten(2, 3).to(query.dtype))
    if len(attn.to_out) > 1:
        out = attn.to_out[1](out)
    return out


_ACTIVO = False


def activar(forzar: bool = False) -> bool:
    """Parchea ZImageTransformerBlock, FeedForward y ZSingleStreamAttnProcessor (todas las instancias). XEIRON_FUSION=0 lo desactiva."""
    global _ACTIVO
    if _ACTIVO or (not forzar and os.environ.get("XEIRON_FUSION", "1") == "0"):
        return _ACTIVO
    from diffusers.models.transformers import transformer_z_image as zi
    zi.ZImageTransformerBlock._forward_original = zi.ZImageTransformerBlock.forward
    zi.ZImageTransformerBlock.forward = _block_forward
    zi.FeedForward._forward_original = zi.FeedForward.forward
    zi.FeedForward.forward = _ff_forward
    zi.ZSingleStreamAttnProcessor._call_original = zi.ZSingleStreamAttnProcessor.__call__
    zi.ZSingleStreamAttnProcessor.__call__ = _attn_call
    _ACTIVO = True
    return True


def desactivar() -> None:
    global _ACTIVO
    if not _ACTIVO:
        return
    from diffusers.models.transformers import transformer_z_image as zi
    zi.ZImageTransformerBlock.forward = zi.ZImageTransformerBlock._forward_original
    zi.FeedForward.forward = zi.FeedForward._forward_original
    zi.ZSingleStreamAttnProcessor.__call__ = zi.ZSingleStreamAttnProcessor._call_original
    _ACTIVO = False
