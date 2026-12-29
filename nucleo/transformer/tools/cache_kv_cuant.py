# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
cache_kv_cuant.py
===============================================================================
Capas de cache KV cuantizadas (int8 simetrico, fp8_e4m3fn + escala fp16 por
(token, cabeza) e int4 asimetrico por grupos de 32 valores) compatibles con
CUDA Graph para Muse-Glimmer-1.5-30B.

Almacenamiento real por valor (head_dim=128):
  - bf16 (referencia): 2 B/valor -> 16.000 bits/valor
  - int8 / fp8:        1 B/valor + 2 B/(128 valores) = 8.125 bits/valor
                       (~49,2 % de ahorro real de VRAM en la cache KV)
  - int4:              0.5 B/valor + 2 B/(16 valores) = 5 bits/valor
                       (dos codigos por byte + escala y minimo fp16 por grupo
                       de 32 valores; ~68,8 % de ahorro real de VRAM)
  - k8v4:              K en int8 y V en int4 -> 6,56 bits/valor (~59 % de ahorro)

Nota critica (PyTorch 2.14.1+cu130): `index_copy_cuda` no esta implementado
directamente sobre `float8_e4m3fn`; en modo `"fp8"` se escribe siempre mediante
vista de 0 copias `.view(torch.uint8)`.
===============================================================================
"""
from __future__ import annotations

import torch
from transformers.cache_utils import StaticLayer


_TROZO_INT4 = 8192
# modo -> formato de K y de V
MODOS = {"int8": ("int8", "int8"), "fp8": ("fp8", "fp8"), "int4": ("int4", "int4"), "k8v4": ("int8", "int4")}
_DTYPE = {"int8": torch.int8, "fp8": torch.float8_e4m3fn, "int4": torch.uint8}


def _cuantizar(x: torch.Tensor, modo: str) -> tuple[torch.Tensor, torch.Tensor]:
    """x [B, H, T, D] bf16 -> (q, s).

    int8/fp8: q [B, H, T, D], escala fp16 [B, H, T, 1].
    int4: q uint8 [B, H, T, D/2] (dos codigos por byte) y s fp16
    [B, H, T, 2*D/32] (primero las escalas de los grupos de 32 y despues
    los minimos).
    """
    xf = x.float()
    if modo == "int8":
        s = (xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0).to(torch.float16)
        q = (xf / s.float()).round().clamp(-127.0, 127.0).to(torch.int8)
    elif modo == "fp8":
        s = (xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0).to(torch.float16)
        q = (xf / s.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    elif modo == "int4":
        if xf.shape[-1] % 32 != 0:
            raise ValueError(f"int4 requiere D multiplo de 32, recibido {xf.shape[-1]}")
        *lead, d = xf.shape
        grupos = d // 32
        xg = xf.view(*lead, grupos, 32)
        minimo = xg.amin(dim=-1).to(torch.float16)
        escala = ((xg.amax(dim=-1) - xg.amin(dim=-1)) / 15.0).clamp_min(1e-6).to(torch.float16)
        codigos = (
            (xg - minimo.float().unsqueeze(-1)) / escala.float().unsqueeze(-1)
        ).round().clamp(0.0, 15.0).to(torch.uint8)
        pares = codigos.view(*lead, grupos, 16, 2)
        q = (pares[..., 0] | (pares[..., 1] << 4)).view(*lead, d // 2)
        s = torch.cat([escala, minimo], dim=-1)
    else:
        raise ValueError(f"modo KV no soportado: {modo!r} (esperado 'int8', 'fp8' o 'int4')")
    return q, s


def _descuantizar(q: torch.Tensor, s: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if q.dtype == torch.uint8:  # int4: q empaquetado y s = [escalas..., minimos...]
        T = q.shape[2]
        if T > _TROZO_INT4:     # por trozos: los intermedios fp32 de 100K posiciones sumaban ~400 MiB en el prefill
            y = torch.empty((*q.shape[:-1], 2 * q.shape[-1]), dtype=dtype, device=q.device)
            for a in range(0, T, _TROZO_INT4):
                b = min(a + _TROZO_INT4, T)
                y[:, :, a:b] = _descuantizar(q[:, :, a:b], s[:, :, a:b], dtype)
            return y
        grupos = s.shape[-1] // 2
        escala = s[..., :grupos].float()
        minimo = s[..., grupos:].float()
        bajo = (q & 0x0F).to(torch.float32)
        alto = ((q >> 4) & 0x0F).to(torch.float32)
        codigos = torch.stack([bajo, alto], dim=-1).reshape(*q.shape[:-1], -1)
        codigos = codigos.view(*q.shape[:-1], grupos, 32)
        x = codigos * escala.unsqueeze(-1) + minimo.unsqueeze(-1)
        return x.reshape(*q.shape[:-1], -1).to(dtype)
    return q.to(dtype) * s.to(dtype)


def _index_copy_cuant(dst: torch.Tensor, idx: torch.Tensor, src: torch.Tensor) -> None:
    if dst.dtype == torch.float8_e4m3fn:
        dst.view(torch.uint8).index_copy_(2, idx, src.view(torch.uint8))
    else:
        dst.index_copy_(2, idx, src)


class StaticLayerCuant(StaticLayer):
    """Cache KV estatica cuantizada (1 byte/elem + escala fp16) para capas globales."""

    is_sliding = False
    es_cuant = True

    def __init__(self, max_cache_len: int, modo: str = "fp8", **kwargs):
        super().__init__(max_cache_len=max_cache_len)
        if modo not in MODOS:
            raise ValueError(f"modo KV no soportado: {modo!r}")
        self.modo = modo
        self.modo_k, self.modo_v = MODOS[modo]
        self.k_q = None
        self.v_q = None
        self.k_s = None
        self.v_s = None
        self.kv_dtype = torch.bfloat16

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.kv_dtype = key_states.dtype
        self.batch_size, self.num_heads = key_states.shape[:2]
        self.k_head_dim = key_states.shape[-1]
        self.v_head_dim = value_states.shape[-1]
        # Sin reservar buffers bf16 grandes: solo tensores vacios de 0 elementos
        self.keys = torch.empty(0, dtype=self.kv_dtype, device=self.device)
        self.values = torch.empty(0, dtype=self.kv_dtype, device=self.device)
        k_q_dim, k_s_dim = (self.k_head_dim // 2, 2 * self.k_head_dim // 32) if self.modo_k == "int4" else (self.k_head_dim, 1)
        v_q_dim, v_s_dim = (self.v_head_dim // 2, 2 * self.v_head_dim // 32) if self.modo_v == "int4" else (self.v_head_dim, 1)
        self.k_q = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, k_q_dim),
            dtype=_DTYPE[self.modo_k], device=self.device,
        )
        self.v_q = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, v_q_dim),
            dtype=_DTYPE[self.modo_v], device=self.device,
        )
        self.k_s = torch.ones(
            (self.batch_size, self.num_heads, self.max_cache_len, k_s_dim),
            dtype=torch.float16, device=self.device,
        )
        self.v_s = torch.ones(
            (self.batch_size, self.num_heads, self.max_cache_len, v_s_dim),
            dtype=torch.float16, device=self.device,
        )
        self.cumulative_length = self.cumulative_length.to(self.device)
        if not torch.compiler.is_compiling():
            torch._dynamo.mark_static_address(self.k_q)
            torch._dynamo.mark_static_address(self.v_q)
            torch._dynamo.mark_static_address(self.k_s)
            torch._dynamo.mark_static_address(self.v_s)
            torch._dynamo.mark_static_address(self.cumulative_length)
        self.is_initialized = True

    def bytes_kv(self) -> int:
        if not self.is_initialized:
            return 0
        return sum(t.numel() * t.element_size() for t in (self.k_q, self.v_q, self.k_s, self.v_s))

    def reset(self) -> None:
        if self.is_initialized:
            self.cumulative_length.zero_()
            self.k_q.zero_()
            self.v_q.zero_()
            self.k_s.fill_(1.0)
            self.v_s.fill_(1.0)

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        T = key_states.shape[-2]
        kq, ks = _cuantizar(key_states, self.modo_k)
        vq, vs = _cuantizar(value_states, self.modo_v)
        idx = torch.arange(T, device=self.device) + self.cumulative_length
        _index_copy_cuant(self.k_q, idx, kq)
        _index_copy_cuant(self.v_q, idx, vq)
        self.k_s.index_copy_(2, idx, ks)
        self.v_s.index_copy_(2, idx, vs)
        self.cumulative_length.add_(T)
        if T == 1:
            return (
                _descuantizar(self.k_q, self.k_s, self.kv_dtype),
                _descuantizar(self.v_q, self.v_s, self.kv_dtype),
            )
        valid = int(self.cumulative_length)
        return (
            _descuantizar(self.k_q[:, :, :valid], self.k_s[:, :, :valid], self.kv_dtype),
            _descuantizar(self.v_q[:, :, :valid], self.v_s[:, :, :valid], self.kv_dtype),
        )


class CapaGlobalPosCuant(StaticLayerCuant):
    """Capa global cuantizada para el borrador DFlash (como CapaGlobalPos): en modo `verificando` escribe en las posiciones pos_ext + arange(T) y
    la atencion (atencion_multi) lee los codigos directamente, sin descuantizar la cache."""

    pos_ext = None
    verificando = False

    def escribir(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        idx = self.pos_ext + torch.arange(key_states.shape[-2], device=self.device)
        for dst, esc, x, modo in ((self.k_q, self.k_s, key_states, self.modo_k), (self.v_q, self.v_s, value_states, self.modo_v)):
            q, s = _cuantizar(x, modo)
            _index_copy_cuant(dst, idx, q)
            esc.index_copy_(2, idx, s)


class CapaAnilloCuant(StaticLayerCuant):
    """Cache KV en anillo cuantizada (1 byte/elem + escala fp16) para capas de ventana deslizante."""

    is_sliding = True
    anillo = True

    def __init__(self, ventana: int, largo_mascara: int = 0, modo: str = "fp8", tam: int = 0, **kwargs):
        super().__init__(max_cache_len=max(tam, ventana), modo=modo)
        self.ventana = ventana
        self.largo_mascara = max(largo_mascara, self.max_cache_len)

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        T, W = key_states.shape[-2], self.max_cache_len
        kq, ks = _cuantizar(key_states, self.modo_k)
        vq, vs = _cuantizar(value_states, self.modo_v)
        if T == 1:
            idx = (self.cumulative_length % W).reshape(1)
            _index_copy_cuant(self.k_q, idx, kq)
            _index_copy_cuant(self.v_q, idx, vq)
            self.k_s.index_copy_(2, idx, ks)
            self.v_s.index_copy_(2, idx, vs)
            self.cumulative_length.add_(1)
            return (
                _descuantizar(self.k_q, self.k_s, self.kv_dtype),
                _descuantizar(self.v_q, self.v_s, self.kv_dtype),
            )
        c = int(self.cumulative_length)
        if c != 0:
            prev_n = min(c, W)
            prev_idx = (torch.arange(c - prev_n, c, device=self.device)) % W
            k_prev = _descuantizar(self.k_q[:, :, prev_idx], self.k_s[:, :, prev_idx], self.kv_dtype)
            v_prev = _descuantizar(self.v_q[:, :, prev_idx], self.v_s[:, :, prev_idx], self.kv_dtype)
            k_cur = _descuantizar(kq, ks, self.kv_dtype)
            v_cur = _descuantizar(vq, vs, self.kv_dtype)
            k_out = torch.cat((k_prev, k_cur), dim=2)
            v_out = torch.cat((v_prev, v_cur), dim=2)
            n = min(T, W)
            pos = torch.arange(c + T - n, c + T, device=self.device) % W
            _index_copy_cuant(self.k_q, pos, kq[:, :, T - n:])
            _index_copy_cuant(self.v_q, pos, vq[:, :, T - n:])
            self.k_s.index_copy_(2, pos, ks[:, :, T - n:])
            self.v_s.index_copy_(2, pos, vs[:, :, T - n:])
            self.cumulative_length.fill_(c + T)
            return k_out, v_out
        n = min(T, W)
        pos = torch.arange(T - n, T, device=self.device) % W
        _index_copy_cuant(self.k_q, pos, kq[:, :, T - n:])
        _index_copy_cuant(self.v_q, pos, vq[:, :, T - n:])
        self.k_s.index_copy_(2, pos, ks[:, :, T - n:])
        self.v_s.index_copy_(2, pos, vs[:, :, T - n:])
        self.cumulative_length.fill_(T)
        return _descuantizar(kq, ks, self.kv_dtype), _descuantizar(vq, vs, self.kv_dtype)

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return (query_length, 0) if query_length > 1 else (self.largo_mascara, 0)


def bytes_cache_kv(cache) -> int:
    """Suma exacta de bytes de cache KV (bf16 o cuantizada) en todas las capas."""
    total = 0
    for c in cache.layers:
        if hasattr(c, "bytes_kv"):
            total += c.bytes_kv()
        elif getattr(c, "is_initialized", False):
            total += c.keys.numel() * c.keys.element_size() + c.values.numel() * c.values.element_size()
    return total
