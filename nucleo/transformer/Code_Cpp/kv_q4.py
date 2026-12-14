# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
kv_q4.py - cache KV de atencion completa a 4 bits (Hadamard + Lloyd-Max) y atencion de decode sin
descomprimirla (kernels en kv_q4.cuh, compilados con NVRTC).

Uso por capa de atencion completa (head_dim 256, GQA):
    cache = CacheKVq4(n_capas, n_kv, max_len, device)
    cache.escribir(capa, k, v, pos)          # k, v [T, n_kv, 256] (SIN rotar); pos: tensor int64 [1] en GPU
    o = cache.atender(capa, q, pos)          # q [T, n_kv*G, 256] (SIN rotar) -> [T, n_kv*G, 256] fp32
La rotacion (Hadamard 256, ortogonal y simetrica) se aplica aqui a q/k/v y se deshace en la salida.
Todo es capturable en CUDA Graph: sin sincronizaciones ni asignaciones en escribir/atender; la
longitud valida (pos + T) se lee en GPU.
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path

import torch

from nucleo.transformer.Code_Cpp.nvrtc_engine import compile_cuda_kernel, launch_kernel

_SRC = Path(__file__).parent / "kv_q4.cuh"
_K = {}
HD = 256


def _kernel(nombre):
    if nombre not in _K:
        _K[nombre] = compile_cuda_kernel(_SRC.read_text(encoding="utf-8"), nombre, nombre + ".cu")
        assert _K[nombre] is not None, f"no compila {nombre}"
    return _K[nombre]


def _p(v):
    return ctypes.cast(ctypes.byref(v), ctypes.c_void_p)


def hadamard(n: int, device, dtype=torch.float32) -> torch.Tensor:
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (H / math.sqrt(n)).to(device=device, dtype=dtype)


class CacheKVq4:
    def __init__(self, n_capas: int, n_kv: int, max_len: int, device, grupo: int = 6, bloques: int = 32):
        self.n_kv, self.max_len, self.G, self.S = n_kv, max_len, grupo, bloques
        u8, f32 = dict(dtype=torch.uint8, device=device), dict(dtype=torch.float32, device=device)
        self.kc = torch.zeros(n_capas, n_kv, max_len, HD // 2, **u8)
        self.vc = torch.zeros(n_capas, n_kv, max_len, HD // 2, **u8)
        self.ks = torch.zeros(n_capas, n_kv, max_len, **f32)
        self.vs = torch.zeros(n_capas, n_kv, max_len, **f32)
        self.H = hadamard(HD, device, torch.bfloat16)
        Rmax = 4 * grupo
        self.po = torch.empty(n_kv, Rmax, bloques, HD, **f32)
        self.pml = torch.empty(n_kv, Rmax, bloques, 2, **f32)
        self.out = {t: torch.empty(t, n_kv * grupo, HD, **f32) for t in (1, 2, 3, 4)}
        self.qr = {t: torch.empty(t, n_kv * grupo, HD, dtype=torch.bfloat16, device=device) for t in (1, 2, 3, 4)}
        self.out_bf16 = {t: torch.empty(t, n_kv * grupo, HD, dtype=torch.bfloat16, device=device) for t in (1, 2, 3, 4)}
        self.escala = HD ** -0.5

    def bytes_por_token(self) -> int:
        return self.kc.shape[0] * self.n_kv * 2 * (HD // 2 + 4)

    def _rotar(self, x):
        return (x.to(torch.bfloat16) @ self.H).contiguous()

    def escribir(self, capa: int, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor):
        T = k.shape[0]
        for x, c, s in ((k, self.kc, self.ks), (v, self.vc, self.vs)):
            xb = x.to(torch.bfloat16).contiguous()
            a = [ctypes.c_void_p(xb.data_ptr()), ctypes.c_void_p(c[capa].data_ptr()), ctypes.c_void_p(s[capa].data_ptr()),
                 ctypes.c_void_p(pos.data_ptr()), ctypes.c_int(self.n_kv), ctypes.c_int(self.max_len)]
            launch_kernel(_kernel("kv_q4_escribir_fwht"), (T * self.n_kv, 1, 1), (HD, 1, 1), [_p(z) for z in a])
            self._vivo = xb                          # mantener vivo hasta el lanzamiento (asincrono)

    def atender(self, capa: int, q: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        T = q.shape[0]
        qb = q.to(torch.bfloat16).contiguous()
        qr = self.qr.get(T)
        if qr is None:
            qr = torch.empty_like(qb)
        aq = [ctypes.c_void_p(qb.data_ptr()), ctypes.c_void_p(qr.data_ptr())]
        launch_kernel(_kernel("kv_q4_fwht256_bf16"), (T * self.n_kv * self.G, 1, 1), (HD, 1, 1), [_p(z) for z in aq])
        R = T * self.G
        a = [ctypes.c_void_p(t.data_ptr()) for t in (qr, self.kc[capa], self.ks[capa], self.vc[capa], self.vs[capa],
                                                     self.po, self.pml, pos)]
        a += [ctypes.c_int(self.n_kv), ctypes.c_int(self.max_len), ctypes.c_float(self.escala)]
        launch_kernel(_kernel(f"kv_q4_atencion_t{T}"), (self.S, self.n_kv, 1), (128, 1, 1), [_p(z) for z in a])
        o = self.out[T]
        a = [ctypes.c_void_p(self.po.data_ptr()), ctypes.c_void_p(self.pml.data_ptr()), ctypes.c_void_p(o.data_ptr()),
             ctypes.c_int(self.n_kv), ctypes.c_int(R), ctypes.c_int(self.G), ctypes.c_int(self.S)]
        launch_kernel(_kernel("kv_q4_reducir_fwht"), (self.n_kv * R, 1, 1), (HD, 1, 1), [_p(z) for z in a])
        self._vivo_q = qb
        return o

    def atender_qkv_fusionado(
        self, capa: int, q_proj_out: torch.Tensor, k_proj_out: torch.Tensor, v_proj_out: torch.Tensor,
        wq: torch.Tensor, wk: torch.Tensor, eps: float, cos: torch.Tensor, sin: torch.Tensor, pos: torch.Tensor,
    ) -> torch.Tensor:
        """Via rapida T <= 4: q_norm/k_norm + MRoPE parcial + FWHT-256 + escribir KV + atencion + reducir + gate."""
        T = q_proj_out.shape[1]
        nq = self.n_kv * self.G
        qr = self.qr[T]
        rotary_dim = cos.shape[-1]
        qp = q_proj_out.contiguous()
        kp = k_proj_out.contiguous()
        vp = v_proj_out.contiguous()
        cp = cos.contiguous()
        sp = sin.contiguous()
        ap = [
            ctypes.c_void_p(qp.data_ptr()), ctypes.c_void_p(kp.data_ptr()), ctypes.c_void_p(vp.data_ptr()),
            ctypes.c_void_p(wq.data_ptr()), ctypes.c_void_p(wk.data_ptr()),
            ctypes.c_void_p(cp.data_ptr()), ctypes.c_void_p(sp.data_ptr()),
            ctypes.c_void_p(qr.data_ptr()),
            ctypes.c_void_p(self.kc[capa].data_ptr()), ctypes.c_void_p(self.ks[capa].data_ptr()),
            ctypes.c_void_p(self.vc[capa].data_ptr()), ctypes.c_void_p(self.vs[capa].data_ptr()),
            ctypes.c_void_p(pos.data_ptr()),
            ctypes.c_int(T), ctypes.c_int(nq), ctypes.c_int(self.n_kv),
            ctypes.c_int(self.max_len), ctypes.c_int(rotary_dim), ctypes.c_float(eps),
        ]
        launch_kernel(_kernel("kv_q4_prep_qkv"), (T * (nq + 2 * self.n_kv), 1, 1), (HD, 1, 1), [_p(z) for z in ap])

        R = T * self.G
        aa = [ctypes.c_void_p(t.data_ptr()) for t in (qr, self.kc[capa], self.ks[capa], self.vc[capa], self.vs[capa],
                                                      self.po, self.pml, pos)]
        aa += [ctypes.c_int(self.n_kv), ctypes.c_int(self.max_len), ctypes.c_float(self.escala)]
        launch_kernel(_kernel(f"kv_q4_atencion_t{T}"), (self.S, self.n_kv, 1), (128, 1, 1), [_p(z) for z in aa])

        ob = self.out_bf16[T]
        ar = [
            ctypes.c_void_p(self.po.data_ptr()), ctypes.c_void_p(self.pml.data_ptr()),
            ctypes.c_void_p(qp.data_ptr()), ctypes.c_void_p(ob.data_ptr()),
            ctypes.c_int(self.n_kv), ctypes.c_int(R), ctypes.c_int(self.G), ctypes.c_int(self.S),
        ]
        launch_kernel(_kernel("kv_q4_reducir_fwht_gate"), (self.n_kv * R, 1, 1), (HD, 1, 1), [_p(z) for z in ar])
        self._vivo_q = (qp, kp, vp, cp, sp)
        # ob (self.out_bf16[T]) se reutiliza entre capas y se escribe via CUDA sin subir _version:
        # invalidamos _ULTIMA_X para que o_proj siempre cuantice el nuevo buffer.
        from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import invalidar_cache_x
        invalidar_cache_x()
        return ob.view(1, T, nq * HD)
