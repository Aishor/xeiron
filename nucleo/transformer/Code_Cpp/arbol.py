# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
"""Arbol de candidatos DFlash-2 en CUDA: un bloque de 512 hilos.

Compila y lanza como kv_enr.py (nvrtc_engine). construir() devuelve tok, prof, padre, anc
(int32, [N]) identicos a tests/arbol_ref.construir. Necesita GPU.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import torch

from nucleo.transformer.Code_Cpp.nvrtc_engine import compile_cuda_kernel, launch_kernel

_DIR = Path(__file__).parent
_K: dict = {}
_TABLA = (None, None)           # (punteros, tabla en GPU) de la ultima cache compactada


def _kernel(nombre):
    if nombre not in _K:
        k = compile_cuda_kernel((_DIR / "arbol.cuh").read_text(encoding="utf-8"), nombre, "arbol.cu")
        if k is None:
            raise RuntimeError(f"no compila {nombre} (necesita GPU)")
        _K[nombre] = k
    return _K[nombre]


def construir(u, cand, z, pre, suc, ancla, N):
    """u [15, K] float32, cand [15, K] int64, z [15, R] float32, pre/suc [V, R] bf16 en GPU;
    ancla: int o tensor int64 [1] (dentro del grafo, tensor: un int quedaria congelado). Devuelve tok, prof, padre, anc (int32, [N]) en GPU."""
    assert u.dtype == torch.float32, f"u debe ser float32, es {u.dtype}"
    assert cand.dtype == torch.int64, f"cand debe ser int64, es {cand.dtype}"
    assert z.dtype == torch.float32, f"z debe ser float32, es {z.dtype}"
    assert pre.dtype == torch.bfloat16, f"pre debe ser bf16, es {pre.dtype}"
    assert suc.dtype == torch.bfloat16, f"suc debe ser bf16, es {suc.dtype}"
    assert u.shape[0] == cand.shape[0] == z.shape[0] >= min(int(N), 16) - 1      # n = T - 1 filas
    assert cand.shape[1] == 16 and z.shape[1] == 256 and pre.shape[1] == 256 and suc.shape[1] == 256
    N = max(1, min(int(N), 16))
    u, cand, z, pre, suc = (x.contiguous() for x in (u, cand, z, pre, suc))
    tok = torch.empty(N, dtype=torch.int32, device=u.device)
    prof = torch.empty(N, dtype=torch.int32, device=u.device)
    padre = torch.empty(N, dtype=torch.int32, device=u.device)
    anc = torch.empty(N, dtype=torch.int32, device=u.device)
    if not isinstance(ancla, torch.Tensor):
        ancla = torch.tensor([ancla], dtype=torch.int64, device=u.device)
    args = [u, cand, z, pre, suc, ancla, N, int(cand.shape[1]), int(z.shape[1]), tok, prof, padre, anc]
    v = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_int(a) for a in args]
    launch_kernel(_kernel("arbol_construir"), (1, 1, 1), (512, 1, 1), [ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in v])
    return tok, prof, padre, anc


def compactar(tensores, camino, p0: int) -> None:
    """tensores: [(t, R)] con t [..., cabezas, huecos, D] en GPU y contiguo. Mueve el hueco (p0 + camino[j]) % R al (p0 + j) % R en todos,
    en un solo lanzamiento y sin esperar a la GPU."""
    global _TABLA
    clave = tuple((t.data_ptr(), R) for t, R in tensores)
    if _TABLA[0] != clave:
        filas = []
        for t, R in tensores:
            paso = t.shape[-1] * t.element_size()
            assert t.is_contiguous() and paso % 2 == 0 and t.shape[:-3].numel() == 1, tuple(t.shape)
            filas += [(t.data_ptr() + h * t.shape[-2] * paso, R, paso) for h in range(t.shape[-3])]
        _TABLA = (clave, torch.tensor(filas, dtype=torch.int64, device=tensores[0][0].device))
    tabla = _TABLA[1]
    v = [ctypes.c_void_p(tabla.data_ptr()), ctypes.c_int64(int(p0)), (ctypes.c_int32 * 16)(*camino), ctypes.c_int32(len(camino))]
    launch_kernel(_kernel("arbol_compactar"), (tabla.shape[0], 1, 1), (128, 1, 1), [ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in v])
