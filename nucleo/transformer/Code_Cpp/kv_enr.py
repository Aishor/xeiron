# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
kv_enr.py - cache KV de las capas globales de Muse-Glimmer a 4,25 o 5,25 bits por valor (transformada aprendida + polar con anillos y enrejado, kernels en kv_enr.cuh).

    c = CapaGlobalEnr(max_len, bits=4, transf=transformadas("muse_glimmer", ...)[capa])      # capa de cache (transformers): update() en la lectura del prompt
    c.escribir(k, v, pos)                      # k, v [1, 2, T, 128] bf16; pos: tensor int64 [1] en la GPU
    y = c.atender(q, pos, escala)              # q [1, 32, T, 128] -> [T, 32, 128] bf16; causal; lee [0, pos + T)

Transformada (kv_enr_<modelo>.npz, la crea tools/calibrar_kv_enr.py): por capa y cabeza, Tk, Tv y las medias. Cualquier matriz invertible da la misma atencion salvo
el error del codec, asi que vale para todas las variantes y ajustes finos de un modelo; solo cambia cuanto error se ahorra. Sin fichero: Hadamard de 128 y medias cero.
Todo apto para CUDA Graph (sin sincronizar; la longitud se lee en la GPU), salvo update() con mas de un token. T = 1..16.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
import torch
from transformers.cache_utils import StaticLayer

from nucleo.transformer.Code_Cpp.nvrtc_engine import compile_cuda_kernel, launch_kernel

_DIR = Path(__file__).parent
_K: dict = {}
_TABLA: dict = {}
ESCALA_TABLA = {4: 0.007704441472301333, 5: 0.00778239730774887}      # punto = kv_enr<bits>.npy (int8) * escala; las mismas tablas que los pesos (L = 12)
HD, G, PP = 128, 16, 64
# Bloques por SM de la atencion: cada uno usa ~45 KB de memoria compartida y ocho warps con muchos registros
POR_SM = 1


def _kernel(nombre: str, bits: int):
    if (nombre, bits) not in _K:
        _K[nombre, bits] = compile_cuda_kernel(f"#define KV_BITS {bits}\n" + (_DIR / "kv_enr.cuh").read_text(encoding="utf-8"), nombre, "kv_enr.cu")
        if _K[nombre, bits] is None:
            raise RuntimeError(f"no compila {nombre} (cache KV con enrejado; necesita una RTX 30 o posterior)")
    return _K[nombre, bits]


def _tabla(device, bits: int) -> torch.Tensor:
    if (str(device), bits) not in _TABLA:
        _TABLA[str(device), bits] = torch.from_numpy(np.load(_DIR / f"kv_enr{bits}.npy")).to(device).contiguous()
    return _TABLA[str(device), bits]


def _puntos(device, bits: int) -> torch.Tensor:
    """La tabla en el orden en que la recorre el Viterbi de kv_enr_escribir: [vuelta i, hilo] = x | y << 8 | (x^2 + y^2) << 16"""
    if (str(device), bits, "v") not in _TABLA:
        t = np.load(_DIR / f"kv_enr{bits}.npy").astype(np.int64)
        i, h = np.meshgrid(np.arange(16), np.arange(256), indexing="ij")
        w = (h & 15) << 8 | i << 4 | h >> 4 if bits == 4 else (h >> 4 & 3) << 10 | (i << 4 | h & 15) << 2 | h >> 6
        x, y = t[w, 0], t[w, 1]
        _TABLA[str(device), bits, "v"] = torch.from_numpy(((x & 255) | (y & 255) << 8 | (x * x + y * y) << 16).astype(np.uint32).view(np.int32)).to(device).contiguous()
    return _TABLA[str(device), bits, "v"]


def hadamard(n: int = HD) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while len(h) < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    return h / n ** 0.5


def transformadas(modelo: str, capas: int, fichero=None) -> dict:
    """capa -> (Tk, mk, Tv, mv) [2, 128, 128] y [2, 128] fp64; {} si no hay fichero para ese modelo o no cuadra con el (o XEIRON_KV_TRANSF=0)."""
    f = Path(fichero) if fichero else _DIR / f"kv_enr_{modelo}.npz"
    if os.environ.get("XEIRON_KV_TRANSF", "1") == "0" or not f.is_file():
        return {}
    d = np.load(f)
    if int(d["capas_modelo"]) != capas:
        return {}
    a = {n: torch.from_numpy(d[n]).double() for n in ("tk", "mk", "tv", "mv")}
    return {int(i): tuple(a[n][j] for n in ("tk", "mk", "tv", "mv")) for j, i in enumerate(d["capas"])}


def _lanza(nombre: str, bits: int, grid, hilos: int, *args) -> None:
    v = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_float(a) if isinstance(a, float) else ctypes.c_int(a) for a in args]
    launch_kernel(_kernel(nombre, bits), grid, (hilos, 1, 1), [ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in v])


def _sm(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


class CapaGlobalEnr(StaticLayer):
    is_sliding = False
    es_enr = True
    pos_ext = None              # borrador DFlash: posicion de la primera consulta del bloque (como CapaGlobalPos)
    verificando = False

    def __init__(self, max_cache_len: int, bits: int = 4, transf=None, **kwargs):
        super().__init__(max_cache_len=max_cache_len)
        self.bits, self.transf = bits, transf
        self.L = -(-max_cache_len // PP) * PP                            # los trozos de 64 se copian enteros

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor = None) -> None:
        self.device, self.kv_dtype = key_states.device, key_states.dtype
        self.batch_size, self.num_heads = key_states.shape[:2]
        if key_states.shape[-1] != HD or self.batch_size != 1:
            raise NotImplementedError(f"cache KV con enrejado: solo head_dim {HD} y una secuencia, no {tuple(key_states.shape)}")
        n = (self.num_heads, self.L)
        self.kc, self.vc = (torch.zeros(*n, HD // 8 * self.bits, dtype=torch.uint8, device=self.device) for _ in range(2))
        tk, mk, tv, mv = self.transf or (hadamard().expand(self.num_heads, -1, -1), torch.zeros(self.num_heads, HD), hadamard().expand(self.num_heads, -1, -1), torch.zeros(self.num_heads, HD))
        tk, tv = (x.to(torch.float16).double() for x in (tk, tv))         # la transformada es la de fp16; las inversas, las suyas
        ik, iv = torch.linalg.inv(tk), torch.linalg.inv(tv)
        self.tk, self.ik, self.tq, self.tv, self.iv = (x.to(self.device, torch.float16).contiguous() for x in (tk, ik, ik.transpose(1, 2), tv, iv))
        self.mk, self.mv = (x.to(self.device, torch.float32).contiguous() for x in (mk, mv))
        self.cab = torch.zeros(*n, 4, dtype=torch.int16, device=self.device)
        self.keys = self.values = torch.empty(0, dtype=self.kv_dtype, device=self.device)
        self.cumulative_length = self.cumulative_length.to(self.device)
        self.is_initialized = True

    def bytes_kv(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.kc, self.vc, self.cab)) if self.is_initialized else 0

    def reset(self) -> None:
        if self.is_initialized:
            self.cumulative_length.zero_()

    def escribir(self, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> None:
        if not self.is_initialized:
            self.lazy_initialization(k, v)
        T, k, v = k.shape[2], k.contiguous(), v.contiguous()
        _lanza("kv_enr_escribir", self.bits, (min(2 * self.num_heads * T, 4 * _sm(self.device)), 1, 1), 256, k, v, self.kc, self.vc, self.cab, _puntos(self.device, self.bits),
               self.tk, self.mk, self.tv, self.mv, pos, ESCALA_TABLA[self.bits], self.num_heads, T, self.L)

    def expandir(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """K y V [1, NKV, n, 128] bf16 de las posiciones 0 .. n-1."""
        r = []
        for cod, d, ti, m in ((self.kc, 0, self.ik, self.mk), (self.vc, 2, self.iv, self.mv)):
            o = torch.empty(1, self.num_heads, n, HD, dtype=torch.bfloat16, device=self.device)
            _lanza("kv_enr_expandir", self.bits, (min(-(-n // 16) * self.num_heads, 4 * _sm(self.device)), 1, 1), 128, cod, self.cab[0, 0, d:], _tabla(self.device, self.bits), ti, m, o,
                   ESCALA_TABLA[self.bits], self.num_heads, n, self.L)
            r.append(o)
        return r[0], r[1]

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        """Lectura del prompt: guarda el trozo y devuelve todo lo escrito en bf16 (el trozo actual tambien pasa por el codec, como en la escritura)."""
        if not self.is_initialized:                                      # antes de leer el contador: hasta entonces vive en la CPU
            self.lazy_initialization(key_states, value_states)
        self.escribir(key_states, value_states, self.cumulative_length.reshape(1).to(torch.int64))
        self.cumulative_length.add_(key_states.shape[2])
        return self.expandir(int(self.cumulative_length))

    def atender(self, q: torch.Tensor, pos: torch.Tensor, escala: float, anc: torch.Tensor = None) -> torch.Tensor:
        _, Hq, T, D = q.shape
        H, dev = self.num_heads, q.device
        if T > 16 or D != HD or Hq != H * G:
            raise NotImplementedError(f"cache KV con enrejado: consultas {tuple(q.shape)}")
        if anc is None:                                   # cadena: anc[t] = (1 << (t + 1)) - 1, como hoy
            anc = (2 << torch.arange(T, dtype=torch.int32, device=dev)) - 1      # sin listas de Python: se llama dentro del grafo
        else:
            anc = anc.contiguous()
        S = min(-(-self.L // PP), max(1, POR_SM * _sm(dev) // (H * -(-T // 8))))
        qa, qs = torch.empty(H, T, 4, 32, 4, dtype=torch.int32, device=dev), torch.empty(H, T, G, dtype=torch.float32, device=dev)
        po, pml = torch.empty(H, T, S, G, HD, dtype=torch.float32, device=dev), torch.empty(H, T, S, G, 2, dtype=torch.float32, device=dev)
        o = torch.empty(T, Hq, HD, dtype=torch.bfloat16, device=dev)
        _lanza("kv_enr_consultas", self.bits, (H * T, 1, 1), 128, q.contiguous(), self.tq, qa, qs, H, T)
        _lanza("kv_enr_atencion", self.bits, (S, H, -(-T // 8)), 256, qa, qs, self.kc, self.vc, self.cab, _tabla(dev, self.bits), po, pml, pos, ESCALA_TABLA[self.bits], float(escala), T, self.L, anc)
        _lanza("kv_enr_reducir", self.bits, (H * T, 1, 1), 128, po, pml, self.iv, self.mv, o, H, T, S)
        return o

