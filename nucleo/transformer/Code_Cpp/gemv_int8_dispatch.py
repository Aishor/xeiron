# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
gemv_int8_dispatch.py - GEMV de decode INT8 + dp4a (gemv_int8_v2.cuh) para LinearCliffordPolar.

Cubre T=1..8 (decode y verificacion especulativa), BLOCK_SIZE=256, NSUB en {0, 8} y BITS 2..6 (sim/asim): en Qwen3.8-27B VBR 3.0b
eso es ~96% de los bytes (3b asim + lm_head 4b); en Gemma 4 12B (4/5/6b) el 99,8 %. El resto (7-8b) devuelve None y sigue por Triton.

No es bit-exacto frente a Triton (x y tabla en INT8): ~1% de error relativo (~40 dB) frente al peso
reconstruido, muy por debajo del error del propio peso a 3-4b. Medido en test_gemv_int8_v2.py.
x lleva UNA ESCALA POR GRUPO DE 32 (lo que cubre una lane): con las entradas reales de Gemma 4 12B el error relativo de x baja de
2,1 % (escala por 256) a 0,93 %, sin coste. Medido con la KL de la ruta de decode frente al Q8_0 de llama.cpp (8160 tokens, pareada):
escala por 256 con las capas de 6b por Triton 0,602 -> escala por 32 con 6b aqui 0,574 (-0,028 +- 0,008), igual que el prefill (0,579).
Opcional: XEIRON_X_RESIDUO_BITS=b -> las capas de >= b bits cuantizan x en DOS planos int8 (valor + residuo, kernels gemv_int8r_*);
con la escala por 32 no mejora la KL (0,575) y en verificacion T=4 cuesta ~+3,7 ms por ciclo: desactivado por defecto (99).

Compatible con CUDA Graph: todos los buffers se crean en la primera llamada (calentamiento eager, antes
de la captura) y se reutilizan; el lanzamiento no asigna memoria ni sincroniza.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from nucleo.transformer.Code_Cpp.nvrtc_engine import compile_cuda_kernel, launch_kernel

_SRC = Path(__file__).parent / "gemv_int8_v2.cuh"
_KERNELS: Dict[str, object] = {}
_TABLAS: Dict[Tuple, Tuple[torch.Tensor, float]] = {}
_XBUF: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ULTIMA_X: Dict[Tuple, Tuple[torch.Tensor, int]] = {}
_GRIDS: Dict[Tuple, int] = {}
_N_SM: Optional[int] = None
_DESACTIVADO = False


def _kernel(nombre: str):
    if nombre not in _KERNELS:
        _KERNELS[nombre] = compile_cuda_kernel(_SRC.read_text(encoding="utf-8"), nombre, nombre + ".cu")
    return _KERNELS[nombre]


def _tabla_int8(bits: int, asym: bool, device) -> Tuple[torch.Tensor, float]:
    from nucleo.transformer.Code_Triton.dequantizer import _tabla_polar, _bits_polares
    clave = (bits, asym, str(device))
    if clave not in _TABLAS:
        th, r = _bits_polares(bits, asym)
        if bits == 8:
            t = _tabla_polar(th, r, False, device)
            _TABLAS[clave] = (torch.round(t.t() * 32512.0).to(torch.int16).contiguous(), 1.0 / 127.0)
        else:
            t = _tabla_polar(th, r, True, device)
            s = t.abs().max().item() / 127.0
            _TABLAS[clave] = (torch.clamp(torch.round(t / s), -127, 127).to(torch.int8).contiguous(), s)
    return _TABLAS[clave]


def _p(v):
    return ctypes.cast(ctypes.byref(v), ctypes.c_void_p)


def soporta(capa) -> bool:
    """El kernel lee los pesos con cargas de 4-16 B y center/gravity como fp16: exige direcciones
    alineadas a 16 B (un acceso desalineado deja el contexto CUDA inservible, no es recuperable con una
    excepcion) y los tipos que produce el lector .xeiron. Cualquier otra cosa -> Triton."""
    bits = capa._bits_val()
    # XEIRON_INT8_MAX_BITS (por defecto 8): profundidad maxima servida por esta ruta (x en INT8); se lee al decidir, es decir, al capturar el grafo
    max_bits = int(os.environ.get("XEIRON_INT8_MAX_BITS", 8))
    return (bits in (2, 3, 4, 5, 6, 8) and bits <= max_bits and not (bits == 8 and capa.asym)
            and capa.block_size == 256 and capa.sub_blocks in (0, 8)
            and capa.in_features % 256 == 0 and not capa.packed_bytes.is_cpu
            and capa.packed_bytes.data_ptr() % 16 == 0
            and capa.centers.dtype == torch.float16 and capa.gravity.dtype == torch.float16
            and getattr(capa, "r_packed", None) is None)


def _usa_residuo(capa, bits: int) -> bool:
    forzado = getattr(capa, "_x_residuo", None)
    if forzado is not None:
        return bool(forzado)
    return bits >= int(os.environ.get("XEIRON_X_RESIDUO_BITS", 99))


# Bloques de tokens: 9..64 se sirven con los kernels de 16/32/64 filas (relleno con ceros). Ver gemv_int8_v2.cuh.
BLOQUE_MAX = 64
# Kernels anchos (1024 hilos, ver gemv_int8_v2.cuh) para T = 4, 8 y 16. Se decide al capturar el grafo; lo activa decode_dflash_muse.
ANCHO = False
# Kernels de 4 filas de salida por lectura de x (2b y 3b) tambien para T = 2..4: lo activa decode_mtp al capturar la verificacion.
FILAS = False


def _filas_kernel(T: int) -> int:
    return T if T <= 8 else (16 if T <= 16 else (32 if T <= 32 else 64))


def invalidar_cache_x() -> None:
    """Invalida la cache de ultima activacion cuantizada (necesario tras CUDAGraph.replay(), que muta buffers sin subir _version)."""
    _ULTIMA_X.clear()


def intentar_gemv_int8(capa, x2d: torch.Tensor, out_dtype: torch.dtype = torch.float32,
                       rotar_hadamard: bool = False) -> Optional[torch.Tensor]:
    """y [T, OUT] fp32 o bf16 (T = 1..64), o None si la capa/entrada no esta cubierta (-> Triton / GEMM).
    rotar_hadamard=True: si capa.hadamard_group == 64, aplica FWHT-64 fusionada en quant_x sin GEMM previo."""
    global _N_SM
    T = x2d.shape[0]
    had64 = bool(rotar_hadamard and getattr(capa, "hadamard_group", 0) == 64)
    if rotar_hadamard and not had64 and getattr(capa, "hadamard_group", 0) != 0:
        return None
    if _DESACTIVADO or not (1 <= T <= BLOQUE_MAX) or out_dtype not in (torch.float32, torch.bfloat16) or not soporta(capa):
        return None
    bits = capa._bits_val()
    res = _usa_residuo(capa, bits) and T <= 8
    TK = _filas_kernel(T)
    if had64:
        kq = _kernel("quant_x_had64_int8_256_res" if res else "quant_x_had64_int8_256")
    else:
        kq = _kernel("quant_x_int8_256_res" if res else "quant_x_int8_256")
    ancho = ANCHO and not res and TK in (4, 8, 16)
    kg = _kernel(("gemv_int8r_v2_%db_t%d" if res else "gemv_int8w_v2_%db_t%d" if ancho else "gemv_int8_v2_%db_t%d") % (bits, TK))
    filas = ((ancho or (FILAS and not res and TK in (2, 3, 4, 8, 16))) and bits in (2, 3) and capa.out_features % 4 == 0 and os.environ.get("XEIRON_GEMV_FILAS", "1") == "1")
    if filas and bits == 2 and not ancho and TK < 4 and capa.in_features > capa.out_features:
        filas = False           # 2b exacto con T = 2..3 y capa ancha (down_proj): el kernel de una fila es un 5-10 % mas rapido
    if filas:
        kg = _kernel(("gemv_int8f_v2_%db_t%d" if ancho else "gemv_int8fx_v2_%db_t%d") % (bits, TK))
    if kq is None or kg is None:
        return None
    dev = x2d.device
    if _N_SM is None:
        _N_SM = torch.cuda.get_device_properties(dev).multi_processor_count
    IN, OUT = capa.in_features, capa.out_features

    clave_x = (IN, T, str(dev), res, had64)
    xb = _XBUF.get(clave_x)
    if xb is None:
        # TK filas (relleno a ceros para los kernels de bloque: las filas T..TK-1 nunca se escriben y aportan 0)
        xb = (torch.zeros((2 if res else 1) * TK, IN, dtype=torch.int8, device=dev), torch.zeros(TK, IN // 32, dtype=torch.float32, device=dev),
              torch.zeros(TK, IN // 256, dtype=torch.float32, device=dev))
        _XBUF[clave_x] = xb
    xq, xs, xsum = xb
    tabla, s_lut = _tabla_int8(bits, bool(capa.asym), dev)
    es_bf16 = out_dtype == torch.bfloat16
    outs = capa.__dict__.setdefault("_gemv_int8_out_bf16" if es_bf16 else "_gemv_int8_out", {})
    out = outs.get(T)
    if out is None or out.device != dev:
        out = torch.empty(TK, OUT, dtype=out_dtype, device=dev)
        outs[T] = out

    x = (x2d if x2d.dtype == torch.bfloat16 else x2d.to(torch.bfloat16)).contiguous()
    # Entrada compartida (q/k/v, las 4 proyecciones GDN, gate/up): si es exactamente la misma x, sin
    # modificar (misma direccion, misma forma, mismo contador de version), el xq de la ultima
    # cuantizacion sigue valido y no se relanza. Se guarda una referencia FUERTE a x para que su
    # memoria no pueda reutilizarse para otro tensor mientras la entrada este en cache. Dentro de un
    # CUDA Graph la decision se toma en la captura y el replay repite exactamente la misma secuencia.
    # En inference_mode x no lleva contador de version (x._version lanza RuntimeError): se cuantiza siempre.
    inferencia = x.is_inference()
    previa = None if inferencia else _ULTIMA_X.get(clave_x)
    if not (previa is not None and previa[0].data_ptr() == x.data_ptr() and previa[0].shape == x.shape
            and previa[1] == x._version):
        aq = [ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(xq.data_ptr()), ctypes.c_void_p(xs.data_ptr()),
              ctypes.c_void_p(xsum.data_ptr()), ctypes.c_int(IN)]
        launch_kernel(kq, (IN // 256, T, 1), (256, 1, 1), [_p(v) for v in aq])
        if inferencia:
            _ULTIMA_X.pop(clave_x, None)
        else:
            _ULTIMA_X[clave_x] = (x, x._version)

    sub = capa.sub_scales if capa.sub_blocks else capa.centers
    nsub_flags = int(capa.sub_blocks) | (0x100 if es_bf16 else 0)
    ag = [ctypes.c_void_p(t.data_ptr()) for t in (xq, xs, xsum, capa.packed_bytes, capa.centers, capa.gravity, sub, tabla)]
    ag += [ctypes.c_float(s_lut), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(IN), ctypes.c_int(OUT),
           ctypes.c_int(nsub_flags)]
    args = [_p(v) for v in ag]
    if filas:                      # warps persistentes: cada uno toma 4 filas
        hilos = 256 if TK == 16 or (not ancho and IN > OUT) else 512
        launch_kernel(kg, (max(1, min(_N_SM, (OUT // 4 + hilos // 32 - 1) // (hilos // 32))), 1, 1), (hilos, 1, 1), args)
    elif ancho:
        launch_kernel(kg, (max(1, min(_N_SM, (OUT + 31) // 32)), 1, 1), (1024, 1, 1), args)
    else:
        launch_kernel(kg, (_grid(kg, args, bits, TK, IN, OUT, res), 1, 1), (256, 1, 1), args)
    return out if TK == T else out[:T]


def _grid(kg, args, bits, T, IN, OUT, res=False) -> int:
    """Bloques del grid persistente adaptados a HBM fria.
    Formas pequenas o vocabulario usan (OUT+7)//8 directo; las grandes eligen entre 4x/6x/8x SMs."""
    clave = (bits, T, IN, OUT, res)
    g = _GRIDS.get(clave)
    if g is not None:
        return g
    max_blk = max(1, (OUT + 7) // 8)
    if max_blk <= 5 * _N_SM or OUT >= 32768:
        _GRIDS[clave] = max_blk
        return max_blk
    cand = sorted({min(m * _N_SM, max_blk) for m in (4, 6, 8)})
    if torch.cuda.is_current_stream_capturing():
        return min(4 * _N_SM, max_blk)
    if len(cand) == 1:
        _GRIDS[clave] = cand[0]
        return cand[0]
    mejor, mejor_ms = cand[0], float("inf")
    for c in cand:
        for _ in range(3):
            launch_kernel(kg, (c, 1, 1), (256, 1, 1), args)
        torch.cuda.synchronize()
        rep = []
        for _ in range(3):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(40):
                launch_kernel(kg, (c, 1, 1), (256, 1, 1), args)
            e1.record()
            torch.cuda.synchronize()
            rep.append(e0.elapsed_time(e1))
        ms = sorted(rep)[1]
        if ms < mejor_ms:
            mejor, mejor_ms = c, ms
    _GRIDS[clave] = mejor
    return mejor
