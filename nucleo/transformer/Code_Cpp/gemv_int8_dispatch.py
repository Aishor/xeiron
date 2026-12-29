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
import hashlib
import json
import os
import weakref
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from nucleo.transformer.Code_Cpp.nvrtc_engine import compile_cuda_kernel, launch_kernel

_SRC = Path(__file__).parent / "gemv_int8_v2.cuh"
_KERNELS: Dict[str, object] = {}
_TABLAS: Dict[Tuple, Tuple[torch.Tensor, float]] = {}
_XBUF: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ULTIMA_X: Dict[Tuple, Tuple[torch.Tensor, int]] = {}
_GRIDS: Dict[Tuple, Tuple[int, int]] = {}         # forma -> (hilos por bloque, bloques por SM) elegidos para esta tarjeta
_CAPAS = weakref.WeakSet()                         # capas de los modelos cargados: sirven para medir el reparto con pesos distintos en cada lanzamiento
_LEIDO: set = set()
_N_SM: Optional[int] = None
_DESACTIVADO = False


def _kernel(nombre: str, enr: bool = False, sin_centro: bool = False, tensor: int = 0):
    clave = nombre + "_sc" * sin_centro + f"_{tensor}" * bool(tensor)
    if clave not in _KERNELS:             # enr: los kernels del enrejado van en un modulo aparte de la misma fuente; sin_centro: no leen ni suman el centro
        pre = ("#define XEIRON_ENREJADO 1\n" if enr else "") + ("#define XEIRON_SIN_CENTRO 1\n" if sin_centro else "") + (f"#define XEIRON_TENSOR {tensor}\n" if tensor else "")
        _KERNELS[clave] = compile_cuda_kernel(pre + _SRC.read_text(encoding="utf-8"), nombre, clave + ".cu")
    return _KERNELS[clave]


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


def expandir_enrejado(capa, out: torch.Tensor, denso: bool) -> None:
    """Descomprime una capa con enrejado: peso denso bf16 (denso=True) o int8 por planos para el GEMM. No asigna memoria ni sincroniza."""
    k = _kernel(f"enrejado_{'denso' if denso else 'int8'}_{100 * capa._bits_val() + capa.enr}", True)
    if k is None:
        raise RuntimeError("no hay kernel para este formato con enrejado")
    nb = capa.centers.numel()
    v = [ctypes.c_void_p(t.data_ptr()) for t in (capa.packed_bytes, capa.sub_scales, capa.centers, capa.gravity, capa.tabla_enr, out)] + [ctypes.c_int(nb)]
    sm = torch.cuda.get_device_properties(out.device).multi_processor_count
    launch_kernel(k, (max(1, min(4 * sm, (nb + 31) // 32)), 1, 1), (256, 1, 1), [_p(x) for x in v])


class FilasUnidas:
    """Varias proyecciones con la MISMA entrada y el mismo formato (q/k/v, gate/up) vistas como UNA matriz con todas sus filas: un solo
    lanzamiento y una sola copia de la tabla por bloque de hilos. Cada capa conserva una vista de su tramo, asi que no gasta mas VRAM."""
    act_scale = bias = r_packed = None
    unida = True

    def __init__(self, capas):
        c0 = capas[0]
        self.capas, self.tams = list(capas), [c.out_features for c in capas]
        self.in_features, self.out_features = c0.in_features, sum(self.tams)
        for n in ("bits", "asym", "block_size", "sub_blocks", "hadamard_group", "enr", "tabla_enr", "sin_centro"):
            setattr(self, n, getattr(c0, n, None))
        self.enr = self.enr or 0
        for n in ("packed_bytes", "sub_scales", "centers", "gravity"):
            ts = [getattr(c, n) for c in capas]
            if ts[0] is None:
                setattr(self, n, None)
                continue
            if n == "centers" and self.sin_centro:
                from nucleo.common.reader import ceros_centro
                self.centers = ceros_centro(sum(x.shape[0] for x in ts), ts[0].device)
                continue
            seguidas = all(a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr() and a.data_ptr() + a.numel() * a.element_size() == b.data_ptr()
                           for a, b in zip(ts, ts[1:]))
            if seguidas:                    # unificar_escalas ya las dejo en un solo tensor
                t = torch.empty(0, dtype=ts[0].dtype, device=ts[0].device).set_(ts[0].untyped_storage(), ts[0].storage_offset(),
                                                                                (sum(x.shape[0] for x in ts), *ts[0].shape[1:]))
            else:
                t = torch.cat(ts)
                o = 0
                for c, x in zip(capas, ts):
                    c._buffers[n] = t[o:o + x.shape[0]]
                    o += x.shape[0]
            setattr(self, n, t)

    def _bits_val(self) -> int:
        return self.capas[0]._bits_val()

    def vigente(self) -> bool:              # si algo movio los pesos de las capas, la vista conjunta ya no vale
        return self.packed_bytes.data_ptr() == self.capas[0].packed_bytes.data_ptr()


def unir_filas(capas) -> bool:
    """Deja seguidos en memoria los pesos de varias proyecciones con la misma entrada. Al cargar, ANTES de capturar ningun CUDA Graph (cambia
    las direcciones). Durante la copia necesita libre lo que ocupa el grupo."""
    c0 = capas[0]
    igual = ("in_features", "asym", "block_size", "sub_blocks", "hadamard_group", "enr", "sin_centro")
    if len(capas) < 2 or not all(
            hasattr(c, "packed_bytes") and c.act_scale is None and c.bias is None and soporta(c) and c._bits_val() == c0._bits_val()
            and all(getattr(c, a, None) == getattr(c0, a, None) for a in igual) and c.packed_bytes.shape[1:] == c0.packed_bytes.shape[1:]
            and c.packed_bytes.device == c0.packed_bytes.device and getattr(c, "tabla_enr", None) is getattr(c0, "tabla_enr", None) for c in capas):
        return False
    c0.__dict__["_filas_unidas"] = FilasUnidas(capas)
    return True


def gemv_unidas(capas, x: torch.Tensor) -> Optional[Tuple[torch.Tensor, list]]:
    """(salida concatenada [..., N] bf16, tamanos) con UN lanzamiento para T <= 16 tokens; None si el grupo no esta unido o no se puede."""
    u = capas[0].__dict__.get("_filas_unidas")
    if u is None or len(u.capas) != len(capas) or any(a is not b for a, b in zip(u.capas, capas)) or not u.vigente():
        return None
    T = x.numel() // x.shape[-1]
    if T > 16 or x.dtype != torch.bfloat16:
        return None
    y = intentar_gemv_int8(u, x.reshape(T, u.in_features).contiguous(), out_dtype=torch.bfloat16, rotar_hadamard=u.hadamard_group == 64)
    return None if y is None else (y.reshape(*x.shape[:-1], u.out_features), u.tams)


def soporta(capa) -> bool:
    """El kernel lee los pesos con cargas de 4-16 B y center/gravity como fp16: exige direcciones
    alineadas a 16 B (un acceso desalineado deja el contexto CUDA inservible, no es recuperable con una
    excepcion) y los tipos que produce el lector .xeiron. Cualquier otra cosa -> Triton."""
    bits = capa._bits_val()
    # XEIRON_INT8_MAX_BITS (por defecto 8): profundidad maxima servida por esta ruta (x en INT8); se lee al decidir, es decir, al capturar el grafo
    max_bits = int(os.environ.get("XEIRON_INT8_MAX_BITS", 8))
    if getattr(capa, "enr", 0) and 100 * bits + capa.enr not in (208, 312, 412):
        return False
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
# Pruebas: bloques por SM e hilos por bloque de los kernels de 4 filas (0 = automatico, ver gemv_int8; experimentos/polar_enrejado/cadena.py).
GRID_FILAS = int(os.environ.get("XEIRON_GRID_FILAS", "0"))
HILOS_FILAS = int(os.environ.get("XEIRON_HILOS_FILAS", "0"))
# Kernels de 4 filas de salida por lectura de x (2b y 3b) tambien para T = 2..4: lo activa decode_mtp al capturar la verificacion.
FILAS = False


def _filas_kernel(T: int) -> int:
    return T if T <= 8 else (16 if T <= 16 else (32 if T <= 32 else 64))


def _con_tensor(capa, bits: int, T: int) -> bool:
    """Kernel con tensor cores (gemm_tc) para T = 5..16 tokens, de 2 a 6 bits, en RTX 30 o posterior. XEIRON_TENSOR=0 lo apaga.
    El polar sin enrejado solo entra con ANCHO: quien no lo activa (MTP) necesita que T tokens den exactamente lo mismo que uno a uno."""
    return (4 < T <= 16 and 2 <= bits <= 6 and (bool(getattr(capa, "enr", 0)) or ANCHO) and capa.out_features % 16 == 0 and os.environ.get("XEIRON_TENSOR", "1") == "1" and torch.cuda.get_device_capability(capa.packed_bytes.device)[0] >= 8)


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
    enr = bool(getattr(capa, "enr", 0))
    if enr and T > 16:
        return None
    res = _usa_residuo(capa, bits) and T <= 8 and not enr
    TK = _filas_kernel(T)
    if enr and TK > 3:                  # con enrejado solo hay T = 1..3 y los kernels de 4 filas (T = 4, 8 y 16)
        TK = 4 if TK == 4 else 8 if TK <= 8 else 16
    tensor = not res and _con_tensor(capa, bits, T)
    sc = bool(getattr(capa, "sin_centro", False))
    if tensor:
        TK = 8 if T <= 8 else 16
        cod = 100 * bits + (capa.enr if enr else 2 * bits)
        kq = _kernel(f"quant_x_{'had64_' if had64 else ''}int8_256_tc{TK}", True, sc, cod)
    elif had64:
        kq = _kernel("quant_x_had64_int8_256_res" if res else "quant_x_had64_int8_256")
    else:
        kq = _kernel("quant_x_int8_256_res" if res else "quant_x_int8_256")
    ancho = ANCHO and not res and not enr and TK in (4, 8, 16)
    kg = _kernel(("gemv_int8r_v2_%db_t%d" if res else "gemv_int8w_v2_%db_t%d" if ancho else "gemv_int8_v2_%db_t%d") % (bits, TK)) if not enr else None
    filas = ((ancho or (FILAS and not res and TK in (2, 3, 4, 8, 16))) and (bits in (2, 3) or (bits == 4 and ancho and TK >= 8)) and capa.out_features % 4 == 0 and os.environ.get("XEIRON_GEMV_FILAS", "1") == "1")
    if filas and bits == 2 and not ancho and TK < 4 and capa.in_features > capa.out_features:
        filas = False           # 2b exacto con T = 2..3 y capa ancha (down_proj): el kernel de una fila es un 5-10 % mas rapido
    if tensor:
        kg = lambda c: _kernel(f"gemm_tc_{cod}b_t{TK}_{c[0]}x{c[1]}", True, sc, cod)  # noqa: E731
    elif enr:
        filas = TK >= 4
        if filas and capa.out_features % 4:
            return None
        kg = _kernel(f"gemv_int8{'f' if filas else ''}_v2_{100 * bits + capa.enr}b_t{TK}", True, bool(getattr(capa, "sin_centro", False)))
    elif filas:
        kg = _kernel(("gemv_int8f_v2_%db_t%d" if ancho else "gemv_int8fx_v2_%db_t%d") % (bits, TK))
    if kq is None or kg is None:
        return None
    dev = x2d.device
    if _N_SM is None:
        _N_SM = torch.cuda.get_device_properties(dev).multi_processor_count
    IN, OUT = capa.in_features, capa.out_features

    clave_x = (IN, T, str(dev), res, had64, tensor and ("tensor", sc))
    xb = _XBUF.get(clave_x)
    if xb is None:
        # TK filas (relleno a ceros para los kernels de bloque: las filas T..TK-1 nunca se escriben y aportan 0)
        xb = (torch.zeros((2 if res else 1) * TK, IN, dtype=torch.int8, device=dev), torch.zeros(TK, IN // 32, dtype=torch.float32, device=dev),
              torch.zeros(TK, IN // 256, dtype=torch.float32, device=dev))
        _XBUF[clave_x] = xb
    xq, xs, xsum = xb
    tabla, s_lut = (capa.tabla_enr, 1.0 / 127.0) if enr else _tabla_int8(bits, bool(capa.asym), dev)
    es_bf16 = out_dtype == torch.bfloat16
    outs = capa.__dict__.setdefault("_gemv_int8_out_bf16" if es_bf16 else "_gemv_int8_out", {})
    out = outs.get((T, TK))         # el kernel escribe TK filas: con otro kernel el mismo T puede necesitar un bufer mayor
    if out is None or out.device != dev:
        out = torch.empty(TK, OUT, dtype=out_dtype, device=dev)
        outs[T, TK] = out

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

    nsub_flags = int(capa.sub_blocks) | (0x100 if es_bf16 else 0)
    ag = _args(capa, xq, xs, xsum, tabla, s_lut, out, nsub_flags)
    args = [_p(v) for v in ag]
    if tensor:                     # (grupos de 16 filas, partes de la entrada, bloques por SM)
        c = _reparto(kg, capa, (cod, TK, IN, OUT, bool(capa.asym), sc, "tensor"), tuple(k for k in CAND_TENSOR if k[0] < 4 or bits < 4), 16, (xq, xs, xsum, tabla, s_lut, out, nsub_flags))
        launch_kernel(kg(c), (_bloques(32 * c[0], c[2], OUT, 16), 1, 1), (32 * c[0] * c[1], 1, 1), args)
    elif filas:                    # warps persistentes: cada uno toma 4 filas
        if enr or ancho:           # 128 hilos x 4 bloques por SM es lo mejor en la RTX 5070 Ti; en otra tarjeta lo decide _reparto
            hilos, por_sm = _reparto(kg, capa, (100 * bits + capa.enr if enr else bits, TK, IN, OUT, bool(capa.asym), bool(getattr(capa, "sin_centro", False)), "filas"),
                                     CAND_FILAS, 4, (xq, xs, xsum, tabla, s_lut, out, nsub_flags))
        else:                      # exactos (fx)
            hilos, por_sm = 256 if TK == 16 or bits == 4 or IN > OUT else 512, 1
        hilos, por_sm = HILOS_FILAS or hilos, GRID_FILAS or por_sm
        launch_kernel(kg, (_bloques(hilos, por_sm, OUT, 4), 1, 1), (hilos, 1, 1), args)
    elif ancho:
        launch_kernel(kg, (max(1, min(_N_SM, (OUT + 31) // 32)), 1, 1), (1024, 1, 1), args)
    else:
        if OUT >= 32768 and not getattr(capa, "unida", False):          # vocabulario
            n = max(1, (OUT + 7) // 8)
        else:
            n = _bloques(*_reparto(kg, capa, (100 * bits + capa.enr if enr else bits, TK, IN, OUT, bool(capa.asym), bool(getattr(capa, "sin_centro", False)), "residuo" if res else "una"),
                                   CAND_UNA, 1, (xq, xs, xsum, tabla, s_lut, out, nsub_flags)), OUT, 1)
        launch_kernel(kg, (n, 1, 1), (256, 1, 1), args)
    return out if TK == T else out[:T]


def _args(capa, xq, xs, xsum, tabla, s_lut, out, nsub_flags) -> list:
    """Valores ctypes del kernel. Quien los lanza debe conservar esta lista: _p() solo guarda la direccion."""
    sub = capa.sub_scales if capa.sub_blocks else capa.centers
    v = [ctypes.c_void_p(t.data_ptr()) for t in (xq, xs, xsum, capa.packed_bytes, capa.centers, capa.gravity, sub, tabla)]
    v += [ctypes.c_float(s_lut), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(capa.in_features), ctypes.c_int(capa.out_features), ctypes.c_int(nsub_flags)]
    return v


def _bloques(hilos: int, por_sm: int, OUT: int, filas: int) -> int:
    """Bloques del grid persistente: por_sm en cada SM de la tarjeta, sin pasar de los que tienen trabajo (cada warp toma `filas` filas)."""
    w = hilos // 32
    return max(1, min(por_sm * _N_SM, (OUT // filas + w - 1) // w))


# ---- reparto por tarjeta ----
# (hilos por bloque, bloques por SM). El primero es el que se usa si no se puede medir o si ningun otro le gana por mas de MARGEN.
CAND_UNA = ((256, 6), (256, 3), (256, 4), (256, 5), (256, 8))
CAND_FILAS = ((128, 4), (128, 2), (128, 3), (128, 6), (256, 1), (256, 2))
# Tensor cores: (grupos de 16 filas por bloque, partes en que se reparte la entrada, bloques por SM). (4, ...) solo a 2b y 3b.
CAND_TENSOR = ((2, 2, 4), (1, 4, 6), (1, 2, 8), (4, 2, 2), (2, 2, 5))
MARGEN = 0.01
BYTES_CADENA = 192 << 20           # pesos distintos por pasada: varias veces la L2, para que cada lanzamiento los lea de la VRAM como en el uso real


def registrar_capas(modulos) -> None:
    """Apunta las capas de un modelo cargado (referencias debiles) para medir el reparto con ellas. Al cargar, DESPUES de unir_filas."""
    for m in modulos:
        if hasattr(m, "packed_bytes") and hasattr(m, "_bits_val"):
            _CAPAS.add(m)


def _ruta_repartos() -> Path:
    from nucleo.transformer.Code_Triton.dequantizer import _ruta_cache_gemv
    return Path(_ruta_cache_gemv()).with_name("gemv_cuda.json")


def _tarjeta() -> str:
    """Tarjeta + version de los kernels y de los candidatos: si algo cambia, se mide otra vez."""
    h = hashlib.sha256(_SRC.read_bytes() + repr((CAND_UNA, CAND_FILAS, CAND_TENSOR)).encode()).hexdigest()[:12]
    return f"{torch.cuda.get_device_name()} | {_N_SM} SM | {h}"


def _leer_repartos() -> dict:
    try:
        d = json.loads(_ruta_repartos().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _guardar_reparto(clave, valor) -> None:
    try:
        d, t, ruta = _leer_repartos(), _tarjeta(), _ruta_repartos()
        if not isinstance(d.get(t), dict):
            d[t] = {}
        d[t][json.dumps(clave)] = valor
        ruta.parent.mkdir(parents=True, exist_ok=True)
        tmp = ruta.with_name(f"{ruta.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
        os.replace(tmp, ruta)
    except OSError:
        pass                                # sin permiso de escritura: se vuelve a medir en el siguiente arranque


def _reparto(kg, capa, clave, cands, filas, comun) -> Tuple[int, ...]:
    """(hilos, bloques por SM) para esta forma en esta tarjeta: de memoria, del disco o medido ahora. Nunca mide dentro de una captura."""
    if clave in _GRIDS:
        return _GRIDS[clave]
    t = _tarjeta()
    if t not in _LEIDO:
        _LEIDO.add(t)
        guardado = _leer_repartos().get(t)
        for k, v in (guardado.items() if isinstance(guardado, dict) else ()):
            try:
                k, v = tuple(json.loads(k)), tuple(v)
            except (ValueError, TypeError):
                continue
            if v in {"filas": CAND_FILAS, "tensor": CAND_TENSOR}.get(k[-1] if k else None, CAND_UNA):
                _GRIDS.setdefault(k, v)
        if clave in _GRIDS:
            return _GRIDS[clave]
    if torch.cuda.is_current_stream_capturing():
        return cands[0]
    OUT, vistos, prueba, tensor = clave[3], set(), [], clave[-1] == "tensor"
    for c in cands:                         # en matrices pequenas varios candidatos son el mismo grid
        g = (32 * c[0] * c[1], _bloques(32 * c[0], c[2], OUT, filas), c[0]) if tensor else (c[0], _bloques(*c, OUT, filas), 0)
        if g not in vistos:
            vistos.add(g)
            prueba.append((c, g))
    if len(prueba) == 1:
        _GRIDS[clave] = cands[0]
        return cands[0]
    cadena, registrada = _hermanas(capa)
    xq, xs, xsum, tabla, s_lut, out, flags = comun
    vivos = [_args(c, xq, xs, xsum, c.tabla_enr if getattr(c, "enr", 0) else tabla, s_lut, out, flags) for c in cadena]
    args = [[_p(v) for v in a] for a in vivos]
    nucleos = {c: kg(c) if tensor else kg for c, _ in prueba}
    if None in nucleos.values():
        raise RuntimeError("no compila el kernel con tensor cores (XEIRON_TENSOR=0 usa el anterior)")
    rep = max(1, -(-8 // len(args)))
    tiempos = {c: [] for c, _ in prueba}
    for i in range(10):                     # intercalados y en orden alterno: una bajada de reloj afecta a todos por igual
        for c, (h, n, _) in (prueba if i % 2 else prueba[::-1]):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(rep):
                for a in args:
                    launch_kernel(nucleos[c], (n, 1, 1), (h, 1, 1), a)
            e1.record()
            torch.cuda.synchronize()
            if i:
                tiempos[c].append(e0.elapsed_time(e1))
    med = {c: sorted(v)[len(v) // 2] for c, v in tiempos.items()}
    mejor = min(med, key=med.get)
    if med[mejor] > (1 - MARGEN) * med[cands[0]]:
        mejor = cands[0]
    _GRIDS[clave] = mejor
    if registrada:                          # una capa suelta cabe en la L2 y no representa el uso real: vale para ahora, pero no se guarda
        _guardar_reparto(clave, mejor)
    return mejor


def _hermanas(capa) -> Tuple[list, bool]:
    """Capas cargadas con la misma forma y formato, hasta BYTES_CADENA; y si juntas no caben en la L2."""
    igual = ("in_features", "out_features", "asym", "block_size", "sub_blocks", "enr", "sin_centro")
    todas = [u for c in list(_CAPAS) for u in (c, c.__dict__.get("_filas_unidas")) if u is not None and u is not capa and (u is c or u.vigente())]
    lista, total = [capa], capa.packed_bytes.numel()
    for u in todas:
        if total >= BYTES_CADENA:
            break
        if (all((getattr(u, a, None) or 0) == (getattr(capa, a, None) or 0) for a in igual) and u._bits_val() == capa._bits_val()
                and u.packed_bytes.device == capa.packed_bytes.device and u.packed_bytes.data_ptr() and soporta(u)):      # puntero 0: su VRAM esta prestada
            lista.append(u)
            total += u.packed_bytes.numel()
    return lista, len(lista) > 1 or total >= BYTES_CADENA
