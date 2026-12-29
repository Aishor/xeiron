# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
dequantizer.py
===============================================================================
XEIRON: Motor de Decodificación Analítica en Silicio (Clifford Torus R^4)
===============================================================================
Reconstrucción analítica pura en registros GPU sin tablas LUT:
  - 4b (16 bits / 2B): th1(4b) + r1(4b) + th2(4b) + r2(4b) -> SQNR ~18 dB
  - 6b (24 bits / 3B): th1(6b) + r1(6b) + th2(6b) + r2(6b) -> SQNR ~26 dB
  - 8b (32 bits / 4B): th1(8b) + r1(8b) + th2(8b) + r2(8b) -> SQNR ~28 dB
"""

from __future__ import annotations
import math
import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from typing import Optional, Dict, Any, Tuple


_HADAMARD_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def _hadamard_matrix(n: int, device, dtype=torch.float32) -> torch.Tensor:
    """Walsh-Hadamard normalizada H_n (simetrica, H@H=I), cacheada por (n, device, dtype)."""
    clave = (n, str(device), dtype)
    if clave in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[clave]
    assert n > 0 and (n & (n - 1)) == 0, f"hadamard_group debe ser potencia de 2, recibido {n}"
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = (H / math.sqrt(n)).to(dtype)
    _HADAMARD_CACHE[clave] = H
    return H


def _rotar_hadamard(x: torch.Tensor, group: int) -> torch.Tensor:
    """Rotacion ortogonal por bloques de tamano `group` a lo largo de la ultima dimension.
    Misma rotacion aplicada a activaciones (aqui) y a pesos (compiler.py) -> el producto
    x_rot @ W_rot^T = x @ W^T se preserva exactamente (H ortogonal: H@H=I)."""
    K = x.shape[-1]
    H = _hadamard_matrix(group, x.device, x.dtype)
    x_g = x.reshape(*x.shape[:-1], K // group, group)
    x_rot = x_g @ H
    return x_rot.reshape(x.shape)


_ROTACION_PREVIA: Dict[int, Tuple[torch.Tensor, int, torch.Tensor]] = {}
_AVISO_GEMV_INT8 = False


def _rotar_hadamard_compartida(x: torch.Tensor, group: int) -> torch.Tensor:
    """Como _rotar_hadamard, pero si llega exactamente la misma x sin modificar (misma direccion, forma y
    version) devuelve la rotacion anterior: q/k/v, las proyecciones GDN y gate/up comparten entrada y
    antes se rotaba (y cuantizaba) una vez por capa. Referencia fuerte a x: su memoria no puede
    reutilizarse para otro tensor mientras siga en esta cache. Valido tambien dentro de CUDA Graphs
    (la decision se toma en la captura y el replay repite la misma secuencia)."""
    if x.is_inference():   # inference_mode: sin contador de version (x._version lanza RuntimeError) -> sin cache
        return _rotar_hadamard(x, group)
    p = _ROTACION_PREVIA.get(group)
    if p is not None and p[0].data_ptr() == x.data_ptr() and p[0].shape == x.shape and p[1] == x._version \
            and p[0].dtype == x.dtype:
        return p[2]
    r = _rotar_hadamard(x, group)
    _ROTACION_PREVIA[group] = (x, x._version, r)
    return r


# -----------------------------------------------------------------------------
# KERNEL TRITON POLAR SIMÉTRICO DIRECTO (2b a 8b)
# -----------------------------------------------------------------------------
@triton.jit
def _bits_en(ptr, base, p, nbytes: tl.constexpr, W: tl.constexpr):
    """Campo de W (<= 8) bits que empieza en el bit `p` (MSB-first) del flujo del bloque (`nbytes` bytes en `base`).
    Ventana de 2 bytes; el segundo byte se enmascara para no leer fuera del bloque (ultimo campo del ultimo bloque)."""
    i = p >> 3
    b0 = tl.load(ptr + base + i).to(tl.int32)
    b1 = tl.load(ptr + base + i + 1, mask=(i + 1) < nbytes, other=0).to(tl.int32)
    return (((b0 << 8) | b1) >> (16 - (p & 7) - W)) & ((1 << W) - 1)


@triton.jit
def _indices_bloque_polar(
    packed_ptr, sub_ptr, pid,
    BITS: tl.constexpr, BLOCK_SIZE: tl.constexpr, NSUB: tl.constexpr, ASYM: tl.constexpr,
):
    """Desempaqueta el bloque `pid`: indices (th1, r1, th2, r2) por quarteto [BLOCK_SIZE/4] y el factor de
    anillo `esc` (1.0 sin anillos). Fuente unica del formato de bits: la usan la reconstruccion de W y la GEMV."""
    # Reparto asimetrico r/theta a 4b y 6b (mas bits al angulo que al radio, a
    # bit-depth total igual) -- ver compiler.py para la medicion y el porque.
    # 8b y el resto de bit-depths se quedan simetricos (ganancia despreciable).
    TH_BITS: tl.constexpr = (BITS + 1) if ASYM else (5 if BITS == 4 else (7 if BITS == 6 else BITS))
    R_BITS: tl.constexpr = (BITS - 1) if ASYM else (3 if BITS == 4 else (5 if BITS == 6 else BITS))
    TH_N: tl.constexpr = 1 << TH_BITS
    R_N: tl.constexpr = 1 << R_BITS
    TH_STEP: tl.constexpr = 6.283185307179586 / TH_N
    TH_BASE: tl.constexpr = -3.141592653589793 + (3.141592653589793 / TH_N)
    R_STEP: tl.constexpr = 1.0 / R_N
    R_BASE: tl.constexpr = 0.5 / R_N

    # N_QUARTETS y BYTES_PER_BLOCK generalizados a cualquier BLOCK_SIZE (antes
    # 16 y los multiplicadores de pid*N estaban hardcodeados para BLOCK_SIZE=64
    # exclusivamente). Validado: BLOCK_SIZE=256 ahorra 0.375 bits/peso a un
    # coste de fidelidad en render indetectable (paper §9.4). Los patrones de
    # bit-shift DENTRO de cada quarteto/par no cambian con BLOCK_SIZE -- solo
    # el desplazamiento pid*BYTES_PER_BLOCK que localiza el bloque, y el numero
    # de quartetos que se procesan en paralelo por programa.
    N_QUARTETS: tl.constexpr = BLOCK_SIZE // 4
    BYTES_PER_BLOCK: tl.constexpr = BLOCK_SIZE * BITS // 8

    q_offs = tl.arange(0, N_QUARTETS)
    q_pair = q_offs // 2
    is_odd = q_offs % 2
    block_base = pid * BYTES_PER_BLOCK

    # ANILLOS ANIDADOS: cada sub-bloque (N_QUARTETS/NSUB quartetos) lleva una escala relativa de 4 bits,
    # s = (nib+1)/16, y su radio efectivo es gravity*s. Sin tablas: un nibble + una multiplicacion.
    if NSUB > 0:
        ring = q_offs // (N_QUARTETS // NSUB)
        sb = tl.load(sub_ptr + pid * (NSUB // 2) + (ring // 2)).to(tl.int32)
        nib = (sb >> ((ring % 2) * 4)) & 0xF
        esc = (nib + 1).to(tl.float32) * 0.0625
    else:
        esc = tl.full([N_QUARTETS], 1.0, tl.float32)

    if ASYM:
        # Reparto asimetrico generico (2/3/5/7 bits, "w{N}a"): palabras [th1|r1|th2|r2] de 4*BITS bits por quarteto,
        # concatenadas MSB-first (ver compiler.py::_empaquetar_generico). Para BITS <= 6 (QW <= 24),
        # ventana maxima = 24+7 = 31 bits -> 4 bytes en int32 (evita int64: menos presion de registros,
        # menos instrucciones de shift de 64 bits). Para BITS >= 7, se mantiene int64 con 5 bytes.
        QW: tl.constexpr = 4 * BITS
        p0 = q_offs * QW
        i0 = block_base + (p0 >> 3)
        lim = block_base + BYTES_PER_BLOCK
        if BITS <= 6:
            v = tl.load(packed_ptr + i0).to(tl.int32)
            for kb in tl.static_range(1, 4):
                v = (v << 8) | tl.load(packed_ptr + i0 + kb, mask=(i0 + kb) < lim, other=0).to(tl.int32)
            palabra = (v >> (32 - (p0 & 7) - QW)) & ((1 << QW) - 1)
        else:
            v = tl.load(packed_ptr + i0).to(tl.int64)
            for kb in tl.static_range(1, 5):
                v = (v << 8) | tl.load(packed_ptr + i0 + kb, mask=(i0 + kb) < lim, other=0).to(tl.int64)
            palabra = ((v >> (40 - (p0 & 7) - QW)) & ((1 << QW) - 1)).to(tl.int32)
        idx_th1 = (palabra >> (QW - TH_BITS)) & (TH_N - 1)
        idx_r1 = (palabra >> (QW - TH_BITS - R_BITS)) & (R_N - 1)
        idx_th2 = (palabra >> R_BITS) & (TH_N - 1)
        idx_r2 = palabra & (R_N - 1)

    elif BITS == 2:
        b = tl.load(packed_ptr + block_base + q_offs)
        idx_th1 = (b >> 6) & 0x03
        idx_r1  = (b >> 4) & 0x03
        idx_th2 = (b >> 2) & 0x03
        idx_r2  = b & 0x03

    elif BITS == 3:
        # Vectorizado int32: 3 bytes (24 bits) por par de quartetos combinados en un
        # registro int32 (bits 23-0). Quarteto A (par) en bits 23-12, quarteto B (impar)
        # en bits 11-0; shift = (1-is_odd)*12 selecciona el quarteto correcto sin tl.where.
        # Layout de 24 bits (MSB=bit23):
        #   23-21: th1_A | 20-18: r1_A | 17-15: th2_A | 14-12: r2_A
        #   11-9:  th1_B | 8-6:   r1_B | 5-3:   th2_B | 2-0:   r2_B
        b_offs = q_pair * 3
        b0 = tl.load(packed_ptr + block_base + b_offs    ).to(tl.int32)
        b1 = tl.load(packed_ptr + block_base + b_offs + 1).to(tl.int32)
        b2 = tl.load(packed_ptr + block_base + b_offs + 2).to(tl.int32)
        w  = (b0 << 16) | (b1 << 8) | b2
        sh = (1 - is_odd.to(tl.int32)) * 12   # 12 para quarteto A (par), 0 para B (impar)
        idx_th1 = (w >> (21 - 12 + sh)) & 0x07
        idx_r1  = (w >> (18 - 12 + sh)) & 0x07
        idx_th2 = (w >> (15 - 12 + sh)) & 0x07
        idx_r2  = (w >> (12 - 12 + sh)) & 0x07

    elif BITS == 4:
        # Vectorizado uint16: lectura contigua de 32 bytes por bloque (16x uint16)
        # sin saltos de memoria, extracción directa en registros con shift/mask.
        p16 = packed_ptr.to(tl.pointer_type(tl.uint16))
        w = tl.load(p16 + (block_base >> 1) + q_offs).to(tl.int32)
        idx_r1  = w & 0x07
        idx_th1 = (w >> 3) & 0x1F
        idx_r2  = (w >> 8) & 0x07
        idx_th2 = (w >> 11) & 0x1F

    elif BITS == 5:
        b_offs = q_pair * 5
        b0 = tl.load(packed_ptr + block_base + b_offs)
        b1 = tl.load(packed_ptr + block_base + b_offs + 1)
        b2 = tl.load(packed_ptr + block_base + b_offs + 2)
        b3 = tl.load(packed_ptr + block_base + b_offs + 3)
        b4 = tl.load(packed_ptr + block_base + b_offs + 4)

        idx_th1 = tl.where(is_odd == 0, (b0 >> 3) & 0x1F, ((b2 & 0x0F) << 1) | ((b3 >> 7) & 0x01))
        idx_r1  = tl.where(is_odd == 0, ((b0 & 0x07) << 2) | ((b1 >> 6) & 0x03), (b3 >> 2) & 0x1F)
        idx_th2 = tl.where(is_odd == 0, (b1 >> 1) & 0x1F, ((b3 & 0x03) << 3) | ((b4 >> 5) & 0x07))
        idx_r2  = tl.where(is_odd == 0, ((b1 & 0x01) << 4) | ((b2 >> 4) & 0x0F), b4 & 0x1F)

    elif BITS == 6:
        # Asimetrico: r=5 bits, th=7 bits
        b_offs = q_offs * 3
        b0 = tl.load(packed_ptr + block_base + b_offs + 0)
        b1 = tl.load(packed_ptr + block_base + b_offs + 1)
        b2 = tl.load(packed_ptr + block_base + b_offs + 2)
        idx_th1 = (b0 >> 1) & 0x7F
        idx_r1  = ((b0 & 0x01) << 4) | ((b1 >> 4) & 0x0F)
        idx_th2 = ((b1 & 0x0F) << 3) | ((b2 >> 5) & 0x07)
        idx_r2  = b2 & 0x1F

    elif BITS == 7:
        b_offs = q_pair * 7
        b0 = tl.load(packed_ptr + block_base + b_offs)
        b1 = tl.load(packed_ptr + block_base + b_offs + 1)
        b2 = tl.load(packed_ptr + block_base + b_offs + 2)
        b3 = tl.load(packed_ptr + block_base + b_offs + 3)
        b4 = tl.load(packed_ptr + block_base + b_offs + 4)
        b5 = tl.load(packed_ptr + block_base + b_offs + 5)
        b6 = tl.load(packed_ptr + block_base + b_offs + 6)

        idx_th1 = tl.where(is_odd == 0, (b0 >> 1) & 0x7F, ((b3 & 0x0F) << 3) | ((b4 >> 5) & 0x07))
        idx_r1  = tl.where(is_odd == 0, ((b0 & 0x01) << 6) | ((b1 >> 2) & 0x3F), ((b4 & 0x1F) << 2) | ((b5 >> 6) & 0x03))
        idx_th2 = tl.where(is_odd == 0, ((b1 & 0x03) << 5) | ((b2 >> 3) & 0x1F), ((b5 & 0x3F) << 1) | ((b6 >> 7) & 0x01))
        idx_r2  = tl.where(is_odd == 0, ((b2 & 0x07) << 4) | ((b3 >> 4) & 0x0F), b6 & 0x7F)

    else: # BITS == 8
        b_offs = q_offs * 4
        idx_th1 = tl.load(packed_ptr + block_base + b_offs + 0)
        idx_r1  = tl.load(packed_ptr + block_base + b_offs + 1)
        idx_th2 = tl.load(packed_ptr + block_base + b_offs + 2)
        idx_r2  = tl.load(packed_ptr + block_base + b_offs + 3)

    return idx_th1, idx_r1, idx_th2, idx_r2, esc


@triton.jit
def _decodificar_bloque_polar(
    packed_ptr, centers_ptr, gravity_ptr, sub_ptr, pid,
    BITS: tl.constexpr, BLOCK_SIZE: tl.constexpr, NSUB: tl.constexpr, ASYM: tl.constexpr,
):
    """Pesos del bloque `pid` como 4 vectores [BLOCK_SIZE/4] (w1..w4 por quarteto) en bf16: exactamente lo
    que escribe la reconstruccion de W (camino de prefill/difusion)."""
    TH_BITS: tl.constexpr = (BITS + 1) if ASYM else (5 if BITS == 4 else (7 if BITS == 6 else BITS))
    R_BITS: tl.constexpr = (BITS - 1) if ASYM else (3 if BITS == 4 else (5 if BITS == 6 else BITS))
    TH_N: tl.constexpr = 1 << TH_BITS
    R_N: tl.constexpr = 1 << R_BITS
    TH_STEP: tl.constexpr = 6.283185307179586 / TH_N
    TH_BASE: tl.constexpr = -3.141592653589793 + (3.141592653589793 / TH_N)
    R_STEP: tl.constexpr = 1.0 / R_N
    R_BASE: tl.constexpr = 0.5 / R_N
    idx_th1, idx_r1, idx_th2, idx_r2, esc = _indices_bloque_polar(packed_ptr, sub_ptr, pid,
                                                                  BITS, BLOCK_SIZE, NSUB, ASYM)
    center = tl.load(centers_ptr + pid).to(tl.float32)
    grav = tl.load(gravity_ptr + pid).to(tl.float32)
    if NSUB > 0:
        grav = grav * esc
    r1 = R_BASE + idx_r1.to(tl.float32) * R_STEP
    r2 = R_BASE + idx_r2.to(tl.float32) * R_STEP
    th1 = TH_BASE + idx_th1.to(tl.float32) * TH_STEP
    th2 = TH_BASE + idx_th2.to(tl.float32) * TH_STEP
    w1 = (center + (r1 * tl.cos(th1)) * grav).to(tl.bfloat16)
    w2 = (center + (r1 * tl.sin(th1)) * grav).to(tl.bfloat16)
    w3 = (center + (r2 * tl.cos(th2)) * grav).to(tl.bfloat16)
    w4 = (center + (r2 * tl.sin(th2)) * grav).to(tl.bfloat16)
    return w1, w2, w3, w4


@triton.jit
def _dequant_clifford_polar_kernel(
    packed_ptr,       # [N_blocks, BYTES_PER_BLOCK] uint8
    centers_ptr,      # [N_blocks] fp16
    gravity_ptr,      # [N_blocks] fp16
    sub_ptr,          # [N_blocks, NSUB/2] uint8 (2 nibbles por byte); ignorado si NSUB == 0
    out_ptr,          # [N_blocks, BLOCK_SIZE] bf16
    N_blocks,
    BITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr = 64,
    NSUB: tl.constexpr = 0,
    ASYM: tl.constexpr = False,
):
    pid = tl.program_id(0)
    if pid >= N_blocks:
        return
    w1, w2, w3, w4 = _decodificar_bloque_polar(packed_ptr, centers_ptr, gravity_ptr, sub_ptr, pid,
                                               BITS, BLOCK_SIZE, NSUB, ASYM)
    q_offs = tl.arange(0, BLOCK_SIZE // 4)
    out_base = out_ptr + (pid * BLOCK_SIZE)
    tl.store(out_base + (q_offs * 4 + 0), w1)
    tl.store(out_base + (q_offs * 4 + 1), w2)
    tl.store(out_base + (q_offs * 4 + 2), w3)
    tl.store(out_base + (q_offs * 4 + 3), w4)


@triton.jit
def _gemv_clifford_polar_kernel(
    x_ptr,            # [T, IN] bf16 contiguo
    packed_ptr, centers_ptr, gravity_ptr, sub_ptr,
    tabla_ptr,        # ver _tabla_polar: conjunta [TH_N*R_N, 2] (r*cos, r*sin) o separada [2, TH_N] (cos, sin)
    out_ptr,          # [T, OUT] fp32 — salida directa si K_SPLIT == 1
    parciales_ptr,    # [K_SPLIT, T_PAD, OUT] fp32 — parciales si K_SPLIT > 1 (dummy si K_SPLIT == 1)
    T, IN, OUT,
    BITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NSUB: tl.constexpr,
    ASYM: tl.constexpr,
    T_PAD: tl.constexpr,
    CONJUNTA: tl.constexpr,
    ETAPAS: tl.constexpr = 1,
    DESENROLLE: tl.constexpr = 1,
    K_SPLIT: tl.constexpr = 1,
):
    """y = x @ W^T sin reconstruir W. Split-K: si K_SPLIT > 1, grid 2D (OUT, K_SPLIT), cada programa
    procesa un segmento de bloques por fila y escribe resultados parciales que un segundo kernel
    (trivial) suma. Mas programas en vuelo -> mas lecturas de HBM simultaneas -> mejor utilizacion
    del ancho de banda en kernels limitados por latencia (bytes -> indices -> tabla -> FMA).
    Con K_SPLIT == 1, identico al kernel original (1 programa por fila, salida directa a out_ptr)."""
    TH_BITS: tl.constexpr = (BITS + 1) if ASYM else (5 if BITS == 4 else (7 if BITS == 6 else BITS))
    R_BITS: tl.constexpr = (BITS - 1) if ASYM else (3 if BITS == 4 else (5 if BITS == 6 else BITS))
    TH_N: tl.constexpr = 1 << TH_BITS
    R_N: tl.constexpr = 1 << R_BITS
    R_STEP: tl.constexpr = 1.0 / R_N
    R_BASE: tl.constexpr = 0.5 / R_N
    row = tl.program_id(0)
    k_split = tl.program_id(1)
    NQ: tl.constexpr = BLOCK_SIZE // 4
    k_offs = tl.arange(0, BLOCK_SIZE)
    q_offs = tl.arange(0, NQ)
    t_offs = tl.arange(0, T_PAD)
    t_mask = t_offs[:, None] < T
    bloques_por_fila = IN // BLOCK_SIZE
    # Split-K: cada programa procesa un segmento contiguo de bloques de la misma fila.
    # Con K_SPLIT == 1: j_inicio=0, bloques_por_split=bloques_por_fila -> identico al kernel original.
    bloques_por_split = (bloques_por_fila + K_SPLIT - 1) // K_SPLIT
    j_inicio = k_split * bloques_por_split
    acc = tl.zeros([T_PAD, NQ], dtype=tl.float32)
    for j0 in tl.range(j_inicio, j_inicio + bloques_por_split, DESENROLLE, num_stages=ETAPAS):
        # DESENROLLE bloques independientes por iteracion: mas lecturas en vuelo (el kernel esta limitado
        # por la latencia de la cadena bytes -> indices -> tabla, no por ancho de banda).
        for u in tl.static_range(DESENROLLE):
            j = j0 + u
            if j < bloques_por_fila:
                blk = row * bloques_por_fila + j
                th1, r1, th2, r2, esc = _indices_bloque_polar(packed_ptr, sub_ptr, blk, BITS, BLOCK_SIZE, NSUB, ASYM)
                if CONJUNTA:
                    k1 = ((th1.to(tl.int32) << R_BITS) | r1.to(tl.int32)) * 2
                    k2 = ((th2.to(tl.int32) << R_BITS) | r2.to(tl.int32)) * 2
                    rc1 = tl.load(tabla_ptr + k1)
                    rs1 = tl.load(tabla_ptr + k1 + 1)
                    rc2 = tl.load(tabla_ptr + k2)
                    rs2 = tl.load(tabla_ptr + k2 + 1)
                else:
                    rv1 = R_BASE + r1.to(tl.float32) * R_STEP
                    rv2 = R_BASE + r2.to(tl.float32) * R_STEP
                    rc1 = rv1 * tl.load(tabla_ptr + th1)
                    rs1 = rv1 * tl.load(tabla_ptr + TH_N + th1)
                    rc2 = rv2 * tl.load(tabla_ptr + th2)
                    rs2 = rv2 * tl.load(tabla_ptr + TH_N + th2)
                center = tl.load(centers_ptr + blk).to(tl.float32)
                grav = tl.load(gravity_ptr + blk).to(tl.float32) * esc
                # Carga contigua de x (128 bytes por línea de caché para BLOCK_SIZE=64) y división en registros
                x_raw = tl.load(x_ptr + t_offs[:, None] * IN + (j * BLOCK_SIZE + k_offs[None, :]), mask=t_mask, other=0.0).to(tl.float32)
                x_4d = tl.reshape(x_raw, [T_PAD, NQ, 2, 2])
                x_even, x_odd = tl.split(x_4d)
                x1, x3 = tl.split(x_even)
                x2, x4 = tl.split(x_odd)
                parte = x1 * rc1[None, :] + x2 * rs1[None, :] + x3 * rc2[None, :] + x4 * rs2[None, :]
                acc += parte * grav[None, :] + center * ((x1 + x2) + (x3 + x4))
    y = tl.sum(acc, axis=1)
    if K_SPLIT == 1:
        tl.store(out_ptr + t_offs * OUT + row, y, mask=t_offs < T)
    else:
        tl.store(parciales_ptr + k_split * T_PAD * OUT + t_offs * OUT + row, y, mask=t_offs < T)


@triton.jit
def _gemv_reducir_parciales_kernel(
    parciales_ptr,    # [K_SPLIT, T_PAD, OUT] fp32
    out_ptr,          # [T, OUT] fp32
    T, OUT,
    K_SPLIT: tl.constexpr,
    T_PAD: tl.constexpr,
):
    """Suma K_SPLIT resultados parciales por fila de salida. Grid = (OUT,), coste despreciable
    (OUT stores de K_SPLIT loads cada uno). Lanzado solo cuando K_SPLIT > 1."""
    row = tl.program_id(0)
    t_offs = tl.arange(0, T_PAD)
    t_mask = t_offs < T
    acc = tl.zeros([T_PAD], dtype=tl.float32)
    for k in tl.static_range(K_SPLIT):
        acc += tl.load(parciales_ptr + k * T_PAD * OUT + t_offs * OUT + row, mask=t_mask, other=0.0)
    tl.store(out_ptr + t_offs * OUT + row, acc, mask=t_mask)


# -----------------------------------------------------------------------------
# CAPA LINEAL DINÁMICA XEIRON
# -----------------------------------------------------------------------------
_GEMV_MAX_TOKENS = 16
_GEMV_BLOQUE = os.environ.get("XEIRON_GEMV_BLOQUE", "0") == "1"   # t32/t64 con dp4a son MAS lentos (relectura de x por fila): apagado
_GEMM_INT8 = os.environ.get("XEIRON_GEMM_INT8", "0") == "1"
# Minimo de tokens para usar el GEMM int8 (con pocos, en eager, sale mas lento: cuantizar x y predecodificar W son lanzamientos extra). 0 = siempre.
_GEMM_INT8_MIN_T = int(os.environ.get("XEIRON_GEMM_INT8_MIN_T", "0"))
_TABLA_CONJUNTA_MAX_BITS = 10  # TH_BITS + R_BITS: hasta 1024 entradas (8KB) la tabla conjunta cabe en L1
_TABLA_CACHE: Dict[Tuple[int, int, bool, str], torch.Tensor] = {}


def _bits_polares(bits: int, asym: bool) -> Tuple[int, int]:
    if asym:
        return bits + 1, bits - 1
    return {4: (5, 3), 6: (7, 5)}.get(bits, (bits, bits))


def _tabla_polar(th_bits: int, r_bits: int, conjunta: bool, device) -> torch.Tensor:
    """Tabla de la GEMV. Conjunta: [TH_N*R_N, 2] con (r*cos th, r*sin th) indexada por (th << R_BITS | r).
    Separada: [2, TH_N] con (cos th, sin th). Angulo y radio calculados en fp32 igual que el kernel de
    reconstruccion; trig en fp64 y redondeo final a fp32."""
    clave = (th_bits, r_bits, conjunta, str(device))
    if clave not in _TABLA_CACHE:
        th_n, r_n = 1 << th_bits, 1 << r_bits
        th = (torch.tensor(-math.pi + math.pi / th_n, dtype=torch.float32)
              + torch.arange(th_n, dtype=torch.float32) * torch.tensor(2 * math.pi / th_n, dtype=torch.float32)).double()
        if conjunta:
            r = (torch.tensor(0.5 / r_n, dtype=torch.float32)
                 + torch.arange(r_n, dtype=torch.float32) * torch.tensor(1.0 / r_n, dtype=torch.float32)).double()
            tabla = torch.stack([r[None, :] * th.cos()[:, None], r[None, :] * th.sin()[:, None]], dim=-1)
            tabla = tabla.reshape(th_n * r_n, 2)
        else:
            tabla = torch.stack([th.cos(), th.sin()])
        _TABLA_CACHE[clave] = tabla.float().contiguous().to(device)
    return _TABLA_CACHE[clave]


_GEMV_CONFIG_CACHE: Dict[Tuple, Tuple[int, int, int, int]] = {}


def _ruta_cache_gemv() -> str:
    """Autotune persistido entre ejecuciones: una configuracion por forma (clave) y por GPU/version de Triton."""
    import os
    base = os.environ.get("XEIRON_AUTOTUNE_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "models-work", "autotune")
    return os.path.normpath(os.path.join(base, "gemv_config.json"))


def _huella_autotune() -> str:
    try:
        return f"{torch.cuda.get_device_name(0)}|triton {triton.__version__}|{sorted(_GEMV_CANDIDATOS) if '_GEMV_CANDIDATOS' in globals() else ''}"
    except Exception:
        return "desconocida"


def _cargar_cache_gemv() -> None:
    import json, os
    try:
        ruta = _ruta_cache_gemv()
        if not os.path.exists(ruta):
            return
        d = json.load(open(ruta, encoding="utf-8"))
        if d.get("huella") != _huella_autotune():
            return
        for k, v in d.get("config", {}).items():
            _GEMV_CONFIG_CACHE[tuple(json.loads(k))] = tuple(v)
    except Exception:
        pass


def _guardar_cache_gemv() -> None:
    import json, os
    try:
        ruta = _ruta_cache_gemv()
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        tmp = ruta + ".tmp"
        json.dump({"huella": _huella_autotune(),
                   "config": {json.dumps(list(k)): list(v) for k, v in _GEMV_CONFIG_CACHE.items()}},
                  open(tmp, "w", encoding="utf-8"))
        os.replace(tmp, ruta)
    except Exception:
        pass

_GEMV_CANDIDATOS = (
    # (num_warps, ETAPAS, DESENROLLE, K_SPLIT)
    # Split-K medido y descartado (ver memoria del proyecto / gemv_splitk_cerrado.md).
    # 312/312 bit-exacto, pero causó regresión consistente de 5-10% en Qwen3.8-27B (overhead de sincronización
    # y segundo kernel nodo dentro del CUDA Graph capturado). Mantenemos K_SPLIT=1 inerte por defecto.
    (1, 1, 1, 1), (1, 1, 2, 1), (1, 1, 4, 1), (1, 2, 2, 1), (1, 2, 4, 1),
    (1, 3, 1, 1), (1, 3, 2, 1), (1, 3, 4, 1), (2, 1, 2, 1), (2, 3, 2, 1), (4, 1, 1, 1),
)


_cargar_cache_gemv()


def _config_gemv(capa, x2d, out, T, tabla, bits, conjunta) -> Tuple[int, int, int, int]:
    """(num_warps, ETAPAS, DESENROLLE, K_SPLIT) sintonizados a mano por forma real. K_SPLIT > 1
    activa la GEMV Split-K (grid 2D + kernel de reduccion): mas programas en vuelo, mejor
    ocupacion de SMs y mas lecturas de HBM simultaneas para cerrar la brecha de ancho de banda
    con kernels CUDA nativos. Cacheado por clave de forma -- solo se banquea la primera vez que
    aparece una combinacion nueva, SIEMPRE en fase de calentamiento eager (antes de capturar el
    CUDA Graph), nunca dentro de la captura."""
    clave = (capa.out_features, capa.in_features, bits, capa.block_size, capa.sub_blocks, capa.asym, conjunta, T)
    cfg = _GEMV_CONFIG_CACHE.get(clave)
    if cfg is not None:
        return cfg

    T_PAD = max(1, triton.next_power_of_2(T))
    bloques_por_fila = capa.in_features // capa.block_size
    # Buffer de parciales compartido por todos los candidatos durante el benchmarking.
    # Tamaño maximo: max_ks * T_PAD * OUT * 4B — despreciable (ej. 8*1*10240*4 = 320KB).
    max_ks = max(c[3] for c in _GEMV_CANDIDATOS)
    parciales_buf = torch.empty(max_ks, T_PAD, capa.out_features, device=x2d.device, dtype=torch.float32)

    def _lanzar(nw, et, de, ks):
        _gemv_clifford_polar_kernel[(capa.out_features, ks)](
            x2d, capa.packed_bytes, capa.centers, capa.gravity,
            capa.sub_scales if capa.sub_blocks else capa.centers,
            tabla, out, parciales_buf,
            T, capa.in_features, capa.out_features,
            BITS=bits, BLOCK_SIZE=capa.block_size, NSUB=capa.sub_blocks, ASYM=capa.asym,
            T_PAD=T_PAD, CONJUNTA=conjunta,
            ETAPAS=et, DESENROLLE=de, K_SPLIT=ks, num_warps=nw,
        )
        if ks > 1:
            _gemv_reducir_parciales_kernel[(capa.out_features,)](
                parciales_buf, out, T, capa.out_features,
                K_SPLIT=ks, T_PAD=T_PAD,
            )

    mejor, mejor_ms = (1, 1, 1, 1), float("inf")
    for nw, et, de, ks in _GEMV_CANDIDATOS:
        if ks > bloques_por_fila:
            continue
        try:
            _lanzar(nw, et, de, ks)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(3):
                _lanzar(nw, et, de, ks)
            e1.record()
            torch.cuda.synchronize()
            ms = e0.elapsed_time(e1) / 3
        except Exception:
            continue
        if ms < mejor_ms:
            mejor_ms, mejor = ms, (nw, et, de, ks)
    del parciales_buf  # liberar buffer de prueba — no se necesita fuera del benchmarking
    _GEMV_CONFIG_CACHE[clave] = mejor
    _guardar_cache_gemv()
    return mejor


@triton.jit
def _embedding_filas_kernel(
    ids_ptr, packed_ptr, centers_ptr, gravity_ptr, sub_ptr, out_ptr, escala,
    NBLK: tl.constexpr, BITS: tl.constexpr, BLOCK_SIZE: tl.constexpr, NSUB: tl.constexpr, ASYM: tl.constexpr, ESCALAR: tl.constexpr,
):
    """Fila `ids[t]` de la matriz cuantizada, bloque j: grid (tokens, bloques por fila). Mismos valores que reconstruir_peso()."""
    t = tl.program_id(0)
    j = tl.program_id(1)
    fila = tl.load(ids_ptr + t).to(tl.int64)
    w1, w2, w3, w4 = _decodificar_bloque_polar(packed_ptr, centers_ptr, gravity_ptr, sub_ptr, fila * NBLK + j,
                                               BITS, BLOCK_SIZE, NSUB, ASYM)
    if ESCALAR:      # Gemma: ScaledWordEmbedding multiplica en bf16 por embed_scale (redondeado a bf16)
        w1 = (w1.to(tl.float32) * escala).to(tl.bfloat16)
        w2 = (w2.to(tl.float32) * escala).to(tl.bfloat16)
        w3 = (w3.to(tl.float32) * escala).to(tl.bfloat16)
        w4 = (w4.to(tl.float32) * escala).to(tl.bfloat16)
    q = tl.arange(0, BLOCK_SIZE // 4)
    base = out_ptr + t.to(tl.int64) * (NBLK * BLOCK_SIZE) + j * BLOCK_SIZE
    tl.store(base + q * 4 + 0, w1)
    tl.store(base + q * 4 + 1, w2)
    tl.store(base + q * 4 + 2, w3)
    tl.store(base + q * 4 + 3, w4)


class EmbeddingClifford(nn.Module):
    """Embedding cuantizado SIN copia densa: descomprime solo las filas pedidas desde los bytes de una LinearCliffordPolar
    (en Gemma 4, los de la lm_head atada). Bit a bit igual que el embedding reconstruido entero (mismo _decodificar_bloque_polar);
    antes se materializaba en bf16: 2,0 GB de VRAM en Gemma 4 12B (262144 x 3840). Apto para CUDA Graph (ids en tensor).
    `weight` es una vista expandida de un solo elemento (forma, dtype y device, sin memoria) para el codigo que solo la consulta."""
    es_clifford = True

    def __init__(self, capa: "LinearCliffordPolar", escala: Optional[float] = None, padding_idx: Optional[int] = None):
        super().__init__()
        self.capa = [capa]                       # lista: no registrar como submodulo (los bytes ya los cuenta la lm_head)
        self.num_embeddings, self.embedding_dim = capa.out_features, capa.in_features
        self.padding_idx = padding_idx
        self.escala = escala
        self.register_buffer("_vacio", torch.zeros(1, dtype=torch.bfloat16, device=capa.packed_bytes.device), persistent=False)

    @property
    def weight(self) -> torch.Tensor:
        return self._vacio.expand(self.num_embeddings, self.embedding_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        c = self.capa[0]
        ids = input_ids.reshape(-1).contiguous()
        n = ids.numel()
        out = torch.empty(n, self.embedding_dim, dtype=torch.bfloat16, device=ids.device)
        if n:
            nblk = self.embedding_dim // c.block_size
            _embedding_filas_kernel[(n, nblk)](
                ids, c.packed_bytes, c.centers, c.gravity, c.sub_scales if c.sub_blocks else c.centers, out,
                float(self.escala or 1.0), NBLK=nblk, BITS=c._bits_val(), BLOCK_SIZE=c.block_size, NSUB=c.sub_blocks,
                ASYM=c.asym, ESCALAR=self.escala is not None, num_warps=2 if c._bits_val() <= 4 else 4)
        return out.view(*input_ids.shape, self.embedding_dim)


class LinearCliffordPolar(nn.Module):
    """
    Capa Lineal con decodificación analítica en silicio en el Toroide de Clifford R^4.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        packed_bytes: torch.Tensor,
        centers: torch.Tensor,
        gravity: torch.Tensor,
        r_packed: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        block_size: int = 64,
        pad_len: int = 0,
        bits: Any = 4,
        act_scale: Optional[torch.Tensor] = None,
        hadamard_group: int = 0,
        quant_fmt: str = "clifford_polar",
        sub_scales: Optional[torch.Tensor] = None,
        tabla_enr: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.pad_len = pad_len
        self.bits = bits
        self.quant_fmt = quant_fmt
        self.hadamard_group = hadamard_group

        # Anillos anidados: quant_fmt "clifford_polar_w4_sub8" -> 8 sub-bloques con escala de 4 bits.
        _m = re.search(r"_sub(\d+)$", str(quant_fmt))
        self.sub_blocks = int(_m.group(1)) if _m else 0
        # Reparto asimetrico generico (opt-in): quant_fmt "clifford_polar_w5a", "..._w3a_sub8", etc.
        self.asym = bool(re.search(r"_w\d+a(?:_|$)", str(quant_fmt)))
        if self.sub_blocks and sub_scales is None:
            raise ValueError(f"quant_fmt={quant_fmt!r} exige sub_scales (el lector las devuelve en "
                             f"load_clifford_tensors()['sub_scales']); sin ellas la capa decodificaria mal en silencio")
        # Polar con enrejado ("..._enr12_sub8"): el punto de cada pareja depende tambien de los bits de la anterior. Solo kernels CUDA.
        _m = re.search(r"_enr(\d+)(?:_|$)", str(quant_fmt))
        self.enr = int(_m.group(1)) if _m else 0
        if self.enr and (tabla_enr is None or self.sub_blocks != 8 or block_size != 256):
            raise ValueError(f"quant_fmt={quant_fmt!r} exige tabla_enr (load_clifford_tensors()['tabla_enr']), bloque 256 y 8 anillos")
        self.sin_centro = "_sc_" in str(quant_fmt)       # centers es una vista del bloque de ceros comun (reader.ceros_centro)
        self.register_buffer("tabla_enr", tabla_enr if self.enr else None, persistent=False)

        self.register_buffer("packed_bytes", packed_bytes)
        self.register_buffer("centers", centers)
        self.register_buffer("gravity", gravity)
        if self.sub_blocks:
            self.register_buffer("sub_scales", sub_scales)
        else:
            self.sub_scales = None
        
        if r_packed is not None and r_packed.numel() > 0:
            self.register_buffer("r_packed", r_packed)
        else:
            self.r_packed = None
        
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.bfloat16))
        else:
            self.bias = None
            
        if act_scale is not None:
            self.register_buffer("act_scale", act_scale.to(torch.float32))
        else:
            self.act_scale = None

    def _bits_val(self) -> int:
        if isinstance(self.bits, str):
            clean_b = self.bits.replace("b", "").replace("polar_w", "").replace("w", "")
            return int(clean_b) if clean_b.isdigit() else 4
        if isinstance(self.bits, int):
            return self.bits
        return 4

    def _gemv(self, x2d: torch.Tensor, out_dtype: torch.dtype = torch.float32, intentar_cuda: bool = True) -> torch.Tensor:
        # (num_warps, ETAPAS, DESENROLLE, K_SPLIT) se sintonizan a mano (ver _config_gemv), NO con
        # @triton.autotune: probado en produccion, el autotune de Triton relanza su busqueda de
        # config EN CADA REPLAY de un CUDA Graph (no solo la primera vez) -- hundio Qwen3-4B de
        # 50 a 0.6 tok/s sin avisar, solo detectable midiendo, no por ningun error. La sintonizacion
        # manual ocurre en el calentamiento EAGER previo a la captura (DecodificadorGrafo._capturar),
        # nunca dentro de la captura -- el grafo solo ve un unico lanzamiento fijo por capa.
        #
        # Split-K (K_SPLIT > 1): grid 2D (out_features, K_SPLIT), cada programa procesa un segmento
        # de bloques de la misma fila; un kernel trivial de reduccion suma los parciales al final.
        # Mas programas en vuelo = mas lecturas de HBM simultaneas = mejor utilizacion del ancho de
        # banda en kernels limitados por latencia (la cadena bytes->indices->tabla->FMA).
        T = x2d.shape[0]
        bits = self._bits_val()
        th_bits, r_bits = _bits_polares(bits, self.asym)
        conjunta = th_bits + r_bits <= _TABLA_CONJUNTA_MAX_BITS
        
        # Decode con T = 1..8 tokens, 2..8 bits, BLOCK_SIZE=256: GEMV CUDA INT8 + dp4a
        # (Code_Cpp/gemv_int8_v2.cuh), 2-3x Triton. No bit-exacto (~1% relativo, ~40 dB frente al peso
        # reconstruido; ~0,6% / 44 dB con x en dos planos int8, ver XEIRON_X_RESIDUO_BITS en gemv_int8_dispatch.py). El resto -> Triton. Un fallo del camino CUDA se avisa UNA vez (antes se tragaba en
        # silencio: una compilacion NVRTC rota en otra maquina solo se habria notado midiendo).
        # (Un despacho CUDA anterior, ya eliminado, leia center/gravity fp16 como bf16 -> salida ~0.)
        if intentar_cuda:
            try:
                from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import intentar_gemv_int8
                res_cuda = intentar_gemv_int8(self, x2d, out_dtype=out_dtype)
                if res_cuda is not None:
                    return res_cuda
            except Exception as e:
                global _AVISO_GEMV_INT8
                if not _AVISO_GEMV_INT8:
                    print(f"[dequantizer] GEMV CUDA INT8 no disponible, se usa Triton: {type(e).__name__}: {e}")
                    _AVISO_GEMV_INT8 = True

        if self.enr:                        # Triton no lee el enrejado: peso denso
            return F.linear(x2d, self.reconstruir_peso()).float()
        out = torch.empty(T, self.out_features, device=x2d.device, dtype=torch.float32)

        tabla = _tabla_polar(th_bits, r_bits, conjunta, x2d.device)
        T_PAD = max(1, triton.next_power_of_2(T))
        nw, et, de, ks = _config_gemv(self, x2d, out, T, tabla, bits, conjunta)

        if ks > 1:
            # Buffer de parciales reutilizado entre llamadas (se crea en calentamiento eager,
            # no dentro de la captura del grafo). Coste: ks * T_PAD * OUT * 4B, despreciable
            # (p.ej. 8 * 1 * 10240 * 4 = 320 KB para la capa mas grande con K_SPLIT=8, T=1).
            pk = (ks, T_PAD, self.out_features)
            if not hasattr(self, '_gemv_parciales') or self._gemv_parciales.shape != pk:
                self._gemv_parciales = torch.empty(*pk, device=x2d.device, dtype=torch.float32)
            parciales = self._gemv_parciales
        else:
            parciales = out  # dummy: rama K_SPLIT==1 escribe directamente a out_ptr
        _gemv_clifford_polar_kernel[(self.out_features, ks)](
            x2d, self.packed_bytes, self.centers, self.gravity,
            self.sub_scales if self.sub_blocks else self.centers,
            tabla, out, parciales,
            T, self.in_features, self.out_features,
            BITS=bits, BLOCK_SIZE=self.block_size, NSUB=self.sub_blocks, ASYM=self.asym,
            T_PAD=T_PAD, CONJUNTA=conjunta,
            ETAPAS=et, DESENROLLE=de, K_SPLIT=ks, num_warps=nw,
        )
        if ks > 1:
            _gemv_reducir_parciales_kernel[(self.out_features,)](
                parciales, out, T, self.out_features,
                K_SPLIT=ks, T_PAD=T_PAD,
            )
        return out

    def reconstruir_peso(self, device: Optional[torch.device] = None, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`out`: vista 1D contigua bf16 de al menos N_blocks*block_size elementos donde escribir (proyecciones fusionadas: q,k,v o
        gate,up se decuantizan seguidas en un unico bufer, que equivale a la matriz concatenada por filas). Por defecto asigna uno nuevo."""
        target_device = device if device is not None else self.centers.device
        N_blocks = self.centers.shape[0]
        # self.block_size (no 64 hardcodeado): permite block_size!=64 --
        # ver paper §9.4 (validado, block_size=256 ahorra 0.375 bits/peso a
        # coste de fidelidad indetectable en render).
        if out is None:
            out_flat = torch.empty(N_blocks * self.block_size, device=target_device, dtype=torch.bfloat16)
        else:
            out_flat = out

        if self.enr:
            from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import expandir_enrejado
            expandir_enrejado(self, out_flat, denso=True)
            return out_flat[:self.out_features * self.in_features].view(self.out_features, self.in_features)
        grid = (N_blocks,)

        bits_val = self._bits_val()
        _dequant_clifford_polar_kernel[grid](
            self.packed_bytes,
            self.centers,
            self.gravity,
            self.sub_scales if self.sub_blocks else self.centers,  # puntero de relleno si NSUB == 0
            out_flat,
            N_blocks,
            BITS=bits_val,
            BLOCK_SIZE=self.block_size,
            NSUB=self.sub_blocks,
            ASYM=self.asym,
            num_warps=2 if bits_val <= 4 else 4,
        )

        N_valid = self.out_features * self.in_features
        W = out_flat[:N_valid].view(self.out_features, self.in_features)
        return W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_in = x.to(torch.bfloat16)

        if self.act_scale is not None:
            x_in = (x_in / self.act_scale.view(1, -1)).to(torch.bfloat16)

        T = x_in.numel() // self.in_features
        quiero_bf16 = (orig_dtype == torch.bfloat16 and self.bias is None)
        cuda_intentado = False
        if ((T <= _GEMV_MAX_TOKENS or (_GEMV_BLOQUE and T <= 64))
                and self.in_features % self.block_size == 0 and x_in.is_cuda
                and self.hadamard_group in (0, 64)):
            cuda_intentado = True
            try:
                from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import intentar_gemv_int8
                y = intentar_gemv_int8(self, x_in.reshape(T, self.in_features).contiguous(),
                                       out_dtype=torch.bfloat16 if quiero_bf16 else torch.float32,
                                       rotar_hadamard=(self.hadamard_group == 64))
            except Exception as e:
                y = None
                if T <= _GEMV_MAX_TOKENS:
                    global _AVISO_GEMV_INT8
                    if not _AVISO_GEMV_INT8:
                        print(f"[dequantizer] GEMV CUDA INT8 no disponible, se usa Triton: {type(e).__name__}: {e}")
                        _AVISO_GEMV_INT8 = True
            if y is not None:
                if self.bias is not None:
                    y = y + self.bias.float()
                y = y.reshape(*x.shape[:-1], self.out_features)
                if y.dtype == orig_dtype:
                    return y if quiero_bf16 else y.clone()
                return y.to(orig_dtype)

        if self.hadamard_group and self.hadamard_group > 0:
            x_in = _rotar_hadamard_compartida(x_in, self.hadamard_group)

        # Decode (pocos tokens): GEMV Triton si CUDA INT8 no cubrio esta capa
        if T <= _GEMV_MAX_TOKENS and self.in_features % self.block_size == 0 and x_in.is_cuda:
            y = self._gemv(x_in.reshape(T, self.in_features).contiguous(),
                           out_dtype=torch.bfloat16 if quiero_bf16 else torch.float32,
                           intentar_cuda=not cuda_intentado)
            if self.bias is not None:
                y = y + self.bias.float()
            y = y.reshape(*x.shape[:-1], self.out_features)
            if y.dtype == orig_dtype:
                return y if quiero_bf16 else y.clone()
            return y.to(orig_dtype)

        # Bloques de 17..64 tokens (decodificacion en bloque / Jacobi): GEMV CUDA int8 por bloque, el peso se lee UNA vez para todo el
        # bloque (gemv_int8_v2.cuh, kernels t16/t32/t64). Antes estas formas reconstruian W entero en bf16 en cada pasada (~3x el coste de
        # 1 token en Qwen3-4B). XEIRON_GEMV_BLOQUE=0 lo desactiva.
        if _GEMV_BLOQUE and _GEMV_MAX_TOKENS < T <= 64 and x_in.is_cuda and self.in_features % self.block_size == 0 and not cuda_intentado:
            try:
                from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import intentar_gemv_int8
                y = intentar_gemv_int8(self, x_in.reshape(T, self.in_features).contiguous(),
                                       out_dtype=torch.bfloat16 if quiero_bf16 else torch.float32)
            except Exception:
                y = None
            if y is not None:
                if self.bias is not None:
                    y = y + self.bias.float()
                y = y.reshape(*x.shape[:-1], self.out_features)
                return y if (quiero_bf16 and y.dtype == orig_dtype) else (y.clone() if orig_dtype == y.dtype else y.to(orig_dtype))   # buffer persistente por capa

        # Muchos tokens con XEIRON_GEMM_INT8=1: GEMM XEIRON en los tensor cores int8 (Code_Triton/gemm_xeiron.py): W descomprimido a int8
        # (escala exacta gravity/127 por bloque, centro aparte), x en int8 por (token, bloque de 256). ~1,75x la ruta bf16 en las
        # formas de Z-Image; error ~40 dB por capa frente a ella. Desactivada por defecto hasta validarla de punta a punta.
        # `sin_gemm_int8 = True` en una capa la deja en la ruta bf16 (capas con activaciones muy atipicas).
        if _GEMM_INT8 and T > _GEMV_MAX_TOKENS and T >= _GEMM_INT8_MIN_T and x_in.is_cuda and not getattr(self, "sin_gemm_int8", False):
            from nucleo.transformer.Code_Triton import gemm_xeiron as _gk
            if _gk.aplicable(self, x_in):
                y = _gk.gemm_xeiron(self, x_in.reshape(T, self.in_features).contiguous(), origen=x_in)
                return y.reshape(*x.shape[:-1], self.out_features).to(orig_dtype)

        W = self.reconstruir_peso(device=x.device)
        out = F.linear(x_in, W, self.bias)
        return out.to(orig_dtype)


# -----------------------------------------------------------------------------
# KERNEL TRITON RETICULO HEXAGONAL A_2 (base oblicua 60 grados, 4b)
# -----------------------------------------------------------------------------
# ESTADO [2026-09-04]: implementado y verificado bit-exacto contra el encoder,
# pero NO competitivo: con las funciones reales de produccion (ambas con resta
# de centro) pierde -2.1..-2.8 dB frente a clifford_polar_w4 en 41/41 tensores.
# El "+0.79 dB" inicial era un artefacto (baseline Clifford sin centro). Ver la
# explicacion geometrica completa en compiler.py::transmutar_capa_hexagonal_a2.
# Se conserva como formato disponible para experimentacion, no como default.
_HEX_A2_SCALE = tl.constexpr(7.0)
_HEX_A2_SQRT3_2 = tl.constexpr(0.8660254037844386)  # sqrt(3)/2


@triton.jit
def _dequant_hexagonal_a2_kernel(
    packed_ptr,       # [N_blocks, 32] uint8 -- 1 byte/par: nibble alto=u, nibble bajo=v
    centers_ptr,      # [N_blocks] fp16
    gravity_ptr,      # [N_blocks] fp16
    out_ptr,          # [N_blocks, 64] bf16
    N_blocks,
):
    pid = tl.program_id(0)
    if pid >= N_blocks:
        return

    center = tl.load(centers_ptr + pid).to(tl.float32)
    grav = tl.load(gravity_ptr + pid).to(tl.float32)

    pair_offs = tl.arange(0, 32)
    b = tl.load(packed_ptr + (pid * 32) + pair_offs)

    u_nib = (b >> 4) & 0x0F
    v_nib = b & 0x0F
    # Sign-extend nibbles de 4 bits en complemento a dos ([-8, 7])
    u = tl.where(u_nib >= 8, u_nib.to(tl.int32) - 16, u_nib.to(tl.int32))
    v = tl.where(v_nib >= 8, v_nib.to(tl.int32) - 16, v_nib.to(tl.int32))

    w1 = (u.to(tl.float32) + 0.5 * v.to(tl.float32)) / _HEX_A2_SCALE
    w2 = (v.to(tl.float32) * _HEX_A2_SQRT3_2) / _HEX_A2_SCALE

    rec1 = center + grav * w1
    rec2 = center + grav * w2

    out_offs1 = pid * 64 + 2 * pair_offs
    out_offs2 = out_offs1 + 1
    tl.store(out_ptr + out_offs1, rec1.to(tl.bfloat16))
    tl.store(out_ptr + out_offs2, rec2.to(tl.bfloat16))


def hex_a2_fused_dequant_step(packed_bytes: torch.Tensor, centers: torch.Tensor, gravity: torch.Tensor,
                               n_blocks: int) -> torch.Tensor:
    out_flat = torch.empty(n_blocks * 64, device=packed_bytes.device, dtype=torch.bfloat16)
    _dequant_hexagonal_a2_kernel[(n_blocks,)](packed_bytes, centers, gravity, out_flat, n_blocks, num_warps=2)
    return out_flat


class LinearHexagonalA2(nn.Module):
    """
    Capa Lineal con decodificacion analitica en silicio del Reticulo Hexagonal
    A_2 (base oblicua 60 grados) -- alternativa a LinearCliffordPolar validada
    con mejor SQNR al mismo presupuesto de bits (solo variante 4b). Ver el
    kernel _dequant_hexagonal_a2_kernel arriba para la derivacion.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        packed_bytes: torch.Tensor,
        centers: torch.Tensor,
        gravity: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        block_size: int = 64,
        pad_len: int = 0,
        bits: Any = 4,
        act_scale: Optional[torch.Tensor] = None,
        hadamard_group: int = 0,
        quant_fmt: str = "hexagonal_a2",
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.pad_len = pad_len
        self.bits = bits
        self.quant_fmt = quant_fmt
        self.hadamard_group = hadamard_group

        self.register_buffer("packed_bytes", packed_bytes)
        self.register_buffer("centers", centers)
        self.register_buffer("gravity", gravity)

        if bias is not None:
            self.register_buffer("bias", bias.to(torch.bfloat16))
        else:
            self.bias = None

        if act_scale is not None:
            self.register_buffer("act_scale", act_scale.to(torch.float32))
        else:
            self.act_scale = None

    def reconstruir_peso(self, device: Optional[torch.device] = None) -> torch.Tensor:
        target_device = device if device is not None else self.centers.device
        N_blocks = self.centers.shape[0]
        out_flat = hex_a2_fused_dequant_step(
            self.packed_bytes.to(target_device), self.centers.to(target_device),
            self.gravity.to(target_device), N_blocks,
        )
        N_valid = self.out_features * self.in_features
        W = out_flat[:N_valid].view(self.out_features, self.in_features)
        return W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_in = x.to(torch.bfloat16)

        if self.act_scale is not None:
            x_in = (x_in / self.act_scale.view(1, -1)).to(torch.bfloat16)

        if self.hadamard_group and self.hadamard_group > 0:
            x_in = _rotar_hadamard(x_in, self.hadamard_group)

        W = self.reconstruir_peso(device=x.device)
        out = F.linear(x_in, W, self.bias)
        return out.to(orig_dtype)


# Aliases de compatibilidad
LinearCliffordTorus = LinearCliffordPolar
LinearCEQ11 = LinearCliffordPolar


def _materializar_solo_meta(model: nn.Module, device: str, dtype: torch.dtype = torch.bfloat16,
                             fp32_patterns: Optional[list] = None) -> None:
    """
    Asigna storage real SOLO a los parametros/buffers que sigan en el device
    'meta', dejando intactos los que ya son reales (p.ej. los buffers de
    LinearCliffordPolar recien inyectados, que son compactos -- uint8/fp16).
    Necesario porque `nn.Module.to_empty()` es incondicional: reasignaria
    storage nuevo (basura) A TODO el arbol, incluidos los pesos ya inyectados,
    y ademas materializaria en denso bf16 las capas que TODAVIA no se
    hubieran reemplazado -- exactamente lo que .xeiron esta disenado para
    evitar (un transformer de 21B parametros en bf16 denso son ~42GB, muy por
    encima de cualquier VRAM de consumo). Se llama DESPUES de la inyeccion de
    LinearCliffordPolar, para que solo queden en meta los tensores pequenos
    (passthrough: normas, bias, tablas de modulacion, proyecciones protegidas).

    `dtype` se fuerza explicitamente a bf16 (no `torch.empty_like`, que
    conservaria el dtype por defecto -- normalmente float32 -- con el que la
    clase del modelo declaro el parametro bajo `torch.device("meta")"). Los
    tensores passthrough de un .xeiron son SIEMPRE bf16
    (`XeironReader.load_tensor_raw` los decodifica asi); materializar en otro
    dtype dejaria el `.data.copy_()` posterior silenciosamente convirtiendo
    los valores al dtype equivocado (contenedor float32 con valores bf16
    "reinterpretados" en precision), provocando un mismatch de dtype contra
    el resto del pipeline (bf16) en el primer `F.linear`.

    `fp32_patterns`: nombres de componente de ruta (p.ej. "norm1", "norm_q")
    que el modelo declara via `_keep_in_fp32_modules` -- se materializan en
    float32 en vez de `dtype`. El valor origen sigue siendo bf16 (asi se
    guardo en el .xeiron), pero `.data.copy_()` lo sube de precision al
    contenedor fp32 sin perdida adicional. Sin esto, capas como
    Krea2RMSNorm (que hace `hidden_states.float()` y espera `weight` fp32
    para despachar al kernel fusionado de `F.rms_norm`) reciben un `weight`
    bf16 -> mismatch de dtype -> PyTorch cae a un fallback no fusionado en
    CADA llamada (mas lento y con mas presion de memoria transitoria).
    """
    fp32_patterns = set(fp32_patterns or [])

    def _es_fp32(name: str) -> bool:
        return bool(fp32_patterns) and any(tok in fp32_patterns for tok in name.split("."))

    for name, param in list(model.named_parameters(recurse=True)):
        if param.device.type != "meta":
            continue
        *path, leaf = name.split(".")
        submod = model
        for tok in path:
            submod = getattr(submod, tok)
        d = torch.float32 if _es_fp32(name) else dtype
        nuevo = torch.nn.Parameter(torch.empty(param.shape, dtype=d, device=device), requires_grad=param.requires_grad)
        setattr(submod, leaf, nuevo)

    for name, buf in list(model.named_buffers(recurse=True)):
        if buf.device.type != "meta":
            continue
        *path, leaf = name.split(".")
        submod = model
        for tok in path:
            submod = getattr(submod, tok)
        d = torch.float32 if _es_fp32(name) else dtype
        setattr(submod, leaf, torch.empty(buf.shape, dtype=d, device=device))


def _envolver_embedding_cpu(emb: nn.Module) -> None:
    """Embedding con la tabla en CPU usable desde cualquier sitio: busca las filas en CPU y devuelve el resultado en el
    device de la ENTRADA (ids en GPU -> vectores en GPU). Asi generate() de HF y el resto de caminos siguen funcionando."""
    orig = emb.forward

    def forward(input_ids, _orig=orig):
        dev = input_ids.device
        if dev.type == "cpu":
            return _orig(input_ids)
        return _orig(input_ids.cpu()).to(dev, non_blocking=True)

    emb.forward = forward


def cargar_modelo(model: nn.Module, xeiron_path: str, device: str = "cuda", verify_sha: bool = False,
                   key_prefix: str = "", **kwargs):
    """
    Inyecta dinámicamente LinearCliffordPolar en el esqueleto del Transformer y
    restaura TODOS los tensores passthrough.

    Soporta un `model` cuyos parametros/buffers todavia esten en el device
    'meta' (esqueleto sin pesos reales, p.ej. `create_meta_model(...)` del
    pipeline nativo de LTX-2.5): la sustitucion de submodulos cuantizados no
    necesita que el meta-tensor original tenga storage real (se reemplaza la
    referencia entera al submodulo), asi que ocurre PRIMERO; recien despues se
    materializan con storage real los tensores que sigan en meta (los
    passthrough, mucho mas pequenos) via `_materializar_solo_meta`, y solo
    entonces se copian sus valores reales del .xeiron. Si `model` ya estaba
    totalmente materializado (uso historico de esta funcion), el paso de
    materializacion no encuentra nada en meta y es un no-op.

    `key_prefix`: prefijo presente en las claves del .xeiron pero AUSENTE en los
    nombres de módulo del `model` en memoria (p.ej. el checkpoint nativo de
    LTX-2.5 guarda sus tensores como "model.diffusion_model.xxx", pero el
    árbol de módulos ya construido no lleva ese prefijo -- se le quita en
    tiempo de carga mediante SDOps, ver LTXV_MODEL_COMFY_RENAMING_MAP en
    external/LTX-2). Con key_prefix="" el comportamiento es idéntico al
    original (claves del .xeiron == nombres de módulo, sin prefijo).
    """
    from nucleo.common.reader import XeironReader
    reader = XeironReader(xeiron_path, verify_sha256=verify_sha)
    print(reader.aviso_autenticidad(), flush=True)   # solo informa: cargar nunca depende de la firma

    for name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            full_key = key_prefix + (f"{name}.{child_name}.weight" if name else f"{child_name}.weight")
            if reader.has_tensor(full_key):
                entry = reader.get_entry(full_key)
                es_hexagonal = entry.quant_fmt.startswith("hexagonal_a2")
                if (es_hexagonal or entry.quant_fmt.startswith("clifford_polar") or
                    entry.quant_fmt.startswith("clifford_hopf") or
                    entry.quant_fmt in ("clifford_torus_r4", "xeiron_field", "ceq_v11")):

                    tensors = reader.load_clifford_tensors(full_key, device=device)

                    # nn.Embedding (p.ej. embed_tokens) no es una capa Lineal: su forward()
                    # hace un lookup de fila (F.embedding), no y=x@W^T -- sustituirlo por
                    # LinearCliffordPolar rompería el lookup en silencio (forma de entrada
                    # incompatible). No hay kernel de lookup-bajo-demanda todavia, asi que
                    # se decodifica UNA VEZ a denso (via el mismo camino de reconstruccion
                    # que usa reconstruir_peso(), bit-exacto) y se copia en el Embedding
                    # real, dejando el modulo intacto. Coste: igual que hoy en VRAM (ya
                    # estaba denso en bf16 como passthrough); gana solo en tamano de fichero
                    # en disco -- no en decode, un lookup de 1 fila es gratis lo comprima o no.
                    if isinstance(child, nn.Embedding):
                        capa_tmp = LinearCliffordPolar(
                            in_features=entry.shape[1], out_features=entry.shape[0],
                            packed_bytes=tensors["packed_bytes"], centers=tensors["centers"],
                            gravity=tensors["gravity"], sub_scales=tensors.get("sub_scales"), tabla_enr=tensors.get("tabla_enr"),
                            block_size=entry.block_size, bits=getattr(entry, "bits", 4),
                            quant_fmt=entry.quant_fmt,
                        ).to(device)
                        with torch.no_grad():
                            W = capa_tmp.reconstruir_peso()
                            # La forja guarda W rotado (W @ H por grupos). En una Linear se compensa
                            # rotando x en forward; un Embedding es un lookup de filas, asi que hay que
                            # deshacer la rotacion aqui (H ortogonal y simetrica: H @ H = I). Sin esto
                            # los embeddings salen decorrelados (error ~141%) y el modelo genera basura.
                            hg = getattr(entry, "hadamard_group", 0) or 0
                            if hg > 0:
                                for i0 in range(0, W.shape[0], 16384):  # por trozos: evita ~5GB fp32 de golpe
                                    W[i0:i0 + 16384] = _rotar_hadamard(W[i0:i0 + 16384].float(), hg).to(W.dtype)
                        # No child.weight.data = W: si child.weight sigue en 'meta' (la
                        # inyeccion ocurre ANTES de _materializar_solo_meta), PyTorch
                        # rechaza la asignacion de .data entre tensores meta/reales
                        # ("incompatible tensor type"). Reemplazar el Parameter entero
                        # es el mismo patron que ya usa _materializar_solo_meta.
                        child.weight = nn.Parameter(
                            W.to(child.weight.dtype).to(device), requires_grad=False)
                        del capa_tmp, W
                        cfg_e = getattr(model, "config", None)
                        if (kwargs.get("embed_en_cpu") and str(device).startswith("cuda") and child.weight.shape[0] > 100_000
                                and not getattr(cfg_e, "tie_word_embeddings", False)):
                            # se decodifica en GPU (rapido) y se baja YA a CPU: no ocupa VRAM el resto de la carga
                            child.weight = nn.Parameter(child.weight.data.cpu(), requires_grad=False)
                            _envolver_embedding_cpu(child)
                            torch.cuda.empty_cache()
                        # Embeddings atados (Gemma 4): el lm_head leia el embedding denso en bf16 (2 GB por token, ~13 % del paso de
                        # decode). Con el embedding cuantizado se instala un lm_head propio que usa el GEMV de 4 bits sobre los mismos bytes.
                        cfg_m = getattr(model, "config", None)
                        if (child_name == "embed_tokens" and getattr(cfg_m, "tie_word_embeddings", False)
                                and hasattr(model, "lm_head") and not os.environ.get("XEIRON_LMHEAD_DENSO")):
                            model.lm_head = LinearCliffordPolar(
                                in_features=entry.shape[1], out_features=entry.shape[0],
                                packed_bytes=tensors["packed_bytes"], centers=tensors["centers"],
                                gravity=tensors["gravity"], sub_scales=tensors.get("sub_scales"), tabla_enr=tensors.get("tabla_enr"),
                                block_size=entry.block_size, pad_len=entry.pad_len, bits=getattr(entry, "bits", 4),
                                quant_fmt=entry.quant_fmt, hadamard_group=getattr(entry, "hadamard_group", 0),
                            ).to(device)
                            model._lm_head_xeiron = True
                            # El embedding de entrada lee las MISMAS filas: sin copia densa (2,0 GB en Gemma 4 12B). Opt-out: XEIRON_EMBED_DENSO=1
                            hg_e = getattr(entry, "hadamard_group", 0) or 0
                            if (not hg_e and not getattr(entry, "pad_len", 0) and entry.shape[1] % entry.block_size == 0
                                    and not os.environ.get("XEIRON_EMBED_DENSO")):
                                es = getattr(child, "scalar_embed_scale", None)
                                es = float(torch.tensor(es, dtype=child.weight.dtype).float()) if es is not None else None
                                setattr(module, child_name, EmbeddingClifford(model.lm_head, escala=es, padding_idx=child.padding_idx))
                                del child
                                torch.cuda.empty_cache()
                        continue

                    bias_key = full_key.replace(".weight", ".bias")

                    if reader.has_tensor(bias_key):
                        bias = reader.load_tensor_raw(bias_key, device=device)
                    elif hasattr(child, "bias") and child.bias is not None:
                        bias = child.bias.data.to(device)
                    else:
                        bias = None

                    bits_layer = getattr(entry, "bits", 4)
                    if es_hexagonal:
                        capa = LinearHexagonalA2(
                            in_features=entry.shape[1],
                            out_features=entry.shape[0],
                            packed_bytes=tensors["packed_bytes"],
                            centers=tensors["centers"],
                            gravity=tensors["gravity"],
                            bias=bias,
                            block_size=entry.block_size,
                            pad_len=entry.pad_len,
                            bits=bits_layer,
                            act_scale=tensors.get("act_scale"),
                            quant_fmt=entry.quant_fmt,
                            hadamard_group=getattr(entry, "hadamard_group", 0),
                        )
                    else:
                        capa = LinearCliffordPolar(
                            in_features=entry.shape[1],
                            out_features=entry.shape[0],
                            packed_bytes=tensors["packed_bytes"],
                            centers=tensors["centers"],
                            gravity=tensors["gravity"],
                            r_packed=tensors.get("r_packed"),
                            sub_scales=tensors.get("sub_scales"), tabla_enr=tensors.get("tabla_enr"),
                            bias=bias,
                            block_size=entry.block_size,
                            pad_len=entry.pad_len,
                            bits=bits_layer,
                            act_scale=tensors.get("act_scale"),
                            quant_fmt=entry.quant_fmt,
                            hadamard_group=getattr(entry, "hadamard_group", 0),
                        )
                    setattr(module, child_name, capa)

    # Materializar SOLO lo que siga en 'meta' (passthrough) -- las capas Clifford
    # recien inyectadas ya tienen storage real y no se tocan. No-op si el modelo
    # ya venia totalmente materializado. Respeta `_keep_in_fp32_modules` del
    # propio modelo (p.ej. Krea2Transformer2DModel: normas en fp32 para poder
    # despachar al kernel fusionado de F.rms_norm) si lo declara.
    fp32_patterns = getattr(model, "_keep_in_fp32_modules", None) or getattr(type(model), "_keep_in_fp32_modules", None)
    # embed_en_cpu=True (opt-in, LLM con vocabulario grande NO atado al lm_head): la tabla de embeddings se materializa y
    # se carga directamente en CPU. Antes subia a la GPU y el decodificador la bajaba luego: en el 27B eso eran 2,54 GB de
    # pico en la carga (14,83 GB, el maximo absoluto de toda la sesion). La busqueda de filas en CPU es exacta.
    emb_cpu = None
    if kwargs.get("embed_en_cpu") and str(device).startswith("cuda") and hasattr(model, "get_input_embeddings"):
        e = model.get_input_embeddings()
        atado = (getattr(model.config, "tie_word_embeddings", False) if hasattr(model, "config") else False) or \
            (hasattr(model, "get_output_embeddings") and model.get_output_embeddings() is e)
        if e is not None and not atado and e.weight.is_meta and e.weight.shape[0] > 100_000:
            e.weight = nn.Parameter(torch.empty(e.weight.shape, dtype=torch.bfloat16, device="cpu"), requires_grad=False)
            emb_cpu = e
            _envolver_embedding_cpu(e)
    _materializar_solo_meta(model, device, fp32_patterns=fp32_patterns)

    # Cargar tensores passthrough
    for key in reader.keys():
        entry = reader.get_entry(key)
        if entry.is_passthrough and not key.startswith("mtp."):      # mtp.*: MTP integrada, la carga decode_mtp.CapaMTP
            try:
                stripped_key = key[len(key_prefix):] if key_prefix and key.startswith(key_prefix) else key
                destino_cpu = emb_cpu is not None and stripped_key.endswith("embed_tokens.weight")
                t_raw = reader.load_tensor_raw(key, device="cpu" if destino_cpu else device)
                tokens = stripped_key.split('.')
                submod = model
                for tok in tokens[:-1]:
                    if hasattr(submod, tok):
                        submod = getattr(submod, tok)
                    else:
                        submod = None
                        break
                if submod is not None and hasattr(submod, tokens[-1]):
                    target = getattr(submod, tokens[-1])
                    if isinstance(target, torch.Tensor):
                        target.data.copy_(t_raw)
                    elif isinstance(target, nn.Parameter):
                        target.data.copy_(t_raw)
            except Exception:
                pass

    reader.close()

    # CRITICO, generico para cualquier modelo con tie_word_embeddings=true (p.ej.
    # Gemma4, Qwen3-4B): lm_head.weight es una VISTA de embed_tokens.weight, no un
    # tensor independiente, asi que el .xeiron no lo guarda y el bucle passthrough
    # de arriba nunca lo toca -- se queda en 'meta' sin inicializar. Sin este
    # tie_weights(), el modelo genera basura (logits de un tensor sin inicializar)
    # en CUALQUIER bit-depth, sin relacion con la calidad de la cuantizacion --
    # sintoma que ya causo una falsa alarma completa sobre un VBR que en realidad
    # era valido (ver memoria qwen3_4b_forge_estado, 2026-09-25). No-op para
    # modelos sin pesos atados.
    if getattr(getattr(model, "config", None), "tie_word_embeddings", False) and not getattr(model, "_lm_head_xeiron", False):
        model.tie_weights()


def cargar_modelo_multi_archivo(*args, **kwargs):
    return cargar_modelo(*args, **kwargs)