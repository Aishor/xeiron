# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
gemm_xeiron.py
===============================================================================
GEMM XEIRON para muchos tokens (difusion, prefill): y = x @ W^T leyendo los bits polares EMPAQUETADOS, sin materializar W en bf16.
Equivalente de la GEMV INT8 + dp4a del decode de LLM (Code_Cpp/gemv_int8_v2.cuh), pero con los tensor cores int8.

Formato (el mismo de reconstruir_peso, via _indices_bloque_polar): w = c_b + g_b * esc * r * cos/sin(theta), bloques de 256 por fila.
  - Peso: u = esc * r * cos/sin(theta) en [-1, 1] -> int8 round(127 u). La escala del bloque es EXACTA (g_b / 127), el centro va aparte:
        sum_k x_k w_k = c_b * sum_{k en b} x_k + (g_b / 127) * sum_k x_k u8_k
  - Activacion: int8 con una escala por (token, bloque de 256) -- o por plano de 64 con XEIRON_GEMM_GX=64 -- y la suma exacta del
    bloque (para el termino del centro).
  - Acumulacion int32 en los tensor cores y reescalado fp32 por bloque (o por trozo de 64).
El orden de K dentro de cada bloque se permuta por planos (k = 4q + i -> i*64 + q): los 4 pesos de un cuarteto salen del decodificador
como 4 vectores separados y se multiplican con 4 tl.dot de K=64 sin intercalar nada; x se escribe ya permutado al cuantizarla.

Modos (XEIRON_GEMM_PRE, def. 1):
  - PREDECODIFICADO: un kernel escribe W en int8 una vez por llamada (la mitad de bytes que la W bf16 transitoria de la ruta actual) y
    la GEMM solo lee int8. Es el que gana: 168 TOPS frente a 93 TF de cuBLAS bf16 (que en GeForce acumula fp32 a media velocidad).
  - FUSIONADO: decodifica W dentro de cada tesela (ni un byte de W intermedio), pero la decodificacion se repite por cada tesela de
    tokens y sin memoria compartida para varias etapas de carga se queda en ~75 TOPS (0,8x la ruta actual). Se conserva como referencia.

Medido en la RTX 5070 Ti con Z-Image-Turbo 4b (1024x1024, T = 4144) -- 2026-10-05:
  - por capa, con activaciones reales: escala por 256 -> 2,0x la ruta actual, error 42,8 dB de media (peor 32,0: w2 de la capa 0);
    escala por 64 -> 1,45-1,7x, 44,9 dB (peor 33,0).
  - de punta a punta: 1,133 -> 0,837 s por paso (con atencion cuDNN 0,650); PSNR frente al bf16 denso 19,28 -> 19,17 dB (2 prompts).
===============================================================================
"""
from __future__ import annotations

import os
import weakref
from typing import Dict, Tuple

import torch
import triton
import triton.language as tl

from .dequantizer import _indices_bloque_polar, _bits_polares, _tabla_polar, _TABLA_CONJUNTA_MAX_BITS

BLOQUE = 256
NQ = BLOQUE // 4


@triton.jit
def _redondear(v):
    return tl.where(v >= 0, v + 0.5, v - 0.5).to(tl.int32)


@triton.jit
def _cuantizar_x_kernel(x_ptr, xq_ptr, xs_ptr, xsum_ptr, K, NB, GX: tl.constexpr):
    """x [T, K] bf16 -> xq [T, K] int8 permutado por planos dentro de cada bloque (k = 4q + i -> i*64 + q), xs [T, K/GX] escala
    (GX = 256: una por bloque; GX = 64: una por plano), xsum [T, NB] suma exacta del bloque (termino del centro)."""
    t = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1)
    x = tl.reshape(tl.load(x_ptr + t * K + b * 256 + tl.arange(0, 256)).to(tl.float32), (64, 4))   # [q, i]
    dest = xq_ptr + t * K + b * 256 + tl.arange(0, 4)[None, :] * 64 + tl.arange(0, 64)[:, None]
    if GX == 64:
        amax = tl.max(tl.abs(x), axis=0)                                  # [4]: un maximo por plano
        inv = tl.where(amax > 0, 127.0 / amax, 0.0)
        q = tl.minimum(tl.maximum(_redondear(x * inv[None, :]), -127), 127)
        tl.store(xs_ptr + t * (K // 64) + b * 4 + tl.arange(0, 4), amax / 127.0)
    else:
        amax = tl.max(tl.max(tl.abs(x), axis=1), axis=0)
        inv = tl.where(amax > 0, 127.0 / amax, 0.0)
        q = tl.minimum(tl.maximum(_redondear(x * inv), -127), 127)
        tl.store(xs_ptr + t * NB + b, amax / 127.0)
    tl.store(dest, q.to(tl.int8))
    tl.store(xsum_ptr + t * NB + b, tl.sum(tl.sum(x, axis=1), axis=0))


@triton.jit
def _u8_cuarteto(packed_ptr, sub_ptr, tabla_ptr, blk,
                 BITS: tl.constexpr, NSUB: tl.constexpr, ASYM: tl.constexpr, CONJUNTA: tl.constexpr):
    """Pesos normalizados u = esc*r*cos/sin(th) de los bloques `blk` ([R, 1]) como 4 planos int8 [R, 64] (round(127 u))."""
    TH_BITS: tl.constexpr = (BITS + 1) if ASYM else (5 if BITS == 4 else (7 if BITS == 6 else BITS))
    R_BITS: tl.constexpr = (BITS - 1) if ASYM else (3 if BITS == 4 else (5 if BITS == 6 else BITS))
    TH_N: tl.constexpr = 1 << TH_BITS
    R_N: tl.constexpr = 1 << R_BITS
    R_STEP: tl.constexpr = 1.0 / R_N
    R_BASE: tl.constexpr = 0.5 / R_N
    th1, r1, th2, r2, esc = _indices_bloque_polar(packed_ptr, sub_ptr, blk, BITS, 256, NSUB, ASYM)
    th1 = th1.to(tl.int32)
    th2 = th2.to(tl.int32)
    r1 = r1.to(tl.int32)
    r2 = r2.to(tl.int32)
    if CONJUNTA:
        k1 = ((th1 << R_BITS) | r1) * 2
        k2 = ((th2 << R_BITS) | r2) * 2
        u1 = tl.load(tabla_ptr + k1)
        u2 = tl.load(tabla_ptr + k1 + 1)
        u3 = tl.load(tabla_ptr + k2)
        u4 = tl.load(tabla_ptr + k2 + 1)
    else:
        rv1 = R_BASE + r1.to(tl.float32) * R_STEP
        rv2 = R_BASE + r2.to(tl.float32) * R_STEP
        u1 = rv1 * tl.load(tabla_ptr + th1)
        u2 = rv1 * tl.load(tabla_ptr + TH_N + th1)
        u3 = rv2 * tl.load(tabla_ptr + th2)
        u4 = rv2 * tl.load(tabla_ptr + TH_N + th2)
    e = esc * 127.0
    return (_redondear(u1 * e).to(tl.int8), _redondear(u2 * e).to(tl.int8),
            _redondear(u3 * e).to(tl.int8), _redondear(u4 * e).to(tl.int8))


@triton.jit
def _predecodificar_kernel(packed_ptr, sub_ptr, tabla_ptr, wq_ptr,
                           BITS: tl.constexpr, NSUB: tl.constexpr, ASYM: tl.constexpr, CONJUNTA: tl.constexpr):
    """Un bloque por programa: W en int8 [N, K] con el mismo orden por planos que xq."""
    blk = tl.program_id(0).to(tl.int64)
    w1, w2, w3, w4 = _u8_cuarteto(packed_ptr, sub_ptr, tabla_ptr, blk, BITS, NSUB, ASYM, CONJUNTA)
    q = tl.arange(0, 64)
    base = wq_ptr + blk * 256
    tl.store(base + q, w1)
    tl.store(base + 64 + q, w2)
    tl.store(base + 128 + q, w3)
    tl.store(base + 192 + q, w4)


@triton.jit
def _gemm_xeiron_kernel(
    xq_ptr, xs_ptr, xsum_ptr,                   # activacion cuantizada
    packed_ptr, centers_ptr, gravity_ptr, sub_ptr, tabla_ptr, wq_ptr,
    bias_ptr, out_ptr,
    T, N, K, LDO,
    BITS: tl.constexpr, NSUB: tl.constexpr, ASYM: tl.constexpr, CONJUNTA: tl.constexpr,
    PRE: tl.constexpr, HAY_BIAS: tl.constexpr, GX: tl.constexpr,
    BT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GRUPO: tl.constexpr,
):
    pid = tl.program_id(0)
    nt = tl.cdiv(T, BT)
    nn = tl.cdiv(N, BN)
    por_grupo = GRUPO * nn
    g = pid // por_grupo
    t0 = g * GRUPO
    gm = tl.minimum(nt - t0, GRUPO)
    pt = t0 + (pid % por_grupo) % gm
    pn = (pid % por_grupo) // gm

    rt = pt * BT + tl.arange(0, BT)
    rn = pn * BN + tl.arange(0, BN)
    mt = rt < T
    rt_c = tl.minimum(rt, T - 1).to(tl.int64)
    rn_c = tl.minimum(rn, N - 1).to(tl.int64)
    q = tl.arange(0, 64)
    NB = K // 256

    kb = tl.arange(0, BK)
    acc = tl.zeros((BT, BN), tl.float32)
    if PRE and GX == 64:
        # x con escala por plano de 64: un reescalado fp32 por cada trozo K = 64 (BK = 64); el centro, aparte, por bloque
        for c in range(0, NB * 4):
            xa = tl.load(xq_ptr + rt_c[:, None] * K + c * 64 + kb[None, :])
            wa = tl.load(wq_ptr + rn_c[None, :] * K + c * 64 + kb[:, None])
            parte = tl.dot(xa, wa, out_dtype=tl.int32)
            sx = tl.load(xs_ptr + rt_c * (NB * 4) + c)
            gr = tl.load(gravity_ptr + rn_c * NB + c // 4).to(tl.float32) * (1.0 / 127.0)
            acc += parte.to(tl.float32) * (sx[:, None] * gr[None, :])
        for b in range(0, NB):
            su = tl.load(xsum_ptr + rt_c * NB + b)
            ce = tl.load(centers_ptr + rn_c * NB + b).to(tl.float32)
            acc += su[:, None] * ce[None, :]
    elif PRE:
        # W ya en int8 con el mismo orden por planos que xq. UN solo bucle sobre todo K: asi las etapas de carga siguen en vuelo al
        # pasar de bloque. Antes era un bucle por bloque con otro dentro de 256/BK vueltas y la segmentacion se reiniciaba en cada uno
        # (medido 2026-12-08, 5070 Ti, to_q/w1/w2 de Z-Image 4b: 3,95 -> 3,4 ms; sin ningun reescalado el bucle plano llega a 316 TOPS).
        # El reescalado se hace al cerrar cada bloque de 256 (BK divide a 256).
        parte = tl.zeros((BT, BN), tl.int32)
        for k in range(0, K, BK):
            xa = tl.load(xq_ptr + rt_c[:, None] * K + k + kb[None, :])
            wa = tl.load(wq_ptr + rn_c[None, :] * K + k + kb[:, None])
            parte = tl.dot(xa, wa, parte, out_dtype=tl.int32)   # out_dtype explicito: Triton 3.5.1 (ComfyUI) lo exige con acumulador int32
            if (k + BK) % 256 == 0:
                b = k // 256
                blk = rn_c * NB + b
                gr = tl.load(gravity_ptr + blk).to(tl.float32) * (1.0 / 127.0)
                sx = tl.load(xs_ptr + rt_c * NB + b)
                acc += parte.to(tl.float32) * (sx[:, None] * gr[None, :])
                su = tl.load(xsum_ptr + rt_c * NB + b)
                ce = tl.load(centers_ptr + blk).to(tl.float32)
                acc += su[:, None] * ce[None, :]
                parte = tl.zeros((BT, BN), tl.int32)
    else:
        for b in range(0, NB):
            blk = rn_c * NB + b
            gr = tl.load(gravity_ptr + blk).to(tl.float32) * (1.0 / 127.0)
            fila_x = xq_ptr + rt_c[:, None] * K + b * 256 + q[None, :]
            w1, w2, w3, w4 = _u8_cuarteto(packed_ptr, sub_ptr, tabla_ptr, blk[:, None], BITS, NSUB, ASYM, CONJUNTA)
            if GX == 64:
                fs = xs_ptr + rt_c * (NB * 4) + b * 4
                acc += tl.dot(tl.load(fila_x), tl.trans(w1), out_dtype=tl.int32).to(tl.float32) * (tl.load(fs)[:, None] * gr[None, :])
                acc += tl.dot(tl.load(fila_x + 64), tl.trans(w2), out_dtype=tl.int32).to(tl.float32) * (tl.load(fs + 1)[:, None] * gr[None, :])
                acc += tl.dot(tl.load(fila_x + 128), tl.trans(w3), out_dtype=tl.int32).to(tl.float32) * (tl.load(fs + 2)[:, None] * gr[None, :])
                acc += tl.dot(tl.load(fila_x + 192), tl.trans(w4), out_dtype=tl.int32).to(tl.float32) * (tl.load(fs + 3)[:, None] * gr[None, :])
            else:
                parte = tl.dot(tl.load(fila_x), tl.trans(w1), out_dtype=tl.int32)
                parte = tl.dot(tl.load(fila_x + 64), tl.trans(w2), parte, out_dtype=tl.int32)
                parte = tl.dot(tl.load(fila_x + 128), tl.trans(w3), parte, out_dtype=tl.int32)
                parte = tl.dot(tl.load(fila_x + 192), tl.trans(w4), parte, out_dtype=tl.int32)
                sx = tl.load(xs_ptr + rt_c * NB + b)
                acc += parte.to(tl.float32) * (sx[:, None] * gr[None, :])
            su = tl.load(xsum_ptr + rt_c * NB + b)
            ce = tl.load(centers_ptr + blk).to(tl.float32)
            acc += su[:, None] * ce[None, :]
    if HAY_BIAS:
        acc += tl.load(bias_ptr + rn_c).to(tl.float32)[None, :]
    tl.store(out_ptr + rt_c[:, None] * LDO + rn_c[None, :], acc.to(tl.bfloat16), mask=mt[:, None] & (rn < N)[None, :])


# --------------------------------------------------------------------------------------------------------------------------------
# (BT, BN, BK, num_warps, num_stages). Fusionado: 4 planos de x y 4 de W por bloque de 256 (BK no aplica); con 2 etapas y 128x128
# piden 160 KB de memoria compartida (limite de la 5070 Ti: 99 KB).
# Teselas pequenas (BT 16/32): bloques de pocos tokens (LLM: decodificacion en bloque / Jacobi con 17-128 tokens). Con BT=128 y T=32 se
# desperdiciaban 3/4 de cada tesela. El autoajuste elige por forma, asi que en difusion (T de miles) siguen ganando las grandes.
_CONFIGS_FUS = ((128, 128, 64, 8, 1), (64, 128, 64, 4, 2), (128, 64, 64, 4, 2), (16, 128, 64, 4, 2), (32, 128, 64, 4, 2),
                (16, 256, 64, 8, 2), (32, 64, 64, 4, 2))
# Probado 2026-11-02: anadir teselas 64x128 (4 warps) sube la capa aislada 5-20 % pero el paso real solo 0-5 % y el autoajuste tarda
# +60 s en la primera imagen: descartado. Con el bucle anidado, reorganizar el reescalado o hacer 2-4 trozos de K por iteracion tampoco
# ganaba; lo que si gano (2026-12-08) es el bucle plano sobre K de la ruta GX = 256.
_CONFIGS_PRE = ((128, 128, 128, 8, 3), (128, 128, 64, 4, 4), (128, 128, 64, 8, 4), (128, 256, 64, 8, 3), (256, 128, 64, 8, 3),
                (128, 128, 128, 8, 2), (16, 128, 64, 4, 3), (32, 128, 64, 4, 3), (16, 256, 64, 8, 3))
# Teselas mas pequenas SOLO para pocos tokens (T <= 1024: prefill de un LLM / text encoder). Con 512 tokens, 128x128 deja sin llenar las 70 SMs en
# las formas estrechas (N = 1024: 32 teselas; N = 2560: 80) y las de 64 filas de tokens llegan a 196 TOPS en gate/up frente a 134 (medido
# 2026-11-23, Qwen3-4B). No se anaden con T de miles (difusion): alli no ganan y alargan el autoajuste.
_CONFIGS_PRE_CORTO = ((64, 128, 64, 4, 4), (128, 64, 64, 4, 4), (64, 256, 64, 8, 3), (64, 128, 128, 4, 3), (64, 64, 128, 4, 3),
                      (128, 64, 128, 4, 3))
_MAX_T_CORTO = 1024
_CONFIG_CACHE: Dict[Tuple, Tuple[int, int, int, int]] = {}
_XBUF: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ULTIMA_X: Dict[Tuple, Tuple] = {}
# Formas vivas del buffer de x (clave = T, K): al llegar al tope se vacia la cache. Los CUDA Graph que capturan estos buffers (tribunal de
# text encoders, un grafo por tramo de longitud) necesitan que NO se liberen: si no, el replay de un grafo antiguo da illegal memory access.
_XBUF_MAX = int(os.environ.get("XEIRON_GEMM_XBUF_MAX", "4"))
# Grupo de la escala de x: 64 (una por plano de 64 dentro del bloque) o 256 (una por bloque).
_GX = int(os.environ.get("XEIRON_GEMM_GX", "256"))
# Capas de mas bits que esto se quedan en la ruta bf16: con pesos de 7-8 bits el error del int8 de x pasa a dominar. Medido en Krea2
# (10 prompts, PSNR frente al baseline): 6b 22,97 dB sin kernel / 21,58 con int8 en todo / 23,04 con int8 solo hasta 6 bits (-20 % de tiempo);
# 8b (todo 8 bits) 25,60 sin kernel / 23,14 con int8. Por defecto 6 (calidad); 8 = todo en int8 (maxima velocidad, el 8b pierde ~2,5 dB).
_MAX_BITS = int(os.environ.get("XEIRON_GEMM_INT8_MAX_BITS", "6"))


def aplicable(capa, x2d: torch.Tensor) -> bool:
    """Formatos polares de bloque 256 sin act_scale, K multiplo de 256, x en CUDA. Con rotacion de Hadamard tambien vale: el unico
    llamador (LinearCliffordPolar.forward) ya pasa la x ROTADA y el peso empaquetado esta en la misma base rotada (igual que en la
    ruta bf16, que hace F.linear(x_rotada, W)). Antes se excluian esas capas y los LLM forjados con Hadamard (Qwen3-4B) caian a
    reconstruir W en bf16 en cada pasada con mas de 16 tokens."""
    return (x2d.is_cuda and capa.block_size == BLOQUE and capa.in_features % BLOQUE == 0
            and capa.act_scale is None and not capa.pad_len and capa.r_packed is None
            and 2 <= capa._bits_val() <= min(8, _MAX_BITS) and str(capa.quant_fmt).startswith("clifford_polar"))


def _predecodificar(capa, sub, tabla, wq: torch.Tensor, bits: int, conjunta: bool) -> None:
    """Peso int8 por planos de `capa` en `wq` (OUT * IN bytes)."""
    if capa.enr:
        from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import expandir_enrejado
        return expandir_enrejado(capa, wq, denso=False)
    _predecodificar_kernel[(capa.out_features * (capa.in_features // BLOQUE),)](capa.packed_bytes, sub, tabla, wq, BITS=bits, NSUB=capa.sub_blocks,
                                                                               ASYM=capa.asym, CONJUNTA=conjunta, num_warps=2)


def _cuantizar_x(x2d: torch.Tensor, origen: torch.Tensor = None, gx: int = None):
    """Cuantiza x2d en el buffer de su forma. `origen`: el tensor que recibio forward(); si es EXACTAMENTE el mismo objeto (vivo)
    que el de la ultima cuantizacion en este buffer, se reutiliza (q/k/v y w1/w3 reciben el mismo hidden_states). Identidad por
    weakref, no por direccion: el asignador de PyTorch reutiliza direcciones de tensores liberados."""
    T, K = x2d.shape
    nb = K // BLOQUE
    gx = gx or _GX
    clave = (T, K, x2d.device, gx)
    buf = _XBUF.get(clave)
    if buf is None:
        if len(_XBUF) >= _XBUF_MAX:               # pocas formas vivas (difusion: K = 3840 y 10240); no acumular las de resoluciones viejas
            _XBUF.clear()
            _ULTIMA_X.clear()
        buf = (torch.empty(T, K, dtype=torch.int8, device=x2d.device), torch.empty(T, K // gx, dtype=torch.float32, device=x2d.device),
               torch.empty(T, nb, dtype=torch.float32, device=x2d.device))
        _XBUF[clave] = buf
    xq, xs, xsum = buf
    previa = _ULTIMA_X.get(clave)
    if origen is not None and previa is not None and previa[0]() is origen and previa[1] == _version(origen):
        return xq, xs, xsum
    _cuantizar_x_kernel[(T, nb)](x2d, xq, xs, xsum, K, nb, GX=gx, num_warps=2)
    _ULTIMA_X[clave] = (weakref.ref(origen), _version(origen)) if origen is not None else (lambda: None, None)
    return xq, xs, xsum


def _version(t: torch.Tensor):
    """Contador de version (None en tensores de inference_mode, que no lo llevan)."""
    return None if t.is_inference() else t._version


def gemm_xeiron(capa, x2d: torch.Tensor, x_cuantizada=None, predecodificar: bool = None, config=None, origen=None,
               gx: int = None) -> torch.Tensor:
    """y [T, OUT] bf16 = x2d [T, IN] (bf16 contiguo) @ W^T de una LinearCliffordPolar, con los tensor cores int8.
    `x_cuantizada`: (xq, xs, xsum) ya calculados (q/k/v y w1/w3 comparten entrada). `predecodificar`: None = XEIRON_GEMM_PRE (def. 1)."""
    T, K = x2d.shape
    N = capa.out_features
    bits = capa._bits_val()
    th_bits, r_bits = _bits_polares(bits, capa.asym)
    conjunta = th_bits + r_bits <= _TABLA_CONJUNTA_MAX_BITS
    tabla = _tabla_polar(th_bits, r_bits, conjunta, x2d.device)
    gx = gx or _GX
    xq, xs, xsum = x_cuantizada if x_cuantizada is not None else _cuantizar_x(x2d, origen, gx)
    if predecodificar is None:
        predecodificar = os.environ.get("XEIRON_GEMM_PRE", "1") == "1"
    predecodificar = predecodificar or bool(capa.enr)          # el modo fusionado no lee el enrejado
    sub = capa.sub_scales if capa.sub_blocks else capa.centers
    wq = xq  # puntero de relleno en modo fusionado
    if predecodificar:
        # Mismo bufer que gemm_xeiron_cat: un solo scratch int8 en vez de uno por GEMM (antes down_proj y gate+up convivian en VRAM).
        wq = _scratch_wq(N * K, x2d.device)[:N * K].view(N, K)
        _predecodificar(capa, sub, tabla, wq, bits, conjunta)
    out = torch.empty(T, N, dtype=torch.bfloat16, device=x2d.device)
    bias = capa.bias if capa.bias is not None else out

    def lanzar(cfg):
        BT, BN, BK, nw, ns = cfg
        # En modo predecodificado la GEMM no decodifica: formato fijo en los constexpr -> un solo binario para todos los formatos.
        fb, fs, fa, fc = (4, 0, False, True) if predecodificar else (bits, capa.sub_blocks, capa.asym, conjunta)
        _gemm_xeiron_kernel[(triton.cdiv(T, BT) * triton.cdiv(N, BN),)](
            xq, xs, xsum, capa.packed_bytes, capa.centers, capa.gravity, sub, tabla, wq, bias, out, T, N, K, N,
            BITS=fb, NSUB=fs, ASYM=fa, CONJUNTA=fc, PRE=predecodificar, HAY_BIAS=capa.bias is not None, GX=gx,
            BT=BT, BN=BN, BK=BK, GRUPO=8, num_warps=nw, num_stages=ns)

    if config is not None:
        lanzar(config)
        return out
    clave = (N, K, predecodificar, gx, (T + 255) // 256) if predecodificar else (N, K, predecodificar, gx, (T + 255) // 256, bits, capa.sub_blocks, capa.asym)
    cfg = _CONFIG_CACHE.get(clave)
    if cfg is None:
        cfg = _cfg_disco().get(repr(clave))
        if cfg is not None:
            cfg = _CONFIG_CACHE[clave] = tuple(cfg)
    if cfg is None:
        mejor, mejor_ms = None, float("inf")
        for c in ((_CONFIGS_PRE + (_CONFIGS_PRE_CORTO if T <= _MAX_T_CORTO else ())) if predecodificar else _CONFIGS_FUS):
            if predecodificar and gx == 64 and c[2] != 64:
                continue
            try:
                lanzar(c)
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(3):
                    lanzar(c)
                e1.record()
                torch.cuda.synchronize()
                ms = e0.elapsed_time(e1) / 3
            except Exception:
                continue
            if ms < mejor_ms:
                mejor, mejor_ms = c, ms
        if mejor is None:
            raise RuntimeError("gemm_xeiron: ninguna configuracion compila")
        cfg = _CONFIG_CACHE[clave] = mejor
        _guardar_cfg_disco(repr(clave), mejor)
    lanzar(cfg)
    return out


# --------------------------------------------------------------------------------------------------------------------------------
# Proyecciones concatenadas (q,k,v / gate,up de un LLM): UN GEMM con N = suma de salidas sobre una misma x cuantizada.
# Medido (Qwen3-4B, 512 tokens, 5070 Ti): q+k+v por separado 326 us -> concatenadas 108 us (cada GEMM estrecho cuesta ~110 us de suelo).
_WQ_SCRATCH: Dict = {}
_CAT_CACHE: Dict = {}
_CAT_SCRATCH_MIB = int(os.environ.get("XEIRON_CAT_SCRATCH_MIB", "160"))


def gemm_xeiron_cat(capas, x2d: torch.Tensor, origen=None):
    """y [T, sum(N_i)] bf16 = x2d @ concat(W_i)^T para varias LinearCliffordPolar con la MISMA entrada (ya rotada) y el mismo formato.
    El peso se predecodifica a int8 de cada capa en un bufer compartido (filas consecutivas = matriz concatenada). None si no es aplicable."""
    c0 = capas[0]
    T, K = x2d.shape
    if not all(aplicable(c, x2d) and c.in_features == K and c._bits_val() == c0._bits_val() and c.asym == c0.asym
               and c.sub_blocks == c0.sub_blocks and c.enr == c0.enr and c.bias is None for c in capas):
        return None
    gx = _GX
    bits = c0._bits_val()
    th_bits, r_bits = _bits_polares(bits, c0.asym)
    conjunta = th_bits + r_bits <= _TABLA_CONJUNTA_MAX_BITS
    tabla = _tabla_polar(th_bits, r_bits, conjunta, x2d.device)
    xq, xs, xsum = _cuantizar_x(x2d, origen, gx)
    Ns = [c.out_features for c in capas]
    N = sum(Ns)
    clave_cat = tuple(id(c) for c in capas)
    gc = _CAT_CACHE.get(clave_cat)
    if gc is None:
        # Sin unificar_escalas previa: copia concatenada (duplica gravity/centers en VRAM). Con unificar_escalas ya no hay copia.
        gc = (torch.cat([c.gravity for c in capas]), torch.cat([c.centers for c in capas]), list(capas))   # refs fuertes: ids estables
        _CAT_CACHE[clave_cat] = gc
    grav, cent = gc[0], gc[1]
    out = torch.empty(T, N, dtype=torch.bfloat16, device=x2d.device)
    NB = K // 256

    # Tramos de capas consecutivas cuyo peso int8 predecodificado quepa en XEIRON_CAT_SCRATCH_MIB (0 = todo junto, como antes).
    # Cada tramo: predecodificar en el scratch y UN GEMM que escribe su franja de columnas de `out` (LDO = N). Resultado identico:
    # cada elemento de salida recorre K igual; solo cambia cuantas filas de W hay en VRAM a la vez (gate+up del 30B: 254 -> 127 MiB).
    limite = _CAT_SCRATCH_MIB * 1024 * 1024
    tramos, actual, filas = [], [], 0
    for c, n in zip(capas, Ns):
        if actual and limite > 0 and (filas + n) * K > limite:
            tramos.append((actual, filas))
            actual, filas = [], 0
        actual.append((c, n))
        filas += n
    tramos.append((actual, filas))
    wq = _scratch_wq(max(f for _, f in tramos) * K, x2d.device)

    col = 0
    for tramo, Nt in tramos:
        off = 0
        for c, n in tramo:
            sub = c.sub_scales if c.sub_blocks else c.centers
            _predecodificar(c, sub, tabla, wq[off * K:(off + n) * K], bits, conjunta)
            off += n
        wq2 = wq[:Nt * K].view(Nt, K)
        cent_t = cent.view(-1)[col * NB:(col + Nt) * NB]      # el kernel indexa plano: bloque = fila * NB + b
        grav_t = grav.view(-1)[col * NB:(col + Nt) * NB]
        out_t = out[:, col:]
        if not _gemm_cat_tramo(xq, xs, xsum, cent_t, grav_t, wq2, out_t, T, Nt, K, N, gx):
            return None
        col += Nt
    return out


def _gemm_cat_tramo(xq, xs, xsum, cent, grav, wq2, out, T, N, K, LDO, gx) -> bool:
    def lanzar(cfg):
        BT, BN, BK, nw, ns = cfg
        _gemm_xeiron_kernel[(triton.cdiv(T, BT) * triton.cdiv(N, BN),)](
            xq, xs, xsum, xq, cent, grav, xq, xq, wq2, out, out, T, N, K, LDO,
            BITS=4, NSUB=0, ASYM=False, CONJUNTA=True, PRE=True, HAY_BIAS=False, GX=gx,
            BT=BT, BN=BN, BK=BK, GRUPO=8, num_warps=nw, num_stages=ns)

    clave = (N, K, True, gx, (T + 255) // 256)
    cfg = _CONFIG_CACHE.get(clave)
    if cfg is None:
        cfg = _cfg_disco().get(repr(clave))
        if cfg is not None:
            cfg = _CONFIG_CACHE[clave] = tuple(cfg)
    if cfg is None:
        mejor, mejor_ms = None, float("inf")
        for c in _CONFIGS_PRE + (_CONFIGS_PRE_CORTO if T <= _MAX_T_CORTO else ()):
            if gx == 64 and c[2] != 64:
                continue
            try:
                lanzar(c)
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(3):
                    lanzar(c)
                e1.record()
                torch.cuda.synchronize()
                ms = e0.elapsed_time(e1) / 3
            except Exception:
                continue
            if ms < mejor_ms:
                mejor, mejor_ms = c, ms
        if mejor is None:
            return False
        cfg = _CONFIG_CACHE[clave] = mejor
        _guardar_cfg_disco(repr(clave), mejor)
    lanzar(cfg)
    return True


def _scratch_wq(numel: int, device) -> torch.Tensor:
    """Bufer int8 unico por dispositivo para el peso predecodificado (gemm_xeiron y gemm_xeiron_cat); crece al maximo pedido."""
    wq = _WQ_SCRATCH.get(device)
    if wq is None or wq.numel() < numel:
        _WQ_SCRATCH.pop(device, None)
        del wq
        wq = torch.empty(numel, dtype=torch.int8, device=device)
        _WQ_SCRATCH[device] = wq
    return wq


def unificar_escalas(capas) -> bool:
    """Guarda gravity y centers de varias proyecciones (misma entrada) en UN tensor concatenado y deja en cada capa una vista de su
    tramo. gemm_xeiron_cat usa ese tensor sin copiarlo (antes duplicaba ~250 MiB en Muse-Glimmer-30B). Llamar al cargar, ANTES de
    capturar ningun CUDA Graph (cambia la direccion de los buffers). Valores identicos: solo cambia donde viven."""
    clave = tuple(id(c) for c in capas)
    if clave in _CAT_CACHE or len(capas) < 2:
        return False
    g0, c0 = capas[0].gravity, capas[0].centers
    if not all(c.gravity.device == g0.device and c.gravity.dtype == g0.dtype and c.gravity.shape[1:] == g0.shape[1:]
               and c.centers.dtype == c0.dtype and c.centers.shape[1:] == c0.shape[1:]
               and getattr(c, "sin_centro", False) == getattr(capas[0], "sin_centro", False) for c in capas):
        return False
    grav = torch.cat([c.gravity for c in capas])
    if getattr(capas[0], "sin_centro", False):
        from nucleo.common.reader import ceros_centro
        cent = ceros_centro(sum(c.centers.shape[0] for c in capas), c0.device)
    else:
        cent = torch.cat([c.centers for c in capas])
    og = oc = 0
    for c in capas:
        ng, nc = c.gravity.shape[0], c.centers.shape[0]
        c._buffers["gravity"] = grav[og:og + ng]
        c._buffers["centers"] = cent[oc:oc + nc]
        og += ng
        oc += nc
    _CAT_CACHE[clave] = (grav, cent, list(capas))
    return True


# Autoajuste persistente: la compilacion de Triton ya se guarda en disco, pero el autoajuste (15 configuraciones x formas) se repetia
# en cada proceso: +1..5 s en la primera peticion de cada longitud (medido 2026-11-27, 27B: prefill 3K 6,6 s la 1a vez frente a 1,2).
# Fichero por GPU y version de Triton; XEIRON_GEMM_CFG_DISCO=0 lo desactiva.
_CFG_DISCO = None


def _ruta_cfg_disco():
    nombre = torch.cuda.get_device_name().replace(" ", "_").replace("/", "_")
    return os.path.join(os.path.expanduser("~"), ".cache", "xeiron", f"gemm_cfg2_{nombre}_triton{triton.__version__}.json")


def _cfg_disco() -> dict:
    global _CFG_DISCO
    if _CFG_DISCO is None:
        _CFG_DISCO = {}
        if os.environ.get("XEIRON_GEMM_CFG_DISCO", "1") == "1":
            try:
                import json
                with open(_ruta_cfg_disco(), encoding="utf-8") as f:
                    _CFG_DISCO = json.load(f)
            except Exception:
                pass
    return _CFG_DISCO


def _guardar_cfg_disco(k: str, cfg) -> None:
    if os.environ.get("XEIRON_GEMM_CFG_DISCO", "1") != "1":
        return
    d = _cfg_disco()
    d[k] = list(cfg)
    try:
        import json
        r = _ruta_cfg_disco()
        os.makedirs(os.path.dirname(r), exist_ok=True)
        tmp = r + f".{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(tmp, r)
    except Exception:
        pass
