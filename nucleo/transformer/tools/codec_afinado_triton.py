# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
codec_afinado_triton.py
===============================================================================
Kernel Triton del bucle interior de `transmutar_gptq_polar` (codec_afinado.py): procesa un panel de NPL planos (block_size columnas
permutadas) para todas las filas en UN lanzamiento. Cada programa toma BM filas y recorre los planos en secuencia dentro de la GPU,
con el panel de pesos y el error en registros; las filas son independientes entre si, asi que no hace falta sincronizar programas.

Hace exactamente lo mismo que el bucle de Python (redondeo, vecindario +-dr / +-dt, eleccion por ||E||^2 con desempate por el primer
candidato, compensacion dentro del panel); la propagacion del error a las columnas siguientes sigue siendo un GEMM en PyTorch.
XEIRON_GPTQ_TRITON=0 vuelve al bucle de Python.
===============================================================================
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


def disponible(W: torch.Tensor, block_size: int) -> bool:
    if os.environ.get("XEIRON_GPTQ_TRITON", "1") == "0" or not W.is_cuda:
        return False
    return block_size >= 16 and (block_size & (block_size - 1)) == 0


@triton.jit
def _panel_gptq_kernel(
    Wc, Err, Wq, U, orden, centro, gring, cos_t, sin_t, idx_r, idx_th,
    M, K, P, t0, c0, sub_blocks, anillo_planos,
    TH_N: tl.constexpr, R_N: tl.constexpr, TH_STEP: tl.constexpr, TH_BASE: tl.constexpr,
    R_STEP: tl.constexpr, R_BASE: tl.constexpr, NPL: tl.constexpr, BS: tl.constexpr,
    DR: tl.constexpr, DT: tl.constexpr, NR: tl.constexpr, BM: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    cols = tl.arange(0, BS)
    rows64 = rows.to(tl.int64)
    m2 = rmask[:, None]
    ptr_w = Wc + rows64[:, None] * K + c0 + cols[None, :]
    W = tl.load(ptr_w, mask=m2, other=0.0)
    E = tl.zeros((BM, BS), dtype=tl.float32)

    for tl_ in range(0, NPL):
        t = t0 + tl_
        o = tl.load(orden + t)
        p = o // NPL
        pl = o % NPL
        j = 2 * t
        jl = 2 * tl_
        cen = tl.load(centro + rows64 * P + p, mask=rmask, other=0.0)
        if sub_blocks > 0:
            ring = pl // anillo_planos
        else:
            ring = 0
        g = tl.load(gring + (rows64 * P + p) * NR + ring, mask=rmask, other=1.0)
        wj = tl.sum(tl.where(cols[None, :] == jl, W, 0.0), axis=1)
        wj1 = tl.sum(tl.where(cols[None, :] == jl + 1, W, 0.0), axis=1)
        a = wj - cen
        b = wj1 - cen
        u_ = a / g
        v_ = b / g
        r = tl.minimum(tl.sqrt_rn(u_ * u_ + v_ * v_), 1.0)
        th = libdevice.atan2(v_, u_)
        it0 = tl.minimum(tl.maximum(libdevice.rint((th - TH_BASE) / TH_STEP), 0.0), TH_N - 1).to(tl.int32)
        ir0 = tl.minimum(tl.maximum(libdevice.rint((r - R_BASE) / R_STEP), 0.0), R_N - 1).to(tl.int32)
        u11 = tl.load(U + j.to(tl.int64) * K + j)
        u12 = tl.load(U + j.to(tl.int64) * K + j + 1)
        u22 = tl.load(U + (j + 1).to(tl.int64) * K + j + 1)
        best = tl.full((BM,), float("inf"), tl.float32)
        br = ir0
        bt = it0
        for di in tl.static_range(0, 2 * DR + 1):
            irc = tl.minimum(tl.maximum(ir0 + (di - DR), 0), R_N - 1)
            cr = g * (R_BASE + irc.to(tl.float32) * R_STEP)
            for dk in tl.static_range(0, 2 * DT + 1):
                itc = (it0 + (dk - DT) + TH_N) % TH_N
                e1 = a - cr * tl.load(cos_t + itc)
                e2 = b - cr * tl.load(sin_t + itc)
                E1 = e1 / u11
                E2 = (e2 - E1 * u12) / u22
                s = E1 * E1 + E2 * E2
                mej = s < best
                best = tl.where(mej, s, best)
                br = tl.where(mej, irc, br)
                bt = tl.where(mej, itc, bt)
        off_idx = (rows64 * P + p) * NPL + pl
        tl.store(idx_r + off_idx, br, mask=rmask)
        tl.store(idx_th + off_idx, bt, mask=rmask)
        rq = g * (R_BASE + br.to(tl.float32) * R_STEP)
        Q1 = cen + rq * tl.load(cos_t + bt)
        Q2 = cen + rq * tl.load(sin_t + bt)
        tl.store(Wq + rows64 * K + j, Q1, mask=rmask)
        tl.store(Wq + rows64 * K + j + 1, Q2, mask=rmask)
        Ea = (wj - Q1) / u11
        Eb = ((wj1 - Q2) - Ea * u12) / u22
        E = tl.where(cols[None, :] == jl, Ea[:, None], E)
        E = tl.where(cols[None, :] == jl + 1, Eb[:, None], E)
        resto = cols >= jl + 2
        Uj = tl.load(U + j.to(tl.int64) * K + c0 + cols, mask=resto, other=0.0)
        Uj1 = tl.load(U + (j + 1).to(tl.int64) * K + c0 + cols, mask=resto, other=0.0)
        W = W - (Ea[:, None] * Uj[None, :] + Eb[:, None] * Uj1[None, :])

    tl.store(ptr_w, W, mask=m2)
    tl.store(Err + rows64[:, None] * BS + cols[None, :], E, mask=m2)


def panel_gptq(Wc, Err, Wq_p, U, orden_t, centro_all, gring_all, cos_t, sin_t, idx_r, idx_th,
               t0, NPL, block_size, sub_blocks, anillo_planos, nr, th_n, r_n, th_step, th_base, r_step, r_base, dr, dt, bm=16):
    """Un panel completo (planos t0 .. t0+NPL-1). Modifica Wc[:, 2*t0 : 2*t0+block_size], escribe Err (M, block_size), Wq_p, idx_r, idx_th."""
    M, K = Wc.shape
    P = centro_all.shape[1]
    for nombre, x in (("Wc", Wc), ("Err", Err), ("Wq", Wq_p), ("U", U), ("orden", orden_t), ("centro", centro_all),
                      ("gring", gring_all), ("idx_r", idx_r), ("idx_th", idx_th)):
        if not x.is_contiguous():
            raise ValueError(f"panel_gptq: {nombre} no es contiguo")
    grid = (triton.cdiv(M, bm),)
    _panel_gptq_kernel[grid](
        Wc, Err, Wq_p, U, orden_t, centro_all, gring_all, cos_t, sin_t, idx_r, idx_th,
        M, K, P, t0, 2 * t0, sub_blocks, anillo_planos,
        TH_N=th_n, R_N=r_n, TH_STEP=th_step, TH_BASE=th_base, R_STEP=r_step, R_BASE=r_base,
        NPL=NPL, BS=block_size, DR=dr, DT=dt, NR=nr, BM=bm, num_warps=4,
    )
