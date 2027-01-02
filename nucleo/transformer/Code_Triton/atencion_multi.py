# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
atencion_multi.py
===============================================================================
Atencion MULTI-CONSULTA con KV partido para la verificacion especulativa de Gemma 4 (T = K+1 consultas a la vez) y para el borrador: mascara causal
por FILA, longitud en TENSOR (apta para CUDA Graph) y modo ANILLO con holgura (cache deslizante de R = ventana + K huecos).
  - Modo lineal (capas globales): el hueco r guarda la posicion r; la fila de la consulta t ve r <= p0 + t (y r <= ultima escrita).
  - Modo anillo: el hueco s guarda la posicion mas reciente congruente con s que no supere la ultima escrita (ult); la fila ve p <= p0 + t y
    p0 + t - p < ventana. Con R >= ventana + (T-1), las escrituras de un bloque no destruyen lo que necesitan las consultas anteriores del mismo bloque,
    y las de las posiciones rechazadas quedan fuera de ventana de las consultas siguientes (no hay que deshacer nada: basta con avanzar `p0`).
  - ult = p0 + ult_off: ultima posicion escrita (verificacion: T-1; borrador, que consulta en p0 con la cache escrita hasta p0-1: -1).
Etapa 1: grid (kv_heads, trozos, bloques de 16 filas = (consulta, cabeza del grupo GQA)); etapa 2: fusion log-sum-exp de los trozos validos.
===============================================================================
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from nucleo.transformer.Code_Triton.atencion_decode import BN, CH, _leer_kv, modo_kv


@triton.jit
def _parcial_m(Q, K, V, Ks, Vs, P0_ptr, Acc, Mx, Ls, escala, skh, skn, svh, svn,
               MODO_K: tl.constexpr, MODO_V: tl.constexpr,
               T: tl.constexpr, G: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr, NSPL: tl.constexpr, NRB: tl.constexpr,
               CHK: tl.constexpr, BNK: tl.constexpr, RING: tl.constexpr, W: tl.constexpr, R: tl.constexpr,
               ULT_OFF: tl.constexpr, LONG: tl.constexpr, TREE: tl.constexpr, Anc=None, Prof=None):
    h = tl.program_id(0)
    sp = tl.program_id(1)
    rb = tl.program_id(2)
    p0 = tl.load(P0_ptr).to(tl.int32)
    ult = p0 + ULT_OFF                         # ultima posicion ESCRITA en la cache
    nloop = ult + 1
    if RING:
        nloop = tl.minimum(nloop, R)
    nloop = tl.minimum(nloop, LONG)
    ini = sp * CHK
    if ini < nloop:
        row = rb * 16 + tl.arange(0, 16)
        t = row // G
        g = row % G
        rv = row < T * G
        d = tl.arange(0, D)
        q = tl.load(Q + ((t * HQ + h * G + g)[:, None]) * D + d[None, :], mask=rv[:, None], other=0.0)
        if TREE:
            anc = tl.load(Anc + t, mask=rv, other=0)
            prof = tl.load(Prof + t, mask=rv, other=0)
            qt = p0 + prof                     # posicion de la consulta de cada fila (RoPE)
        else:
            qt = p0 + t                        # posicion de la consulta de cada fila
        fin = tl.minimum(ini + CHK, nloop)
        m_i = tl.full([16], float("-inf"), tl.float32)
        l_i = tl.zeros([16], tl.float32)
        acc = tl.zeros([16, D], tl.float32)
        for s in range(ini, fin, BNK):
            r = s + tl.arange(0, BNK)
            mk = r < fin
            k = _leer_kv(K, Ks, h, r, mk, skh, skn, LONG, MODO_K, D, BNK)
            sc = tl.dot(q, tl.trans(k)) * escala
            if RING:
                pr = r + R * ((ult - r) // R)  # posicion que guarda el hueco r (la mas reciente <= ult)
                if TREE:
                    # hueco p: visible si p < p0, o si el bit (p - p0) de anc[t] esta puesto; ademas ventana desde p0 + prof[t]
                    off = pr[None, :] - p0
                    en_arbol = (off >= 0) & (off < T) & (((anc[:, None] >> tl.maximum(off, 0)) & 1) == 1)
                    ok = ((pr[None, :] < p0) | en_arbol) & ((qt[:, None] - pr[None, :]) < W) & (pr[None, :] >= 0)
                else:
                    ok = (pr[None, :] <= qt[:, None]) & ((qt[:, None] - pr[None, :]) < W) & (pr[None, :] >= 0)
            elif TREE:
                off = r[None, :] - p0
                en_arbol = (off >= 0) & (off < T) & (((anc[:, None] >> tl.maximum(off, 0)) & 1) == 1)
                ok = ((r[None, :] < p0) | en_arbol) & (r[None, :] <= ult)
            else:
                ok = (r[None, :] <= qt[:, None]) & (r[None, :] <= ult)
            sc = tl.where(ok & mk[None, :] & rv[:, None], sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            m_s = tl.where(m_new == float("-inf"), 0.0, m_new)
            a = tl.exp(m_i - m_s)
            p = tl.exp(sc - m_s[:, None])
            l_i = l_i * a + tl.sum(p, 1)
            v = _leer_kv(V, Vs, h, r, mk, svh, svn, LONG, MODO_V, D, BNK)
            acc = acc * a[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        base = (h * NSPL + sp) * (NRB * 16)
        tl.store(Acc + (base + row)[:, None] * D + d[None, :], acc)
        tl.store(Mx + base + row, m_i)
        tl.store(Ls + base + row, l_i)


@triton.jit
def _fusion_m(Acc, Mx, Ls, P0_ptr, Out, T: tl.constexpr, G: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr,
              NSPL: tl.constexpr, NRB: tl.constexpr, CHK: tl.constexpr, RING: tl.constexpr, R: tl.constexpr,
              ULT_OFF: tl.constexpr, LONG: tl.constexpr):
    i = tl.program_id(0)
    t = i // HQ
    hq = i % HQ
    h = hq // G
    row = t * G + (hq % G)
    p0 = tl.load(P0_ptr).to(tl.int32)
    nloop = p0 + ULT_OFF + 1
    if RING:
        nloop = tl.minimum(nloop, R)
    nloop = tl.minimum(nloop, LONG)
    nsv = (nloop + CHK - 1) // CHK
    d = tl.arange(0, D)
    m_i = tl.full([1], float("-inf"), tl.float32)
    l_i = tl.zeros([1], tl.float32)
    acc = tl.zeros([D], tl.float32)
    for sp in range(0, nsv):
        fila = (h * NSPL + sp) * (NRB * 16) + row
        m_j = tl.load(Mx + fila)
        l_j = tl.load(Ls + fila)
        a_j = tl.load(Acc + fila * D + d)
        m_new = tl.maximum(m_i, m_j)
        m_s = tl.where(m_new == float("-inf"), 0.0, m_new)
        w0 = tl.exp(m_i - m_s)
        w1 = tl.exp(m_j - m_s)
        acc = acc * w0 + a_j * w1
        l_i = l_i * w0 + l_j * w1
        m_i = m_new
    tl.store(Out + i * D + d, (acc / l_i).to(Out.dtype.element_ty))


def atencion_multi(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, p0: torch.Tensor, escala: float, *,
                   ring: bool = False, ventana: int = 0, ult_off: int | None = None, k_s: torch.Tensor = None, v_s: torch.Tensor = None,
                   anc: torch.Tensor = None, prof: torch.Tensor = None) -> torch.Tensor:
    """q [T,Hq,D] (T consultas en las posiciones p0..p0+T-1; p0 = tensor escalar entero); k,v [1,Hkv,L,D] = cache completa (lineal o anillo de L huecos).
    Devuelve [T,Hq,D]. ult_off: la ultima posicion escrita es p0 + ult_off (por defecto T-1: las T consultas ya estan escritas).
    k_s, v_s: escalas si K o V van en int8 o int4, igual que en atencion_decode.
    anc, prof: arbol de candidatos (int32 [T]): anc[t] tiene el bit m puesto si el nodo m esta en el camino raiz..t; prof[t] es la profundidad
    (la posicion de la fila es p0 + prof[t]). Con anc=None el comportamiento es el de siempre (cadena)."""
    T, Hq, D = q.shape
    Hkv, L = k.shape[1], k.shape[2]
    G = Hq // Hkv
    nrb = triton.cdiv(T * G, 16)
    nspl = triton.cdiv(L, CH)
    if ult_off is None:
        ult_off = T - 1
    dev = q.device
    filas = Hkv * nspl * nrb * 16
    acc = torch.empty(filas, D, dtype=torch.float32, device=dev)
    mx = torch.empty(filas, dtype=torch.float32, device=dev)
    ls = torch.empty_like(mx)
    out = torch.empty(T, Hq, D, dtype=q.dtype, device=dev)
    q = q.contiguous()
    mk, mv = modo_kv(k, k_s), modo_kv(v, v_s)
    if anc is not None:
        if prof is None:
            raise ValueError("atencion_multi: prof es obligatorio si se pasa anc")
        anc, prof = anc.contiguous(), prof.contiguous()
    _parcial_m[(Hkv, nspl, nrb)](q, k, v, k_s if mk else q, v_s if mv else q, p0, acc, mx, ls, float(escala), k.stride(1), k.stride(2), v.stride(1), v.stride(2),
                                 MODO_K=mk, MODO_V=mv, T=T, G=G, HQ=Hq, D=D, NSPL=nspl, NRB=nrb, CHK=CH, BNK=(16 if D >= 512 else BN),
                                 RING=ring, W=int(ventana) if ring else 1 << 30, R=L, ULT_OFF=ult_off, LONG=L,
                                 TREE=anc is not None, Anc=anc, Prof=prof,
                                 num_warps=4, num_stages=(1 if D >= 512 else 2))
    _fusion_m[(T * Hq,)](acc, mx, ls, p0, out, T=T, G=G, HQ=Hq, D=D, NSPL=nspl, NRB=nrb, CHK=CH, RING=ring, R=L,
                         ULT_OFF=ult_off, LONG=L, num_warps=4)
    return out
