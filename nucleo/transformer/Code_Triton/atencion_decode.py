# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
atencion_decode.py
===============================================================================
Atencion de DECODE (1 consulta) con KV partido (split-KV), apta para CUDA Graph: la longitud valida llega en un TENSOR de la GPU y cada programa recorre solo
las posiciones que hay de verdad. SDPA (mem-efficient, head_dim 512 no admite flash) recorre los `max_len` huecos de la cache aunque la secuencia sea corta,
y el decode a max_len 4096 perdia ~22 % de velocidad frente a 672. Aqui el coste es proporcional a la longitud real.
Etapa 1: grid (kv_heads, trozos): softmax parcial de un trozo de CH posiciones (grupo GQA completo en un tl.dot de 16 filas).
Etapa 2: grid (cabezas de consulta): fusiona los trozos validos (log-sum-exp).
===============================================================================
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

CH = 128        # posiciones por trozo
BN = 32         # posiciones por iteracion


@triton.jit
def _parcial(Q, K, V, N_ptr, Acc, Mx, Ls, escala, skh, skn, svh, svn,
             G: tl.constexpr, D: tl.constexpr, NSPL: tl.constexpr, CHK: tl.constexpr, BNK: tl.constexpr):
    h = tl.program_id(0)
    sp = tl.program_id(1)
    n = tl.load(N_ptr).to(tl.int32)
    ini = sp * CHK
    if ini < n:
        g = tl.arange(0, 16)
        d = tl.arange(0, D)
        q = tl.load(Q + (h * G + g)[:, None] * D + d[None, :], mask=(g < G)[:, None], other=0.0)
        fin = tl.minimum(ini + CHK, n)
        m_i = tl.full([16], float("-inf"), tl.float32)
        l_i = tl.zeros([16], tl.float32)
        acc = tl.zeros([16, D], tl.float32)
        for s in range(ini, fin, BNK):
            r = s + tl.arange(0, BNK)
            mk = r < fin
            k = tl.load(K + h * skh + r[:, None] * skn + d[None, :], mask=mk[:, None], other=0.0)
            sc = tl.dot(q, tl.trans(k)) * escala
            sc = tl.where(mk[None, :], sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            a = tl.exp(m_i - m_new)
            p = tl.exp(sc - m_new[:, None])
            l_i = l_i * a + tl.sum(p, 1)
            v = tl.load(V + h * svh + r[:, None] * svn + d[None, :], mask=mk[:, None], other=0.0)
            acc = acc * a[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        base = (h * NSPL + sp) * 16
        tl.store(Acc + (base + g)[:, None] * D + d[None, :], acc)
        tl.store(Mx + base + g, m_i)
        tl.store(Ls + base + g, l_i)


@triton.jit
def _fusion(Acc, Mx, Ls, N_ptr, Out, G: tl.constexpr, D: tl.constexpr, NSPL: tl.constexpr, CHK: tl.constexpr):
    hq = tl.program_id(0)
    h = hq // G
    g = hq % G
    n = tl.load(N_ptr).to(tl.int32)
    nsv = (n + CHK - 1) // CHK
    d = tl.arange(0, D)
    m_i = tl.full([1], float("-inf"), tl.float32)
    l_i = tl.zeros([1], tl.float32)
    acc = tl.zeros([D], tl.float32)
    for sp in range(0, nsv):
        fila = (h * NSPL + sp) * 16 + g
        m_j = tl.load(Mx + fila)
        l_j = tl.load(Ls + fila)
        a_j = tl.load(Acc + fila * D + d)
        m_new = tl.maximum(m_i, m_j)
        w0 = tl.exp(m_i - m_new)
        w1 = tl.exp(m_j - m_new)
        acc = acc * w0 + a_j * w1
        l_i = l_i * w0 + l_j * w1
        m_i = m_new
    tl.store(Out + hq * D + d, (acc / l_i).to(Out.dtype.element_ty))


def atencion_decode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n_valid: torch.Tensor, escala: float) -> torch.Tensor:
    """q [1,Hq,1,D]; k,v [1,Hkv,L,D] (cache completa); n_valid: tensor escalar entero = posiciones validas a leer (huecos 0..n-1).
    Devuelve [1,Hq,1,D]. Los huecos >= n no se leen."""
    _, Hq, _, D = q.shape
    Hkv, L = k.shape[1], k.shape[2]
    G = Hq // Hkv
    nspl = triton.cdiv(L, CH)
    q2 = q.reshape(Hq, D).contiguous()
    dev = q.device
    acc = torch.empty(Hkv * nspl * 16, D, dtype=torch.float32, device=dev)
    mx = torch.empty(Hkv * nspl * 16, dtype=torch.float32, device=dev)
    ls = torch.empty_like(mx)
    out = torch.empty(Hq, D, dtype=q.dtype, device=dev)
    _parcial[(Hkv, nspl)](q2, k, v, n_valid, acc, mx, ls, float(escala), k.stride(1), k.stride(2), v.stride(1), v.stride(2),
                          G=G, D=D, NSPL=nspl, CHK=CH, BNK=(16 if D >= 512 else BN),
                          num_warps=4, num_stages=(1 if D >= 512 else 2))
    _fusion[(Hq,)](acc, mx, ls, n_valid, out, G=G, D=D, NSPL=nspl, CHK=CH, num_warps=4)
    return out.view(1, Hq, 1, D)


def aplicable(q: torch.Tensor, k: torch.Tensor) -> bool:
    Hq, D = q.shape[1], q.shape[3]
    Hkv = k.shape[1]
    return q.shape[2] == 1 and D in (64, 128, 256, 512) and Hq % Hkv == 0 and Hq // Hkv <= 16 and k.stride(3) == 1
