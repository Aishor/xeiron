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
def _descuant_int4(P, S, h, r, mk, skh, skn, L, D: tl.constexpr, BNK: tl.constexpr):
    """Descuantiza un bloque [BNK, D/2] de bytes int4 (dos codigos por byte: indice par en el
    nibble bajo, impar en el alto) con escalas/minimos fp16 por grupo de 32 valores. Devuelve
    [BNK, D] en bfloat16. Las filas con mk falso se leen con la mascara (byte 0, escala/minimo 0)."""
    NG: tl.constexpr = D // 32
    d2 = tl.arange(0, D // 2)
    b = tl.load(P + h * skh + r[:, None] * skn + d2[None, :], mask=mk[:, None], other=0)
    cod = tl.interleave((b & 0x0F).to(tl.float32), ((b >> 4) & 0x0F).to(tl.float32))
    g = tl.arange(0, NG)
    base = (h * L + r)[:, None] * (2 * NG)
    es = tl.load(S + base + g[None, :], mask=mk[:, None], other=0.0).to(tl.float32)
    mn = tl.load(S + base + NG + g[None, :], mask=mk[:, None], other=0.0).to(tl.float32)
    cod3 = tl.reshape(cod, [BNK, NG, 32])
    es3 = tl.broadcast_to(tl.reshape(es, [BNK, NG, 1]), [BNK, NG, 32])
    mn3 = tl.broadcast_to(tl.reshape(mn, [BNK, NG, 1]), [BNK, NG, 32])
    return tl.reshape(cod3 * es3 + mn3, [BNK, D]).to(tl.bfloat16)


@triton.jit
def _parcial(Q, K, V, Ks, Vs, N_ptr, Acc, Mx, Ls, escala, skh, skn, svh, svn, L,
             MODO: tl.constexpr, G: tl.constexpr, D: tl.constexpr, NSPL: tl.constexpr, CHK: tl.constexpr, BNK: tl.constexpr):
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
            if MODO == 2:                   # K int4: bytes empaquetados, escalas/minimos por grupo de 32
                k = _descuant_int4(K, Ks, h, r, mk, skh, skn, L, D, BNK)
            else:
                k = tl.load(K + h * skh + r[:, None] * skn + d[None, :], mask=mk[:, None], other=0.0)
                if MODO == 1:               # K int8 con una escala fp16 por (cabeza, posicion): se descuantiza al vuelo
                    es = tl.load(Ks + h * L + r, mask=mk, other=0.0).to(tl.bfloat16)
                    k = (k.to(tl.bfloat16) * es[:, None]).to(tl.bfloat16)
            sc = tl.dot(q, tl.trans(k)) * escala
            sc = tl.where(mk[None, :], sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            a = tl.exp(m_i - m_new)
            p = tl.exp(sc - m_new[:, None])
            l_i = l_i * a + tl.sum(p, 1)
            if MODO == 2:                   # V int4: bytes empaquetados, escalas/minimos por grupo de 32
                v = _descuant_int4(V, Vs, h, r, mk, svh, svn, L, D, BNK)
            else:
                v = tl.load(V + h * svh + r[:, None] * svn + d[None, :], mask=mk[:, None], other=0.0)
                if MODO == 1:
                    ev = tl.load(Vs + h * L + r, mask=mk, other=0.0).to(tl.bfloat16)
                    v = (v.to(tl.bfloat16) * ev[:, None]).to(tl.bfloat16)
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


def atencion_decode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n_valid: torch.Tensor, escala: float,
                    k_s: torch.Tensor = None, v_s: torch.Tensor = None) -> torch.Tensor:
    """q [1,Hq,1,D]; k,v [1,Hkv,L,D] (cache completa); n_valid: tensor escalar entero = posiciones validas a leer (huecos 0..n-1).
    Devuelve [1,Hq,1,D]. Los huecos >= n no se leen. Con k_s, v_s [1,Hkv,L,1] fp16, k y v son int8 (cache cuantizada).
    Con k, v uint8 [1,Hkv,L,D/2] y k_s, v_s [1,Hkv,L,2*D/32] fp16 (primero las escalas y despues los minimos por grupo de 32),
    k y v son int4: cada byte guarda dos codigos (indice par en el nibble bajo, impar en el alto) y el valor es
    codigo * escala[grupo] + minimo[grupo]. La descuantizacion se hace al vuelo en el kernel."""
    if k.dtype == torch.uint8:
        modo = 2
    elif k_s is not None:
        modo = 1
    else:
        modo = 0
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
    _parcial[(Hkv, nspl)](q2, k, v, k_s if modo else q2, v_s if modo else q2, n_valid, acc, mx, ls, float(escala), k.stride(1), k.stride(2), v.stride(1), v.stride(2), L,
                          MODO=modo, G=G, D=D, NSPL=nspl, CHK=CH, BNK=(16 if D >= 512 else BN),
                          num_warps=4, num_stages=(1 if D >= 512 else 2))
    _fusion[(Hq,)](acc, mx, ls, n_valid, out, G=G, D=D, NSPL=nspl, CHK=CH, num_warps=4)
    return out.view(1, Hq, 1, D)


def aplicable(q: torch.Tensor, k: torch.Tensor) -> bool:
    Hq, D = q.shape[1], q.shape[3]
    Hkv = k.shape[1]
    return q.shape[2] == 1 and D in (64, 128, 256, 512) and Hq % Hkv == 0 and Hq // Hkv <= 16 and k.stride(3) == 1
