# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
"""Referencia CPU (torch) del arbol de candidatos DFlash-2: construccion mejor-primero y aceptacion.

Construccion mejor-primero:
los hijos de un nodo a profundidad d son los candidatos `cand[d]`; la puntuacion de un hijo k es
u[d][k] + (pre[tok_nodo] * z[d]) . suc[cand[d][k]]; la probabilidad condicional es
softmax(4 * 20*tanh(puntuacion * 0.19611613513818404 / 20)) sobre la fila. Cada paso anade el
candidato de mayor probabilidad acumulada entre los abiertos (empates: indice menor, como un heap). El padre va siempre antes que el hijo y los primeros W nodos son un arbol valido.
Solo CPU, sin efectos laterales.
"""
import heapq

import torch

BETA = 4.0
TOPE = 20.0
ESCALA = 0.19611613513818404


def _distribucion(u, cand, z, pre, suc, d, tok_padre):
    """Probabilidad condicional de cada candidato de la fila d dado el token del padre."""
    clave = pre[int(tok_padre)].float() * z[d].float()
    puntuacion = u[d].float() + suc[cand[d]].float() @ clave
    q = TOPE * torch.tanh(puntuacion * ESCALA / TOPE)
    return torch.softmax(BETA * q, dim=0)


def construir(u, cand, z, pre, suc, ancla, N):
    """Construye el arbol de N nodos (el 0 es el ancla). Devuelve tok, prof, padre, anc (int32, [N]).

    u [15, K], cand [15, K] (ids), z [15, R], pre/suc [V, R]. anc[t] tiene el bit m puesto si el
    nodo m esta en el camino raiz..t, incluido t. padre[0] = -1.
    """
    N = max(1, min(int(N), 16))
    tok = torch.full((N,), int(ancla), dtype=torch.int32)
    prof = torch.zeros(N, dtype=torch.int32)
    padre = torch.full((N,), -1, dtype=torch.int32)
    anc = torch.zeros(N, dtype=torch.int32)
    anc[0] = 1
    if N == 1:
        return tok, prof, padre, anc
    # Entradas abiertas: (-prob_acum, fila d, indice del padre en su fila, k, nodo padre).
    cola = [(-float(p), 0, 0, k, 0) for k, p in enumerate(_distribucion(u, cand, z, pre, suc, 0, ancla))]
    heapq.heapify(cola)
    n = 1
    while n < N and cola:
        neg_p, d, _pa, k, padre_nodo = heapq.heappop(cola)
        tok[n] = int(cand[d][k])
        prof[n] = d + 1
        padre[n] = padre_nodo
        anc[n] = anc[padre_nodo] | (1 << n)
        if d + 1 < min(15, u.shape[0]):     # u puede traer solo las N-1 filas que usa el motor
            for k2, p in enumerate(_distribucion(u, cand, z, pre, suc, d + 1, int(tok[n]))):
                heapq.heappush(cola, (-(-neg_p) * float(p), d + 1, k, k2, n))
        n += 1
    return tok, prof, padre, anc


def _hijos(padre):
    hijos = {}
    for m in range(1, len(padre)):
        hijos.setdefault(int(padre[m]), []).append(m)
    return hijos


def aceptar_greedy(filas, tok, padre):
    """Aceptacion greedy: desde la raiz, bajar al hijo cuyo token es el argmax de la fila del nodo
    actual; si no hay tal hijo, parar emitiendo ese argmax. Devuelve los tokens emitidos (los de
    los nodos del camino sin la raiz, mas el ultimo). filas: [N, V] logits o probabilidades."""
    hijos = _hijos(padre)
    emitidos, nodo = [], 0
    while True:
        a = int(torch.argmax(filas[nodo]))
        siguiente = next((m for m in hijos.get(nodo, ()) if int(tok[m]) == a), None)
        if siguiente is None:
            emitidos.append(a)
            return emitidos
        emitidos.append(int(tok[siguiente]))
        nodo = siguiente


def aceptar_temperatura(filas, tok, padre, gen=None):
    """Aceptacion exacta con temperatura para candidatos fijos. En cada nodo, P = softmax de su
    fila; por cada hijo (en orden de creacion) se acepta con probabilidad P[tok]; si se rechaza,
    P[tok] = 0 y se renormaliza. Si ningun hijo se acepta, se muestrea de P. Devuelve los tokens
    emitidos. `gen` es un torch.Generator opcional (None: generador global)."""
    hijos = _hijos(padre)
    emitidos, nodo = [], 0
    while True:
        P = torch.softmax(filas[nodo].float(), dim=-1)
        aceptado = None
        for m in hijos.get(nodo, ()):
            p = float(P[int(tok[m])])
            if p > 0.0 and float(torch.rand((), generator=gen)) < p:
                aceptado = m
                break
            P[int(tok[m])] = 0.0
            s = float(P.sum())
            if s > 0.0:
                P = P / s
        if aceptado is None:
            emitidos.append(int(torch.multinomial(P, 1, generator=gen)))
            return emitidos
        emitidos.append(int(tok[aceptado]))
        nodo = aceptado
