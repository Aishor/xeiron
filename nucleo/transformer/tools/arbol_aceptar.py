# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
"""Aceptacion del arbol de candidatos DFlash-2 (fase 3, solo CPU/GPU sin grafo).

caminar / caminar_temperatura: tras la verificacion, bajan por el arbol segun la
fila de cada nodo y devuelven (camino de nodos [m0=0..mk], token final).
compactar: tras aceptar, mueve en cada capa de cache el hueco p0+m_j al p0+j
(anillo: modulo), con index_select e index_copy_.
"""
from __future__ import annotations

import torch


def _lista(x):
    return x.tolist() if isinstance(x, torch.Tensor) else list(x)


def _hijos(padre):
    hijos = {}
    for m in range(1, len(padre)):
        hijos.setdefault(int(padre[m]), []).append(m)
    return hijos


def caminar(filas_o_argmax, tok, padre):
    """Greedy: nodo=0; a = argmax de la fila `nodo`; si hay un hijo con tok == a,
    bajar a el; si no, parar con z = a. Devuelve (camino, token final).
    filas_o_argmax: tensor [N] de argmax o [N, V] de logits/probabilidades."""
    tok, padre = _lista(tok), _lista(padre)
    if isinstance(filas_o_argmax, torch.Tensor) and filas_o_argmax.dim() > 1:
        arg = filas_o_argmax.argmax(-1).tolist()
    else:
        arg = _lista(filas_o_argmax)
    hijos = _hijos(padre)
    camino, nodo = [0], 0
    while True:
        a = int(arg[nodo])
        siguiente = next((m for m in hijos.get(nodo, ()) if int(tok[m]) == a), None)
        if siguiente is None:
            return camino, a
        camino.append(siguiente)
        nodo = siguiente


def caminar_temperatura(P, tok, padre, gen=None):
    """Exacto para candidatos fijos: P [N, V] YA son probabilidades filtradas
    (no se aplica softmax). En cada nodo, por cada hijo (en orden de creacion)
    se acepta con prob P[tok]; si se rechaza, P[tok]=0 y se renormaliza.
    Si ningun hijo se acepta, se muestrea de P. Devuelve (camino, token final)."""
    tok, padre = _lista(tok), _lista(padre)
    hijos = _hijos(padre)
    N = len(tok)
    # una sola lectura de la GPU: la prob. de cada nodo en la fila de su padre y un aleatorio por nodo
    fila = torch.tensor([max(x, 0) for x in padre], device=P.device)
    col = torch.tensor([int(x) for x in tok], device=P.device)
    prob, azar = torch.stack((P[fila, col].double(), torch.rand(N, generator=gen, device=P.device).double())).tolist()
    camino, nodo = [0], 0
    while True:
        resta, aceptado, fuera = 1.0, None, []
        for m in hijos.get(nodo, ()):
            if prob[m] > 0.0 and azar[m - 1] * resta < prob[m]:
                aceptado = m
                break
            fuera.append(int(tok[m]))
            resta -= prob[m]
        if aceptado is None:
            p = P[nodo].float().clone()
            if fuera:
                p[torch.tensor(fuera, device=P.device)] = 0.0
            return camino, int(torch.multinomial(p, 1, generator=gen)[0])
        camino.append(aceptado)
        nodo = aceptado


def _mover(t, dim, src, dst):
    if t.dtype == torch.float8_e4m3fn:      # index_copy_ no va sobre fp8: vista uint8
        t = t.view(torch.uint8)
    t.index_copy_(dim, dst, t.index_select(dim, src))


def compactar(capas, camino, p0):
    """Mueve el hueco p0+m_j al p0+j en cada capa (anillo: modulo R).
    bf16: keys/values; cuant: k_q, v_q, k_s, v_s; enrejado: kc, vc, cab."""
    if list(camino) == list(range(len(camino))):       # la rama ya esta en sus huecos: nada que mover
        return
    grupos = []
    for capa in capas:
        if getattr(capa, "es_enr", False):
            grupos += [(t, capa.L) for t in (capa.kc, capa.vc, capa.cab)]
        elif getattr(capa, "es_cuant", False):
            grupos += [(t, capa.max_cache_len) for t in (capa.k_q, capa.v_q, capa.k_s, capa.v_s)]
        elif hasattr(capa, "keys"):
            grupos += [(t, capa.keys.shape[2]) for t in (capa.keys, capa.values)]
    if grupos and grupos[0][0].is_cuda:                # todas las capas en un lanzamiento (las sueltas de abajo costaban 26 ms)
        from nucleo.transformer.Code_Cpp import arbol
        arbol.compactar(grupos, camino, p0)
        return
    _compactar_torch(grupos, camino, p0)


def _compactar_torch(grupos, camino, p0):
    """Referencia (CPU y pruebas)."""
    for t, R in grupos:
        src = (p0 + torch.tensor(camino, dtype=torch.long, device=t.device)) % R
        dst = (p0 + torch.arange(len(camino), dtype=torch.long, device=t.device)) % R
        _mover(t, t.dim() - 2, src, dst)
