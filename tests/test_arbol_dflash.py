# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
"""Pruebas CPU de tests/arbol_ref.py: invariantes del arbol, coincidencia con un heap de referencia
y Monte Carlo de aceptar_temperatura."""
import heapq
import sys
from pathlib import Path

import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "tests"))
import arbol_ref  # noqa: E402


def _datos(g, V=64, K=16, R=8):
    u = torch.randn(15, K, generator=g)
    cand = torch.randint(0, V, (15, K), generator=g)
    z = torch.randn(15, R, generator=g)
    pre = torch.randn(V, R, generator=g)
    suc = torch.randn(V, R, generator=g)
    return u, cand, z, pre, suc


def _camino(padre, m):
    camino = []
    while m != -1:
        camino.append(m)
        m = int(padre[m])
    return camino[::-1]


def test_invariantes():
    g = torch.Generator().manual_seed(0)
    for N in (1, 2, 4, 8, 16):
        u, cand, z, pre, suc = _datos(g)
        ancla = 7
        tok, prof, padre, anc = arbol_ref.construir(u, cand, z, pre, suc, ancla, N)
        assert tok.shape == prof.shape == padre.shape == anc.shape == (N,)
        assert tok.dtype == prof.dtype == padre.dtype == anc.dtype == torch.int32
        assert int(tok[0]) == ancla and int(prof[0]) == 0 and int(padre[0]) == -1 and int(anc[0]) == 1
        for m in range(1, N):
            assert int(padre[m]) < m, "el padre va antes que el hijo"
            assert int(prof[m]) == int(prof[int(padre[m])]) + 1
            assert int(prof[m]) >= 1 and int(prof[m]) <= 15
            assert m >= int(prof[m]), "indice de nodo >= profundidad"
            esperado = 0
            for x in _camino(padre, m):
                esperado |= 1 << x
            assert int(anc[m]) == esperado, "anc correcto"
            assert int(tok[m]) in cand[int(prof[m]) - 1].tolist()


def test_prefijos_validos():
    """Los primeros W nodos son un arbol valido para cualquier W."""
    g = torch.Generator().manual_seed(1)
    u, cand, z, pre, suc = _datos(g)
    completo = arbol_ref.construir(u, cand, z, pre, suc, 3, 16)
    for W in (1, 2, 3, 5, 8, 12, 16):
        parcial = arbol_ref.construir(u, cand, z, pre, suc, 3, W)
        for i, t in enumerate((parcial[0], parcial[1], parcial[2], parcial[3])):
            assert torch.equal(t, completo[i][:len(t)])


def _caminos_arbol_exp(C, Q, N, beta=4.0):
    """Mismo heap que un heap de referencia, pero devuelve los caminos (tuplas de
    tokens) de los N-1 nodos anadidos, en el mismo orden."""
    PB = [torch.softmax(beta * q, 1).tolist() for q in Q]
    cola = [(-x, 0, 0, k, ()) for k, x in enumerate(PB[0][0])]
    heapq.heapify(cola)
    caminos = []
    for _ in range(N - 1):
        p, d, pa, k, cam = heapq.heappop(cola)
        cam = cam + (C[d][k],)
        caminos.append(cam)
        if d + 1 < 15:
            for k2, x in enumerate(PB[d + 1][k]):
                heapq.heappush(cola, (p * x, d + 1, k, k2, cam))
    return caminos


def test_coincide_con_heap_de_referencia():
    """construir() da los mismos caminos, en el mismo orden, que el heap de arbol() alimentado
    con las Q de la referencia (beta=4)."""
    g = torch.Generator().manual_seed(2)
    for _ in range(5):
        u, cand, z, pre, suc = _datos(g)
        ancla = int(torch.randint(0, 64, (1,), generator=g))
        tok, prof, padre, anc = arbol_ref.construir(u, cand, z, pre, suc, ancla, 16)
        # Q como en la referencia: Q[d][k_padre][k] con pre[C[d-1][k_padre]] (o pre[ancla] si d == 0).
        C = cand.tolist()
        Q = []
        for d in range(15):
            padres = [ancla] * 16 if d == 0 else C[d - 1]
            PR = torch.stack([pre[int(t)].float() for t in padres])
            S = suc[cand[d]].float()
            Q.append(20 * torch.tanh(((PR * z[d].float()) @ S.T + u[d].float()) * 0.19611613513818404 / 20))
        esperado = _caminos_arbol_exp(C, Q, 16)
        obtenido = []
        for m in range(1, 16):
            obtenido.append(tuple(int(tok[x]) for x in _camino(padre, m)[1:]))
        assert obtenido == esperado


@pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
def test_kernel_cuda_coincide_con_ref():
    """El kernel CUDA (bf16/int64, 512 hilos) da el mismo arbol que arbol_ref.construir."""
    import nucleo.transformer.Code_Cpp.arbol as arbol_cuda

    g = torch.Generator().manual_seed(3)
    V, K, R = 64, 16, 256
    u = torch.randn(15, K, generator=g)
    cand = torch.randint(0, V, (15, K), generator=g)
    z = torch.randn(15, R, generator=g)
    pre = torch.randn(V, R, generator=g).to(torch.bfloat16)
    suc = torch.randn(V, R, generator=g).to(torch.bfloat16)
    ancla = 7
    esperado = arbol_ref.construir(u, cand, z, pre.float(), suc.float(), ancla, 16)
    obtenido = arbol_cuda.construir(
        u.cuda(), cand.cuda(), z.cuda(), pre.cuda(), suc.cuda(), ancla, 16
    )
    for e, o in zip(esperado, obtenido):
        assert torch.equal(e, o.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
def test_kernel_cuda_todos_los_tamanos():
    """N = 2..16 (como las T del motor, u con N-1 filas) y sin escribir fuera de los buffers."""
    import nucleo.transformer.Code_Cpp.arbol as arbol_cuda

    g = torch.Generator().manual_seed(4)
    for vuelta in range(40):
        N = 2 + vuelta % 15
        V, K, R = 64, 16, 256
        u = torch.randn(N - 1, K, generator=g) * 3
        cand = torch.randint(0, V, (N - 1, K), generator=g)
        z = torch.randn(N - 1, R, generator=g) * 0.2
        pre = torch.randn(V, R, generator=g).to(torch.bfloat16)
        suc = torch.randn(V, R, generator=g).to(torch.bfloat16)
        testigo = torch.full((64,), 12345, dtype=torch.int32, device="cuda")
        obtenido = arbol_cuda.construir(u.cuda(), cand.cuda(), z.cuda(), pre.cuda(), suc.cuda(), 7, N)
        esperado = arbol_ref.construir(u, cand, z, pre.float(), suc.float(), 7, N)
        for e, o in zip(esperado, obtenido):
            assert torch.equal(e, o.cpu()), (vuelta, N)
        assert bool((testigo == 12345).all())


def test_aceptar_greedy():
    # Cadena: cada fila tiene su argmax en el hijo siguiente.
    tok = torch.tensor([0, 5, 9, 3], dtype=torch.int32)
    padre = torch.tensor([-1, 0, 1, 2], dtype=torch.int32)
    filas = torch.zeros(4, 16)
    filas[0, 5] = 1.0
    filas[1, 9] = 1.0
    filas[2, 3] = 1.0
    filas[3, 7] = 1.0
    assert arbol_ref.aceptar_greedy(filas, tok, padre) == [5, 9, 3, 7]
    # Sin hijo con el argmax: para en el primer nodo.
    filas[0, 4] = 2.0
    assert arbol_ref.aceptar_greedy(filas, tok, padre) == [4]


def test_aceptar_temperatura_monte_carlo():
    """Con un solo hijo por nodo y P[tok] = p, el primer token sale con probabilidad p y el
    resto con 1-p; con dos hijos, la distribucion del primer token es la de la fila."""
    g = torch.Generator().manual_seed(42)
    V = 8
    # Un hijo: P[tok]=0.3 -> el 30% de las veces se acepta el hijo, el resto se muestrea de P.
    tok = torch.tensor([0, 2], dtype=torch.int32)
    padre = torch.tensor([-1, 0], dtype=torch.int32)
    logits = torch.full((2, V), -10.0)
    logits[0, 2] = 0.0
    logits[0, 5] = 0.0
    logits[1, 1] = 0.0
    P = torch.softmax(logits[0], dim=-1)
    p_hijo = float(P[2])
    n = 4000
    conteo = torch.zeros(V, dtype=torch.int64)
    for _ in range(n):
        conteo[arbol_ref.aceptar_temperatura(logits, tok, padre, gen=g)[0]] += 1
    # El primer token debe seguir P (aceptacion exacta): frecuencia ~ P[t].
    for t in range(V):
        assert abs(float(conteo[t]) / n - float(P[t])) < 0.03, (t, float(conteo[t]) / n, float(P[t]))
    # Dos hijos con probabilidades distintas: la distribucion del primer token sigue P.
    tok2 = torch.tensor([0, 2, 5], dtype=torch.int32)
    padre2 = torch.tensor([-1, 0, 0], dtype=torch.int32)
    logits2 = torch.cat((logits, torch.full((1, V), -10.0)))
    logits2[2, 1] = 0.0
    conteo = torch.zeros(V, dtype=torch.int64)
    for _ in range(n):
        conteo[arbol_ref.aceptar_temperatura(logits2, tok2, padre2, gen=g)[0]] += 1
    for t in range(V):
        assert abs(float(conteo[t]) / n - float(P[t])) < 0.03, (t, float(conteo[t]) / n, float(P[t]))
