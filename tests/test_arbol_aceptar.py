# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
"""Pruebas CPU de arbol_aceptar: caminar, caminar_temperatura y compactar."""
import pytest
import torch

from nucleo.transformer.tools.arbol_aceptar import caminar, caminar_temperatura, compactar


def _arbol():
    # raiz 0 (tok 10); hijos: 1 (tok 20), 2 (tok 30); hijo de 1: 3 (tok 40)
    tok = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    padre = torch.tensor([-1, 0, 0, 1], dtype=torch.int32)
    return tok, padre


def test_caminar_greedy():
    tok, padre = _arbol()
    # argmax de la raiz = 20 -> baja a 1; argmax de 1 = 40 -> baja a 3; argmax de 3 = 99 -> parar
    assert caminar(torch.tensor([20, 40, 0, 99]), tok, padre) == ([0, 1, 3], 99)
    # argmax de la raiz = 30 -> baja a 2; argmax de 2 = 7 -> parar
    assert caminar(torch.tensor([30, 0, 7, 0]), tok, padre) == ([0, 2], 7)
    # sin hijo con ese token: parar en la raiz
    assert caminar(torch.tensor([55, 0, 0, 0]), tok, padre) == ([0], 55)


def test_caminar_con_filas():
    tok, padre = _arbol()
    filas = torch.zeros(4, 100)
    filas[0, 20] = 1.0
    filas[1, 40] = 1.0
    filas[3, 99] = 1.0
    assert caminar(filas, tok, padre) == ([0, 1, 3], 99)


def test_caminar_temperatura_determinista():
    tok, padre = _arbol()
    P = torch.zeros(4, 100)
    P[0, 20] = 1.0          # hijo 1 seguro
    P[1, 40] = 1.0          # hijo 3 seguro
    P[3, 99] = 1.0          # sin hijos: muestreo seguro
    assert caminar_temperatura(P, tok, padre, gen=torch.Generator().manual_seed(0)) == ([0, 1, 3], 99)


def test_caminar_temperatura_rechazo_y_renormaliza():
    tok, padre = _arbol()
    P = torch.zeros(4, 100)
    P[0, 20] = 0.5
    P[0, 30] = 0.5
    P[2, 7] = 1.0
    # con semilla fija, el primer hijo (20) se rechaza y el segundo (30) se acepta
    g = torch.Generator().manual_seed(1)
    assert float(torch.rand((), generator=g)) > 0.5
    assert caminar_temperatura(P, tok, padre, gen=torch.Generator().manual_seed(1)) == ([0, 2], 7)


def _capa_bf16(R):
    class C:
        pass
    c = C()
    c.keys = torch.arange(2 * R).reshape(1, 1, R, 2)
    c.values = torch.arange(100, 100 + 2 * R).reshape(1, 1, R, 2)
    return c


def test_compactar_bf16():
    capa = _capa_bf16(8)
    compactar([capa], [0, 2, 3], 5)   # huecos 5,7,0 -> 5,6,7
    assert capa.keys[0, 0, 5].tolist() == [10, 11]
    assert capa.keys[0, 0, 6].tolist() == [14, 15]
    assert capa.keys[0, 0, 7].tolist() == [0, 1]
    assert capa.values[0, 0, 6].tolist() == [114, 115]


def test_compactar_cuant_y_enr():
    class C:
        pass
    c = C()
    c.es_cuant = True
    c.max_cache_len = 8
    c.k_q = torch.arange(8).reshape(1, 1, 8, 1)
    c.v_q = torch.arange(20, 28).reshape(1, 1, 8, 1)
    c.k_s = torch.ones(1, 1, 8, 1)
    c.v_s = torch.ones(1, 1, 8, 1)
    compactar([c], [0, 2], 6)         # huecos 6,0 -> 6,7
    assert c.k_q[0, 0, 6, 0].item() == 6
    assert c.k_q[0, 0, 7, 0].item() == 0
    e = C()
    e.es_enr = True
    e.L = 8
    e.kc = torch.arange(8).reshape(1, 8, 1)
    e.vc = torch.arange(30, 38).reshape(1, 8, 1)
    e.cab = torch.arange(40, 48).reshape(1, 8, 1)
    compactar([e], [0, 2], 6)
    assert e.kc[0, 6, 0].item() == 6
    assert e.kc[0, 7, 0].item() == 0
    assert e.cab[0, 7, 0].item() == 40


def test_caminar_temperatura_distribucion():
    """Con hijos en la raiz, el primer token emitido sigue la distribucion del modelo."""
    tok, padre = torch.tensor([10, 2, 5, 1]), torch.tensor([-1, 0, 0, 0])
    P = torch.tensor([0.05, 0.1, 0.4, 0.15, 0.1, 0.2] + [0.0] * 5).repeat(4, 1)
    g, n, cuenta = torch.Generator().manual_seed(5), 20000, torch.zeros(11)
    for _ in range(n):
        camino, z = caminar_temperatura(P, tok, padre, gen=g)
        cuenta[int(tok[camino[1]]) if len(camino) > 1 else z] += 1
    assert (cuenta / n - P[0]).abs().max() < 0.015


@pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
def test_compactar_kernel_igual_a_torch():
    """El kernel deja la cache igual que la version torch, con anillo que da la vuelta y los tres tipos de capa."""
    class C:
        pass

    def capas(dev):
        g = torch.Generator().manual_seed(0)
        def r(*f, dt):
            return torch.randint(-120, 120, f, generator=g).to(dt).to(dev)
        bf, cu, en = C(), C(), C()
        bf.keys, bf.values = (r(1, 2, 37, 128, dt=torch.bfloat16) for _ in range(2))
        cu.es_cuant, cu.max_cache_len = True, 64
        cu.k_q, cu.v_q = (r(1, 2, 64, 128, dt=torch.int8) for _ in range(2))
        cu.k_s, cu.v_s = (r(1, 2, 64, 1, dt=torch.float16) for _ in range(2))
        en.es_enr, en.L = True, 64
        en.kc, en.vc = (r(2, 64, 80, dt=torch.int8).view(torch.uint8) for _ in range(2))
        en.cab = r(2, 64, 4, dt=torch.int16)
        return [bf, cu, en]

    A, B = capas("cpu"), capas("cuda")
    for camino, p0 in (([0, 2, 3, 7], 30), ([0, 1, 4], 5), ([0, 3, 6, 9, 15], 31), ([0, 15], 48), (list(range(0, 16, 2)), 25)):
        compactar(A, camino, p0)
        compactar(B, camino, p0)
    for a, b in zip(A, B):
        for n, x in vars(a).items():
            if isinstance(x, torch.Tensor):
                assert torch.equal(x, getattr(b, n).cpu()), n
