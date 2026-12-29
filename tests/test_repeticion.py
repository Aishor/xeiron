# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Borrador por repeticion (prompt lookup): busqueda y politica. Sin GPU."""
import random

from nucleo.transformer.tools.repeticion import BuscadorRepeticion as B


def bruto(h, n):
    """La definicion: la coincidencia mas larga (hasta MAXIMO); a igualdad, la mas reciente."""
    mejor, largo = -1, 0
    for fin in range(len(h) - 1, B.MINIMO - 1, -1):
        k = 0
        while k < min(fin, B.MAXIMO) and h[fin - 1 - k] == h[-1 - k]:
            k += 1
        if k >= B.MINIMO and k > largo:
            mejor, largo = fin, k
    if mejor < 0:
        return [], 0
    x = list(h)
    for i in range(n):
        x.append(x[mejor + i])
    return x[len(h):], largo


def test_igual_que_la_definicion(monkeypatch):
    monkeypatch.setattr(B, "CANDIDATOS", 10 ** 6)
    r = random.Random(0)
    for _ in range(300):
        h = [r.randrange(r.choice((2, 4, 12))) for _ in range(r.randrange(0, 90))]
        b, i = B(), 0
        while i < len(h):                       # a trozos, como llegan al generar
            j = i + r.randrange(1, 9)
            b.anadir(h[i:j])
            i = j
        assert b.h == h
        for n in (1, 7, 15, 40):
            assert b.proponer(n) == bruto(h, n)


def test_copia_y_no_se_encuentra_a_si_mismo():
    assert B([1, 2, 3, 4, 5]).proponer(4) == ([], 0)
    assert B([1, 2]).proponer(4) == ([], 0) and B().proponer(4) == ([], 0)
    assert B([7, 1, 2, 3, 4, 5, 6, 9, 1, 2, 3]).proponer(3) == ([4, 5, 6], 3)
    assert B([5, 6, 7] * 3).proponer(5)[0] == [5, 6, 7, 5, 6]       # ciclo: sigue mas alla del final
    assert B([9, 1, 2, 3, 8, 1, 2, 3, 7, 9, 1, 2, 3]).proponer(1) == ([8], 4)   # gana la mas larga, no la mas reciente


def test_politica():
    b = B()
    ini = [b.esperados(largo, 15) for largo in (3, 6, 12, 20)]
    assert ini == sorted(ini) and ini[-1] <= 16
    for _ in range(B.RONDAS):
        b.anotar(20, 15, 15)
    assert b.esperados(20, 15) == 16 and b.esperados(20, 7) == 8 and b.esperados(3, 15) == ini[0]
    for _ in range(B.RONDAS):
        b.anotar(20, 0, 15)
    assert b.esperados(20, 15) == 1
    for k in (15, 15, 2, 15) * 2:                                    # un JSON con una clave cambiada: aciertos largos y fallo fijo
        b.anotar(20, k, 15)
    assert B.RONDAS == 8 and abs(b.esperados(20, 15) - (16 * 6 + 3 * 2) / 8) < 1e-9


def test_observar():
    b, c = B([7] * 4), B([7] * 4)
    b.observar([1, 2, 3, 4], 6)
    b.anadir([1])                                                    # todavia no se sabe: no se apunta nada
    b.anadir([2])
    assert b.hist == c.hist
    b.anadir([9])                                                    # fallo en el tercero
    c.anotar(6, 2, 4)
    assert b.hist == c.hist and not b._abiertas
    b.observar([5, 6], 20)
    b.observar([], 0)
    b.anadir([5, 6, 7])                                              # acertada entera
    c.anotar(20, 2, 2)
    assert b.hist == c.hist and not b._abiertas


def test_rapido():
    import time
    r = random.Random(1)
    h = [r.randrange(50000) for _ in range(100_000)]
    t = time.perf_counter()
    b = B(h + h[500:520])
    for i in range(520, 1520):
        assert b.proponer(1)[0] == [h[i]]
        b.anadir([h[i]])
    assert time.perf_counter() - t < 1
