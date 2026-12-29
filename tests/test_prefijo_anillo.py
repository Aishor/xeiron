# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Reutilizacion de conversaciones (prefijo_anillo.py): la actual en la GPU y las demas en RAM. Capas de verdad con contenido que depende solo de los tokens leidos. Necesita GPU."""
import pytest
import torch
from types import SimpleNamespace

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
L, W, D = 6000, 64, 128


def hacer(formato):
    from transformers.cache_utils import StaticLayer

    from nucleo.transformer.Code_Cpp.kv_enr import CapaGlobalEnr
    from nucleo.transformer.tools.cache_anillo import CapaAnillo
    from nucleo.transformer.tools.cache_kv_cuant import StaticLayerCuant
    from nucleo.transformer.tools.prefijo_anillo import PrefijoAnillo
    g = {"bf16": lambda: StaticLayer(L), "enr4": lambda: CapaGlobalEnr(L), "k8v4": lambda: StaticLayerCuant(L, modo="k8v4")}[formato]
    cache = SimpleNamespace(layers=[CapaAnillo(W), g(), CapaAnillo(W), g()])
    return cache, PrefijoAnillo(cache)


def kv(ids, a, b):
    """K/V de las posiciones a..b-1: dependen del token y de todos los anteriores, como en un modelo"""
    h = torch.tensor(ids[:b], dtype=torch.float64).mul(torch.arange(1, b + 1)).cumsum(0)[a:b].remainder(997).cuda()
    x = torch.sin(h[:, None] * torch.arange(1, D + 1, device="cuda") * .01).to(torch.bfloat16)
    return x.expand(1, 2, b - a, D).contiguous()


def leer(cache, pref, ids, trozo=512):
    p = pref.abrir(ids)
    if p == 0:
        for c in cache.layers:
            if c.is_initialized:
                c.cumulative_length.zero_()
    cortes = pref.cortes(p, len(ids), trozo)                          # como DecodificadorGrafo._prefill
    for a, b in zip(cortes[:-1], cortes[1:]):
        if a > p and (a == cortes[-2] or a == pref.corte):
            pref.guardar(a)
        x = kv(ids, a, b)
        for c in cache.layers:
            c.update(x, -x)
    pref.guardar(len(ids))
    pref.cerrar(ids)
    return p


def estado(cache, n):
    from nucleo.transformer.tools.prefijo_anillo import _globales
    r = []
    for c in cache.layers:
        assert int(c.cumulative_length) == n
        r += [c.keys.clone(), c.values.clone()] if getattr(c, "anillo", False) else [t.narrow(d, 0, n).clone() for t, d in _globales(c)]
    return r


def igual_que_en_frio(formato, cache, ids):
    fria, pf = hacer(formato)
    leer(fria, pf, ids)
    return all(torch.equal(a, b) for a, b in zip(estado(cache, len(ids)), estado(fria, len(ids))))


@pytest.mark.parametrize("formato", ["bf16", "enr4", "k8v4"])
def test_varias_conversaciones(formato):
    cache, pref = hacer(formato)
    sistema = list(range(1, 301))
    A, B, C = (sistema + [k * 1000 + i for i in range(n)] for k, n in ((1, 2500), (2, 1800), (3, 3100)))
    assert leer(cache, pref, A) == 0 and leer(cache, pref, B) == 0 and leer(cache, pref, C) == 0
    assert len(pref.archivo.lista) == 2 and pref.archivo.archivadas == 2
    A2 = A + list(range(9000, 9400))                                 # vuelve a A con un turno mas: solo se lee lo nuevo
    assert leer(cache, pref, A2) == len(A) and igual_que_en_frio(formato, cache, A2)
    A3 = A2 + list(range(9500, 9600))                                # y otro turno seguido: nada que archivar
    antes = pref.archivo.archivadas
    assert leer(cache, pref, A3) == len(A2) and pref.archivo.archivadas == antes and igual_que_en_frio(formato, cache, A3)
    B2 = B[:-5] + list(range(7000, 7300))                            # B con el final cambiado: sirve la copia anterior a su ultimo trozo
    p = leer(cache, pref, B2)
    assert 0 < p < len(B) - 5 and igual_que_en_frio(formato, cache, B2)
    assert leer(cache, pref, C + [5, 6, 7]) == len(C) and igual_que_en_frio(formato, cache, C + [5, 6, 7])
    assert leer(cache, pref, A3 + [8, 9]) == len(A3) and igual_que_en_frio(formato, cache, A3 + [8, 9])
    assert pref.archivo.recuperadas == 4 and "recuperadas" in pref.resumen()


def test_limite_de_ram():
    cache, pref = hacer("enr4")
    conv = [[k * 1000 + i for i in range(1500)] for k in range(1, 6)]
    leer(cache, pref, conv[0])
    leer(cache, pref, conv[1])
    pref.archivo.limite = int(2.5 * pref.archivo.bytes())            # caben dos
    for x in conv[2:]:
        leer(cache, pref, x)
    assert len(pref.archivo.lista) == 2 and pref.archivo.bytes() <= pref.archivo.limite
    assert leer(cache, pref, conv[0] + [1, 2]) == 0                  # la mas antigua ya no esta
    pref.archivo.limite = 0
    pref.archivo.lista.clear()
    leer(cache, pref, conv[1] + [1, 2, 3])
    assert not pref.archivo.lista


def test_lectura_interrumpida():
    """abrir() sin cerrar(): lo que hay en la GPU no se archiva ni se reutiliza."""
    cache, pref = hacer("enr4")
    A, B = ([k * 1000 + i for i in range(2000)] for k in (1, 2))
    leer(cache, pref, A)
    pref.abrir(B)
    assert len(pref.archivo.lista) == 1
    assert leer(cache, pref, A + [1, 2, 3]) == len(A) and igual_que_en_frio("enr4", cache, A + [1, 2, 3])


@pytest.mark.parametrize("formato", ["bf16", "enr4"])
def test_chats_nuevos_con_las_mismas_instrucciones(formato):
    """El segundo chat descubre donde acaban las instrucciones comunes; desde el tercero no se releen. Y los chats anteriores siguen archivados."""
    cache, pref = hacer(formato)
    sistema = [7 * i % 991 for i in range(2900)]
    chats = [sistema + [k * 1000 + i for i in range(1700)] for k in range(1, 5)]
    assert leer(cache, pref, chats[0]) == 0
    assert leer(cache, pref, chats[1]) == 0 and 2900 - 128 < max(pref.fijas) <= 2900      # se separan en 2900: ahi se corta y se guarda
    s = max(pref.fijas)
    assert igual_que_en_frio(formato, cache, chats[1])
    for x in chats[2:]:
        assert leer(cache, pref, x) == s and igual_que_en_frio(formato, cache, x)
    assert len(pref.archivo.lista) == 3                                    # ninguno se pierde por haber prestado su principio
    for x in chats[:3]:
        assert leer(cache, pref, x + [1, 2, 3]) == len(x) and igual_que_en_frio(formato, cache, x + [1, 2, 3])


def test_cortes_de_lectura():
    """Los trozos cubren todo sin huecos ni solapes, ninguno intermedio baja de 128 tokens y no hay corte fuera del tramo."""
    _, pref = hacer("bf16")
    for p in (0, 700, 1300):
        for corte in (0, 600, 1301, 1500, 1812, 2047, 2300, 4000):
            for n in (1400, 2301, 3000):
                pref.corte = corte
                c = pref.cortes(p, n, 512)
                assert c[0] == p and c[-1] == n and all(0 < b - a <= 512 for a, b in zip(c, c[1:]))
                assert pref.corte == 0 or (pref.corte in c and corte - 128 < pref.corte <= corte)
                assert all(b - a >= 128 for a, b in zip(c, c[1:]) if b != n)


def testcomunes():
    from nucleo.transformer.tools.archivo_chats import comunes
    a = list(range(1000))
    for n in (0, 1, 2, 499, 500, 998, 999):
        assert comunes(a, a[:n] + [-1] + a[n + 1:]) == n and comunes(a, a[:n]) == n
    assert comunes(a, a) == 1000 and comunes([], a) == 0
