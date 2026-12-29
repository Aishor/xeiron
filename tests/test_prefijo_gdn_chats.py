# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Varias conversaciones en RAM con el estado de Qwen 3.x (prefijo_cache.py): K/V a 4 bits por posicion + estados GDN, con datos que dependen solo de los tokens leidos. Necesita GPU."""
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
L, PASO = 9000, 512


class Modelo:
    """El bucle de lectura de los decodificadores (_prefill_kv4) con un 'modelo' cuyo estado es funcion de todos los tokens anteriores."""

    def __init__(self, alinear=PASO):
        from nucleo.transformer.tools.prefijo_cache import PrefijoGDN
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device="cuda")
        self.kv = SimpleNamespace(kc=z(3, 4, L, 128, dt=torch.uint8), vc=z(3, 4, L, 128, dt=torch.uint8), ks=z(3, 4, L), vs=z(3, 4, L))
        self.gdn = [SimpleNamespace(recurrent_states=[z(1, 4, 64, 64)], conv_states=[z(1, 32, 3)]) for _ in range(5)]
        capas = self.gdn[:2] + [SimpleNamespace()] + self.gdn[2:]
        self.pf = PrefijoGDN(SimpleNamespace(layers=capas), ["linear_attention"] * 2 + ["full_attention"] + ["linear_attention"] * 3, alinear=alinear, kv=self.kv)

    def _h(self, ids, b):
        return torch.tensor(ids[:b], dtype=torch.float64).mul(torch.arange(1, b + 1)).cumsum(0).remainder(997).cuda()

    def leer(self, ids, celdas=True, reutilizar=True):
        n, pf = len(ids), self.pf
        if not reutilizar:
            pf.invalidar()
        p = pf.abrir(ids, celdas) if reutilizar else 0
        if p:                                                        # el estado restaurado es el que habia tras leer p tokens
            assert torch.equal(pf.h_restaurada, self._h(ids, p)[-1:])
        ult = p + ((n - 1 - p) // PASO) * PASO
        for s in range(p, n, PASO):
            if reutilizar and s > 0 and s in (ult, pf.corte):
                pf.guardar(s, self._h(ids, s)[-1:])
            e = min(s + PASO, n)
            h = self._h(ids, e)[s:]
            for c in range(3):
                for t, m in ((self.kv.kc, 3), (self.kv.vc, 5)):
                    t[c, :, s:e] = (h * m + c).remainder(251).to(torch.uint8)[None, :, None]
                self.kv.ks[c, :, s:e], self.kv.vs[c, :, s:e] = h.float() + c, h.float() - c
            for i, c in enumerate(self.gdn):
                c.recurrent_states[0].fill_(float(h[-1]) + i), c.conv_states[0].fill_(float(h[-1]) - i)
        if reutilizar:
            pf.guardar(n, self._h(ids, n)[-1:])
            pf.cerrar(ids, celdas)
        return p

    def estado(self, n):
        return [t[:, :, :n].clone() for t in (self.kv.kc, self.kv.vc, self.kv.ks, self.kv.vs)] + [t.clone() for c in self.gdn for t in (c.recurrent_states[0], c.conv_states[0])]

    def bien(self, ids):
        frio = Modelo()
        frio.leer(ids)
        return all(torch.equal(a, b) for a, b in zip(self.estado(len(ids)), frio.estado(len(ids))))


def chat(k, n, sistema=()):
    return list(sistema) + [k * 1000 + i for i in range(n)]


def test_volver_a_un_chat():
    m = Modelo()
    A, B, C = chat(1, 2500), chat(2, 1800), chat(3, 3100)
    assert [m.leer(x) for x in (A, B, C)] == [0, 0, 0] and len(m.pf.archivo.lista) == 2
    A2 = A + chat(9, 700)
    assert m.leer(A2) == 2048 and m.bien(A2)                         # ultimo multiplo del trozo
    antes = m.pf.archivo.archivadas
    A3 = A2 + chat(8, 100)
    assert m.leer(A3) == 3072 and m.bien(A3) and m.pf.archivo.archivadas == antes
    assert m.leer(B + [1, 2, 3]) == 1536 and m.bien(B + [1, 2, 3])
    assert m.leer(C + [1]) == 3072 and m.bien(C + [1])
    assert m.leer(A3 + [4]) == 3072 and m.bien(A3 + [4])
    assert m.pf.archivo.recuperadas == 4 and "recuperadas" in m.pf.resumen()


def test_instrucciones_comunes():
    m = Modelo()
    sis = [7 * i % 991 for i in range(2900)]
    x = [chat(k, 1700, sis) for k in range(1, 6)]
    assert m.leer(x[0]) == 0 and m.leer(x[1]) == 0 and m.pf.fijas == {2560}
    for i in (2, 3, 4):
        assert m.leer(x[i]) == 2560 and m.bien(x[i])
    assert len(m.pf.archivo.lista) == 4
    for i in (0, 3, 1):
        assert m.leer(x[i] + [1, 2]) == 4096 and m.bien(x[i] + [1, 2])
    turno = x[1] + chat(7, 1500)                                     # la copia compartida sobrevive a varios turnos
    m.leer(turno), m.leer(turno + chat(6, 1500))
    m.pf.archivo.lista.clear()
    assert m.leer(x[4]) == 2560 and m.bien(x[4])


def test_celdas_y_lecturas_sin_reutilizar():
    m = Modelo()
    A, B = chat(1, 2500), chat(2, 1800)
    m.leer(A, celdas=False), m.leer(B)
    assert m.leer(A + [1], celdas=True) == 0                         # se leyo sin celdas del borrador: no vale para quien las necesita
    m = Modelo()
    m.leer(A)
    m.leer(B, reutilizar=False)                                      # pisa la GPU: A se ha archivado antes y B no se registra
    assert m.leer(A + [1]) == 2048 and m.bien(A + [1]) and len(m.pf.archivo.lista) == 0


def test_sin_archivo(monkeypatch):
    monkeypatch.setenv("XEIRON_PREFIJO_RAM_GB", "0")
    m = Modelo()
    A, B = chat(1, 2500), chat(2, 1800)
    assert m.leer(A) == 0 and m.leer(A + [1]) == 2048 and m.leer(B) == 0 and m.leer(A + [2]) == 0 and m.bien(A + [2])
    assert not m.pf.archivo.lista
