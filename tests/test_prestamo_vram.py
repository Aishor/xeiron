# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Prestamo de la memoria del borrador a la vision: mismas direcciones, contenido restaurado. En CPU, sin modelos."""
import types
from collections import OrderedDict

import pytest
import torch
from torch import nn

from nucleo.transformer.prestamo_vram import PrestamoVRAM
from nucleo.transformer.vision_runtime import ErrorImagen, VisionQwen35


class Torre(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(16, 16, dtype=torch.bfloat16), nn.Linear(16, 8)
        self.register_buffer("bytes_", torch.arange(100, dtype=torch.uint8))
        self.register_buffer("nada", None)
        self.atado = self.a.weight


def _borrador():
    return [torch.randn(40, 40), torch.randint(0, 255, (900,), dtype=torch.uint8), torch.randn(300).bfloat16()]


def test_ocupa_la_memoria_del_borrador_y_la_restaura():
    pesos, torre = _borrador(), Torre()
    antes, direcciones = [p.clone() for p in pesos], [p.data_ptr() for p in pesos]
    original = {k: v.clone() for k, v in torre.state_dict().items()}
    propios = {k: v.data_ptr() for k, v in torre.state_dict().items()}
    p = PrestamoVRAM(pesos + [pesos[0].T])                    # una vista no cuenta dos veces
    assert len(p.huecos) == 3
    for _ in range(2):
        p.ocupar(torre)
        assert p.fuera_mb == 0 and torre.a.weight is torre.atado
        assert all(torch.equal(v, original[k]) for k, v in torre.state_dict().items())
        rangos = [(h.data_ptr(), h.data_ptr() + h.numel()) for h in p.huecos]
        assert all(any(a <= v.data_ptr() < b for a, b in rangos) for v in torre.state_dict().values())
        assert any(not torch.equal(x, y) for x, y in zip(pesos, antes))
        p.devolver()
        assert all(torch.equal(x, y) for x, y in zip(pesos, antes)) and [x.data_ptr() for x in pesos] == direcciones
        assert {k: v.data_ptr() for k, v in torre.state_dict().items()} == propios


def test_lo_que_no_cabe_va_aparte():
    pesos, torre = [torch.ones(30)], Torre()
    p = PrestamoVRAM(pesos)
    p.ocupar(torre)
    assert p.fuera_mb > 0 and torre.bytes_[99] == 99
    p.devolver()
    assert torch.equal(pesos[0], torch.ones(30))


@pytest.mark.parametrize("error, esperado", [(torch.OutOfMemoryError("x"), ErrorImagen), (RuntimeError("otro"), RuntimeError), (None, None)])
def test_activar_devuelve_el_borrador_aunque_falle(error, esperado):
    pesos = _borrador()
    antes = [p.clone() for p in pesos]
    v = VisionQwen35.__new__(VisionQwen35)
    v.modo, v._vec, v.torre, v.prestamo = "demanda", OrderedDict(), Torre(), PrestamoVRAM(pesos)
    v.fijar_posiciones = lambda *a: None

    def codificar(im):
        if error:
            raise error
        return torch.ones(2, 4)
    v._codificar = codificar
    im = types.SimpleNamespace(huella=1, n_tokens=2)
    if esperado:
        with pytest.raises(esperado):
            v.activar([im], None, 0)
    else:
        v.activar([im], None, 0)
        assert 1 in v._vec
    assert all(torch.equal(x, y) for x, y in zip(pesos, antes))
