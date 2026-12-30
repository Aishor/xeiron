# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Forja con enrejado de Muse, sin GPU: lo escrito se lee igual, las tablas son validas y mejora al polar normal."""
import torch

from nucleo.transformer.tools import forjar_enrejado_muse as FE
from nucleo.transformer.tools import perfiles_vbr_muse as PV


def _datos(filas=6, ancho=512, semilla=0):
    g = torch.Generator().manual_seed(semilla)
    W = torch.randn(filas, ancho, generator=g) * .02
    X = torch.randn(2 * ancho, ancho, generator=g) * torch.linspace(.2, 2, ancho)
    return W, X.T @ X / len(X)


def test_tablas():
    T = FE.cargar_tablas()
    assert {b: v[2] for b, v in T.items()} == {2: 8, 3: 12, 4: 12}
    assert all(p.abs().max() == 127 for p, _, _ in T.values())


def test_ida_y_vuelta_y_mas_bits_menos_error():
    W, H = _datos()
    T, sqnr = FE.cargar_tablas(), {}
    for b in (2, 3, 4):
        for centro in (False, True):
            d, db, cos = FE.comprimir_grupo(["w"], [W], H.clone(), .1, T[b], b, 1, centro)["w"]   # se relee por dentro
            assert len(d) == W.numel() // 256 * (32 * b + 4 + 2 + 2 * centro)
            sqnr[b, centro] = db
    assert sqnr[2, False] < sqnr[3, False] < sqnr[4, False]


def test_colocar_quita_los_centros():
    e = {"model.language_model.layers.0.mlp.up_proj.weight": dict(offset=0, length=108, len_centers=2, bits=3, quant_fmt="clifford_polar_w3a_sub8",
                                                                  encoder="gptq(had64,act,damp0.1)", block_size=256, hadamard_group=64),
         "lm_head.weight": dict(offset=4096, length=10, bits=6, quant_fmt="clifford_polar_w6_sub8", encoder="polar")}
    T = FE.cargar_tablas()
    ks, damp = FE.elegir_texto(e, 52, T)
    n, total = FE.colocar(e, ks, T, 2)
    assert damp == .1 and len(ks) == 1 and total == 4106
    assert n[ks[0]]["length"] == 106 and n[ks[0]]["quant_fmt"] == "clifford_polar_w3a_enr12_sc_sub8"
    assert n["lm_head.weight"]["quant_fmt"] == "clifford_polar_w6_sub8"


def test_perfiles_cerca_del_objetivo():
    for base, emb, lm, objetivo in PV.VERSIONES.values():
        assert abs(PV.bpw(PV.reparto(base, emb, lm, objetivo)) - objetivo) < .06
