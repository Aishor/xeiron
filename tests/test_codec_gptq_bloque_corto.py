# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""transmutar_gptq_polar(bloque_corto=True): anchos no multiplos de 256 sin que un bloque cruce filas (Nemotron: 2688 y 1856).
Todo en CPU. El decodificador de aqui es independiente del codec: lee los bits MSB primero, cuarteto a cuarteto."""
import math

import numpy as np
import pytest
import torch

from nucleo.transformer.tools.codec_afinado import _repartos, transmutar_gptq_polar

BS, SUB = 256, 8


def _datos(M, K):
    g = torch.Generator().manual_seed(0)
    X = torch.randn(2 * K, K // 8, generator=g) @ torch.randn(K // 8, K, generator=g) + 0.3 * torch.randn(2 * K, K, generator=g)
    return torch.randn(M, K, generator=g) * 0.02 + 0.01, X.T @ X / X.shape[0]


def _forjar(W, H, bits, **kw):
    return transmutar_gptq_polar(W, H, bits=bits, device="cpu", damp_modo="mediana", bloque_corto=True, **kw)


def _decodificar(r):
    M, K = r["shape"]
    bits, P = r["bits"], math.ceil(K / BS)
    r_bits, th_bits, _ = _repartos(bits, True)
    b = np.unpackbits(r["packed_bytes"].numpy().reshape(M, K * bits // 8), axis=1).reshape(M, K // 2, 2 * bits).astype(np.int64)
    entero = lambda x: (x << np.arange(x.shape[-1] - 1, -1, -1)).sum(-1)
    th, rad = entero(b[..., :th_bits]), entero(b[..., th_bits:])
    col = np.arange(0, K, 2)
    bloque, anillo = col // BS, col % BS // (BS // SUB)
    cen = r["centers"].numpy().astype(np.float32).reshape(M, P)[:, bloque]
    grav = r["gravity"].numpy().astype(np.float32).reshape(M, P)[:, bloque]
    nib = (r["sub_scales"].numpy().reshape(M, P, SUB // 2)[:, bloque, anillo // 2] >> (4 * (anillo % 2))) & 15
    radio = grav * (nib + 1) / 16 * (rad + 0.5) / 2 ** r_bits
    ang = -math.pi + (th + 0.5) * 2 * math.pi / 2 ** th_bits
    return torch.from_numpy(np.stack([cen + radio * np.cos(ang), cen + radio * np.sin(ang)], -1).reshape(M, K)).float()


@pytest.mark.parametrize("bits", [2, 3, 4, 6])
@pytest.mark.parametrize("K", [576, 640])                 # colas de 64 y 128, como 1856 y 2688
def test_se_decodifica_lo_codificado(bits, K, monkeypatch):
    monkeypatch.setenv("XEIRON_GPTQ_DEBUG", "1")
    W, H = _datos(12, K)
    r = _forjar(W, H, bits)
    assert r["disposicion"] == "fila" and r["shape"] == [12, K]
    assert r["packed_bytes"].shape == (12, K * bits // 8)
    assert r["centers"].numel() == 12 * math.ceil(K / BS)
    assert torch.allclose(_decodificar(r), r["afinado"]["_Wq"], rtol=0, atol=1e-6)


@pytest.mark.parametrize("act_order", [False, True])
def test_compensar_baja_el_error_de_salida(act_order):
    W, H = _datos(24, 576)
    def err(r):
        D = _decodificar(r) - W
        return float(((D @ H) * D).sum())
    assert err(_forjar(W, H, 4, act_order=act_order)) < 0.8 * err(_forjar(W, H, 4, compensar=False))


def test_la_cola_no_es_peor_que_el_resto():
    """Si el relleno se colara en el centro o en los anillos, el error de la cola subiria (los pesos tienen media no nula)."""
    W, _ = _datos(64, 576)
    D = (_decodificar(_forjar(W, torch.eye(576), 4, compensar=False)) - W).pow(2)
    assert float(D[:, 512:].mean()) < 1.1 * float(D[:, :512].mean())


def test_ancho_multiplo_no_cambia():
    W, H = _datos(12, 512)
    a, b = _forjar(W, H, 4), transmutar_gptq_polar(W, H, bits=4, device="cpu", damp_modo="mediana")
    assert "disposicion" not in a
    for c in ("packed_bytes", "centers", "gravity", "sub_scales"):
        assert torch.equal(a[c], b[c])


def test_sin_pedirlo_sigue_fallando():
    W, H = _datos(4, 576)
    with pytest.raises(ValueError):
        transmutar_gptq_polar(W, H, device="cpu")
    with pytest.raises(ValueError):
        _forjar(W, H, 4, hadamard_group=64)
