# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""transmutar_gptq_polar_flujo: anchos no multiplos del bloque (vision). El peso decodificado por el motor debe ser el del codificador,
y la compensacion debe bajar el error de salida frente a no compensar."""
import pytest
import torch

from nucleo.transformer.tools.codec_afinado import _hadamard_para_ancho, transmutar_gptq_polar, transmutar_gptq_polar_flujo

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita CUDA")


def _datos(M, K):
    g = torch.Generator().manual_seed(0)
    X = torch.randn(4 * K, K // 8, generator=g) @ torch.randn(K // 8, K, generator=g) + 0.3 * torch.randn(4 * K, K, generator=g)
    return torch.randn(M, K, generator=g) * 0.02 + 0.001, X.T @ X / X.shape[0], X


def _capa(r):
    from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar
    M, K = r["shape"]
    return LinearCliffordPolar(in_features=K, out_features=M, packed_bytes=r["packed_bytes"], centers=r["centers"], gravity=r["gravity"],
                               block_size=256, bits=r["bits"], quant_fmt=r["tipo"], pad_len=r["pad_len"], sub_scales=r["sub_scales"],
                               hadamard_group=r["hadamard_group"]).to("cuda:0")


def test_hadamard_para_ancho():
    assert [_hadamard_para_ancho(k, 64) for k in (1152, 4304, 4608, 12)] == [64, 16, 64, 0]


@pytest.mark.parametrize("bits", [3, 4, 6, 8])
@pytest.mark.parametrize("forma", [(130, 1152), (37, 4304)])      # la segunda deja relleno al final
def test_decodifica_lo_codificado_y_compensa(bits, forma, monkeypatch):
    monkeypatch.setenv("XEIRON_GPTQ_DEBUG", "1")
    W, H, X = _datos(*forma)
    r = transmutar_gptq_polar_flujo(W, H, bits=bits, hadamard_group=64)
    capa = _capa(r)
    rec, esperado = capa.reconstruir_peso().float(), r["afinado"]["_Wq"]
    assert torch.allclose(rec, esperado, rtol=0, atol=float(esperado.abs().max()) / 128)   # salida del motor en bf16
    x = X[:512].cuda().bfloat16()
    ref = x.float() @ W.cuda().T
    err = lambda c: float((c(x).float() - ref).pow(2).mean())
    sin = _capa(transmutar_gptq_polar_flujo(W, H, bits=bits, hadamard_group=64, compensar=False))
    if bits <= 6:   # a 8b el suelo lo pone el bf16 del motor
        assert err(capa) < 0.8 * err(sin)


def test_ancho_alineado_da_lo_mismo_que_el_codificador_de_siempre(monkeypatch):
    monkeypatch.setenv("XEIRON_GPTQ_DEBUG", "1")
    W, H, _ = _datos(40, 1024)
    a = transmutar_gptq_polar(W, H, bits=4, act_order=True, hadamard_group=64)
    b = transmutar_gptq_polar_flujo(W, H, bits=4, act_order=True, hadamard_group=64)
    for c in ("centers", "gravity", "sub_scales"):
        assert torch.equal(a[c], b[c])
    assert abs(a["sqnr_db"] - b["sqnr_db"]) < 0.02
    assert (a["packed_bytes"] == b["packed_bytes"]).float().mean() > 0.97   # empates de coma flotante (kernel Triton frente a bucle)
