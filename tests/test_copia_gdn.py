# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Ronda de copia en Qwen (prompt lookup): 8 tokens de una vez por el GatedDeltaNet y rechazo de cualquiera de ellos. Necesita GPU."""
import pytest
import torch

pytest.importorskip("transformers.models.qwen3_5")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")


@pytest.fixture(scope="module")
def capa():
    from transformers import StaticCache
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    from nucleo.transformer import fusion_qwen3_5 as fq
    c = Qwen3_5TextConfig(hidden_size=512, intermediate_size=512, num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2, head_dim=64, vocab_size=128,
                          layer_types=["linear_attention", "full_attention"], linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=64, linear_value_head_dim=64)
    torch.manual_seed(0)
    m = Qwen3_5GatedDeltaNet(c, 0).to("cuda", torch.bfloat16)
    m.A_log.data = m.A_log.data.float() if hasattr(m, "A_log") else None
    fq.activar(forzar=True)
    yield fq, m, lambda: StaticCache(config=c, max_cache_len=64)
    fq.desactivar()


def estado(cache):
    return cache.layers[0].recurrent_states[0], cache.layers[0].conv_states[0]


def test_ocho_de_golpe_y_rechazos(capa, monkeypatch):
    fq, m, nueva = capa
    if not hasattr(m, "chunk_gated_delta_rule") and not hasattr(m, "torch_chunk_gated_delta_rule"):
        pytest.skip("version de transformers sin las reglas que usa el MTP")
    x0, x = (torch.randn(1, n, 512, device="cuda", dtype=torch.bfloat16) for n in (6, 8))
    with torch.no_grad():
        c1, c8 = nueva(), nueva()
        for c in (c1, c8):
            m(x0, cache_params=c)
        pasos, salida = [], []
        for i in range(8):
            salida.append(m(x[:, i:i + 1], cache_params=c1))
            pasos.append([t.clone() for t in estado(c1)])
        antes = [t.clone() for t in estado(c8)]
        monkeypatch.setattr(fq, "MAX_T_GDN", 8)
        m._rec_ini, m._rehacer = torch.empty_like(antes[0]), None
        y = m(x, cache_params=c8)
        assert m._rehacer is not None and torch.isfinite(y).all()
        ref = torch.cat(salida, 1).float()
        assert (y.float() - ref).norm() / ref.norm() < 1e-2                          # bf16: multiplicar 1 u 8 filas redondea distinto
        assert torch.equal(m._rec_ini, antes[0])
        for n in (8, 3, 1, 7, 5, 2, 6, 4):                                           # en cualquier orden: siempre parte del estado inicial
            if n < 8:
                fq.rehacer_gdn(m, c8.layers[0], n)
            for a, b in zip(estado(c8), pasos[n - 1]):
                assert (a.float() - b.float()).norm() / b.float().norm() < 1e-2, n


def test_la_capa_anotada_no_sobrevive_al_modelo():
    """Al descargar Qwen, la ultima capa ejecutada no puede quedarse en la VRAM (transformers >= 5.25)."""
    import gc
    from nucleo.transformer.tools import decode_mtp
    capa = torch.nn.Linear(2, 2)
    decode_mtp._anotar_capa(capa, None)
    assert decode_mtp._capa_gdn[0]() is capa
    del capa
    gc.collect()
    assert decode_mtp._capa_gdn[0]() is None
