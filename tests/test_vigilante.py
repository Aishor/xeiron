# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Vigilante del motor: la atención que enseña el panel es la que calcula el modelo. Modelos diminutos en CPU."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
transformers = pytest.importorskip("transformers")
from transformers.cache_utils import StaticCache  # noqa: E402

from nucleo.transformer.server.vigilante import Vigilante  # noqa: E402

CTX = 32


def _qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
                                        num_key_value_heads=2, head_dim=8, attn_implementation="eager"))


def _qwen35():
    m = pytest.importorskip("transformers.models.qwen3_5")
    cfg = m.Qwen3_5TextConfig(vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=4,
                              num_key_value_heads=2, head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                              linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"] * 2, attn_implementation="eager")
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mod
    with pytest.MonkeyPatch.context() as mp:            # los kernels de `fla`, si está instalada, solo van en GPU
        for f in ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule", "FusedRMSNormGated"):
            mp.setattr(mod, f, None, raising=False)
        return m.Qwen3_5ForCausalLM(cfg)


def _muse():
    m = pytest.importorskip("transformers.models.muse_glimmer")
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel
    cfg = m.MuseGlimmerTextConfig(vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=4,
                                  num_key_value_heads=2, head_dim=8, attn_implementation="eager")
    return MuseGlimmerTextModel(cfg)


@pytest.mark.parametrize("crear", [_qwen3, _qwen35, _muse])
def test_los_pesos_coinciden_con_los_del_modelo(crear):
    torch.manual_seed(0)
    modelo = crear().eval()
    cache = StaticCache(config=modelo.config, max_cache_len=CTX)
    dec = SimpleNamespace(cache=cache, pos=torch.zeros(1, dtype=torch.long), max_len=CTX, trozo=8)
    v = Vigilante(modelo, dec, con_atencion=True)
    ids = torch.randint(0, 50, (1, 12))
    v.empezar(ids[0].tolist())
    v.vigilar(None, cada=1)
    nombre = "past_key_values"
    with torch.no_grad():
        for a in (0, 8):
            modelo(input_ids=ids[:, a:a + 8], position_ids=torch.arange(a, min(a + 8, 12))[None], use_cache=True, **{nombre: cache})
        v.al_token(7)
        dec.pos.fill_(12)
        s = modelo(input_ids=torch.tensor([[7]]), position_ids=torch.tensor([[12]]), use_cache=True, output_attentions=True, **{nombre: cache})
        v.al_token(9)
    assert v.error_atencion == ""
    capas = v.capas_atencion()
    reales = [a for a in s.attentions if a is not None]
    assert len(reales) == len(capas) > 0
    for i, real in zip(capas, reales):
        A, pos = v.pesos_atencion(i, 12)
        assert torch.allclose(A, real[0, :, 0, :13].float(), atol=1e-4), i
    m = v.momentos[-1]
    assert m["posicion"] == 12 and len(m["mapa"]) == len(capas) and len(m["mapa"][0]) == 13
    assert all(abs(sum(f) - 1) < 1e-2 for f in m["mapa"])
    assert m["principales"][0]["peso"] >= m["principales"][1]["peso"]
    v.vigilar(capas[0], cada=1)
    with torch.no_grad():
        assert len(v._momento()["filas"]) == 4                      # una fila por cabeza
        assert v._momento() is None                                 # misma posición (varios tokens MTP): no se repite
    n = len(v.momentos)
    v.vigilar(None)                                                 # automático: tras una captura, descansa
    v._descanso_hasta = float("inf")
    v.al_token(3)
    assert len(v.momentos) == n
    v._descanso_hasta = 0.0
    v.al_token(3)
    assert len(v.momentos) == n + 1 and v._descanso_hasta > 0
    t1 = v.momentos[-2]["t"]                                        # al panel solo viajan los momentos nuevos
    assert len(v.estado(True, t1)["atencion"]["momentos"]) == 1 and v.estado()["atencion"]["momentos"] == []
    v._atencion_hasta = 0.0
    v.vigilar(None, atencion=False)                                 # la vista del motor no enciende la atención
    assert not v.atencion()["mirando"] and v._mira_hasta > 0
    t = v.trozos()
    assert [(x["desde"], x["n"]) for x in t["lista"]] == [(0, 8), (8, 4)] and t["prompt"] == 12 and t["generados"] == 4
    assert len(v.secciones()) == len(v.capas) and min(v.secciones()) >= 0
    v.quitar()
    assert not v._hooks and not modelo._forward_pre_hooks


def test_cache_a_4_bits_del_27b():
    """Las claves guardadas rotadas y a 4 bits dan (casi) la misma atención que las densas."""
    from nucleo.transformer.Code_Cpp.kv_q4 import CacheKVq4
    from nucleo.transformer.tools.kv4_modelo import _LM_NIVEL
    torch.manual_seed(1)
    c = CacheKVq4(1, 2, CTX, "cpu", grupo=2, bloques=1)
    LM = torch.tensor(_LM_NIVEL)
    K = torch.randn(2, 20, 256)
    R = K @ c.H.float()
    esc = R.pow(2).mean(-1).sqrt()
    cod = (R / esc[..., None])[..., None].sub(LM).abs().argmin(-1).to(torch.uint8)
    c.kc[0, :, :20] = cod[..., ::2] | (cod[..., 1::2] << 4)
    c.ks[0, :, :20] = esc
    v = Vigilante.__new__(Vigilante)
    v.decoder = SimpleNamespace(rt=SimpleNamespace(cache=c, slot={0: 0}, LM=LM, H=c.H, max_len=CTX))
    v.capas = [SimpleNamespace(self_attn=SimpleNamespace(scaling=1 / 16))]
    q = torch.randn(4, 256)
    v._consulta = lambda i: q
    A, pos = v.pesos_atencion(0, 19)
    exacta = torch.softmax(torch.einsum("kgd,knd->kgn", q.view(2, 2, 256), K).reshape(4, 20) / 16, -1)
    assert pos.tolist() == list(range(20)) and (A - exacta).abs().max() < 0.05


def test_anillo_solo_ve_la_ventana():
    from nucleo.transformer.tools.cache_anillo import CapaAnillo
    capa = CapaAnillo(4, tam=6)
    x = torch.randn(1, 2, 11, 8)
    for t in range(11):
        capa.update(x[:, :, t:t + 1], x[:, :, t:t + 1])
    v = Vigilante.__new__(Vigilante)
    v.decoder = SimpleNamespace(cache=SimpleNamespace(layers=[capa]))
    leer, pos, rot = v._claves(0, 10)
    vistas = sorted(p for p in pos.tolist() if p >= 0)
    assert vistas == [7, 8, 9, 10] and not rot
    for hueco, p in enumerate(pos.tolist()):
        if p >= 0:
            assert torch.equal(leer(hueco, hueco + 1)[:, 0], x[0, :, p])


def test_memoria_y_kv_por_seccion():
    modelo = _qwen3().eval()
    dec = SimpleNamespace(cache=StaticCache(config=modelo.config, max_cache_len=CTX), max_len=CTX, trozo=8)
    v = Vigilante(modelo, dec)
    ids = torch.randint(0, 50, (1, 8))
    v.empezar(ids[0].tolist())
    with torch.no_grad():
        modelo(input_ids=ids, past_key_values=dec.cache, use_cache=True)
    m, k = v.memoria(), v.kv()
    total = sum(p.numel() * p.element_size() for p in {id(p): p for p in list(modelo.parameters()) + list(modelo.buffers())}.values())
    assert abs(m["ram_mb"] + m["vram_mb"] - total / 2 ** 20) < 0.2
    assert len(m["capas"]) == 3 and all(32 <= c["bits"] < 34 for c in m["capas"])
    assert k["tokens"] == 8 and all(c["capacidad"] == CTX and c["tokens"] == 8 for c in k["capas"])
    assert abs(sum(c["usado_mb"] for c in k["capas"]) - sum(c["mb"] for c in k["capas"]) / 4) < 0.02
    assert v.estado()["atencion"]["activa"] is False
