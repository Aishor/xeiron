# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Entrada de imagenes del servidor (vision_runtime.py): posiciones 3D, ids por contenido, ganchos y mensajes. Sin GPU ni pesos."""
import base64
import io
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn

from nucleo.transformer import vision_runtime as vr
from nucleo.transformer.server import api_openai as api

PAD = 248056


def _png(color, tam=(64, 64), modo="RGB"):
    b = io.BytesIO()
    Image.new(modo, tam, color).save(b, "PNG")
    return b.getvalue()


def _vision(max_len=512, D=8):
    from transformers import Qwen2VLImageProcessor
    v = vr.VisionQwen35.__new__(vr.VisionQwen35)
    emb = nn.Embedding(300_000, D)

    class Rot(nn.Module):
        def forward(self, x, p):
            return p, x
    v.m = SimpleNamespace(get_input_embeddings=lambda: emb, model=SimpleNamespace(rotary_emb=Rot()))
    v.parche, v.fusion, v.factor, v.min_px, v.max_px, v.id_imagen = 16, 2, 32, 65536, 1024 * 1024, PAD
    v.proc = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2, image_mean=[.5] * 3, image_std=[.5] * 3, do_resize=False)
    v.modo, v.dev, v.max_len, v._vec, v._en_uso, v._lineal = "residente", torch.device("cpu"), max_len, vr.OrderedDict(), set(), True
    v.tabla = torch.arange(max_len + 64).expand(3, -1).contiguous()
    v.torre = SimpleNamespace(visual=lambda px, grid_thw: SimpleNamespace(
        pooler_output=torch.arange(int(grid_thw.prod()) // 4).float().view(-1, 1).expand(-1, D) + 100))
    v._instalar()
    return v, emb


def test_posiciones_iguales_a_transformers():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    falso = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
    falso.get_vision_position_ids = lambda *x, **k: Qwen3_5Model.get_vision_position_ids(falso, *x, **k)
    grids, ids, tramos = [(1, 8, 12), (1, 20, 6)], [], []
    ids += [5] * 7
    for g in grids:
        tramos.append((len(ids), *g))
        ids += [PAD] * (g[1] * g[2] // 4) + [6] * 5
    t = torch.tensor([ids])
    ref, delta = Qwen3_5Model.get_rope_index(falso, t, (t == PAD).long(), image_grid_thw=torch.tensor(grids))
    pos, desfase = vr.posiciones_3d(len(ids), tramos, 2)
    assert torch.equal(pos, ref[:, 0]) and desfase == int(delta)


@pytest.mark.parametrize("h,w", [(1080, 1920), (50, 50), (333, 2000), (4000, 3000)])
def test_medida_igual_a_transformers(h, w):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    assert vr.medida_ajustada(h, w, 32, 65536, 1024 * 1024) == tuple(smart_resize(h, w, 32, 65536, 1024 * 1024))


def test_ids_por_contenido_y_embeddings():
    v, emb = _vision()
    a, a2, b = v.preparar(_png("red")), v.preparar(_png("red")), v.preparar(_png("blue", (64, 256)))
    assert a.huella == a2.huella != b.huella and a.n_tokens == 64
    ids, pos, desf = v.expandir([1, PAD, 2, PAD, 3], [a, b])
    assert len(ids) == 3 + a.n_tokens + b.n_tokens == pos.shape[1] and max(ids) < 2 ** 62
    v.activar([a, b], pos, desf)
    t = torch.tensor([ids])
    out = emb(t)
    assert torch.equal(out[0, 0], emb.weight[1]) and torch.equal(out[0, -1], emb.weight[3])
    assert out[0, 1, 0] == 100 and out[0, a.n_tokens, 0] == 100 + a.n_tokens - 1 and out[0, a.n_tokens + 2, 0] == 100
    corte = emb(t[:, 10:11])                                  # un trozo que empieza (y acaba) dentro de la imagen
    assert corte.shape[1] == 1 and corte[0, 0, 0] == 109


def test_rotary_traduce_y_vuelve_a_la_identidad():
    v, _ = _vision()
    rot, lin = v.m.model.rotary_emb, torch.arange(0, 100).view(1, -1)
    assert torch.equal(rot(None, lin)[0], lin.expand(3, 1, -1))
    a = v.preparar(_png("red"))
    ids, pos, desf = v.expandir([1, PAD, 2], [a])
    v.activar([a], pos, desf)
    n = len(ids)
    assert torch.equal(rot(None, torch.arange(n).view(1, 1, -1).expand(3, 1, -1))[0][:, 0], pos)
    assert rot(None, torch.tensor([[n + 4]]))[0].flatten().tolist() == [n + 4 + desf] * 3
    v.activar([], None, 0)
    assert torch.equal(rot(None, lin)[0], lin.expand(3, 1, -1))


def test_errores_de_imagen():
    v, _ = _vision()
    for malo in ("http://example.com/a.png", "file:///c/a.png", "data:image/png,abc", "data:image/png;base64,@@@", ""):
        with pytest.raises(vr.ErrorImagen):
            vr.decodificar_base64(malo)
    with pytest.raises(vr.ErrorImagen):
        v.preparar(b"no es una imagen")
    with pytest.raises(vr.ErrorImagen):
        v.expandir([1, PAD], [])
    assert v.preparar(_png((255, 0, 0, 0), modo="RGBA")).huella == v.preparar(_png("white")).huella    # transparente = blanco


def test_mensajes_con_y_sin_vision():
    url = "data:image/png;base64," + base64.b64encode(_png("red")).decode()
    msgs = [api.ChatMessage(role="user", content=[{"type": "text", "text": "que es <|image_pad|>?"}, {"type": "image_url", "image_url": {"url": url}}])]
    con = api._normalizar_mensajes(msgs, vision=True)[0]["content"]
    assert [p["type"] for p in con] == ["text", "image"] and con[1]["image"] == _png("red") and "<|image_pad|>" not in con[0]["text"]
    sin = api._normalizar_mensajes(msgs)[0]["content"]
    assert isinstance(sin, str) and "imagen omitida" in sin
    assert api._normalizar_mensajes([api.ChatMessage(role="user", content="hola")], vision=True)[0]["content"] == "hola"


def test_necesita_recarga(tmp_path, monkeypatch):
    from nucleo.transformer.server.model_manager import LoadedModel, ModelInfo, ModelManager
    from nucleo.transformer.server.config import ServerConfig
    from nucleo.transformer.server.perfiles import Fichas, de_peticion
    monkeypatch.delenv("XEIRON_VARIANT", raising=False)
    monkeypatch.delenv("XEIRON_VISION", raising=False)
    g = ModelManager.__new__(ModelManager)
    g.config, g.fichas = ServerConfig(variante="mtp-kv4", vision="off", ctx=8192), Fichas(tmp_path / "f.json")
    info = ModelInfo("m", tmp_path / "m.xeiron")
    g.registry, g.loaded = {"m": info}, {"m": LoadedModel(info, None, None, None, pedido=de_peticion("mtp-kv4", None, 8192))}
    assert not g.necesita_recarga("m") and not g.necesita_recarga("m", variante="mtp-kv4")
    assert g.necesita_recarga("m", vision="demanda") and g.necesita_recarga("m", variante="kv4") and g.necesita_recarga("m", ctx=4096)
