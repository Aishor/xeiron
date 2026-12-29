# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""MCP: carga con variant/vision/ctx, MTP/visión en el listado e imágenes en base64. Servidor simulado: sin GPU."""
import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

from mcp_server import server as srv

META = {"Qwen3.8-27B-A3-S": {"has_mtp": True, "has_vision": True, "loaded": True, "variant": "mtp-kv4",
                             "vision": "off", "context_window": 81920},
        "Qwen3-4B": {"has_mtp": False, "has_vision": False, "loaded": False}}


@pytest.fixture
def falso(monkeypatch):
    """Registra los POST y devuelve respuestas fijas; el servidor se da por arrancado."""
    llamadas = []
    respuestas = {}

    def post(endpoint, data):
        llamadas.append((endpoint, data))
        return respuestas.get(endpoint, {"choices": [{"message": {"content": "ok"}}], "usage": {}})

    def get(endpoint):
        if endpoint == "/v1/models":
            return {"data": [{"id": k, "meta": v} for k, v in META.items()]}
        if endpoint == "/xeiron/models":
            return {"models": [{"model_id": k, "type": "llm", "bits_per_weight": 3.8, "sqnr_db_avg": 17.5,
                                "file_size_gb": 11.78, "loaded": v["loaded"]} for k, v in META.items()]}
        return {"error": "no"}

    monkeypatch.setattr(srv, "_xeiron_post", post)
    monkeypatch.setattr(srv, "_xeiron_get", get)
    monkeypatch.setattr(srv, "_asegurar_servidor", lambda: None)
    return llamadas, respuestas


def test_load_sin_opciones_manda_solo_el_modelo(falso):
    llamadas, resp = falso
    resp["/xeiron/load"] = {"model_id": "m", "vram_mb": 100.0, "variant": "mtp-kv4", "vision": "off", "ctx": 81920}
    out = srv.xeiron_load_model("m")
    assert llamadas == [("/xeiron/load", {"model_id": "m"})]
    assert "variante: mtp-kv4" in out and "visión: off" in out and "ctx: 81920" in out


def test_load_pasa_variant_vision_y_ctx(falso):
    llamadas, resp = falso
    resp["/xeiron/load"] = {"model_id": "m", "vram_mb": 1.0, "variant": "kv4", "vision": "demanda", "ctx": 8192}
    out = srv.xeiron_load_model("m", variant="kv4", vision="demanda", ctx=8192)
    assert llamadas[0][1] == {"model_id": "m", "variant": "kv4", "vision": "demanda", "ctx": 8192}
    assert "visión: demanda" in out


def test_load_pasa_las_opciones_del_motor_nuevo(falso):
    llamadas, resp = falso
    resp["/xeiron/load"] = {"model_id": "m", "vram_mb": 1.0, "cache_kv": "enr4"}
    out = srv.xeiron_load_model("m", borrador="si", cache_kv="enr4", borrador_k=3)
    assert llamadas[0][1] == {"model_id": "m", "draft": "si", "settings": {"cache_kv": "enr4", "borrador_k": 3}}
    assert "caché: enr4" in out


def test_load_reinicia_si_el_modelo_pide_otro_entorno(falso, monkeypatch):
    llamadas, resp = falso
    resp["/xeiron/load"] = {"error": "HTTP 400: q necesita otra versión de transformers: ..."}
    def reinicia(modelo):
        resp["/xeiron/load"] = {"model_id": "q", "vram_mb": 1.0, "ctx": 65536}
        llamadas.append(("reinicio", modelo))
    monkeypatch.setattr(srv, "_reiniciar_con", reinicia)
    assert "Cargado q" in srv.xeiron_load_model("q", borrador_k=3)
    assert [x[0] for x in llamadas] == ["/xeiron/load", "reinicio", "/xeiron/load"] and llamadas[0] == llamadas[2]
    resp["/xeiron/load"] = {"error": "HTTP 400: q necesita otra versión de transformers: ..."}
    monkeypatch.setattr(srv, "_reiniciar_con", lambda m: "está respondiendo")
    assert srv.xeiron_load_model("q") == "Error: está respondiendo"


@pytest.mark.parametrize("codigo,pista", [("409", "generando"), ("400", "no válido")])
def test_load_explica_409_y_400(falso, codigo, pista):
    _, resp = falso
    resp["/xeiron/load"] = {"error": f"HTTP {codigo}: x"}
    out = srv.xeiron_load_model("m", vision="raro")
    assert out.startswith("Error:") and pista in out


def test_list_models_muestra_mtp_vision_y_lo_activo(falso):
    out = srv.xeiron_list_models()
    assert "trae MTP+visión" in out and "activo: mtp-kv4, visión off, ctx 81920" in out
    assert "solo texto" in out


def test_imagen_va_en_base64_como_image_url(falso, tmp_path):
    llamadas, _ = falso
    f = tmp_path / "a.png"
    f.write_bytes(b"\x89PNG-falso")
    srv.xeiron_chat("Qwen3.8-27B-A3-S", "¿qué ves?", imagenes=[str(f)])
    contenido = llamadas[0][1]["messages"][1]["content"]
    assert contenido[0] == {"type": "text", "text": "¿qué ves?"}
    url = contenido[1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == b"\x89PNG-falso"


def test_sin_imagenes_el_contenido_sigue_siendo_texto(falso):
    llamadas, _ = falso
    srv.xeiron_chat("m", "hola")
    assert llamadas[0][1]["messages"][1]["content"] == "hola"


def test_aviso_si_la_vision_esta_apagada(falso, tmp_path):
    f = tmp_path / "a.jpg"
    f.write_bytes(b"x")
    assert "visión 'off'" in srv.xeiron_chat("Qwen3.8-27B-A3-S", "mira", imagenes=[str(f)])


@pytest.mark.parametrize("nombre,pista", [("a.tiff", "no admitido"), (".env.png", "credenciales")])
def test_imagen_rechazada_sin_llamar_al_servidor(falso, tmp_path, nombre, pista):
    llamadas, _ = falso
    f = tmp_path / nombre
    f.write_bytes(b"x")
    assert pista in srv.xeiron_chat("m", "x", imagenes=[str(f)])
    assert llamadas == []


def test_imagen_inexistente_y_demasiadas(falso, tmp_path):
    llamadas, _ = falso
    assert "no se pudo leer" in srv.xeiron_chat("m", "x", imagenes=[str(tmp_path / "no.png")])
    assert "máximo es 32" in srv.xeiron_chat("m", "x", imagenes=["a.png"] * 33)
    assert llamadas == []


def test_chat_razonar_va_por_peticion_y_no_devuelve_el_razonamiento(falso):
    llamadas, resp = falso
    resp["/v1/chat/completions"] = {"choices": [{"message": {"content": "pienso\n</think>\n\n4"}}], "usage": {}}
    out = srv.xeiron_chat("m", "2+2", razonar=True)
    cuerpo = llamadas[0][1]
    assert cuerpo["chat_template_kwargs"] == {"enable_thinking": True} and cuerpo["max_tokens"] == 16384
    assert out.startswith("4") and "pienso" not in out


def test_chat_sin_indicar_razonar_deja_el_defecto_del_servidor(falso):
    llamadas, _ = falso
    srv.xeiron_chat("m", "hola")
    assert "chat_template_kwargs" not in llamadas[0][1] and llamadas[0][1]["max_tokens"] == 512


def test_razonamiento_que_cita_el_cierre_no_corta_la_respuesta(falso):
    _, resp = falso
    texto = 'el codigo hace partition("</think>") y sigo\n</think>\n\nla respuesta cita </think> tal cual'
    resp["/v1/chat/completions"] = {"choices": [{"message": {"content": texto}}], "usage": {}}
    assert srv.xeiron_chat("m", "x", razonar=True).startswith("la respuesta cita </think> tal cual")
    assert srv.xeiron_chat("m", "x", razonar=False).startswith("el codigo hace")   # sin pensar no se toca


def test_listar_arranca_el_servidor_y_explica_si_no_puede(falso, monkeypatch):
    arranques = []
    monkeypatch.setattr(srv, "_asegurar_servidor", lambda: arranques.append(1))
    assert "Modelos XEIRON" in srv.xeiron_list_models() and arranques == [1]
    monkeypatch.setattr(srv, "_asegurar_servidor", lambda: "la GPU está ocupada")
    assert srv.xeiron_list_models() == "Error: la GPU está ocupada"


@pytest.mark.parametrize("razonar", [None, True])
def test_razonamiento_aparte_no_se_confunde_con_la_respuesta(falso, razonar):
    _, resp = falso
    def pon(contenido, fin):
        resp["/v1/chat/completions"] = {"choices": [{"message": {"content": contenido, "reasoning_content": "pienso"}, "finish_reason": fin}], "usage": {}}
    pon("a medias", "length")
    assert srv.xeiron_chat("m", "x", razonar=razonar).startswith("a medias")      # cortada, pero lo escrito vale
    pon(None, "length")
    assert "razonamiento agotó" in srv.xeiron_chat("m", "x", razonar=razonar)


def test_temperatura_la_pedida_la_del_modelo_o_la_de_siempre(falso, monkeypatch, tmp_path):
    llamadas, _ = falso
    monkeypatch.setitem(META, "Cascade", {"loaded": True, "temperature": 1.0})
    f = tmp_path / "a.txt"
    f.write_text("hola", encoding="utf-8")
    srv.xeiron_chat("Cascade", "x"); srv.xeiron_chat("Cascade", "x", temperature=0.0); srv.xeiron_chat("Qwen3-4B", "x")
    srv.xeiron_tarea("resume", [str(f)], model="Cascade"); srv.xeiron_tarea("resume", [str(f)], model="Qwen3-4B")
    assert [d["temperature"] for r, d in llamadas if r == "/v1/chat/completions"] == [1.0, 0.0, 0.7, 1.0, 0.2]
