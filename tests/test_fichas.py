# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Fichas de modelo con el servidor apagado: mismos datos y mismas cuentas que el servidor, sin torch en el panel. Sin GPU."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mcp_server import ajustes, equipo, fichas, panel_api

CAP = dict(pesos_mb=8379, kv_bytes_token=15800.0, vision=True, vision_mb=976, borrador=True, borrador_mb=1152, calibrado=True, esfuerzo=True)
LISTA = [{"model_id": n, "type": t, "muestreo": [0.0, 1.0], "razona": False, "capacidades": dict(CAP, model_id=n)}
         for n, t in (("muse", "llm"), ("imagen", "diffusion"))]


@pytest.fixture(autouse=True)
def disco(tmp_path, monkeypatch):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"servidor": {"XEIRON_CTX": 32768, "XEIRON_VISION": "auto", "XEIRON_MAX_VRAM_GB": 15.0}}), encoding="utf-8")
    monkeypatch.setattr(ajustes, "FICHERO", cfg)
    for k in ("XEIRON_CTX", "XEIRON_VISION", "XEIRON_VARIANT", "XEIRON_THINKING", "XEIRON_VRAM_RESERVA_MB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(fichas, "MODELOS", tmp_path)
    monkeypatch.setattr(equipo, "gpus", lambda: [{"total_mb": 16303, "usada_mb": 396, "pantalla": False}])
    monkeypatch.setenv("XEIRON_SERVER_URL", "http://127.0.0.1:9")                       # nadie escucha
    return tmp_path


@pytest.fixture
def lista(monkeypatch):
    monkeypatch.setattr(fichas, "modelos", lambda: LISTA)


def test_ver_guardar_y_planificar_sin_servidor(lista, disco):
    f = panel_api.GET["ficha"]({"model_id": "muse"})
    assert f["apagado"] and f["servidor"] == {"ctx": 32768} and f["plan"]["ctx"] == 32768 and f["plan"]["cabe"]
    assert f["admite"]["esfuerzo"] and not f["admite"]["borrador_k"] and f["defecto"]["temperatura"] == 0.0
    f = panel_api.POST["ficha/guardar"]({"model_id": "muse", "ajustes": {"ctx": 8192, "temperatura": 0.5}})
    assert f["plan"]["ctx"] == 8192
    assert json.loads((disco / "fichas_modelos.json").read_text(encoding="utf-8"))["modelos"]["muse"]["ajustes"] == {"ctx": 8192, "temperatura": 0.5}
    assert panel_api.POST["ficha/plan"]({"model_id": "muse", "perfil": "auto", "ajustes": {"ctx": 16384}})["ctx"] == 16384
    assert panel_api.GET["roles"]({})["elegidos"] == {"ligero": None, "pesado": None}
    assert panel_api.POST["roles/guardar"]({"ligero": "muse"})["elegidos"]["ligero"] == "muse"


@pytest.mark.parametrize("d", [{"model_id": "nada"}, {"model_id": "imagen"}, {"model_id": "muse", "ajustes": {"temperatura": 9}}])
def test_errores_claros(lista, d):
    with pytest.raises(panel_api.ErrorPanel):
        panel_api.POST["ficha/guardar"](d)


def test_un_servidor_que_responde_con_error_no_se_confunde_con_apagado(lista, monkeypatch):
    def ocupado(*a):
        raise panel_api.ErrorPanel("el servidor no contesta", 502)
    monkeypatch.setattr(panel_api, "_al_servidor", ocupado)
    monkeypatch.setattr(panel_api, "apagado", lambda url: False)
    with pytest.raises(panel_api.ErrorPanel, match="no contesta"):
        panel_api.GET["ficha"]({"model_id": "muse"})


def test_el_inventario_se_guarda_y_un_fallo_no_se_repite(disco, monkeypatch):
    monkeypatch.setattr(fichas, "CACHE", disco / "c" / "inv.json")
    monkeypatch.setattr(fichas, "_fallo", ())
    veces = []

    def falso(orden, **kw):
        veces.append(kw["env"]["CUDA_VISIBLE_DEVICES"])
        if len(veces) > 1:
            Path(orden[-1]).write_text(json.dumps(LISTA), encoding="utf-8")
        return subprocess.CompletedProcess(orden, 1, b"", b"Traceback\nImportError: x")
    monkeypatch.setattr(subprocess, "run", falso)
    for _ in range(2):
        with pytest.raises(fichas.ErrorFichas, match="ImportError: x"):
            fichas.modelos()
    assert veces == ["-1"]
    (disco / "a").mkdir()
    (disco / "a" / "nuevo.xeiron").write_bytes(b"x")                                    # cambia el disco: se vuelve a leer
    assert fichas.modelos() == LISTA and fichas.modelos() == LISTA and len(veces) == 2


def test_el_panel_sigue_sin_importar_torch():
    r = subprocess.run([sys.executable, "-c", "import sys, mcp_server.fichas; sys.exit('torch' in sys.modules)"], cwd=ROOT)
    assert r.returncode == 0


def test_ajuste_sin_uso_no_se_ensena():
    assert "XEIRON_MAX_VRAM_GB" not in {c["clave"] for s in panel_api.ajustes_leer()["secciones"] for c in s["campos"]}


def test_el_chat_usa_la_temperatura_del_modelo_si_no_se_escribe_otra(monkeypatch):
    monkeypatch.setattr(panel_api, "_al_servidor", lambda r: {"data": [{"id": "m", "meta": {"temperature": 0.0, "max_tokens": 700}}]})
    base = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
    c = panel_api.cuerpo_chat(base)
    assert (c["temperature"], c["max_tokens"]) == (0.0, 700)
    c = panel_api.cuerpo_chat({**base, "temperature": 0.9, "max_tokens": 10})
    assert (c["temperature"], c["max_tokens"]) == (0.9, 10)


def test_la_pagina_de_ajustes_conoce_todas_las_claves():
    js = (ROOT / "mcp_server/panel_web/panel_ia.js").read_text(encoding="utf-8").split("const AJUSTES = [")[1].split("let originales")[0]
    assert not [k for k in panel_api.ESPEC if f"    {k}: [" not in js]


def test_cascade3_lleva_sus_avisos(monkeypatch):
    lista = [{**LISTA[0], "capacidades": {**LISTA[0]["capacidades"], "razona": r}, "model_id": n} for n, r in (("c3", True), ("otro", False))]
    monkeypatch.setattr(fichas, "modelos", lambda: lista)
    assert set(fichas.ficha("c3")["consejos"]) == {"razonamiento", "temperatura", "max_tokens"} and fichas.ficha("otro")["consejos"] == {}


def test_el_chat_deja_pensar_segun_la_ficha(monkeypatch):
    meta = {"thinking": True}
    monkeypatch.setattr(panel_api, "_al_servidor", lambda r: {"data": [{"id": "m", "meta": meta}]})
    base = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
    c = panel_api.cuerpo_chat(base)
    assert "chat_template_kwargs" not in c and c["max_tokens"] == 16384          # con 2048 podría no llegar a responder
    assert panel_api.cuerpo_chat({**base, "max_tokens": 500})["max_tokens"] == 500
    assert panel_api.cuerpo_chat({**base, "razonar": False})["chat_template_kwargs"] == {"enable_thinking": False}
    meta["thinking"] = False
    assert panel_api.cuerpo_chat(base)["max_tokens"] == 2048


def test_opciones_del_motor_1_1_con_un_config_antiguo(disco, monkeypatch):
    claves = lambda: {c["clave"] for s in panel_api.ajustes_leer()["secciones"] for c in s["campos"]}
    monkeypatch.setattr(fichas.perfiles, "motor_con_enrejado", lambda: False)
    assert not set(panel_api._MOTOR_11) & claves()                               # con el motor anterior no harían nada
    monkeypatch.setattr(fichas.perfiles, "motor_con_enrejado", lambda: True)
    monkeypatch.setattr(panel_api, "DATOS", disco / "datos")
    assert set(panel_api._MOTOR_11) <= claves()
    r = panel_api.ajustes_guardar({"cambios": {"XEIRON_KV_DTYPE": "enr4", "XEIRON_PREFIJO_RAM_GB": "1.5", "XEIRON_REPETICION": False}})
    assert r["servidor"] and not r["programas"]
    d = ajustes.leer()
    assert (d["XEIRON_KV_DTYPE"], d["XEIRON_PREFIJO_RAM_GB"], d["XEIRON_REPETICION"], d["XEIRON_CTX"]) == ("enr4", "1.5", "0", "32768")
    panel_api.ajustes_guardar({"cambios": {"XEIRON_KV_DTYPE": ""}})
    assert "XEIRON_KV_DTYPE" not in ajustes.leer()
