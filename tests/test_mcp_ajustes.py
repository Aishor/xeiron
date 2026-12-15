# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""config.json del MCP: prioridad entorno > fichero > defecto, rutas, bools y entradas inválidas."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_server import ajustes


def _f(tmp_path, datos):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(datos), encoding="utf-8")
    return p


def test_aplana_secciones_y_convierte_tipos(tmp_path):
    p = _f(tmp_path, {"_ayuda": "x", "s": {"_n": "y", "XEIRON_CTX": 4096, "XEIRON_PREFIX_CACHE": False,
                                           "XEIRON_VISION": "demanda", "XEIRON_AUTO_LOAD": ""}, "PANEL_PORT": 9000})
    assert ajustes.leer(p) == {"XEIRON_CTX": "4096", "XEIRON_PREFIX_CACHE": "0", "XEIRON_VISION": "demanda",
                               "PANEL_PORT": "9000"}


def test_el_entorno_manda_sobre_el_fichero(tmp_path, monkeypatch):
    monkeypatch.setenv("XEIRON_CTX", "1000")
    monkeypatch.delenv("XEIRON_VISION", raising=False)
    p = _f(tmp_path, {"servidor": {"XEIRON_CTX": 4096, "XEIRON_VISION": "demanda"}})
    puestas = ajustes.aplicar(p)
    assert puestas == {"XEIRON_VISION": "demanda"}
    assert ajustes.os.environ["XEIRON_CTX"] == "1000"
    monkeypatch.delenv("XEIRON_VISION")


def test_rutas_relativas_van_a_la_raiz_y_off_se_respeta(tmp_path):
    r = ajustes.leer(_f(tmp_path, {"XEIRON_AGENTE_LOGS": "logs/x", "XEIRON_AGENTE_MEMORIA": "off"}))
    assert Path(r["XEIRON_AGENTE_LOGS"]) == ajustes.RAIZ / "logs" / "x"
    assert r["XEIRON_AGENTE_MEMORIA"] == "off"


def test_desconocidas_y_valores_compuestos_se_ignoran(tmp_path, capsys):
    r = ajustes.leer(_f(tmp_path, {"HOME": "x", "XEIRON_CTX": [1, 2], "XEIRON_PORT": 8081}))
    assert r == {"XEIRON_PORT": "8081"}
    err = capsys.readouterr()
    assert "HOME" in err.err and err.out == ""          # stdout intacto: es el canal JSON-RPC del MCP


@pytest.mark.parametrize("contenido", ["{no es json", "[1,2]"])
def test_fichero_roto_o_ausente_no_lanza(tmp_path, contenido):
    p = tmp_path / "c.json"
    p.write_text(contenido, encoding="utf-8")
    assert ajustes.leer(p) == {}
    assert ajustes.leer(tmp_path / "no_existe.json") == {}


def test_config_json_del_repo_es_valido_y_solo_trae_claves_conocidas(capsys):
    r = ajustes.leer(ROOT / "mcp_server" / "config.json")
    assert r["XEIRON_VARIANT"] == "mtp-kv4" and r["XEIRON_VISION"] == "off" and r["XEIRON_CTX"] == "81920"
    assert "desconocido" not in capsys.readouterr().err
