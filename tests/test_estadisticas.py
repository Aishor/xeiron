# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Estadísticas de uso: guardado, resumen, apagado y registro de las herramientas MCP. Sin GPU."""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp_server import estadisticas as est


@pytest.fixture(autouse=True)
def bd(tmp_path, monkeypatch):
    monkeypatch.setattr(est, "FICHERO", tmp_path / "e.db")


def test_guarda_sin_duplicar_y_resume():
    est.registrar("xeiron_tarea", ms=2000, modelo="m")
    est.registrar("xeiron_tarea", ok=False)
    pet = {"t": time.time(), "model_id": "m", "prompt_tokens": 10, "generated_tokens": 5, "tok_per_sec": 80}
    assert est.guardar_peticiones([pet, "basura", {}]) == 1
    assert est.guardar_peticiones([pet]) == 0
    r = est.resumen(1)
    assert r["total"] == {"usos": 2, "peticiones": 1, "prompt": 10, "generados": 5}
    assert r["usos"][0]["veces"] == 2 and r["usos"][0]["errores"] == 1
    assert r["por_dia"][0]["usos"] == 2 and r["modelos"][0]["tok_s_medio"] == 80
    assert est.csv_texto("usos").startswith("t,origen,accion")
    with pytest.raises(ValueError):
        est.csv_texto("usos; drop table usos")


def test_off_no_escribe(monkeypatch):
    monkeypatch.setenv("XEIRON_ESTADISTICAS", "off")
    est.registrar("x")
    assert not est.FICHERO.exists()


def test_las_herramientas_mcp_se_cuentan_sin_contenido():
    server = pytest.importorskip("mcp_server.server")
    server.xeiron_agente_estado("no-existe")
    u = est.resumen(1)["usos"]
    assert u[0]["accion"] == "xeiron_agente_estado" and u[0]["errores"] == 1
    assert "no-existe" not in est.csv_texto("usos")
