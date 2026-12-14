# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Pruebas de la sección de memoria del panel (mcp_server/panel.py): funciones y rutas HTTP, sin servidor XEIRON."""
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib import error, request

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mcp_server import panel  # noqa: E402
from mcp_server.memoria import MemoriaAgente  # noqa: E402


@pytest.fixture
def mem(tmp_path, monkeypatch):
    monkeypatch.delenv("XEIRON_AGENTE_MEMORIA", raising=False)
    monkeypatch.setattr(panel._memoria, "DIR_MEMORIA", tmp_path / "mem")
    return MemoriaAgente(tmp_path / "mem")


@pytest.fixture
def url(mem):
    panel.Manejador.estado = None                     # las rutas de memoria no usan el estado
    srv = ThreadingHTTPServer(("127.0.0.1", 0), panel.Manejador)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url, ruta):
    try:
        with request.urlopen(url + ruta, timeout=5) as r:
            return r.status, json.loads(r.read())
    except error.HTTPError as e:
        return e.code, json.loads(e.read())


def post(url, ruta, datos, tipo="application/json"):
    req = request.Request(url + ruta, data=json.dumps(datos).encode(), headers={"Content-Type": tipo}, method="POST")
    try:
        with request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_estado_vacio_y_con_recuerdos(mem, url):
    codigo, datos = get(url, "/api/memoria")
    assert codigo == 200 and datos["activa"] and datos["recuerdos"] == [] and datos["indice_usado"] == 0
    mem.recordar("Trampa uno", "una descripcion", "error", "texto del recuerdo")
    datos = get(url, "/api/memoria")[1]
    assert [r["nombre"] for r in datos["recuerdos"]] == ["Trampa uno"]
    assert 0 < datos["indice_usado"] <= datos["indice_max"]


def test_leer_un_recuerdo_y_uno_inexistente(mem, url):
    mem.recordar("Trampa uno", "d", "error", "texto del recuerdo")
    assert "texto del recuerdo" in get(url, "/api/memoria?nombre=trampa-uno")[1]["texto"]
    assert get(url, "/api/memoria?nombre=no-existe")[0] == 404


def test_leer_no_sale_de_la_carpeta(mem, url, tmp_path):
    (tmp_path / "secreto.md").write_text("no debe verse", encoding="utf-8")
    codigo, datos = get(url, "/api/memoria?nombre=..%2Fsecreto")
    assert "no debe verse" not in json.dumps(datos)


def test_olvidar_borra_archivo_e_indice(mem, url):
    mem.recordar("Viejo", "d", "proyecto", "t")
    codigo, datos = post(url, "/api/memoria/olvidar", {"nombre": "viejo"})
    assert codigo == 200 and datos["archivo"] == "viejo.md"
    assert mem.listar() == [] and mem.indice_texto() == ""


def test_olvidar_inexistente_da_400(mem, url):
    assert post(url, "/api/memoria/olvidar", {"nombre": "nada"})[0] == 400
    assert post(url, "/api/memoria/olvidar", {})[0] == 400


def test_olvidar_exige_json(mem, url):
    mem.recordar("Viejo", "d", "proyecto", "t")
    assert post(url, "/api/memoria/olvidar", {"nombre": "viejo"}, tipo="text/plain")[0] == 415
    assert len(mem.listar()) == 1


def test_memoria_desactivada(mem, url, monkeypatch):
    monkeypatch.setenv("XEIRON_AGENTE_MEMORIA", "off")
    assert get(url, "/api/memoria")[1] == {"activa": False, "recuerdos": []}
    assert post(url, "/api/memoria/olvidar", {"nombre": "x"})[0] == 400
