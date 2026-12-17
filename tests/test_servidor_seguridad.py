# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Pruebas de la API key del servidor (HTTP y WebSocket) y del lanzador del .mcpb. Sin GPU ni modelos."""
import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
pytest.importorskip("fastapi")
from starlette.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from nucleo.transformer.server import main as servidor  # noqa: E402
from nucleo.transformer.server.config import ServerConfig  # noqa: E402

CLAVE = "clave-de-prueba"


def _cliente(tmp_path, monkeypatch, clave):
    monkeypatch.setenv("XEIRON_REGISTRO", "off")
    cfg = ServerConfig()
    cfg.models_dir = tmp_path
    cfg.api_key = clave
    return TestClient(servidor.create_app(cfg))             # sin `with`: no ejecuta el arranque (no carga modelos)


# ── HTTP ──
def test_http_sin_clave_se_rechaza_y_con_clave_pasa(tmp_path, monkeypatch):
    c = _cliente(tmp_path, monkeypatch, CLAVE)
    assert c.get("/xeiron/models").status_code == 401
    assert c.get("/xeiron/models", headers={"Authorization": "Bearer otra"}).status_code == 401
    assert c.get("/xeiron/models", headers={"Authorization": "Bearer " + CLAVE}).status_code == 200
    assert c.get("/health").status_code == 200                # exenta


def test_http_sin_api_key_configurada_no_pide_nada(tmp_path, monkeypatch):
    assert _cliente(tmp_path, monkeypatch, None).get("/xeiron/models").status_code == 200


# ── WebSocket ──
def test_ws_sin_clave_se_cierra_con_1008(tmp_path, monkeypatch):
    c = _cliente(tmp_path, monkeypatch, CLAVE)
    with pytest.raises(WebSocketDisconnect) as e:
        with c.websocket_connect("/ws/chat"):
            pass
    assert e.value.code == 1008


def test_ws_clave_incorrecta_se_cierra(tmp_path, monkeypatch):
    c = _cliente(tmp_path, monkeypatch, CLAVE)
    for ruta, cab in (("/ws/chat?api_key=mala", {}), ("/ws/chat", {"Authorization": "Bearer mala"})):
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect(ruta, headers=cab):
                pass


@pytest.mark.parametrize("ruta,cab", [("/ws/chat?api_key=" + CLAVE, {}), ("/ws/chat", {"Authorization": "Bearer " + CLAVE})])
def test_ws_con_clave_correcta_funciona(tmp_path, monkeypatch, ruta, cab):
    c = _cliente(tmp_path, monkeypatch, CLAVE)
    with c.websocket_connect(ruta, headers=cab) as ws:
        ws.send_json({"action": "no-existe"})
        assert "Acción desconocida" in ws.receive_json()["detail"]


def test_ws_sin_api_key_configurada_acepta(tmp_path, monkeypatch):
    c = _cliente(tmp_path, monkeypatch, None)
    with c.websocket_connect("/ws/chat") as ws:
        ws.send_json({"action": "no-existe"})
        assert ws.receive_json()["type"] == "error"


# ── Lanzador del .mcpb ──
@pytest.fixture(scope="module")
def launcher():
    ruta = Path(__file__).resolve().parent.parent / "mcp_server" / "mcpb" / "server" / "launcher.py"
    spec = importlib.util.spec_from_file_location("launcher_mcpb", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _proyecto(base):
    (base / "mcp_server").mkdir(parents=True)
    (base / "mcp_server" / "server.py").write_text("", encoding="utf-8")
    return base


def test_launcher_usa_xeiron_raiz(launcher, tmp_path):
    raiz = _proyecto(tmp_path / "instalado")
    assert launcher.buscar_raiz({"XEIRON_RAIZ": str(raiz)}, aqui=str(tmp_path / "x" / "l.py")) == str(raiz)


def test_launcher_raiz_indicada_pero_inexistente_no_cae_en_otra(launcher, tmp_path):
    assert launcher.buscar_raiz({"XEIRON_RAIZ": str(tmp_path / "no-existe")}) is None


def test_launcher_sube_desde_su_carpeta_hasta_el_repositorio(launcher, tmp_path):
    raiz = _proyecto(tmp_path / "repo")
    hondo = raiz / "mcp_server" / "mcpb" / "server"
    hondo.mkdir(parents=True)
    assert launcher.buscar_raiz({}, aqui=str(hondo / "launcher.py")) == str(raiz)


def test_launcher_sin_proyecto_devuelve_none(launcher, tmp_path):
    assert launcher.buscar_raiz({"XEIRON_RAIZ": ""}, aqui=str(tmp_path / "a" / "b" / "launcher.py")) is None


def test_launcher_python_del_venv_o_el_actual(launcher, tmp_path):
    assert launcher.buscar_python(str(tmp_path)) == sys.executable
    sub = ("Scripts", "python.exe") if sys.platform == "win32" else ("bin", "python")
    venv = tmp_path / ".venv" / sub[0] / sub[1]
    venv.parent.mkdir(parents=True)
    venv.write_text("", encoding="utf-8")
    assert launcher.buscar_python(str(tmp_path)) == str(venv)


# ── Host y Origin sin API key (DNS rebinding, WebSocket de otra web) ──
@pytest.mark.parametrize("cab", [{"Origin": "http://malo.example"}, {"Origin": "null"}, {"Host": "malo.example"}])
def test_ws_sin_clave_rechaza_origen_o_host_ajeno(tmp_path, monkeypatch, cab):
    c = _cliente(tmp_path, monkeypatch, None)
    with pytest.raises(WebSocketDisconnect):
        with c.websocket_connect("/ws/chat", headers=cab):
            pass


def test_ws_sin_clave_admite_una_web_local(tmp_path, monkeypatch):
    c = _cliente(tmp_path, monkeypatch, None)
    with c.websocket_connect("/ws/chat", headers={"Origin": "http://localhost:3000"}) as ws:
        ws.send_json({"action": "no-existe"})
        assert ws.receive_json()["type"] == "error"


def test_http_sin_clave_rechaza_host_ajeno(tmp_path, monkeypatch):
    c = _cliente(tmp_path, monkeypatch, None)
    assert c.get("/xeiron/models", headers={"Host": "malo.example"}).status_code == 403
    assert c.get("/xeiron/models", headers={"Host": "192.168.1.20:8080"}).status_code == 200
    monkeypatch.setenv("XEIRON_HOSTS", "malo.example")
    assert c.get("/xeiron/models", headers={"Host": "malo.example"}).status_code == 200


def test_http_sin_clave_rechaza_ordenes_de_otra_web(tmp_path, monkeypatch):
    c = _cliente(tmp_path, monkeypatch, None)
    ajena = {"Origin": "http://malo.example", "Content-Type": "text/plain"}
    assert c.post("/xeiron/unload", content="{}", headers=ajena).status_code == 403
    assert c.post("/xeiron/unload", headers={"Origin": "http://localhost:3000"}).status_code != 403
