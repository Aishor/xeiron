# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Panel: protección de las órdenes, validación de ajustes, chat, habilidades y programador. Sin GPU."""
import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib import request
from urllib.error import HTTPError

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_server import ajustes, panel, panel_api


@pytest.fixture
def datos(tmp_path, monkeypatch):
    for nombre, ruta in (("DATOS", "d"), ("CHATS", "d/chats"), ("SUBIDAS", "d/sub"), ("PROGRAMADAS", "d/p.json"),
                         ("HABILIDADES", "hab"), ("PLANTILLAS", "d/pl.json"), ("AGENTES", "ag")):
        monkeypatch.setattr(panel_api, nombre, tmp_path / ruta)
    cfg = tmp_path / "config.json"
    cfg.write_text((ROOT / "mcp_server" / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(ajustes, "FICHERO", cfg)
    return tmp_path


@pytest.mark.parametrize("ip,host,origen,vale", [
    ("127.0.0.1", "127.0.0.1:8765", None, True), ("127.0.0.1", "localhost:8765", "http://localhost:8765", True),
    ("127.0.0.1", "malo.example:8765", None, False), ("192.168.1.5", "127.0.0.1:8765", None, False),
    ("127.0.0.1", "127.0.0.1:8765", "http://malo.example", False), ("127.0.0.1", "127.0.0.1:8765", "null", False),
])
def test_solo_peticiones_de_esta_maquina(ip, host, origen, vale):
    assert panel_api.peticion_local(ip, host, origen) is vale


def test_el_servidor_http_rechaza_origen_y_host_ajenos(datos):
    s = ThreadingHTTPServer(("127.0.0.1", 0), panel.Manejador)
    panel.Manejador.estado = panel.Estado("http://127.0.0.1:1", 1, 10)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_port}"

    def pide(ruta, cabeceras=None, cuerpo=None):
        req = request.Request(url + ruta, data=cuerpo, headers=cabeceras or {})
        try:
            with request.urlopen(req, timeout=10) as r:
                return r.status
        except HTTPError as e:
            return e.code

    try:
        j = {"Content-Type": "application/json"}
        assert pide("/api/ia/chats") == 200
        assert pide("/api/ia/chats", {"Host": "malo.example"}) == 403
        assert pide("/api/ia/servidor/parar", dict(j, Origin="http://malo.example"), b"{}") == 403
        assert pide("/api/ia/habilidades/guardar", {"Content-Type": "text/plain"}, b"{}") == 415
        assert pide("/api/ia/no-existe", j, b"{}") == 404
        assert pide("/api/forge", {"Host": "malo.example"}) == 403
        assert pide("/api/ia/chat/guardar", j, b'{"id":"c1","messages":[1]}') == 400
        assert pide("/api/ia/chat/guardar", j, b"[]") == 400
        with request.urlopen(url + "/", timeout=10) as r:
            assert r.headers["X-Frame-Options"] == "DENY"
        assert pide("/panel_ia.js") == 200
        assert pide("/idioma.js") == 200
    finally:
        s.shutdown()


@pytest.mark.parametrize("clave,valor", [("XEIRON_CTX", 10), ("XEIRON_VISION", "siempre"), ("XEIRON_AUTO_LOAD", 'a"&calc'),
                                         ("XEIRON_AGENTE_PYTHON", "C:/x.exe"), ("XEIRON_SERVER_URL", "http://fuera.com"),
                                         ("HOME", "x"), ("XEIRON_THINKING", "si"),
                                         ("XEIRON_AUTO_LOAD", "!USERNAME!")])
def test_ajustes_rechazados(clave, valor):
    with pytest.raises(panel_api.ErrorPanel):
        panel_api.validar_ajuste(clave, valor)


def test_guardar_ajustes_conserva_el_resto_y_deja_copia(datos):
    original = ajustes.FICHERO.read_bytes()
    r = panel_api.ajustes_guardar({"cambios": {"XEIRON_VISION": "demanda", "XEIRON_CTX": "8192"}})
    nuevo = json.loads(ajustes.FICHERO.read_text(encoding="utf-8"))
    assert nuevo["servidor"]["XEIRON_VISION"] == "demanda" and nuevo["servidor"]["XEIRON_CTX"] == 8192
    assert nuevo["panel"]["PANEL_PORT"] == 8765 and Path(r["copia"]).is_file()
    assert ajustes.leer()["XEIRON_CTX"] == "8192"
    panel_api.ajustes_guardar({"cambios": {"XEIRON_VISION": json.loads(original)["servidor"]["XEIRON_VISION"], "XEIRON_CTX": json.loads(original)["servidor"]["XEIRON_CTX"]}})
    assert ajustes.FICHERO.read_bytes() == original        # solo cambian los valores tocados


def test_chat_valida_y_activa_el_razonamiento():
    c = panel_api.cuerpo_chat({"model": "m", "messages": [{"role": "user", "content": "x"}], "razonar": True,
                               "temperature": 9})
    assert c["stream"] and c["temperature"] == 2.0 and c["max_tokens"] == 16384
    assert c["chat_template_kwargs"] == {"enable_thinking": True}
    with pytest.raises(panel_api.ErrorPanel):
        panel_api.cuerpo_chat({"model": "m", "messages": []})


def test_un_rol_inventado_no_se_guarda(datos):
    with pytest.raises(panel_api.ErrorPanel):
        panel_api.chat_guardar({"id": "c1", "messages": [{"role": '"><img src=x>', "content": "x"}]})


def test_un_chat_con_imagen_tiene_titulo_y_se_encuentra(datos):
    contenido = [{"type": "text", "text": "describe el cuadrado"}, {"type": "image_url", "image_url": {"url": "data:"}}]
    panel_api.chat_guardar({"id": "c2", "messages": [{"role": "user", "content": contenido}]})
    assert panel_api.chats_lista()[0]["titulo"] == "describe el cuadrado"
    assert panel_api.buscar("cuadrado")["resultados"][0]["id"] == "c2"


def test_chat_guardar_y_leer_con_y_sin_sistema(datos):
    panel_api.chat_guardar({"id": "c3", "messages": [{"role": "user", "content": "hola"}], "sistema": "  sé breve  "})
    assert panel_api.chat_leer("c3")["sistema"] == "  sé breve  "
    panel_api.chat_guardar({"id": "c4", "messages": [{"role": "user", "content": "hola"}]})
    assert "sistema" not in panel_api.chat_leer("c4")
    panel_api.chat_guardar({"id": "c5", "messages": [{"role": "user", "content": "hola"}], "sistema": "   "})
    assert "sistema" not in panel_api.chat_leer("c5")
    panel_api.chat_guardar({"id": "c6", "messages": [{"role": "user", "content": "hola"}], "sistema": 42})
    assert "sistema" not in panel_api.chat_leer("c6")
    panel_api.chat_guardar({"id": "c7", "messages": [{"role": "user", "content": "hola"}], "sistema": "x" * 20001})
    assert panel_api.chat_leer("c7")["sistema"] == "x" * 20000


def test_chats_no_salen_de_su_carpeta(datos):
    panel_api.chat_guardar({"id": "c1", "messages": [{"role": "user", "content": "hola mundo"}]})
    assert panel_api.chats_lista()[0]["titulo"] == "hola mundo"
    assert panel_api.buscar("mundo")["resultados"][0]["id"] == "c1"
    for malo in ("../x", "a/b", ""):
        with pytest.raises(panel_api.ErrorPanel):
            panel_api.chat_guardar({"id": malo, "messages": []})


def test_un_borrador_no_se_usa_hasta_aprobarlo(datos):
    d = {"nombre": "Arreglar Tests!", "texto": "cuando fallen pruebas de pytest: leer traza primero", "borrador": True}
    assert panel_api.habilidad_guardar(d)["nombre"] == "arreglar-tests"
    tarea = "las pruebas de pytest fallan: leer la traza"
    assert panel_api.habilidades_para(tarea, ["arreglar-tests"], True) == []
    panel_api.habilidad_guardar(dict(d, borrador=False))
    assert [h["nombre"] for h in panel_api.habilidades_para(tarea, [], True)] == ["arreglar-tests"]


def test_programada_no_arranca_el_servidor(datos, monkeypatch):
    class Apagado:
        def _servidor_vivo(self):
            return False

        def _asegurar_servidor(self):
            raise AssertionError("una tarea programada no puede arrancar el servidor")

    monkeypatch.setattr(panel_api, "_mcp", lambda: Apagado())
    panel_api.programada_guardar({"nombre": "n", "tipo": "tarea", "instruccion": "i", "donde": "a.txt", "cada_min": 5})
    panel_api.vuelta_programador(time.time() + 1)
    p = panel_api.programadas_lista()[0]
    assert p["resultado"].startswith("omitida") and not panel_api.toca(p, p["ultima"] + 10)
    panel_api.programada_cambiar({"id": p["id"], "borrar": True})
    assert panel_api.programadas_lista() == []


def test_cabida_por_modelo(monkeypatch):
    """La cabida de la lista de modelos: nombre de fichero desde model_id, tamaño desde file_size_gb."""
    llamadas = []
    monkeypatch.setattr(panel.descargas, "cabida", lambda tipo, nombre, nbytes, vram: llamadas.append((tipo, nombre, nbytes, vram)) or {"estado": "si"})
    modelos = [{"model_id": "Muse-Glimmer-1.5-30B-A3-L", "type": "llm", "file_size_gb": 11.5},
               {"model_id": "otro", "type": "imagen", "file_size_gb": 4.0},
               {"model_id": "sin-tamano", "type": "llm"}]
    res = panel._con_cabida(modelos, 16303)
    assert res[0]["cabida"] == {"estado": "si"} and res[1]["cabida"] == {"estado": "si"}
    assert "cabida" not in res[2]
    assert llamadas[0] == ("llm", "Muse-Glimmer-1.5-30B-A3-L.xeiron", round(11.5 * 1024 ** 3), 16303)
    assert llamadas[1][1] == "otro.xeiron"
    assert panel._con_cabida(modelos, None) == modelos
    monkeypatch.setattr(panel.descargas, "cabida", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    assert panel._con_cabida(modelos, 16303) == modelos


def test_parar_no_toca_un_programa_ajeno(monkeypatch):
    class R:
        def __init__(self, out):
            self.stdout, self.returncode, self.stderr = out, 0, ""

    def run(args, **_):
        assert args[0] != "taskkill", "no debe matar un proceso ajeno"
        return R("  TCP    127.0.0.1:8080    0.0.0.0:0    LISTENING    999\n" if args[0] == "netstat" else "otro.exe")

    monkeypatch.setattr(panel_api.subprocess, "run", run)
    monkeypatch.setenv("XEIRON_SERVER_URL", "http://127.0.0.1:8080")
    with pytest.raises(panel_api.ErrorPanel):
        panel_api.servidor_parar()
