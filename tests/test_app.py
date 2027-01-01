# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""XEIRON como aplicación: acceso directo, ventana propia y apagado desde el panel."""
import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp_server import ajustes, app, panel, panel_api, panel_auto, server

WEB = Path(panel.__file__).resolve().parent / "panel_web"


@pytest.fixture
def mundo(monkeypatch):
    """Sin abrir ni lanzar nada: apunta lo que se haría."""
    m = {"abierto": None, "lanzado": [], "ventanas": [], "ordenes": [], "avisos": [], "encender": True}
    monkeypatch.setattr(panel_auto, "_version_abierta", lambda url: m["abierto"])
    monkeypatch.setattr(panel_auto, "leer_config", lambda: {"encender": m["encender"]})
    monkeypatch.setattr(app, "_lanzar_panel", lambda *a: (m["lanzado"].append(a), m.get("falla") or m.update(abierto="1")))
    monkeypatch.setattr(app, "abrir_ventana", m["ventanas"].append)
    monkeypatch.setattr(app, "_orden", lambda url, ruta, datos=None: m["ordenes"].append((ruta, datos) if datos else ruta))
    monkeypatch.setattr(app, "_avisar", m["avisos"].append)
    monkeypatch.setenv("PANEL_PORT", "8799")
    return m


def test_abre_panel_ventana_y_modelo(mundo):
    assert app.abrir() and len(mundo["lanzado"]) == 1 and mundo["ventanas"] == ["http://127.0.0.1:8799/"]
    assert mundo["ordenes"] == ["api/ia/servidor/arrancar"]


def test_si_ya_esta_abierto_no_lanza_otro_y_respeta_no_encender(mundo):
    mundo.update(abierto="1", encender=False)
    assert app.abrir() and not mundo["lanzado"] and not mundo["ordenes"] and len(mundo["ventanas"]) == 1


def test_sin_modelo_enciende_el_servidor_vacio(mundo):
    mundo["encender"] = False
    assert app.abrir(sin_modelo=True) and mundo["ordenes"] == [("api/ia/servidor/arrancar", {"modelo": "ninguno"})]


@pytest.mark.parametrize("modelo, arranca", [("ninguno", True), ("", False)])
def test_sin_modelo_no_exige_vram_libre(monkeypatch, tmp_path, modelo, arranca):
    lanzados, vivo = [], iter([False, True])
    monkeypatch.setattr(server, "_ROOT", tmp_path)
    monkeypatch.setattr(server, "AUTOARRANQUE", True)
    monkeypatch.setattr(server.os, "name", "nt")
    monkeypatch.setattr(server, "_servidor_vivo", lambda: next(vivo))
    monkeypatch.setattr(server, "_vram_libre_mb", lambda: 100.0)
    monkeypatch.setattr(server.time, "sleep", lambda s: None)
    monkeypatch.setattr(server.subprocess, "Popen", lambda *a, **k: lanzados.append(k["env"]["XEIRON_AUTO_LOAD"]))
    assert (server._asegurar_servidor(mostrar_panel=False, modelo=modelo) is None) == arranca
    assert lanzados == (["ninguno"] if arranca else [])


def test_si_el_panel_no_arranca_lo_dice(mundo):
    mundo["falla"] = True
    assert not app.abrir(espera=0.1) and not mundo["ventanas"] and "8799" in mundo["avisos"][0]


def test_sin_navegador_conocido_usa_el_de_siempre(monkeypatch):
    abiertos = []
    monkeypatch.setattr(app, "_navegador", lambda: None)
    monkeypatch.setattr(app.webbrowser, "open", abiertos.append)
    app.abrir_ventana("http://127.0.0.1:1/")
    assert abiertos == ["http://127.0.0.1:1/"]


@pytest.mark.skipif(os.name != "nt", reason="solo Windows")
def test_el_acceso_directo_apunta_a_la_aplicacion(tmp_path):
    carpeta = tmp_path / "Mesa de José & 'yo'"
    carpeta.mkdir()
    ruta = app.crear_acceso(str(carpeta))
    assert Path(ruta) == carpeta / "XEIRON.lnk" and Path(ruta).is_file()
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:X_L); "
                        "$s.TargetPath; $s.Arguments; $s.WorkingDirectory; $s.IconLocation"], capture_output=True, text=True, env={**os.environ, "X_L": ruta})
    destino, argumentos, carpeta_, icono = r.stdout.split("\n")[:4]
    assert Path(destino).name.startswith("python") and argumentos == "-m mcp_server.app" and Path(carpeta_) == ajustes.RAIZ and "xeiron.ico" in icono


@pytest.mark.skipif(os.name != "nt", reason="solo Windows")
def test_el_acceso_sin_modelo_no_pisa_al_normal(tmp_path):
    assert Path(app.crear_acceso(str(tmp_path), sin_modelo=True)).name == "XEIRON sin modelo.lnk"
    assert Path(app.crear_acceso(str(tmp_path))).name == "XEIRON.lnk" and len(list(tmp_path.glob("*.lnk"))) == 2


def test_un_hijo_no_hereda_config_como_fijada(monkeypatch):
    monkeypatch.setenv("XEIRON_CTX", "auto")
    monkeypatch.setenv("XEIRON_PORT", "9")
    monkeypatch.setattr(ajustes, "APLICADAS", {"XEIRON_CTX"})
    e = ajustes.entorno_limpio()
    assert "XEIRON_CTX" not in e and e["XEIRON_PORT"] == "9"


@pytest.mark.skipif(os.name != "nt", reason="solo Windows")
@pytest.mark.parametrize("desde_mcp", [True, False])
def test_el_servidor_arranca_siempre_sin_terminal(monkeypatch, tmp_path, desde_mcp):
    lanzados, paneles, vivo = [], [], iter([False, True])
    monkeypatch.setattr(panel_auto, "levantar_si_procede", lambda *a: paneles.append(a) or "")
    monkeypatch.setattr(server, "_ROOT", tmp_path)
    monkeypatch.setattr(server, "_servidor_vivo", lambda: next(vivo))
    monkeypatch.setattr(server, "_vram_libre_mb", lambda: 99999)
    monkeypatch.setattr(server, "AUTOARRANQUE", True)
    monkeypatch.setattr(server, "XEIRON_SERVER_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(server.time, "sleep", lambda s: None)
    monkeypatch.setattr(server.subprocess, "Popen", lambda a, **k: lanzados.append(k))
    assert server._asegurar_servidor(mostrar_panel=desde_mcp) is None
    k = lanzados[0]
    assert k["creationflags"] == subprocess.CREATE_NO_WINDOW and k["stdout"] == subprocess.DEVNULL and k["env"]["XEIRON_PANEL"] == "0"
    assert paneles == ([("127.0.0.1", 9)] if desde_mcp else [])


@pytest.mark.skipif(os.name != "nt", reason="solo Windows")
@pytest.mark.parametrize("hay, abre", [({1}, 0), (set(), 1)])
def test_no_repite_la_ventana_si_ya_hay_una(monkeypatch, hay, abre):
    abiertas = []
    monkeypatch.setattr(app, "_ventanas", lambda: hay)
    monkeypatch.setattr(app, "abrir_ventana", abiertas.append)
    panel_auto._enseñar("http://127.0.0.1:1/")
    assert len(abiertas) == abre


@pytest.fixture
def vivo(monkeypatch):
    s = panel.ServidorPanel(("127.0.0.1", 0), panel.Manejador)
    h = threading.Thread(target=s.serve_forever, daemon=True)
    h.start()

    def pide(ruta, cuerpo=None, **cab):
        r = urllib.request.Request(f"http://127.0.0.1:{s.server_port}{ruta}", data=None if cuerpo is None else json.dumps(cuerpo).encode(),
                                   headers={"Content-Type": "application/json", **cab})
        try:
            with urllib.request.urlopen(r, timeout=5) as x:
                return x.status, x.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
    yield pide, h
    s.shutdown()
    s.server_close()


def test_sirve_icono_y_logo(vivo):
    pide, _ = vivo
    for ruta in ("/favicon.ico", "/icono.png", "/logo.svg", "/panel_inicio.js"):
        assert pide(ruta)[0] == 200, ruta


def test_cerrar_para_el_servidor_y_luego_el_panel(vivo, monkeypatch):
    pide, hilo = vivo
    parados = []
    monkeypatch.setattr(panel_api, "servidor_parar", lambda *a: parados.append(1))
    assert pide("/api/cerrar", {}, Origin="http://malo.example")[0] == 403 and not parados
    assert pide("/api/cerrar", {})[0] == 200
    hilo.join(5)
    assert parados and not hilo.is_alive()


def test_si_no_se_puede_parar_el_servidor_el_panel_sigue(vivo, monkeypatch):
    pide, hilo = vivo

    def falla(*a):
        raise panel_api.ErrorPanel("escucha otro programa")
    monkeypatch.setattr(panel_api, "servidor_parar", falla)
    codigo, texto = pide("/api/cerrar", {})
    assert codigo == 409 and "otro programa" in json.loads(texto)["error"]
    assert pide("/favicon.ico")[0] == 200 and hilo.is_alive()


def test_portada_y_avisos_de_error_que_no_se_borran_solos():
    html = (WEB / "panel.html").read_text(encoding="utf-8")
    assert html.index("panel_modelos.js") < html.index("panel_inicio.js") < html.index("panel_monitor.js")
    assert "aviso(" not in html.split("async function refrescar()")[1].split("// ── Peticiones ──")[0]


def test_el_panel_no_se_cae_si_la_salida_no_admite_iconos():
    """Abierto con el acceso directo, la salida va a la nada en cp1252 y el icono del saludo lo cerraba (2026-12-29)."""
    r = subprocess.run([sys.executable, "-c", "from mcp_server import panel; panel._out('\\U0001f6f0 Panel XEIRON')"], cwd=app._RAIZ, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       env={**{k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}, "PYTHONIOENCODING": "cp1252"})
    assert r.returncode == 0, r.stderr.decode(errors="replace")[-300:]


def test_el_panel_no_rechaza_los_ficheros_de_la_pagina_al_arrancar():
    """La página pide varios a la vez y el panel recién abierto tarda en atender: si se rechaza uno, falta medio menú."""
    import socket
    from mcp_server import panel
    s = panel.ServidorPanel(("127.0.0.1", 0), panel.Manejador)
    clientes = []
    try:
        for _ in range(20):                                  # nadie atiende todavía: todas tienen que esperar en la cola
            clientes.append(socket.create_connection(s.server_address, timeout=5))
    finally:
        for c in clientes:
            c.close()
        s.server_close()
