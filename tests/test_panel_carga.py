# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Mientras carga un modelo el servidor no contesta: el panel dice «Cargando», no «Apagado». Y la velocidad del chat es la del servidor."""
import asyncio
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_server import panel, panel_api


class Bloqueado(BaseHTTPRequestHandler):
    """Atiende de una en una, como el servidor real: durante la carga acepta conexiones pero no responde a nada."""
    def log_message(self, *a): pass

    def responde(self, codigo, d):
        b = json.dumps(d).encode()
        try:
            self.send_response(codigo); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        except OSError:
            pass                                            # quien preguntaba ya se había cansado de esperar

    def do_GET(self): self.responde(200, {"gpu": {}, "inference": {}, "loaded_models": list(self.server.cargados)})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.soltar.wait(20)
        if self.server.falla:
            return self.responde(400, {"detail": "no cabe"})
        self.server.cargados.append("m"); self.responde(200, {"status": "loaded"})


@pytest.fixture
def mundo(monkeypatch):
    s = HTTPServer(("127.0.0.1", 0), Bloqueado)
    s.soltar, s.falla, s.cargados = threading.Event(), False, []
    threading.Thread(target=s.serve_forever, daemon=True).start()
    e = panel.Estado(f"http://127.0.0.1:{s.server_port}", 2, 10)
    real = e.xeiron
    monkeypatch.setattr(e, "xeiron", lambda ruta, cuerpo=None, timeout=10.0: real(ruta, cuerpo, 0.5 if cuerpo is None else timeout))
    monkeypatch.setattr(panel.equipo, "instantanea", lambda: {})
    monkeypatch.setattr(panel, "gpu_local", lambda: {"name": "x"})
    monkeypatch.setattr(panel.estadisticas, "registrar", lambda *a, **k: None)
    monkeypatch.setattr(panel.Manejador, "estado", e)
    p = panel.ServidorPanel(("127.0.0.1", 0), panel.Manejador)
    threading.Thread(target=p.serve_forever, daemon=True).start()

    def pide(ruta, cuerpo=None):
        from urllib import error, request
        r = request.Request(f"http://127.0.0.1:{p.server_port}{ruta}", data=None if cuerpo is None else json.dumps(cuerpo).encode(), headers={"Content-Type": "application/json"})
        try:
            return json.loads(request.urlopen(r, timeout=30).read())
        except error.HTTPError as x:
            return json.loads(x.read())
    yield s, e, pide
    s.soltar.set()
    for x in (p, s):
        x.shutdown(); x.server_close()


@pytest.mark.parametrize("falla", [False, True])
def test_mientras_carga_dice_cargando_y_al_acabar_no(mundo, falla):
    s, e, pide = mundo
    s.falla = falla
    e.sondear()
    assert pide("/api/estado")["cargando"] is None
    res = []
    h = threading.Thread(target=lambda: res.append(pide("/api/cargar", {"model_id": "m"})))
    h.start()
    time.sleep(0.3)
    e.sondear()                                             # esta lectura se queda sin respuesta
    d = pide("/api/estado")
    assert d["error"] and d["cargando"]["modelo"] == "m"
    s.soltar.set(); h.join(10)
    assert pide("/api/estado")["cargando"]["modelo"] == "m"                  # hasta releer el estado no se dice «Apagado»
    e.sondear()
    d = pide("/api/estado")
    assert d["cargando"] is None and d["xeiron_ok"] and d["telemetria"]["loaded_models"] == ([] if falla else ["m"])
    assert ("no cabe" in res[0].get("error", "")) is falla


def test_una_carga_pedida_por_otro_programa_tambien_se_ve(mundo, monkeypatch):
    s, e, pide = mundo
    threading.Thread(target=lambda: panel.Estado(e.xeiron_url, 2, 10).xeiron("/xeiron/load", {"a": 1}), daemon=True).start()
    time.sleep(0.3)
    e.sondear()
    assert pide("/api/estado")["cargando"]["modelo"] == ""
    e.sin_contestar -= 200                                  # si no vuelve, deja de llamarse carga
    assert pide("/api/estado")["cargando"] is None
    monkeypatch.setattr(panel_api, "apagado", lambda url: True)
    e.sondear()
    assert e.carga() is None and e.error                    # apagado de verdad


def test_encendido_por_el_conector(monkeypatch, tmp_path):
    monkeypatch.setattr(panel_api, "RAIZ", tmp_path)
    assert not panel_api.servidor_estado()["en_curso"]
    (tmp_path / "logs").mkdir(); (tmp_path / "logs" / ".autoarranque_mcp").write_text("1")
    assert panel_api.servidor_estado()["en_curso"]


def test_el_servidor_manda_su_velocidad_medida(monkeypatch):
    """Muse, 2027-01-01: 68 tokens casi todos de razonamiento oculto salían a 11.166,7 tok/s en el chat; el servidor midió 153,9."""
    api = pytest.importorskip("nucleo.transformer.server.api_openai")

    class Cola:
        async def submit(self, *a, **k):
            yield {"text": "Hola", "is_last": False}
            yield {"text": "", "is_last": True, "finish_reason": "stop", "prompt_tokens": 166, "generated_tokens": 68, "tok_per_sec": 153.94, "ttft_ms": 6704.6}
    monkeypatch.setattr(api, "_queue", Cola())

    async def todo():
        return [x async for x in api._stream_sse("r", 0, "m", [], 9, 0, 1, 0, None, usage=True)]
    final = json.loads(asyncio.run(todo())[-2][5:])
    assert final["usage"]["completion_tokens"] == 68 and final["xeiron"] == {"tok_per_sec": 153.9, "ttft_ms": 6704.6}
    js = (ROOT / "mcp_server/panel_web/panel_ia.js").read_text(encoding="utf-8")
    assert "medido.tok_per_sec" in js and "completion_tokens" not in js.split("async function responder()")[1].split("async function compactar()")[0]
