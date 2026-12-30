# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Informe de instalación: no deja pasar datos personales, no envía nada y mide contra un servidor de mentira."""
import importlib.util
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

RUTA = Path(__file__).resolve().parents[1] / "scripts" / "install-report" / "install_report.py"
_spec = importlib.util.spec_from_file_location("install_report", RUTA)
IR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(IR)
WIN = dict(root="D:\\Mis cosas\\xeiron", home="C:\\Users\\Juana Pérez", user="juanap", host="PC-JUANA")


@pytest.mark.parametrize("texto, espera", [
    (r"File D:\Mis cosas\xeiron\nucleo\a.py", r"File [repo]\nucleo\a.py"),
    ("d:/mis cosas/xeiron/setup.bat", "[repo]/setup.bat"),
    (r"C:\\Users\\Juana Pérez\\x.txt", r"[home]\\x.txt"),
    (r"no existe E:\Fotos de Ana\2024\a.png", "no existe [path]/a.png"),
    (r"\\servidor\compartido\b.txt", "[path]/b.txt"),
    ("/mnt/datos/ana/c.py", "[path]/c.py"),
    ("juanap en PC-JUANA", "[user] en [computer]"),
    ("ana@example.com desde 192.168.1.20", "[email] desde [ip]"),
    ("hf_abcdefghijklmnop y Bearer abc.def", "[token] y Bearer [token]"),
    ("XEIRON_API_KEY=secreto", "XEIRON_API_KEY=[hidden]"),
])
def test_limpia(texto, espera):
    assert IR.clean(texto, **WIN) == espera


@pytest.mark.parametrize("texto", ["https://download.pytorch.org/whl/cu128", "http://127.0.0.1:8080/v1", "torch 2.14.0+cu130, driver 581.80",
                                   "set PY_VER=3.12 and/or reinstall", "scripts/verify/x.py"])
def test_deja_lo_util(texto):
    assert IR.clean(texto, **WIN) == texto


def test_limpia_en_linux():
    assert IR.clean("/home/ana/xeiron/a.py y /home/ana/b", root="/home/ana/xeiron", home="/home/ana", user="ana", host="pc") == "[repo]/a.py y [home]/b"


def test_informe_y_enlace(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(IR, "FOLDER", tmp_path)
    monkeypatch.setattr(IR, "ROOT", tmp_path)
    monkeypatch.setattr(IR.request, "urlopen", lambda *a, **k: pytest.fail("no debe usar la red"))
    IR.main(["--task", "install", "--result", "partial", "--problem", "<class 'E'> en @functools", "--problem", "dos", "--fix", "arreglo"])
    texto = next(tmp_path.glob("report_*.md")).read_text(encoding="utf-8")
    assert "&lt;class 'E'> en &#64;functools" in texto
    assert "**Fix:** arreglo" in texto and "**Fix:** not solved" in texto
    enlace = capsys.readouterr().out.strip().splitlines()[-1]
    assert parse_qs(urlsplit(enlace).query)["body"][0].strip() == texto.strip()


def test_informe_largo_sin_cuerpo_en_el_enlace():
    a = type("A", (), dict(task="install", result="failed", model=""))
    enlace, entero = IR.issue_link(a, "x" * 9000)
    assert not entero and "body" not in enlace


def test_solo_mide_en_este_equipo():
    with pytest.raises(SystemExit):
        IR.main(["--task", "llm", "--result", "ok", "--measure", "http://example.com"])


def test_mide(monkeypatch):
    class Falso(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"models_loaded": ["Modelo-A3-S"]}).encode())

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            for d in ({"choices": [{"delta": {"role": "assistant"}}]}, {"choices": [{"delta": {"reasoning_content": "a"}}]},
                      {"choices": [{"delta": {"content": "b"}}]}, {"choices": [], "usage": {"completion_tokens": 21}}):
                self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(.1)
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *a):
            pass

    monkeypatch.setattr(IR, "_run", lambda *a, **k: "2048")
    s = HTTPServer(("127.0.0.1", 0), Falso)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        modelo, texto = IR.measure(f"http://127.0.0.1:{s.server_port}")
    finally:
        s.shutdown()
        s.server_close()
    assert modelo == "Modelo-A3-S" and "2.0 GB of VRAM" in texto and "21 tokens" in texto
    assert 30 < float(texto.split()[0]) < 105
