# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""El selector de idioma del panel: traduce los textos propios y deja los demás igual."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "mcp_server" / "panel_web"
_ARRANQUE = """
const fs = require('fs'), falso = { observe() {} };
global.window = { confirm() {}, prompt() {} }; global.document = { documentElement: {} };
global.localStorage = { getItem: () => process.argv[2], setItem() {} }; global.MutationObserver = function () { return falso; };
const I = new Function(fs.readFileSync(process.argv[1], 'utf8') + ';return IDIOMA')();
console.log(JSON.stringify(JSON.parse(process.argv[3]).map(I.T)));
"""


def traduce(textos, idioma="en"):
    import json
    if not shutil.which("node"):
        pytest.skip("hace falta node")
    r = subprocess.run(["node", "-e", _ARRANQUE, str(WEB / "idioma.js"), idioma, json.dumps(textos)],
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_se_carga_antes_que_el_panel():
    html = (WEB / "panel.html").read_text(encoding="utf-8")
    assert html.index('src="/idioma.js"') < html.index("<body>") and 'id="idioma"' in html


def test_sin_lineas_repetidas_ni_huecos_distintos():
    texto = (WEB / "idioma.js").read_text(encoding="utf-8").split("const TEXTOS = `")[1].split("`;")[0]
    pares = [x.split("|") for x in texto.strip().splitlines()]
    assert all(len(p) == 2 and all(p) for p in pares)
    assert len({p[0] for p in pares}) == len(pares)
    assert all(len(re.findall(r"\{n?\}", a)) == len(re.findall(r"\{n?\}", b)) for a, b in pares)


def test_traduce_frases_compuestas():
    casos = {
        "generados · 23,0 K de prompt · 5 peticiones": "generated · 23,0 K prompt · 5 requests",
        "Prompt 48 tokens (0 reutilizados) · generados 12 · contexto usado 59 %": "Prompt 48 tokens (0 reused) · generated 12 · context used 59 %",
        "Según el perfil (Solo al usarla)": "From the profile (Only when used)",
        "En automático cabe con contexto 8192, visión off, borrador sí.": "On automatic it fits with context 8192, vision off, draft model on.",
        " de 15,9 GiB": " of 15,9 GiB",
    }
    assert traduce(list(casos)) == list(casos.values())


def test_lo_desconocido_y_el_espanol_no_cambian():
    ajeno = ["Qwen3.8-27B-A3-S", "C:\\trabajo\\logs\\a.txt", "Un texto cualquiera de la persona"]
    assert traduce(ajeno) == ajeno
    assert traduce(["Modelos", "Guardar"], "es") == ["Modelos", "Guardar"]


def test_cabeceras_y_menu_tienen_traduccion():
    html = (WEB / "panel.html").read_text(encoding="utf-8") + (WEB / "panel_monitor.js").read_text(encoding="utf-8")
    titulos = sorted({t for t in re.findall(r"<h2[^>]*>([^<$]{3,}?)\s*<", html) if re.search("[a-z]", t)})
    assert len(titulos) > 20
    assert [t for t, n in zip(titulos, traduce(titulos)) if t == n] == []
