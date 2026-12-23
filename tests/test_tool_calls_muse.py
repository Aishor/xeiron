# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Llamadas a herramientas de Muse-Glimmer (`<atem:invoke>`) y que el formato de Qwen no cambia."""
import json

from nucleo.transformer.server.tool_calls import ToolStreamSplitter, parse_tool_calls

TOOLS = [{"type": "function", "function": {"name": "leer", "parameters": {"properties": {
    "path": {"type": "string"}, "desde": {"type": "integer"}, "lista": {"type": "array"}}}}}]
UNA = ('<atem:function_calls>\n<atem:invoke name="leer">\n<atem:parameter name="path"> a.py\n</atem:parameter>\n'
       '<atem:parameter name="desde">12</atem:parameter>\n<atem:parameter name="lista">[1, 2]</atem:parameter>\n'
       '</atem:invoke>\n</atem:function_calls>')
QWEN = "<tool_call>\n<function=leer>\n<parameter=path>\nb.py\n</parameter>\n</function>\n</tool_call>"


def args(c):
    return json.loads(c["function"]["arguments"])


def test_muse():
    texto, cs = parse_tool_calls("Miro.\n" + UNA + UNA, TOOLS)
    assert texto == "Miro." and len(cs) == 2 and cs[0]["function"]["name"] == "leer"
    assert args(cs[0]) == {"path": " a.py\n", "desde": 12, "lista": [1, 2]}


def test_muse_cortado_no_se_ejecuta():
    texto, cs = parse_tool_calls(UNA[:-30], TOOLS, cortado=True)
    assert not cs and "atem" in texto


def test_qwen_igual():
    texto, cs = parse_tool_calls("x " + QWEN, TOOLS)
    assert texto == "x" and args(cs[0]) == {"path": "b.py"}


def test_streaming():
    for bloque in (UNA, QWEN):
        s = ToolStreamSplitter()
        fuera = "".join(s.feed(c) for c in "a < b y " + bloque) + s.finish()
        assert fuera == "a < b y " and s.bloque == bloque


def test_ida_y_vuelta_plantillas():
    """Llamada + resultado de herramienta, como los manda un agente OpenAI, con las plantillas reales de Muse y de Qwen."""
    from pathlib import Path

    import pytest

    from nucleo.transformer.server.api_openai import ChatMessage, _normalizar_mensajes
    raiz = Path(__file__).resolve().parents[1] / "models"
    rutas = [raiz / "Muse-Glimmer-1.5-30B" / "chat_template.jinja", *raiz.glob("Qwen3.8-27B*/chat_template.jinja")]
    rutas = [r for r in rutas if r.exists()]
    if not rutas:
        pytest.skip("sin plantillas locales")
    _, cs = parse_tool_calls(UNA, TOOLS)
    ms = _normalizar_mensajes([ChatMessage(role="system", content="s"), ChatMessage(role="user", content="u"),
                               ChatMessage(role="assistant", tool_calls=cs),
                               ChatMessage(role="tool", tool_call_id=cs[0]["id"], content="RESULTADO")])
    for r in rutas:
        from transformers.utils.chat_template_utils import render_jinja_template
        t, _ = render_jinja_template([ms], tools=TOOLS, chat_template=r.read_text(encoding="utf-8"), add_generation_prompt=True)
        assert "RESULTADO" in t[0] and "leer" in t[0], r
