# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Servidor XEIRON: llamadas a herramientas (tool_calls), filtro de streaming, normalizacion de mensajes OpenAI,
detokenizado incremental y stop-strings. Sin GPU: la plantilla real de Qwen3.8 se prueba solo con su tokenizer."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nucleo.transformer.server.tool_calls import ToolStreamSplitter, parar_en_cadenas, parse_tool_calls

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "lee",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "line": {"type": "integer"},
                                                       "flags": {"type": "array"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "execute_command", "description": "ejecuta",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}},
]

XML = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/a.py\n</parameter>\n<parameter=line>\n12\n</parameter>\n</function>\n</tool_call>"


def test_xml_basico_con_tipos_del_esquema():
    texto, llamadas = parse_tool_calls("Voy a leerlo.\n\n" + XML, TOOLS)
    assert texto == "Voy a leerlo."
    assert len(llamadas) == 1
    f = llamadas[0]["function"]
    assert f["name"] == "read_file"
    assert json.loads(f["arguments"]) == {"path": "src/a.py", "line": 12}     # line: integer segun el esquema
    assert llamadas[0]["id"].startswith("call_") and llamadas[0]["type"] == "function"


def test_parametro_string_no_se_convierte_aunque_parezca_numero():
    t = "<tool_call>\n<function=execute_command>\n<parameter=command>\n123\n</parameter>\n</function>\n</tool_call>"
    _, ll = parse_tool_calls(t, TOOLS)
    assert json.loads(ll[0]["function"]["arguments"]) == {"command": "123"}


def test_valor_multilinea_conserva_saltos_internos():
    t = "<tool_call>\n<function=execute_command>\n<parameter=command>\necho a\necho b\n</parameter>\n</function>\n</tool_call>"
    _, ll = parse_tool_calls(t, TOOLS)
    assert json.loads(ll[0]["function"]["arguments"])["command"] == "echo a\necho b"


def test_varias_llamadas():
    _, ll = parse_tool_calls(XML + "\n" + XML.replace("a.py", "b.py"), TOOLS)
    assert [json.loads(c["function"]["arguments"])["path"] for c in ll] == ["src/a.py", "src/b.py"]
    assert len({c["id"] for c in ll}) == 2


def test_formato_json_de_qwen3():
    t = '<tool_call>\n{"name": "read_file", "arguments": {"path": "x.py"}}\n</tool_call>'
    _, ll = parse_tool_calls(t, TOOLS)
    assert ll[0]["function"]["name"] == "read_file"
    assert json.loads(ll[0]["function"]["arguments"]) == {"path": "x.py"}


def test_bloque_sin_cerrar_con_fin_natural_se_recupera():
    _, ll = parse_tool_calls(XML.replace("</tool_call>", ""), TOOLS)
    assert len(ll) == 1 and ll[0]["function"]["name"] == "read_file"


def test_bloque_cortado_por_max_tokens_no_es_llamada():
    medio = "Escribo.\n<tool_call>\n<function=execute_command>\n<parameter=command>\necho a\necho"
    texto, ll = parse_tool_calls(medio, TOOLS, cortado=True)
    assert ll == [] and texto == medio.strip()            # se devuelve como texto, nada se ejecuta


def test_cortado_conserva_las_llamadas_completas_anteriores():
    texto, ll = parse_tool_calls(XML + "\n<tool_call>\n<function=execute_command>\n<parameter=command>\nrm", TOOLS, cortado=True)
    assert [c["function"]["name"] for c in ll] == ["read_file"] and "<function=execute_command>" in texto


def test_texto_sin_llamadas_queda_igual():
    assert parse_tool_calls("Hola, <b>mundo</b>", TOOLS) == ("Hola, <b>mundo</b>", [])


def test_bloque_irreconocible_se_conserva_como_texto():
    texto, ll = parse_tool_calls("<tool_call>nada util</tool_call>", TOOLS)
    assert ll == [] and "nada util" in texto


def _stream(trozos, activo=True):
    s = ToolStreamSplitter(activo)
    visible = "".join(s.feed(t) for t in trozos) + s.finish()
    return visible, s


@pytest.mark.parametrize("paso", [1, 2, 3, 5, 100])
def test_splitter_no_pierde_ni_filtra_el_marcador(paso):
    entero = "Primero pienso.\n\n" + XML
    visible, s = _stream([entero[i:i + paso] for i in range(0, len(entero), paso)])
    assert visible == "Primero pienso.\n\n"
    assert s.en_llamada and s.bloque == XML


def test_splitter_texto_que_se_parece_al_marcador():
    visible, s = _stream(["a <tool", "_x> b <", "tool_ca", "ll"])
    assert visible == "a <tool_x> b <tool_call"       # nunca llego a completarse el marcador: se devuelve todo
    assert not s.en_llamada


def test_splitter_inactivo_deja_pasar_todo():
    visible, s = _stream(["<tool_call>", "x"], activo=False)
    assert visible == "<tool_call>x" and not s.en_llamada


def test_parar_en_cadenas():
    assert parar_en_cadenas("abc</x>def", ["</x>", "def"]) == 3
    assert parar_en_cadenas("abc", ["zz"]) is None
    assert parar_en_cadenas("abc", [""]) is None


# ── Normalizacion de mensajes OpenAI ────────────────────────────────────────────────────────────

def _api():
    from nucleo.transformer.server import api_openai
    return api_openai


def _msgs(*lista):
    api = _api()
    return [api.ChatMessage(**m) for m in lista]


def test_normaliza_roles_contenido_y_argumentos():
    api = _api()
    out = api._normalizar_mensajes(_msgs(
        {"role": "developer", "content": "Eres util."},
        {"role": "user", "content": [{"type": "text", "text": "hola"}, {"type": "image_url", "image_url": {"url": "x"}}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "contenido"},
        {"role": "system", "content": "tardio"},
    ))
    assert out[0] == {"role": "system", "content": "Eres util."}
    assert "hola" in out[1]["content"] and "imagen omitida" in out[1]["content"]
    assert out[2]["content"] == "" and out[2]["tool_calls"][0]["function"]["arguments"] == {"path": "a.py"}
    assert out[3]["role"] == "tool"
    assert out[4] == {"role": "user", "content": "tardio"}       # un system que no es el primero pasa a usuario


def test_varios_system_iniciales_se_fusionan():
    out = _api()._normalizar_mensajes(_msgs(
        {"role": "system", "content": "A"}, {"role": "system", "content": "B"}, {"role": "user", "content": "x"}))
    assert [m["role"] for m in out] == ["system", "user"] and out[0]["content"] == "A\n\nB"


def test_argumentos_invalidos_no_rompen():
    api = _api()
    assert api._argumentos_dict("") == {} and api._argumentos_dict("no json") == {"input": "no json"}
    assert api._argumentos_dict({"a": 1}) == {"a": 1}


# ── Plantilla real de Qwen3.8 con herramientas ──────────────────────────────────────────────────

QWEN = ROOT / "models" / "Qwen3.8-27B-text"


@pytest.mark.skipif(not (QWEN / "tokenizer.json").exists(), reason="falta models/Qwen3.8-27B-text")
def test_plantilla_qwen_con_tools_y_ciclo_de_herramienta():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(QWEN))
    msgs = _api()._normalizar_mensajes(_msgs(
        {"role": "system", "content": "Eres un agente."},
        {"role": "user", "content": "lee a.py"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py", "line": 3}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "print(1)"},
    ))
    texto = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert "<tools>" in texto and '"name": "read_file"' in texto
    assert "<function=read_file>" in texto and "<parameter=path>\na.py\n</parameter>" in texto
    assert "<tool_response>\nprint(1)\n</tool_response>" in texto
    assert texto.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    # lo que el modelo escriba de vuelta en ese mismo formato se parsea a la misma llamada
    _, ll = parse_tool_calls("<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=line>\n3\n</parameter>\n</function>\n</tool_call>", TOOLS)
    assert json.loads(ll[0]["function"]["arguments"]) == {"path": "a.py", "line": 3}


# ── Detokenizado incremental ────────────────────────────────────────────────────────────────────

class _TokBytes:
    """Tokenizer de juguete: cada id es un byte UTF-8; decode devuelve U+FFFD si queda un caracter cortado."""
    def decode(self, ids, skip_special_tokens=True):
        return bytes(ids).decode("utf-8", errors="replace")


def test_detokenizador_no_emite_caracteres_a_medias():
    from nucleo.transformer.server.inference_queue import _Detokenizador
    d = _Detokenizador(_TokBytes())
    salida = [d.add(b) for b in "añ😀b".encode("utf-8")]
    assert "�" not in "".join(salida)
    assert "".join(salida) + d.flush() == "añ😀b"
    assert "" in salida                                  # mientras el caracter estaba incompleto no emitio nada
