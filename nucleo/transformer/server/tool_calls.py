# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# nucleo/transformer/server/tool_calls.py
# -*- coding: utf-8 -*-
"""
Llamadas a herramientas (function calling) para el endpoint OpenAI del servidor XEIRON.

La plantilla de chat de Qwen3.8 ya sabe renderizar `tools=` en el prompt y pide al modelo responder con

    <tool_call>
    <function=nombre>
    <parameter=clave>
    valor
    </parameter>
    </function>
    </tool_call>

Este modulo hace la mitad que faltaba: convertir ese texto en `tool_calls` de OpenAI (parse_tool_calls) y,
en streaming, dejar pasar el texto normal sin filtrar el marcador a medias (ToolStreamSplitter).
Tambien se entiende el formato JSON de Qwen3 (`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`).
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

TOOL_ABRE = "<tool_call>"
TOOL_CIERRA = "</tool_call>"

_RE_BLOQUE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.DOTALL)
_RE_FUNCION = re.compile(r"<function=([^>\s]+)\s*>(.*?)(?:</function>|\Z)", re.DOTALL)
_RE_PARAM = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|\Z)", re.DOTALL)


def _esquema_params(tools: Optional[List[dict]], nombre: str) -> Dict[str, dict]:
    """Propiedades (JSON Schema) de los parametros de la herramienta `nombre`, o {} si no se conocen."""
    for t in tools or []:
        f = t.get("function", t) if isinstance(t, dict) else {}
        if f.get("name") == nombre:
            return (f.get("parameters") or {}).get("properties") or {}
    return {}


def _valor(crudo: str, esquema: Optional[dict]) -> Any:
    """La plantilla escribe '\\nvalor\\n': se quita un salto inicial y uno final. Un parametro 'string' se deja tal cual;
    el resto (number, boolean, array, object o sin esquema) se intenta leer como JSON y, si no es JSON valido, queda como texto."""
    if crudo.startswith("\n"):
        crudo = crudo[1:]
    if crudo.endswith("\n"):
        crudo = crudo[:-1]
    tipo = (esquema or {}).get("type")
    if tipo == "string":
        return crudo
    try:
        v = json.loads(crudo)
    except (ValueError, TypeError):
        return crudo
    if tipo is None and not isinstance(v, (dict, list)):
        return crudo                     # sin esquema: "123" o "true" podrian ser texto; solo estructuras se promueven
    return v


def _llamada(nombre: str, argumentos: Dict[str, Any]) -> dict:
    return {
        "id": "call_" + uuid.uuid4().hex[:24],
        "type": "function",
        "function": {"name": nombre, "arguments": json.dumps(argumentos, ensure_ascii=False)},
    }


def _parse_bloque(cuerpo: str, tools: Optional[List[dict]]) -> Optional[dict]:
    cuerpo = cuerpo.strip()
    m = _RE_FUNCION.search(cuerpo)
    if m:
        nombre, interior = m.group(1), m.group(2)
        esquema = _esquema_params(tools, nombre)
        args = {k: _valor(v, esquema.get(k)) for k, v in _RE_PARAM.findall(interior)}
        return _llamada(nombre, args)
    if cuerpo.startswith("{"):           # formato JSON de Qwen3
        try:
            d = json.loads(cuerpo)
        except ValueError:
            return None
        if isinstance(d, dict) and isinstance(d.get("name"), str):
            a = d.get("arguments", d.get("parameters", {}))
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except ValueError:
                    a = {"input": a}
            return _llamada(d["name"], a if isinstance(a, dict) else {})
    return None


def parse_tool_calls(texto: str, tools: Optional[List[dict]] = None,
                     cortado: bool = False) -> Tuple[str, List[dict]]:
    """(texto_sin_llamadas, [tool_call de OpenAI]). Un bloque sin parsear se conserva como texto para no perder la respuesta.

    cortado=True indica que la generacion acabo por max_tokens: entonces un bloque sin </tool_call> esta incompleto
    (p. ej. un write_file con el contenido a medias) y NO se convierte en llamada; queda como texto. Si la generacion
    acabo de forma natural, un bloque sin cerrar se sigue recuperando."""
    llamadas: List[dict] = []
    trozos: List[str] = []
    ultimo = 0
    for m in _RE_BLOQUE.finditer(texto):
        incompleto = cortado and not m.group(0).rstrip().endswith(TOOL_CIERRA)
        c = None if incompleto else _parse_bloque(m.group(1), tools)
        trozos.append(texto[ultimo:m.start()])
        if c is None:
            trozos.append(m.group(0))
        else:
            llamadas.append(c)
        ultimo = m.end()
    trozos.append(texto[ultimo:])
    return "".join(trozos).strip(), llamadas


class ToolStreamSplitter:
    """Separa, en streaming, el texto visible del bloque <tool_call>. feed() devuelve el texto que ya se puede emitir
    como contenido (retiene la cola que podria ser el inicio del marcador); cuando aparece el marcador, todo lo que
    sigue se acumula en `bloque` y no se emite. finish() devuelve el texto retenido si nunca hubo llamada."""

    def __init__(self, activo: bool = True):
        self.activo = activo
        self._pendiente = ""
        self.bloque = ""
        self.en_llamada = False

    def feed(self, pieza: str) -> str:
        if not self.activo:
            return pieza
        if self.en_llamada:
            self.bloque += pieza
            return ""
        self._pendiente += pieza
        i = self._pendiente.find(TOOL_ABRE)
        if i >= 0:
            fuera = self._pendiente[:i]
            self.bloque = self._pendiente[i:]
            self._pendiente = ""
            self.en_llamada = True
            return fuera
        # retener el sufijo mas largo que sea prefijo del marcador
        for n in range(min(len(TOOL_ABRE) - 1, len(self._pendiente)), 0, -1):
            if TOOL_ABRE.startswith(self._pendiente[-n:]):
                fuera, self._pendiente = self._pendiente[:-n], self._pendiente[-n:]
                return fuera
        fuera, self._pendiente = self._pendiente, ""
        return fuera

    def finish(self) -> str:
        fuera, self._pendiente = self._pendiente, ""
        return fuera


def parar_en_cadenas(texto: str, stops: List[str]) -> Optional[int]:
    """Indice donde empieza la primera cadena de `stops` en `texto`, o None."""
    mejor = None
    for s in stops:
        if not s:
            continue
        i = texto.find(s)
        if i >= 0 and (mejor is None or i < mejor):
            mejor = i
    return mejor
