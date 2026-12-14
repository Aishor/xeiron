# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Prueba de integracion REAL (necesita GPU y el servidor en marcha): un agente con herramientas de solo lectura lee
documentos de _Docs/ a traves de /v1/chat/completions y escribe un resumen. Ejercita tool_calls, el historial creciente
(cache de prefijo) y el streaming, igual que lo haria Cline.

    scripts-transformer\\server\\launch_server.bat          (en otra ventana)
    python -m pytest tests/test_servidor_agente_docs.py -s
    python tests/test_servidor_agente_docs.py [ruta_doc ...]    # modo informe: imprime el resumen

Se salta sola si el servidor no responde. Variables: XEIRON_URL, XEIRON_MODEL.
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "_Docs"
URL = os.environ.get("XEIRON_URL", "http://127.0.0.1:8080")
MODELO = os.environ.get("XEIRON_MODEL", "qwen3.8-27b-vbr3p0-3b")
MAX_CARACTERES = 14000                      # un read_file devuelve como mucho esto (~4K tokens)

TOOLS = [
    {"type": "function", "function": {
        "name": "list_files", "description": "Lista los archivos y carpetas de un directorio dentro de _Docs.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "ruta relativa a _Docs, '.' para la raiz"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Lee un documento de texto dentro de _Docs.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "ruta relativa a _Docs"}}, "required": ["path"]}}},
]

SISTEMA = ("Eres un agente que resume documentacion tecnica. Solo puedes usar las herramientas list_files y read_file, "
           "que leen dentro de la carpeta _Docs. Lee los documentos que se te piden y, cuando los hayas leido, "
           "responde con el resumen final en espanol, sin llamar a mas herramientas.")


# ── herramientas reales (solo lectura, confinadas a _Docs) ─────────────────────────────────────────

def _resolver(ruta: str) -> Path:
    p = (DOCS / (ruta or ".")).resolve()
    if DOCS.resolve() != p and DOCS.resolve() not in p.parents:
        raise ValueError("ruta fuera de _Docs")
    return p


def ejecutar(nombre: str, args: dict) -> str:
    try:
        p = _resolver(args.get("path", "."))
        if nombre == "list_files":
            return "\n".join(sorted(f"{x.name}{'/' if x.is_dir() else ''}" for x in p.iterdir()))
        if nombre == "read_file":
            t = p.read_text(encoding="utf-8", errors="replace")
            return t[:MAX_CARACTERES] + (f"\n[... recortado: {len(t)} caracteres en total]" if len(t) > MAX_CARACTERES else "")
        return f"herramienta desconocida: {nombre}"
    except Exception as e:                  # el modelo ve el error y puede corregirse
        return f"ERROR: {e}"


# ── cliente ─────────────────────────────────────────────────────────────────────────────────────

def servidor_vivo() -> bool:
    try:
        urllib.request.urlopen(URL + "/health", timeout=3)
        return True
    except Exception:
        return False


def turno(msgs):
    """Una peticion en streaming -> (texto, tool_calls, usage, ttft_s, total_s)."""
    cuerpo = json.dumps({"model": MODELO, "messages": msgs, "tools": TOOLS, "stream": True, "max_tokens": 1500,
                         "temperature": 0, "stream_options": {"include_usage": True}}).encode()
    r = urllib.request.Request(URL + "/v1/chat/completions", cuerpo, {"Content-Type": "application/json"})
    t0, t1, texto, llamadas, usage = time.time(), None, "", {}, None
    for linea in urllib.request.urlopen(r, timeout=900):
        linea = linea.decode().strip()
        if not linea.startswith("data: ") or linea.endswith("[DONE]"):
            continue
        e = json.loads(linea[6:])
        if e.get("error"):
            raise RuntimeError(e["error"]["message"])
        usage = e.get("usage") or usage
        if not e["choices"]:
            continue
        d = e["choices"][0]["delta"]
        if (d.get("content") or d.get("tool_calls")) and t1 is None:
            t1 = time.time()
        texto += d.get("content") or ""
        for c in d.get("tool_calls") or []:
            llamadas[c["index"]] = c
    return texto, [llamadas[i] for i in sorted(llamadas)], usage, (t1 or time.time()) - t0, time.time() - t0


def agente(tarea: str, max_turnos: int = 8, verbose: bool = True):
    """Bucle de herramientas. Devuelve (resumen_final, historial_de_llamadas, turnos)."""
    msgs = [{"role": "system", "content": SISTEMA}, {"role": "user", "content": tarea}]
    llamadas_hechas, turnos = [], []
    for i in range(1, max_turnos + 1):
        texto, llamadas, usage, ttft, total = turno(msgs)
        turnos.append({"prompt": usage["prompt_tokens"], "ttft": ttft, "total": total, "llamadas": len(llamadas)})
        if verbose:
            print(f"  turno {i}: prompt {usage['prompt_tokens']:>6} tok | TTFT {ttft:5.2f}s | total {total:5.2f}s | "
                  f"{[c['function']['name'] + ' ' + c['function']['arguments'] for c in llamadas] or 'respuesta final'}")
        if not llamadas:
            return texto.strip(), llamadas_hechas, turnos
        msgs.append({"role": "assistant", "content": texto or None,
                     "tool_calls": [{"id": c["id"], "type": "function", "function": c["function"]} for c in llamadas]})
        for c in llamadas:
            args = json.loads(c["function"]["arguments"] or "{}")
            llamadas_hechas.append((c["function"]["name"], args))
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": ejecutar(c["function"]["name"], args)})
    return "", llamadas_hechas, turnos


# ── tests ───────────────────────────────────────────────────────────────────────────────────────

pytestmark = pytest.mark.skipif(not servidor_vivo(), reason=f"servidor XEIRON no disponible en {URL}")


def test_herramientas_confinadas_a_docs():
    assert "ERROR" in ejecutar("read_file", {"path": "../README.md"})
    assert "produccion/" in ejecutar("list_files", {"path": "."})


def test_agente_lee_un_documento_y_lo_resume():
    resumen, llamadas, turnos = agente(
        "Lee el documento produccion/Qwen3.8-27B.md y resumelo en 5 o 6 lineas: que modelo es, "
        "que cuantizacion usa y que velocidad y memoria consigue.")
    print("\n--- RESUMEN ---\n" + resumen)
    leidos = [a["path"] for n, a in llamadas if n == "read_file"]
    assert any(p.replace("\\", "/").endswith("Qwen3.8-27B.md") for p in leidos), f"no leyo el documento pedido: {llamadas}"
    assert len(resumen) > 200, "resumen demasiado corto o vacio"
    assert "<tool_call>" not in resumen and "<function=" not in resumen, "se filtro el formato interno de herramientas"
    assert "27" in resumen, "el resumen no menciona el modelo (27B)"
    assert turnos[-1]["llamadas"] == 0


def test_agente_explora_y_resume_varios_documentos():
    resumen, llamadas, turnos = agente(
        "Lista la carpeta produccion, lee los documentos Qwen3-4B.md y Gemma-4-12B.md y dime en una frase por documento "
        "de que trata cada uno.", max_turnos=10)
    print("\n--- RESUMEN ---\n" + resumen)
    nombres = {n for n, _ in llamadas}
    leidos = " ".join(a.get("path", "") for n, a in llamadas if n == "read_file")
    assert "list_files" in nombres and "read_file" in nombres
    assert "Qwen3-4B" in leidos and "Gemma-4-12B" in leidos
    assert len(resumen) > 150
    # con el historial creciente la cache de prefijo debe notarse: los turnos 2+ no rehacen el prompt entero
    if len(turnos) >= 3:
        assert max(t["ttft"] for t in turnos[1:]) < turnos[0]["ttft"] + 5


if __name__ == "__main__":
    if not servidor_vivo():
        sys.exit(f"El servidor no responde en {URL}. Arranca scripts-transformer\\server\\launch_server.bat")
    docs = sys.argv[1:] or ["produccion/Qwen3.8-27B.md"]
    print(f"Agente ({MODELO}) leyendo: {', '.join(docs)}\n")
    res, _, tn = agente("Lee estos documentos de _Docs y haz un resumen conjunto claro y fiel (maximo 12 lineas): " + ", ".join(docs), max_turnos=12)
    print("\n=== RESUMEN ===\n" + res)
