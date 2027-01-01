# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# mcp_server/server.py
# -*- coding: utf-8 -*-
"""
XEIRON MCP Server — Herramientas para agentes IA.

Expone la inferencia XEIRON como herramientas MCP (Model Context Protocol)
para que agentes como Claude Code puedan invocar nuestros modelos locales
como una herramienta más, no solo como un chat.

Un agente puede: listar modelos y ver su firma, generar texto,
generar imágenes — todo invocando herramientas locales sin API key externa.

Uso:
  python -m mcp_server.server

Configuración para Claude Code (.claude/mcp_config.json):
  {
    "mcpServers": {
      "xeiron": {
        "command": "python",
        "args": ["-m", "mcp_server.server"],
        "cwd": "/ruta/a/xeiron"
      }
    }
  }

El servidor MCP se comunica por stdio (JSON-RPC), NO por HTTP.
Para la inferencia real, hace peticiones HTTP al servidor XEIRON principal
(que debe estar corriendo en el puerto configurado).
"""
from __future__ import annotations

import os
import sys
import json
import ast
import base64
import functools
import logging
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

# NUNCA usar print() en un servidor MCP stdio — corrompe el stream JSON-RPC.
# Usar logging a stderr exclusivamente.
logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                    format="[MCP] %(levelname)s: %(message)s")
logger = logging.getLogger("xeiron-mcp")

# Raíz del proyecto
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mcp_server import ajustes  # noqa: E402
from mcp_server import estadisticas as _estadisticas  # noqa: E402
from mcp_server import firmas as _firmas  # noqa: E402

# URL del servidor XEIRON principal (debe estar corriendo)
XEIRON_SERVER_URL = os.environ.get("XEIRON_SERVER_URL", "http://127.0.0.1:8080")

# Tope de entrada de xeiron_tarea: ~64K tokens (~3,1 caracteres/token medidos), deja margen en el contexto de 81920
MAX_CARACTERES_TAREA = int(os.environ.get("XEIRON_TAREA_MAX_CARACTERES", "200000"))
_NOMBRES_SECRETOS = (".env", "credential", "secret", "id_rsa", ".pem", ".key")

# Autoarranque del servidor cuando una herramienta lo necesita (XEIRON_AUTOARRANQUE=0 lo desactiva)
AUTOARRANQUE = os.environ.get("XEIRON_AUTOARRANQUE", "1") != "0"
VRAM_LIBRE_MIN_MB = int(os.environ.get("XEIRON_VRAM_LIBRE_MIN_MB", "14500"))
ESPERA_ARRANQUE_S = int(os.environ.get("XEIRON_ESPERA_ARRANQUE_S", "240"))

try:
    # mcp 2.x renombró FastMCP -> MCPServer (mcp.server.mcpserver); mcp 1.x lo tiene en mcp.server.fastmcp
    try:
        from mcp.server.mcpserver import MCPServer as FastMCP
    except ImportError:
        from mcp.server.fastmcp import FastMCP
except ImportError:
    logger.error(
        "La librería 'mcp' no está instalada. Instala con: pip install 'mcp[cli]'\n"
        "Requiere Python >= 3.10"
    )
    sys.exit(1)

try:
    import httpx
except ImportError:
    # httpx viene con mcp[cli], pero por si acaso
    logger.error("La librería 'httpx' no está instalada. Instala con: pip install httpx")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════
# SERVIDOR MCP
# ═══════════════════════════════════════════════════════════════════════

mcp = FastMCP(
    "xeiron",
    description="Motor de inferencia local XEIRON. "
                "Modelos LLM y de difusión cuantizados; cada uno indica su firma.",
)


def _con_estadisticas(registrar_tool):
    """Envuelve @mcp.tool() para apuntar cada uso: nombre, si falló, cuánto tardó y modelo. Nunca el contenido."""
    def tool(*args, **kwargs):
        decorar = registrar_tool(*args, **kwargs)

        def envolver(f):
            @functools.wraps(f)
            def contada(*a, **k):
                t0, ok = time.perf_counter(), False
                try:
                    r = f(*a, **k)
                    ok = not str(r).startswith("Error")
                    return r
                finally:
                    modelo = k.get("model") or k.get("model_id") or ""
                    _estadisticas.registrar(f.__name__, ok, (time.perf_counter() - t0) * 1000, str(modelo))
            decorar(contada)
            return contada
        return envolver
    return tool


mcp.tool = _con_estadisticas(mcp.tool)


def _xeiron_get(endpoint: str) -> dict:
    """GET síncrono al servidor XEIRON."""
    url = f"{XEIRON_SERVER_URL}{endpoint}"
    try:
        resp = httpx.get(url, timeout=30.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.ConnectError:
        return {"error": f"No se pudo conectar al servidor XEIRON en {XEIRON_SERVER_URL}. "
                         f"¿Está corriendo? Arranca con: scripts-transformer/server/launch_server.bat"}
    except Exception as e:
        return {"error": str(e)}


def _xeiron_post(endpoint: str, data: dict) -> dict:
    """POST síncrono al servidor XEIRON."""
    url = f"{XEIRON_SERVER_URL}{endpoint}"
    try:
        # Un LLM grande puede tardar: carga en frío (~35 s) + prefill de prompts largos (~900 tok/s) + generación
        resp = httpx.post(url, json=data, timeout=600.0)
        if resp.status_code >= 400:
            try:
                detalle = resp.json().get("detail") or resp.text
            except ValueError:
                detalle = resp.text
            return {"error": f"HTTP {resp.status_code}: {detalle}"}
        return resp.json()
    except httpx.ConnectError:
        return {"error": f"No se pudo conectar al servidor XEIRON en {XEIRON_SERVER_URL}. "
                         f"¿Está corriendo? Arranca con: scripts-transformer/server/launch_server.bat"}
    except Exception as e:
        return {"error": str(e)}


# ═══════════════════════════════════════════════════════════════════════
# AUTOARRANQUE DEL SERVIDOR
# ═══════════════════════════════════════════════════════════════════════

def _servidor_vivo() -> bool:
    try:
        return httpx.get(f"{XEIRON_SERVER_URL}/health", timeout=3.0).status_code == 200
    except httpx.HTTPError:
        return False


def _vram_libre_mb() -> Optional[float]:
    try:
        s = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, errors="replace", timeout=10, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return max(float(l) for l in s.stdout.split())  # con varias GPU, la más libre
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _asegurar_servidor(mostrar_panel: bool = True, modelo: str = "") -> Optional[str]:
    """
    Deja el servidor XEIRON en marcha, arrancándolo sin ventana de terminal si está apagado.
    Devuelve None si está listo, o el motivo por el que no lo está.
    modelo: el que debe cargar al arrancar (vacío = el de config.json; «ninguno» = sin modelo, y entonces da igual que la GPU esté ocupada); de él depende el entorno de Python que elige launch_server.bat.
    mostrar_panel: levanta el panel y enseña XEIRON en su ventana, según configs/panel.json (False cuando ya lo pide el panel).
    Se para con el botón del panel y la salida queda en logs/xeiron_server_*.txt. Para verlo en una terminal: launch_server.bat a mano.
    """
    if _servidor_vivo():
        return None
    local = any(h in XEIRON_SERVER_URL for h in ("127.0.0.1", "localhost"))
    if not (AUTOARRANQUE and local and os.name == "nt"):
        return f"El servidor XEIRON no responde en {XEIRON_SERVER_URL} y el autoarranque no está disponible."

    # La marca evita que dos llamadas (o dos procesos MCP) lancen dos servidores durante la carga
    marca = _ROOT / "logs" / ".autoarranque_mcp"
    arrancando = marca.exists() and time.time() - marca.stat().st_mtime < ESPERA_ARRANQUE_S
    if not arrancando:
        libre = _vram_libre_mb()
        if modelo != "ninguno" and libre is not None and libre < VRAM_LIBRE_MIN_MB:
            return (f"No arranco el servidor: solo hay {libre:.0f} MB de VRAM libres y hacen falta "
                    f"{VRAM_LIBRE_MIN_MB}. La GPU está ocupada (¿forja, tribunal, ComfyUI o un servidor cargando?).")
        marca.parent.mkdir(exist_ok=True)
        marca.write_text(str(os.getpid()), encoding="utf-8")
        bat = _ROOT / "scripts-transformer" / "server" / "launch_server.bat"
        logger.info(f"Arrancando el servidor XEIRON: {bat}")
        propio = {"XEIRON_AUTO_LOAD": modelo} if modelo else {}
        nada = subprocess.DEVNULL                            # sin heredar el stdout JSON-RPC; el panel se levanta aquí, no desde el servidor
        subprocess.Popen(["cmd.exe", "/c", str(bat)], cwd=str(_ROOT), stdin=nada, stdout=nada, stderr=nada, creationflags=subprocess.CREATE_NO_WINDOW,
                         env={**ajustes.entorno_limpio(), "XEIRON_PANEL": "0", "XEIRON_STUDIO_NAVEGADOR": "0", **propio})
        if mostrar_panel:
            from mcp_server import panel_auto
            try:
                logger.info(panel_auto.levantar_si_procede("127.0.0.1", int(XEIRON_SERVER_URL.rstrip("/").rsplit(":", 1)[-1])))
            except (OSError, ValueError) as e:               # sin panel también se puede trabajar
                logger.warning(f"No se ha podido abrir el panel: {e}")

    limite = time.time() + ESPERA_ARRANQUE_S
    while time.time() < limite:
        time.sleep(3)
        if _servidor_vivo():
            marca.unlink(missing_ok=True)
            return None
    marca.unlink(missing_ok=True)
    return f"El servidor no respondió en {ESPERA_ARRANQUE_S} s; revisa logs/xeiron_server_*.txt."


def _reiniciar_con(modelo: str) -> Optional[str]:
    """Muse y Qwen3.8-27B necesitan versiones distintas de transformers: para pasar de uno a otro hay que reiniciar el servidor."""
    t = _xeiron_get("/xeiron/telemetry")
    if (t.get("inference") or {}).get("active") or any((t.get("queued") or {}).values()):
        return "hay que reiniciar el servidor para cambiar a ese modelo y ahora está respondiendo: espera a que termine."
    from mcp_server import panel_api
    try:
        panel_api.servidor_parar()
    except panel_api.ErrorPanel as e:
        return str(e)
    limite = time.time() + 20
    while time.time() < limite and (_vram_libre_mb() or VRAM_LIBRE_MIN_MB) < VRAM_LIBRE_MIN_MB:
        time.sleep(1)                                    # Windows tarda un poco en devolver la memoria de la tarjeta
    return _asegurar_servidor(modelo=modelo)


# ═══════════════════════════════════════════════════════════════════════
# HERRAMIENTAS MCP
# ═══════════════════════════════════════════════════════════════════════

def _meta_llm() -> dict:
    """id -> meta de /v1/models (has_mtp, has_vision, variant, vision, context_window). Vacío si el servidor no lo da."""
    r = _xeiron_get("/v1/models")
    if "error" in r:
        return {}
    return {m.get("id"): m.get("meta") or {} for m in r.get("data", [])}


def _etiqueta_opciones(meta: dict) -> str:
    """Texto corto con MTP/visión de un modelo: lo que trae el fichero y, si está cargado, lo que quedó activo."""
    if not meta:
        return ""
    trae = [n for n, k in (("MTP", "has_mtp"), ("visión", "has_vision")) if meta.get(k)]
    txt = "trae " + "+".join(trae) if trae else "solo texto"
    if meta.get("loaded"):
        txt += (f" │ activo: {meta.get('variant') or '?'}, visión {meta.get('vision') or 'off'}, "
                f"ctx {meta.get('context_window') or '?'}")
    return txt


@mcp.tool()
def xeiron_list_models() -> str:
    """
    Lista los modelos .xeiron disponibles en el servidor local XEIRON.

    Devuelve información de cada modelo incluyendo:
    - model_id: identificador del modelo
    - type: 'llm' o 'diffusion'
    - bits_per_weight: bits por peso (menor = más comprimido)
    - sqnr_db: SQNR de los pesos en dB (mayor = mejor)
    - firma: oficial, sin firmar, otra clave, alterado o sin comprobar
    - file_size_gb: tamaño del archivo en disco
    - loaded: si está cargado en VRAM actualmente
    - Para LLM: si el fichero trae MTP y visión (has_mtp / has_vision) y, si está cargado,
      la variante y el modo de visión activos

    Si el servidor está apagado, lo arranca (~1 min).
    """
    fallo = _asegurar_servidor()
    if fallo:
        return f"Error: {fallo}"
    result = _xeiron_get("/xeiron/models")
    if "error" in result:
        return f"Error: {result['error']}"

    models = result.get("models", [])
    if not models:
        return "No hay modelos disponibles. Verifica que models-export/ contiene archivos .xeiron."

    meta = _meta_llm()
    lines = ["Modelos XEIRON disponibles:", ""]
    for m in _firmas.completar(models):
        estado = "✅ cargado" if m.get("loaded") else "⬚ disponible"
        extra = _etiqueta_opciones(meta.get(m["model_id"], {}))
        lines.append(
            f"  {m['model_id']:40s} │ {m['type']:10s} │ {m['bits_per_weight']:.1f}b │ "
            f"SQNR {m['sqnr_db_avg']:.1f} dB │ {m['file_size_gb']:.2f} GB │ {_firmas.linea(m['firma'])} │ {estado}"
            + (f" │ {extra}" if extra else "")
        )

    lines.append(f"\nTotal: {len(models)} modelos")
    return "\n".join(lines)


_MIME_IMAGEN = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
                ".gif": "image/gif", ".bmp": "image/bmp"}
MAX_IMAGENES = 32
MAX_BYTES_IMAGEN = 32 * 2 ** 20   # mismos límites que el servidor (vision_runtime)


def _partes_imagen(rutas: list[str]) -> tuple[list[dict], Optional[str]]:
    """
    Lee imágenes del disco (este conector es local) y las codifica en base64 como partes `image_url` de OpenAI.
    El servidor solo acepta base64: nunca URL ni rutas. Devuelve (partes, error).
    """
    if len(rutas) > MAX_IMAGENES:
        return [], f"{len(rutas)} imágenes: el máximo es {MAX_IMAGENES}."
    partes = []
    for r in rutas:
        p = Path(r)
        p = p if p.is_absolute() else _ROOT / p
        mime = _MIME_IMAGEN.get(p.suffix.lower())
        if mime is None:
            return [], f"{p.name}: formato no admitido (usa {', '.join(sorted(_MIME_IMAGEN))})."
        if any(s in p.name.lower() for s in _NOMBRES_SECRETOS):
            return [], f"{p.name} parece contener credenciales; no se envía."
        try:
            if p.stat().st_size > MAX_BYTES_IMAGEN:
                return [], f"{p.name}: más de {MAX_BYTES_IMAGEN // 2 ** 20} MB."
            datos = p.read_bytes()
        except OSError as e:
            return [], f"no se pudo leer {p}: {e}"
        b64 = base64.b64encode(datos).decode("ascii")
        partes.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    return partes, None


def _aviso_vision(model: str, n_imagenes: int) -> str:
    """Si hay imágenes pero el modelo está cargado sin visión, el servidor las sustituye por un aviso: se lo decimos al usuario."""
    if not n_imagenes:
        return ""
    m = _meta_llm().get(model, {})
    if m and m.get("loaded") and (m.get("vision") or "off") == "off":
        return ("\nAVISO: el modelo está cargado con visión 'off': el servidor no vio las imágenes. "
                "Recárgalo con xeiron_load_model(model, vision='demanda').")
    if m and not m.get("has_vision"):
        return "\nAVISO: este modelo no trae torre de visión: las imágenes no se ven."
    return ""


# El cierre real de la plantilla de Qwen va solo en su línea; el texto "</think>" citado dentro del razonamiento
# (p. ej. al analizar este mismo código) no debe cortar la respuesta
_CIERRE_THINK = re.compile(r"(?m)^[ \t]*</think>[ \t]*\r?$")


def _separar_razonamiento(contenido: str) -> tuple[str, bool]:
    """(respuesta sin razonamiento, se encontró el cierre)."""
    m = _CIERRE_THINK.search(contenido)
    return (contenido[m.end():].strip(), True) if m else (contenido, False)


def _leer_respuesta(eleccion: dict, razonar: Optional[bool]) -> tuple[str, bool]:
    """(respuesta sin razonamiento, se quedó sin tokens antes de responder). El razonamiento llega aparte (Cascade-3) o dentro del texto."""
    msg, cortada = eleccion.get("message") or {}, eleccion.get("finish_reason") == "length"
    contenido = msg.get("content") or ""
    if msg.get("reasoning_content"):
        return contenido, cortada and not contenido.strip()
    if razonar is False:                         # la plantilla ya cierra <think> en el prompt: no hay nada que quitar
        return contenido, False
    contenido, cerrado = _separar_razonamiento(contenido)
    return contenido, bool(razonar) and not cerrado and cortada


def _temperatura(model: str, pedida: Optional[float], defecto: float) -> float:
    """La que pida quien llama; si no, la que recomienda el modelo (Cascade-3 entra en bucle con valores bajos); si no, la de la herramienta."""
    if pedida is not None:
        return pedida
    propia = _meta_llm().get(model, {}).get("temperature")
    return defecto if propia is None else propia


@mcp.tool()
def xeiron_chat(
    model: str,
    prompt: str,
    system: str = "Eres un asistente de inteligencia artificial útil, preciso y conciso.",
    max_tokens: int = 512,
    temperature: Optional[float] = None,
    imagenes: Optional[list[str]] = None,
    razonar: Optional[bool] = None,
) -> str:
    """
    Envía un prompt a un modelo LLM XEIRON local y devuelve la respuesta.

    El modelo se carga automáticamente en VRAM si no lo está.
    La respuesta incluye métricas de rendimiento (tok/s, VRAM pico).

    Args:
        model: ID del modelo (ej. 'Qwen3.8-27B-A3-G16')
        prompt: El texto del prompt a enviar
        system: Mensaje de sistema (opcional)
        max_tokens: Máximo de tokens a generar (default: 512)
        temperature: Temperatura de muestreo (0 = greedy, >0 = creativo). Sin indicar: la que recomienda el modelo, o 0.7
        imagenes: rutas de imágenes (png, jpg, webp, gif, bmp; hasta 32 de 32 MB) que el modelo debe mirar.
            Requiere cargarlo con visión: xeiron_load_model(model, vision='demanda'). Con visión 'off'
            el servidor no las ve y el modelo dirá que no puede verlas
        razonar: true = el modelo piensa antes de responder (sube max_tokens a 16384 como mínimo; el
            razonamiento no se devuelve); false = sin pensar; sin indicar = lo que diga el servidor.
            Se aplica solo a esta petición, sin recargar el modelo
    """
    partes, err = _partes_imagen(imagenes or [])
    if err:
        return f"Error: {err}"
    fallo = _asegurar_servidor()
    if fallo:
        return f"Error: {fallo}"

    if razonar:
        max_tokens = max(max_tokens, 16384)  # el razonamiento sale del mismo presupuesto que la respuesta
    contenido_usuario = ([{"type": "text", "text": prompt}] + partes) if partes else prompt
    data = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": contenido_usuario},
        ],
        "max_tokens": max_tokens,
        "temperature": _temperatura(model, temperature, 0.7),
        "stream": False,
    }
    if razonar is not None:
        data["chat_template_kwargs"] = {"enable_thinking": razonar}

    result = _xeiron_post("/v1/chat/completions", data)
    if "error" in result:
        return f"Error: {result['error']}"

    choices = result.get("choices", [])
    if not choices:
        return "No se generó respuesta."

    content, agotada = _leer_respuesta(choices[0], razonar)
    if agotada:
        return f"Error: el razonamiento agotó los {max_tokens} tokens sin llegar a responder; sube max_tokens."
    usage = result.get("usage", {})

    return (
        f"{content}\n\n"
        f"---\n"
        f"Modelo: {model} ({_firmas.de(model)}) │ "
        f"Tokens: {usage.get('prompt_tokens', '?')}→{usage.get('completion_tokens', '?')} │ "
        f"Total: {usage.get('total_tokens', '?')}"
        + _aviso_vision(model, len(partes))
    )


def _modulos_locales(ruta: Path) -> list[Path]:
    """Ficheros .py del propio proyecto que importa `ruta` (un nivel, incluidos los imports dentro de funciones)."""
    try:
        arbol = ast.parse(ruta.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return []
    nombres = []
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Import):
            nombres += [(0, a.name) for a in nodo.names]
        elif isinstance(nodo, ast.ImportFrom):
            base = nodo.module or ""
            nombres.append((nodo.level, base))
            nombres += [(nodo.level, f"{base}.{a.name}".lstrip(".")) for a in nodo.names]
    hallados = []
    for nivel, nombre in nombres:
        if not nombre:
            continue
        # Relativo: desde el paquete; absoluto: la primera carpeta ascendente donde exista el módulo
        raices = [ruta.parents[nivel - 1]] if nivel else list(ruta.parents)
        for raiz in raices:
            f = raiz.joinpath(*nombre.split(".")).with_suffix(".py")
            if f.is_file():
                if f != ruta and f not in hallados and ".venv" not in f.parts:
                    hallados.append(f)
                break
    return hallados


@mcp.tool()
def xeiron_tarea(
    instruccion: str,
    archivos: list[str],
    salida: str = "",
    max_tokens: int = 4096,
    temperature: Optional[float] = None,
    model: str = "",
    incluir_imports: bool = False,
    razonar: bool = False,
) -> str:
    """
    DELEGA en el LLM local una tarea sobre archivos SIN que tengas que leerlos tú.

    Úsala para resumir documentos o logs largos, extraer o clasificar datos, y
    redactar borradores (traducciones, docstrings, READMEs). El conector lee los
    archivos del disco y se los pasa al modelo local: a ti solo te llega la
    respuesta, así que no gastas contexto en la entrada.

    Args:
        instruccion: qué debe hacer el modelo con los archivos (sé concreto y di el formato de salida)
        archivos: rutas de archivos de texto (absolutas o relativas a la raíz del proyecto)
        salida: opcional, archivo NUEVO donde guardar la respuesta; entonces solo se devuelve un extracto
        max_tokens: máximo de tokens a generar
        temperature: temperatura de muestreo. Sin indicar: la que recomienda el modelo, o 0.2
        model: ID del modelo; vacío = el que esté cargado en el servidor
        incluir_imports: actívalo al comparar o explicar código: añade los módulos locales que importan los .py
        razonar: el modelo piensa antes de responder; solo para análisis difíciles (comparar, diagnosticar).
            Más lento y sube max_tokens a 16384 como mínimo; el razonamiento no se devuelve
    """
    if razonar:
        max_tokens = max(max_tokens, 16384)  # el razonamiento sale del mismo presupuesto que la respuesta
    bloques, total = [], 0
    for ruta in archivos:
        p = Path(ruta)
        p = p if p.is_absolute() else _ROOT / p
        if any(s in p.name.lower() for s in _NOMBRES_SECRETOS):
            return f"Error: {p.name} parece contener credenciales; no se envía."
        try:
            texto = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            return f"Error: no se pudo leer {p} como texto UTF-8: {e}"
        total += len(texto)
        bloques.append(f"===== ARCHIVO: {p.name} =====\n{texto}")
    anadidos, omitidos = [], []
    if incluir_imports and total <= MAX_CARACTERES_TAREA:
        dados = [(Path(r) if Path(r).is_absolute() else _ROOT / r).resolve() for r in archivos]
        for origen in [d for d in dados if d.suffix == ".py"]:
            for f in _modulos_locales(origen):
                if f in dados or f.name in anadidos or f.name in omitidos:
                    continue
                if any(x in f.name.lower() for x in _NOMBRES_SECRETOS):
                    continue
                texto = f.read_text(encoding="utf-8", errors="replace")
                if total + len(texto) > MAX_CARACTERES_TAREA:
                    omitidos.append(f.name)
                    continue
                total += len(texto)
                anadidos.append(f.name)
                bloques.append(f"===== ARCHIVO (importado): {f.name} =====\n{texto}")
    if total > MAX_CARACTERES_TAREA:
        return (f"Error: los archivos suman {total} caracteres y el máximo es {MAX_CARACTERES_TAREA}. "
                f"Divide la tarea en varias llamadas.")

    destino = None
    if salida:
        destino = Path(salida)
        destino = destino if destino.is_absolute() else _ROOT / destino
        if destino.exists():
            return f"Error: {destino} ya existe; elige otro nombre (no se sobrescribe)."

    fallo = _asegurar_servidor()
    if fallo:
        return f"Error: {fallo}"

    if not model:
        estado = _xeiron_get("/xeiron/telemetry")
        if "error" in estado:
            return f"Error: {estado['error']}"
        cargados = estado.get("loaded_models") or []
        if not cargados:
            return "Error: no hay ningún modelo cargado; usa xeiron_load_model o indica 'model'."
        model = cargados[0]

    result = _xeiron_post("/v1/chat/completions", {
        "model": model,
        "messages": [
            {"role": "system", "content": "Eres un asistente técnico preciso. Responde en español. "
                                          "Usa solo lo que dicen los archivos, y solo ves los que se te dan: "
                                          "puede haber otros. Si algo no aparece, NUNCA digas que no existe o que "
                                          "no está implementado: ponlo en «No comprobable». Solo afirma una "
                                          "discrepancia si puedes citar la línea textual del archivo que la "
                                          "contradice."},
            {"role": "user", "content": instruccion + "\n\n" + "\n\n".join(bloques)},
        ],
        "max_tokens": max_tokens,
        "temperature": _temperatura(model, temperature, 0.2),
        "stream": False,
        # Siempre explícito: así XEIRON_THINKING del servidor no cambia lo que hace esta herramienta
        "chat_template_kwargs": {"enable_thinking": razonar},
    })
    if "error" in result:
        return f"Error: {result['error']}"
    choices = result.get("choices", [])
    if not choices:
        return "No se generó respuesta."
    contenido, agotada = _leer_respuesta(choices[0], razonar)
    if agotada:
        return (f"Error: el razonamiento agotó los {max_tokens} tokens sin llegar a responder; "
                f"sube max_tokens o divide la tarea.")
    usage = result.get("usage", {})
    pie = (f"---\nModelo local: {model} │ {len(archivos)} archivo(s), {total} caracteres │ "
           f"Tokens: {usage.get('prompt_tokens', '?')}→{usage.get('completion_tokens', '?')}")
    if anadidos:
        pie += f"\nImportados añadidos: {', '.join(anadidos)}"
    if omitidos:
        pie += f"\nAVISO: no cupieron (no vistos por el modelo): {', '.join(omitidos)}"
    if choices[0].get("finish_reason") == "length":
        pie += " │ AVISO: respuesta cortada por max_tokens"

    if destino is None:
        return f"{contenido}\n\n{pie}"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(contenido, encoding="utf-8")
    return f"Guardado en {destino} ({len(contenido)} caracteres). Extracto:\n{contenido[:600]}\n\n{pie}"


@mcp.tool()
def xeiron_refinar(instruccion: str, archivos: list[str], salida: str = "", max_tokens: int = 4096) -> str:
    """
    Trabajo en dos pasadas con dos modelos locales: el LIGERO escribe un borrador y el PESADO lo revisa contra los
    mismos archivos y entrega la versión final. El servidor cambia de modelo solo (~25-45 s por cambio) y deja cargado
    el pesado. Los modelos se eligen en el panel (Modelos → ligero y pesado).

    Args:
        instruccion: qué hay que hacer con los archivos
        archivos: rutas de archivos de texto (deben caber también en el contexto del modelo pesado, que es menor)
        salida: opcional, archivo NUEVO donde guardar la versión final
        max_tokens: máximo de tokens de cada pasada
    """
    if salida and (Path(salida) if Path(salida).is_absolute() else _ROOT / salida).exists():
        return f"Error: {salida} ya existe; elige otro nombre (no se sobrescribe)."
    with tempfile.TemporaryDirectory() as tmp:
        borrador = Path(tmp) / "borrador.md"
        r = xeiron_tarea(instruccion, archivos, salida=str(borrador), max_tokens=max_tokens, model="xeiron-light")
        if r.startswith("Error") or not borrador.is_file():
            return f"Falló el borrador del modelo ligero. {r}"
        final = xeiron_tarea(
            "Revisa borrador.md, escrito por otro modelo para este encargo:\n" + instruccion +
            "\n\nCorrige lo que no cuadre con los demás archivos, completa lo que falte y devuelve SOLO la versión final completa.",
            [*archivos, str(borrador)], salida=salida, max_tokens=max_tokens, model="xeiron-heavy")
        if final.startswith("Error"):
            return f"Falló la revisión del modelo pesado: {final}\n\nBorrador del ligero, sin revisar:\n{borrador.read_text(encoding='utf-8')}"
        return final


@mcp.tool()
def xeiron_model_info(model: str) -> str:
    """
    Muestra información detallada de un modelo .xeiron, incluyendo su
    firma y su SQNR de pesos.

    Args:
        model: ID del modelo (ej. 'qwen3-4b-vbr-4b')
    """
    result = _xeiron_get(f"/xeiron/models/{model}")
    if "error" in result:
        return f"Error: {result['error']}"

    firma = _firmas.completar([dict(result, model_id=result.get("model_id", model))])[0]["firma"]
    lines = [
        f"Modelo: {result.get('model_id', model)}",
        f"Tipo: {result.get('type', 'N/A')}",
        f"Bits/peso: {result.get('bits_per_weight', 0):.2f}",
        f"SQNR de los pesos: {result.get('sqnr_db_avg', 0):.1f} dB",
        f"Tamaño: {result.get('file_size_gb', 0):.2f} GB",
        f"Cargado: {'Sí' if result.get('loaded') else 'No'}",
        f"SHA-256: {result.get('sha256', 'N/A')}",
        f"Firma: {_firmas.linea(firma)}. {firma['explicacion']}",
    ]
    extra = _etiqueta_opciones(_meta_llm().get(result.get("model_id", model), {}))
    if extra:
        lines.append(f"Opciones: {extra}")

    arch = result.get("arch_metadata", {})
    if arch:
        lines.extend([
            f"\nArquitectura:",
            f"  model_type: {arch.get('model_type', 'N/A')}",
            f"  pipeline: {arch.get('pipeline_class', 'N/A')}",
            f"  transformer: {arch.get('transformer_class', 'N/A')}",
        ])

    return "\n".join(lines)


@mcp.tool()
def xeiron_load_model(model: str, variant: str = "", vision: str = "", ctx: int = 0, perfil: str = "",
                      borrador: str = "", cache_kv: str = "", borrador_k: int = 0) -> str:
    """
    Carga un modelo LLM en VRAM (la carga en frío del 27B tarda ~35 s). Si ya está cargado con otras
    opciones, lo recarga (~25-45 s). Lo que dejes vacío sale de la ficha del modelo (panel → Modelos → Ajustes)
    o, si está en automático, lo elige el servidor según la memoria libre de la tarjeta.

    Args:
        model: ID del modelo (ver xeiron_list_models), o xeiron-light / xeiron-heavy
        perfil: auto | rapido | contexto | imagenes | calidad, o un perfil propio del usuario
        variant: normal | kv4 (MTP desconectada) · mtp | mtp-kv4 (MTP conectada; defecto del servidor)
        vision: off (defecto, la torre no ocupa VRAM) | demanda (pesos en RAM, suben a la GPU solo al
            codificar una imagen; recomendada) | residente (siempre en GPU, ~240 MiB fijos más)
        borrador: si | no (vacío = automático). Acelera la respuesta a cambio de memoria
        cache_kv: formato de la caché de contexto, solo Muse: bf16 | int8 | k8v4 | int4 | enr5 | enr4. Más pequeña = más contexto en
            la misma memoria; enr5 y enr4 piden RTX 30 o posterior
        borrador_k: palabras que adelanta el borrador, solo Qwen3.8-27B (1 a 3)
        ctx: contexto en tokens (0 = automático). Con visión residente y ctx grande la VRAM va muy justa
            en G16 y A3-L; A4-S solo cabe con ctx ~8192 en 16 GB
    """
    cuerpo: dict = {"model_id": model}
    if variant:
        cuerpo["variant"] = variant
    if vision:
        cuerpo["vision"] = vision
    if ctx:
        cuerpo["ctx"] = ctx
    if perfil:
        cuerpo["profile"] = perfil
    if borrador:
        cuerpo["draft"] = borrador
    extra = {k: v for k, v in (("cache_kv", cache_kv), ("borrador_k", borrador_k)) if v}
    if extra:
        cuerpo["settings"] = extra
    fallo = _asegurar_servidor()
    if fallo:
        return f"Error: {fallo}"
    result = _xeiron_post("/xeiron/load", cuerpo)
    if "otra versión de transformers" in result.get("error", ""):
        fallo = _reiniciar_con(model)
        if fallo:
            return f"Error: {fallo}"
        result = _xeiron_post("/xeiron/load", cuerpo)
    if "error" in result:
        e = result["error"]
        if e.startswith("HTTP 409"):
            e += " (el modelo está generando: espera a que termine para cambiar sus opciones)"
        elif e.startswith("HTTP 400") and "No cabe" not in e:
            e += " (valor no válido: variant = normal|kv4|mtp|mtp-kv4|dflash; vision = off|demanda|residente)"
        return f"Error: {e}"
    cargado = result.get("model_id", model)
    datos = _xeiron_get(f"/xeiron/models/{cargado}")
    firma = "" if "error" in datos else f"\nFirma: {_firmas.linea(_firmas.completar([dict(datos, model_id=cargado)])[0]['firma'])}"
    return (f"Cargado {cargado} ({result.get('vram_mb', 0):.0f} MB VRAM) │ "
            f"variante: {result.get('variant', '?')} │ visión: {result.get('vision', 'off')} │ "
            f"ctx: {result.get('ctx', '?')}" + (f" │ caché: {result['cache_kv']}" if result.get("cache_kv") else "") + "".join(f"\nAVISO: {a}" for a in result.get("avisos") or []) + firma)


@mcp.tool()
def xeiron_unload_model(model: str) -> str:
    """
    Descarga un modelo de VRAM para liberar memoria.

    Args:
        model: ID del modelo cargado
    """
    result = _xeiron_post("/xeiron/unload", {"model_id": model})
    if "error" in result:
        return f"Error: {result['error']}"
    return f"Descargado {result.get('model_id', model)}"


@mcp.tool()
def xeiron_telemetry() -> str:
    """
    Muestra la telemetría en vivo del servidor XEIRON:
    GPU, VRAM, modelos cargados, tok/s promedio.
    """
    result = _xeiron_get("/xeiron/telemetry")
    if "error" in result:
        return f"Error: {result['error']}"

    gpu = result.get("gpu", {})
    inf = result.get("inference", {})
    loaded = result.get("loaded_models", [])

    lines = [
        f"GPU: {gpu.get('name', 'N/A')}",
        f"VRAM: {gpu.get('vram_used_mb', 0):.0f} / {gpu.get('vram_total_mb', 0):.0f} MB "
        f"({gpu.get('vram_used_pct', 0):.1f}%)",
        f"Utilización GPU: {gpu.get('gpu_utilization', 0)}%",
        f"Temperatura: {gpu.get('temperature_c', 0)}°C",
        f"\nModelos cargados: {', '.join(f'{x} ({_firmas.de(x)})' for x in loaded) if loaded else 'Ninguno'}",
        f"Sesiones totales: {inf.get('total_sessions', 0)}",
        f"tok/s promedio (últimas 10): {inf.get('avg_tok_s_last_10', 0):.1f}",
    ]

    if inf.get("active"):
        lines.extend([
            f"\n🔥 Inferencia activa:",
            f"  Modelo: {inf.get('active_model', 'N/A')} ({_firmas.de(inf.get('active_model'))})",
            f"  Tokens generados: {inf.get('active_tokens', 0)}",
        ])

    return "\n".join(lines)


@mcp.tool()
def xeiron_generate_image(
    prompt: str,
    model: str = "z-image-turbo-4b",
    steps: int = 8,
    width: int = 1024,
    height: int = 1024,
) -> str:
    """
    Genera una imagen usando un modelo de difusión XEIRON local.

    NOTA: Requiere que ComfyUI esté corriendo con el Plugin_ComfyUI de XEIRON.
    Si ComfyUI no está disponible, devuelve un error con instrucciones.

    Args:
        prompt: Descripción de la imagen a generar
        model: ID del modelo de difusión (default: 'z-image-turbo-4b')
        steps: Pasos de difusión (default: 8 para modelos turbo)
        width: Ancho de la imagen (default: 1024)
        height: Alto de la imagen (default: 1024)
    """
    # La generación de imagen se delega al backend ComfyUI
    # por ahora devolvemos un mensaje informativo
    return (
        f"⚠️ La generación de imagen requiere ComfyUI con Plugin_ComfyUI de XEIRON.\n"
        f"\n"
        f"Modelo solicitado: {model}\n"
        f"Prompt: {prompt}\n"
        f"Configuración: {steps} pasos, {width}x{height}\n"
        f"\n"
        f"Para habilitar esta funcionalidad:\n"
        f"1. Instalar ComfyUI\n"
        f"2. Copiar Plugin_ComfyUI/ a ComfyUI/custom_nodes/\n"
        f"3. Arrancar ComfyUI en el puerto por defecto (8188)\n"
        f"4. Configurar COMFYUI_URL=http://127.0.0.1:8188"
    )


# ═══════════════════════════════════════════════════════════════════════
# AGENTE AUTÓNOMO
# ═══════════════════════════════════════════════════════════════════════

from mcp_server import agente as _agente  # noqa: E402
from mcp_server import memoria as _memoria  # noqa: E402


def _memoria_agente():
    """Memoria permanente del agente local; XEIRON_AGENTE_MEMORIA=off la desactiva."""
    if os.environ.get("XEIRON_AGENTE_MEMORIA", "").lower() in ("off", "0", "no"):
        return None
    try:
        return _memoria.MemoriaAgente(_memoria.DIR_MEMORIA)
    except OSError as e:                              # carpeta no escribible: el agente sigue sin memoria
        logging.getLogger(__name__).warning("Sin memoria del agente: %s", e)
        return None


def _cliente_agente(model: str, url: str):
    """(cliente, modelo, error): arranca el servidor local si hace falta y elige el modelo cargado."""
    if not url:
        fallo = _asegurar_servidor()
        if fallo:
            return None, model, fallo
        if not model:
            est = _xeiron_get("/xeiron/telemetry")
            cargados = est.get("loaded_models") or []
            if not cargados:
                return None, model, f"no hay ningún modelo cargado. {est.get('error', '')}".strip()
            model = cargados[0]
    elif not model:
        return None, model, "con un 'url' propio hay que indicar 'model'."
    clave = os.environ.get("XEIRON_AGENTE_API_KEY", "")
    # con el servidor propio se activa el razonamiento: el agente lo necesita para no divagar
    return _agente.ClienteOpenAI(url or XEIRON_SERVER_URL, model, clave, razonar=not url), model, ""


@mcp.tool()
def xeiron_agente_lanzar(
    tarea: str,
    carpeta: str,
    modo: str = "lectura",
    permitir_comandos: bool = False,
    max_pasos: int = 20,
    esperar_s: int = 0,
    model: str = "",
    url: str = "",
    modo_llamadas: str = "auto",
) -> str:
    """
    Lanza un agente que COMPLETA una tarea solo (lee, busca, edita, prueba) en segundo plano.

    Úsalo para encargos con un objetivo claro: arreglar un test, añadir una función,
    documentar archivos, investigar en varios archivos. Planifica, busca, edita y prueba solo.
    Si el resultado se queda a medias, sigue con xeiron_agente_continuar en vez de lanzar otro.
    Devuelve un id; sigue con xeiron_agente_estado y lee el resultado con xeiron_agente_informe.
    Revisa siempre el diff del informe: el modelo puede equivocarse.

    Args:
        tarea: qué debe conseguir, con el criterio de "hecho" (p. ej. qué test debe pasar)
        carpeta: carpeta de trabajo absoluta; no puede salir de ella
        modo: "lectura" (solo mira) o "edicion" (edita y crea archivos; nunca borra)
        permitir_comandos: deja ejecutar python -m pytest, python -m py_compile y git status/diff/log/show (sin GPU)
        max_pasos: turnos máximos del modelo (1-60)
        esperar_s: segundos a esperar antes de devolver (0 = devolver ya)
        model: ID del modelo; vacío = el cargado en XEIRON
        url: endpoint compatible con OpenAI; vacío = el servidor XEIRON local. La clave va en XEIRON_AGENTE_API_KEY
        modo_llamadas: "auto", "nativo" o "texto" (para modelos sin llamadas a herramientas nativas)
    """
    cliente, model, fallo = _cliente_agente(model, url)
    if fallo:
        return f"Error: {fallo}"
    try:
        ag = _agente.Agente(tarea, carpeta, cliente, modo=modo, permitir_comandos=permitir_comandos,
                            max_pasos=max_pasos, ventana=cliente.ventana(), modo_llamadas=modo_llamadas,
                            memoria=_memoria_agente())
        id_trabajo = _agente.lanzar(ag)
    except (ValueError, RuntimeError) as e:
        return f"Error: {e}"
    if esperar_s > 0:
        e = _agente.esperar(id_trabajo, esperar_s)
        if e["estado"] != "en_curso":
            return _agente.informe(id_trabajo)
    return (f"Agente {id_trabajo} en marcha con {model} (ventana {ag.ventana} tokens, hasta {ag.max_pasos} pasos). "
            f"Consulta xeiron_agente_estado.")


@mcp.tool()
def xeiron_agente_estado(id_trabajo: str, esperar_s: int = 0) -> str:
    """
    Estado de un agente: en_curso, terminado, inacabado, bloqueado, cancelado o error.

    Args:
        id_trabajo: id devuelto por xeiron_agente_lanzar
        esperar_s: espera hasta este número de segundos a que termine (máximo 300)
    """
    try:
        e = _agente.esperar(id_trabajo, min(max(esperar_s, 0), 300))
    except KeyError:
        return f"Error: no conozco el agente {id_trabajo}."
    plan = e.get("plan") or []
    return (f"{e['estado']} | paso {e['paso']}/{e['max_pasos']} | último: {e['ultimo'] or '-'}"
            + (f" | plan {e.get('plan_hechos', 0)}/{len(plan)}" if plan else "")
            + (f" | motivo: {e['motivo']}" if e.get("motivo") else "")
            + f" | tokens {e['tokens_entrada']}→{e['tokens_salida']}")


@mcp.tool()
def xeiron_agente_continuar(id_trabajo: str, mensaje: str, max_pasos: int = 20, esperar_s: int = 0,
                            model: str = "", url: str = "") -> str:
    """
    Sigue un agente ya terminado: conserva su conversación, su plan, sus cambios y sus permisos.

    Úsalo para corregirle ("la prueba X sigue fallando"), pedir lo que falta o responder a una duda.

    Args:
        id_trabajo: id del agente terminado, inacabado o bloqueado
        mensaje: la nueva instrucción
        max_pasos: turnos adicionales (1-60)
        esperar_s: segundos a esperar antes de devolver (0 = devolver ya)
        model: ID del modelo; vacío = el cargado en XEIRON
        url: endpoint compatible con OpenAI; vacío = el servidor XEIRON local
    """
    cliente, model, fallo = _cliente_agente(model, url)
    if fallo:
        return f"Error: {fallo}"
    try:
        ag = _agente.continuar(id_trabajo, mensaje, cliente, max_pasos=max_pasos, ventana=cliente.ventana(),
                               memoria=_memoria_agente())
        _agente.lanzar(ag)
    except KeyError:
        return f"Error: no puedo continuar el agente {id_trabajo} (no existe o es anterior a esta versión)."
    except (ValueError, RuntimeError) as e:
        return f"Error: {e}"
    if esperar_s > 0:
        e = _agente.esperar(id_trabajo, esperar_s)
        if e["estado"] != "en_curso":
            return _agente.informe(id_trabajo)
    return f"Agente {id_trabajo} continuando con {model} (hasta {ag.max_pasos} pasos más)."


@mcp.tool()
def xeiron_agente_cancelar(id_trabajo: str) -> str:
    """Pide al agente que pare tras el paso en curso."""
    return "Cancelación pedida." if _agente.cancelar(id_trabajo) else "Ese agente no está en marcha."


@mcp.tool()
def xeiron_agente_informe(id_trabajo: str) -> str:
    """Informe final: estado, diff real de los archivos tocados, comandos ejecutados y respuesta del modelo."""
    try:
        return _agente.informe(id_trabajo)
    except KeyError:
        return f"Error: no conozco el agente {id_trabajo}."


# ═══════════════════════════════════════════════════════════════════════
# RECURSOS MCP
# ═══════════════════════════════════════════════════════════════════════

@mcp.resource("xeiron://models")
def resource_models() -> str:
    """Lista de modelos .xeiron disponibles."""
    return xeiron_list_models()


# ═══════════════════════════════════════════════════════════════════════
# PUNTO DE ENTRADA
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logger.info(f"Iniciando servidor MCP XEIRON (conecta a {XEIRON_SERVER_URL})")
    mcp.run()
