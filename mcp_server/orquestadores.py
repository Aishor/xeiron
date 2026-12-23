# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# -*- coding: utf-8 -*-
"""
Agentes orquestadores conectados a XEIRON desde el panel: Hermes, OpenClaw y cualquier otro compatible.

  estado()    qué hay instalado, si usa el modelo local y su actividad (cifras y títulos de tareas; bases abiertas en solo lectura)
  conectar()  añade el modelo local y el servidor MCP `xeiron` a la configuración del orquestador con sus propias órdenes,
              dejando antes una copia. No cambia el modelo por defecto salvo que se pida.
  encargar()  manda una tarea única al orquestador usando el modelo local; la salida queda en logs/panel/orquestadores/

Nunca se abren los ficheros de credenciales de los orquestadores.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
SALIDAS = RAIZ / "logs" / "panel" / "orquestadores"
_NO_VENTANA = 0x08000000 if os.name == "nt" else 0
CTX_MINIMO_HERMES = 64000                # Hermes rechaza modelos con menos contexto
CLAVE_LOCAL = "xeiron-local"             # el servidor no la comprueba salvo que haya XEIRON_API_KEY; los clientes exigen una
_trabajos: dict = {}
_CERROJO = threading.Lock()


class ErrorOrquestador(ValueError):
    pass


def _url_v1() -> str:
    return os.environ.get("XEIRON_SERVER_URL", "http://127.0.0.1:8080").rstrip("/") + "/v1"


def _python() -> str:
    p = RAIZ / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return str(p if p.is_file() else sys.executable)


def _casa_hermes() -> Path:
    if os.environ.get("HERMES_HOME"):
        return Path(os.environ["HERMES_HOME"])
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "hermes"
    return local if os.name == "nt" and local.is_dir() else Path.home() / ".hermes"


def _casa_openclaw() -> Path:
    return Path(os.environ.get("OPENCLAW_STATE_DIR") or Path.home() / ".openclaw")


def _ejecutar(orden: list, segundos: int = 90) -> tuple:
    try:
        s = subprocess.run(orden, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=segundos,
                           stdin=subprocess.DEVNULL, creationflags=_NO_VENTANA)
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, f"{type(e).__name__}: {e}"
    return s.returncode, (s.stdout + s.stderr).strip()[-2000:]


def _puerto_abierto(puerto: int) -> bool:
    with contextlib.closing(socket.socket()) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", puerto)) == 0


def _consulta(db: Path, sql: str) -> list:
    """Solo lectura; [] si la base no existe o cambió de forma en una versión nueva."""
    if not db.is_file():
        return []
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=2)) as con:
            con.row_factory = sqlite3.Row
            return [dict(f) for f in con.execute(sql)]
    except sqlite3.Error:
        return []


def _leer(fichero: Path) -> str:
    try:
        return fichero.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return ""


def _usa_modelo_local(texto: str) -> bool:
    sitio = _url_v1().split("//", 1)[1]
    return sitio in texto or sitio.replace("127.0.0.1", "localhost") in texto


def _hermes() -> dict:
    casa, exe = _casa_hermes(), shutil.which("hermes")
    r = {"id": "hermes", "nombre": "Hermes", "instalado": bool(exe or casa.is_dir()), "ejecutable": exe, "carpeta": str(casa)}
    if not r["instalado"]:
        return r
    try:
        g = json.loads(_leer(casa / "gateway_state.json") or "{}")
    except ValueError:
        g = {}
    vivo = False
    try:
        import psutil
        vivo = bool(g.get("pid")) and psutil.pid_exists(int(g["pid"]))
    except (ImportError, ValueError, TypeError):
        pass
    texto = _leer(casa / "config.yaml")
    r.update(version=g.get("code_version"), agentes_activos=g.get("active_agents") if vivo else 0,
             pasarela="en marcha" if vivo and g.get("gateway_state") == "running" else "parada",
             modelo_local=_usa_modelo_local(texto), mcp=bool(re.search(r"(?m)^mcp_servers:(?:\n[ \t]+.*)*?\n[ \t]+xeiron:", texto)))
    r["sesiones"] = _consulta(casa / "state.db", "SELECT COUNT(*) AS n, COALESCE(SUM(message_count), 0) AS mensajes, MAX(started_at) AS ultima FROM sessions")
    r["uso"] = _consulta(casa / "state.db", "SELECT model AS modelo, SUM(api_call_count) AS llamadas, SUM(input_tokens) AS entrada, "
                                            "SUM(output_tokens) AS salida FROM session_model_usage GROUP BY model ORDER BY 2 DESC LIMIT 12")
    r["tareas"] = _consulta(casa / "kanban.db", "SELECT title AS titulo, status AS estado, assignee AS agente, created_at AS creada "
                                                "FROM tasks ORDER BY created_at DESC LIMIT 30")
    return r


def _openclaw() -> dict:
    casa, exe = _casa_openclaw(), shutil.which("openclaw")
    r = {"id": "openclaw", "nombre": "OpenClaw", "instalado": bool(exe or casa.is_dir()), "ejecutable": exe, "carpeta": str(casa)}
    if r["instalado"]:                   # openclaw.json es JSON5: solo se mira si están nuestras entradas, no se interpreta
        texto = _leer(casa / "openclaw.json")
        r.update(pasarela="en marcha" if _puerto_abierto(18789) else "parada", modelo_local=_usa_modelo_local(texto),
                 mcp="mcp_server.server" in texto)
    return r


def _modelo_valido(modelo: str) -> str:
    modelo = str(modelo or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,119}", modelo):
        raise ErrorOrquestador("carga antes un modelo: hace falta su nombre")
    return modelo


def _ejecutable(cual: str) -> str:
    exe = shutil.which(cual) if cual in ("hermes", "openclaw") else None
    if not exe:
        raise ErrorOrquestador(f"{cual}: no está instalado o no está en el PATH")
    return exe


def estado(modelo: str = "", ctx: int = 0) -> dict:
    with _CERROJO:
        trabajos = [{k: v for k, v in t.items() if k != "proceso"} for t in sorted(_trabajos.values(), key=lambda t: -t["inicio"])[:20]]
    nombre = modelo or "<modelo cargado>"
    return {"orquestadores": [_hermes(), _openclaw()], "trabajos": trabajos, "ctx_corto": bool(ctx and ctx < CTX_MINIMO_HERMES),
            "fragmentos": {
                "openai": f"OPENAI_BASE_URL={_url_v1()}\nOPENAI_API_KEY={CLAVE_LOCAL}\nOPENAI_MODEL={nombre}",
                "mcp": json.dumps({"mcpServers": {"xeiron": {"command": _python(), "args": ["-m", "mcp_server.server"], "cwd": str(RAIZ),
                                                             "env": {"PYTHONPATH": str(RAIZ)}}}}, indent=2, ensure_ascii=False),
                "openclaw": json.dumps(parche_openclaw(nombre, ctx, False), indent=2, ensure_ascii=False)}}


# ── Conectar ───────────────────────────────────────────────────────────────

def ordenes_hermes(exe: str, modelo: str, ctx: int, por_defecto: bool) -> list:
    """`hermes mcp add` pregunta por pantalla; las mismas claves se escriben sin interacción con `config set`."""
    claves = [("providers.xeiron.base_url", _url_v1()), ("providers.xeiron.api_key", CLAVE_LOCAL), ("providers.xeiron.model", modelo),
              ("mcp_servers.xeiron.command", _python()), ("mcp_servers.xeiron.args", json.dumps(["-m", "mcp_server.server"])),
              ("mcp_servers.xeiron.env.PYTHONPATH", str(RAIZ)), ("mcp_servers.xeiron.timeout", "900")]
    if por_defecto:
        claves += [("model.provider", "custom"), ("model.default", modelo), ("model.base_url", _url_v1()), ("model.api_key", CLAVE_LOCAL)]
        claves += [("model.context_length", str(ctx))] if ctx else []
    return [[exe, "config", "set", k, v] for k, v in claves]


def parche_openclaw(modelo: str, ctx: int, por_defecto: bool) -> dict:
    d = {"models": {"mode": "merge", "providers": {"xeiron": {
        "baseUrl": _url_v1(), "apiKey": CLAVE_LOCAL, "api": "openai-completions", "timeoutSeconds": 900,
        "models": [{"id": modelo, "name": f"{modelo} (local)", "reasoning": False, "input": ["text"],
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}, "contextWindow": ctx or 81920, "maxTokens": 8192}]}}},
        "mcp": {"servers": {"xeiron": {"command": _python(), "args": ["-m", "mcp_server.server"], "cwd": str(RAIZ)}}}}
    if por_defecto:
        d["agents"] = {"defaults": {"model": {"primary": f"xeiron/{modelo}"}}}
    return d


def conectar(cual: str, modelo: str, ctx: int = 0, por_defecto: bool = False) -> dict:
    modelo, exe = _modelo_valido(modelo), _ejecutable(cual)
    if cual == "hermes" and ctx and ctx < CTX_MINIMO_HERMES:
        raise ErrorOrquestador(f"Hermes pide al menos {CTX_MINIMO_HERMES} tokens de contexto y el modelo está cargado con {ctx}")
    fichero = _casa_hermes() / "config.yaml" if cual == "hermes" else _casa_openclaw() / "openclaw.json"
    copia = ""
    if fichero.is_file():
        copia = str(fichero.with_name(f"{fichero.name}.antes-de-xeiron-{time.strftime('%Y%m%d-%H%M%S')}"))
        shutil.copy2(fichero, copia)
    if cual == "hermes":
        ordenes = ordenes_hermes(exe, modelo, ctx, por_defecto)
    else:
        SALIDAS.mkdir(parents=True, exist_ok=True)
        parche = SALIDAS / "parche-openclaw.json"
        parche.write_text(json.dumps(parche_openclaw(modelo, ctx, por_defecto), ensure_ascii=False, indent=2), encoding="utf-8")
        ordenes = [[exe, "config", "patch", "--file", str(parche)]]
    for o in ordenes:
        codigo, texto = _ejecutar(o)
        if codigo:
            raise ErrorOrquestador(f"falló «{' '.join(o[1:4])}»: {texto[-400:]}" + (f" · copia anterior: {copia}" if copia else ""))
    return {"ok": True, "copia": copia, "detalle": f"{cual} conectado a {modelo}. Reinícialo para que lo cargue."}


# ── Encargar ───────────────────────────────────────────────────────────────

def orden_encargo(cual: str, exe: str, modelo: str, fichero: str) -> list:
    if cual == "hermes":                 # `chat --query-file` respeta las aprobaciones de Hermes; `-z` se las salta
        return [exe, "chat", "--query-file", fichero, "-Q", "--provider", "custom", "--base-url", _url_v1(),
                "--api-key", CLAVE_LOCAL, "-m", modelo]
    return [exe, "agent", "exec", "--message-file", fichero, "--model", f"xeiron/{modelo}", "--json"]


def encargar(cual: str, modelo: str, tarea: str, carpeta: str = "") -> dict:
    modelo, exe, tarea = _modelo_valido(modelo), _ejecutable(cual), str(tarea or "").strip()
    if not tarea:
        raise ErrorOrquestador("falta la tarea")
    if carpeta and not (Path(carpeta).is_absolute() and Path(carpeta).is_dir()):
        raise ErrorOrquestador("la carpeta debe ser absoluta y existir")
    SALIDAS.mkdir(parents=True, exist_ok=True)
    ident = f"{cual}_{time.time_ns()}"
    entrada = SALIDAS / f"{ident}.txt"
    entrada.write_text(tarea, encoding="utf-8")
    with open(SALIDAS / f"{ident}.log", "wb") as f:
        p = subprocess.Popen(orden_encargo(cual, exe, modelo, str(entrada)), stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, cwd=carpeta or str(SALIDAS), creationflags=_NO_VENTANA)
    t = {"id": ident, "orquestador": cual, "tarea": tarea[:200], "inicio": time.time(), "fin": None, "estado": "en curso", "proceso": p}
    with _CERROJO:
        _trabajos[ident] = t

    def espera():
        codigo = p.wait()
        t["fin"] = time.time()
        if t["estado"] == "en curso":
            t["estado"] = "terminado" if codigo == 0 else f"error ({codigo})"
    threading.Thread(target=espera, daemon=True, name=ident).start()
    return {"ok": True, "id": ident}


def _trabajo(ident: str) -> dict:
    if ident not in _trabajos:
        raise ErrorOrquestador("no existe ese encargo")
    return _trabajos[ident]


def salida(ident: str) -> dict:
    t = _trabajo(ident)
    texto = (SALIDAS / f"{ident}.log").read_text(encoding="utf-8", errors="replace")[-40000:]
    return {"texto": re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", texto), "estado": t["estado"]}


def cancelar(ident: str) -> dict:
    t = _trabajo(ident)
    if t["proceso"].poll() is None:
        t["estado"] = "cancelado"
        if os.name == "nt":              # con sus hijos: el ejecutable de Windows es un lanzador
            _ejecutar(["taskkill", "/PID", str(t["proceso"].pid), "/T", "/F"], 20)
        else:
            t["proceso"].terminate()
    return {"ok": True}
