# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# mcp_server/panel_auto.py
# -*- coding: utf-8 -*-
"""
Arranque automático del panel al levantar el servidor XEIRON. Solo stdlib.

Se configura desde el propio panel (se guarda en configs/panel.json) o con variables de entorno,
que si están definidas mandan sobre el fichero:
    XEIRON_PANEL=0|1             levantar el panel con el servidor
    XEIRON_PANEL_NAVEGADOR=0|1   enseñar el panel en su ventana
    PANEL_PORT=8765
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from urllib import request as urlrequest

_RAIZ = Path(__file__).resolve().parent.parent
FICHERO = _RAIZ / "configs" / "panel.json"
_DEFECTO = {"activar": True, "navegador": True, "encender": True}     # encender: el servidor, al abrir XEIRON desde su acceso directo
_ENTORNO = {"activar": "XEIRON_PANEL", "navegador": "XEIRON_PANEL_NAVEGADOR"}


def leer_config() -> dict:
    """Configuración efectiva y qué claves están fijadas por el entorno."""
    cfg = dict(_DEFECTO)
    try:
        datos = json.loads(FICHERO.read_text(encoding="utf-8"))
        cfg.update({k: bool(v) for k, v in datos.items() if k in _DEFECTO})
    except (OSError, ValueError, AttributeError):
        pass
    fijadas = []
    for clave, var in _ENTORNO.items():
        if os.environ.get(var) in ("0", "1"):
            cfg[clave] = os.environ[var] == "1"
            fijadas.append(clave)
    cfg["fijadas_por_entorno"] = fijadas
    return cfg


def guardar_config(cambios: dict) -> dict:
    actual = {k: v for k, v in leer_config().items() if k in _DEFECTO}
    actual.update({k: bool(v) for k, v in cambios.items() if k in _DEFECTO})
    FICHERO.parent.mkdir(parents=True, exist_ok=True)
    FICHERO.write_text(json.dumps(actual, indent=1), encoding="utf-8")
    return leer_config()


def version() -> str:
    """Fecha del fichero más nuevo del panel: distingue un panel que se quedó abierto desde antes de una actualización."""
    carpeta = Path(__file__).resolve().parent
    return str(max(f.stat().st_mtime_ns for p in ("*.py", "panel_web/*") for f in carpeta.glob(p)))


def _version_abierta(url: str) -> str | None:
    """Versión del panel que responde en `url` ("" si es anterior a este aviso; None si no hay ninguno)."""
    try:
        with urlrequest.urlopen(f"{url}api/estado", timeout=1.0) as r:
            d = json.loads(r.read().decode("utf-8"))
            return str(d.get("version", "")) if "xeiron_url" in d else None
    except (OSError, ValueError):
        return None


def _lanzar(puerto: int, url_servidor: str) -> None:
    from mcp_server import app               # aquí dentro: app importa este módulo
    app._lanzar_panel(puerto, url_servidor)


def _enseñar(url: str) -> None:
    """La misma ventana que abre el acceso directo; si ya hay una de XEIRON, no se repite."""
    from mcp_server import app
    if os.name != "nt" or not app._ventanas():
        app.abrir_ventana(url)


def levantar_si_procede(host: str, puerto_servidor: int) -> str:
    """Levanta el panel (si no está ya) y enseña su ventana, según la configuración. Devuelve un texto para el log.
    Los avisos van a stderr: por stdout habla el conector MCP."""
    cfg = leer_config()
    if not cfg["activar"]:
        return "Panel: arranque automático desactivado (se activa en configs/panel.json o XEIRON_PANEL=1)"
    puerto = int(os.environ.get("PANEL_PORT", "8765"))
    url = f"http://127.0.0.1:{puerto}/"
    cliente = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    abierta = _version_abierta(url)
    ya = abierta is not None
    if ya and abierta != version():
        print(f"[!] El panel abierto en {url} es de una versión anterior: ciérralo con su botón de apagado y "
              "vuelve a abrir XEIRON.", file=sys.stderr)
    if not ya:
        _lanzar(puerto, f"http://{cliente}:{puerto_servidor}")

    def abrir():
        for _ in range(40):
            if _version_abierta(url) is not None:
                _enseñar(url)
                return
            time.sleep(0.5)
        print(f"[!] El panel no respondió en {url}; revisa logs/panel_errores.txt.", file=sys.stderr)

    if cfg["navegador"]:
        threading.Thread(target=abrir, daemon=True, name="abrir-panel").start()
    return f"Panel: {url} ({'ya estaba en marcha' if ya else 'arrancado'}{', abriendo su ventana' if cfg['navegador'] else ''})"
