# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# -*- coding: utf-8 -*-
"""
Ajustes del usuario para el servidor XEIRON, el MCP, el agente y el panel: `mcp_server/config.json`.

El fichero agrupa por secciones variables de entorno con su mismo nombre. Orden de prioridad:
    1. variable de entorno ya definida  >  2. config.json  >  3. valor por defecto del código.
`null` o "" = «usa el defecto». Booleanos se guardan como 1/0. Una ruta relativa de carpeta se
resuelve contra la raíz del proyecto. Las claves que empiezan por «_» son comentarios.

Solo biblioteca estándar y sin imprimir en stdout al importarlo (stdout es el canal JSON-RPC del MCP).
Uso:
    from mcp_server import ajustes; ajustes.aplicar()     # lo hace mcp_server/__init__.py al importarse
    python mcp_server/ajustes.py --bat                    # líneas `set "K=V"` para launch_server.bat
    python mcp_server/ajustes.py --mostrar                # qué valdría cada ajuste y de dónde sale
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
FICHERO = Path(os.environ.get("XEIRON_MCP_CONFIG") or Path(__file__).resolve().parent / "config.json")

# Variables que se aceptan (el resto se ignora con un aviso en stderr) y las que son carpetas/ficheros
_PERMITIDAS = re.compile(r"^(XEIRON_[A-Z0-9_]+|PANEL_[A-Z0-9_]+|CUDA_VISIBLE_DEVICES)$")
_RUTAS = {"XEIRON_AGENTE_LOGS", "XEIRON_AGENTE_MEMORIA", "XEIRON_AGENTE_PYTHON"}
_APAGADO = {"off", "0", "no"}


def _aviso(msg: str) -> None:
    if sys.stderr:                       # con pythonw (acceso directo) no hay salida de errores
        sys.stderr.write(f"[ajustes] {msg}\n")


def entorno_limpio() -> dict[str, str]:
    """El entorno sin lo que puso este módulo: un proceso hijo relee config.json en vez de heredar valores viejos como fijados."""
    return {k: v for k, v in os.environ.items() if k not in APLICADAS}


def _texto(clave: str, valor) -> str | None:
    """Valor del JSON como texto de entorno, o None si hay que usar el defecto."""
    if valor is None or valor == "":
        return None
    if isinstance(valor, bool):
        return "1" if valor else "0"
    if isinstance(valor, (dict, list)):
        _aviso(f"{clave}: un valor simple (texto, número o true/false), no {type(valor).__name__}")
        return None
    texto = str(valor)
    if clave in _RUTAS and texto.lower() not in _APAGADO and not Path(texto).is_absolute():
        texto = str(RAIZ / texto)
    return texto


def leer(fichero: Path | None = None) -> dict[str, str]:
    """Variables definidas en el fichero (secciones o claves sueltas), ya como texto. Nunca lanza."""
    fichero = fichero or FICHERO
    try:
        datos = json.loads(fichero.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        _aviso(f"no se pudo leer {fichero}: {e}")
        return {}
    if not isinstance(datos, dict):
        _aviso(f"{fichero}: debe ser un objeto JSON")
        return {}
    salida: dict[str, str] = {}

    def recoger(objeto: dict, nivel: int) -> None:
        for clave, valor in objeto.items():
            if clave.startswith("_"):
                continue
            if isinstance(valor, dict) and nivel == 0:
                recoger(valor, 1)          # sección: se aplanan sus variables
            elif _PERMITIDAS.match(clave):
                t = _texto(clave, valor)
                if t is not None:
                    salida[clave] = t
            else:
                _aviso(f"{clave}: ajuste desconocido (solo XEIRON_*, PANEL_* y CUDA_VISIBLE_DEVICES); se ignora")

    recoger(datos, 0)
    return salida


APLICADAS: set[str] = set()     # las que puso este módulo (las demás del entorno las fijó el usuario)


def aplicar(fichero: Path | None = None) -> dict[str, str]:
    """Pone en os.environ lo que el entorno no tenga ya. Devuelve lo aplicado."""
    puestas = {}
    for k, v in leer(fichero).items():
        if k not in os.environ:
            os.environ[k] = v
            puestas[k] = v
    APLICADAS.update(puestas)
    return puestas


def _main(argv: list[str]) -> int:
    if "--bat" in argv:
        for k, v in leer().items():
            if k not in os.environ and not any(c in v for c in '"%!\r\n'):   # comillas, % y ! romperían el .bat
                print(f'set "{k}={v}"')
        return 0
    if "--mostrar" in argv:
        for k, v in leer().items():
            print(f"{k:34s} = {os.environ.get(k, v)}   [{'entorno' if k in os.environ else 'config.json'}]")
        return 0
    sys.stderr.write(__doc__ or "")
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
