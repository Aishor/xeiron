# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Lanzador del MCP XEIRON: delega en el .venv del proyecto (solo stdlib).

Dónde está el proyecto, por orden: la variable XEIRON_RAIZ (la rellena el manifiesto con la carpeta que elija
el usuario), o el repositorio que contiene este archivo si se ejecuta desde él.
"""
import os
import subprocess
import sys


def _es_raiz(carpeta: str) -> bool:
    return bool(carpeta) and os.path.isfile(os.path.join(carpeta, "mcp_server", "server.py"))


def buscar_raiz(entorno=None, aqui=None):
    """Devuelve la carpeta del proyecto o None."""
    entorno = os.environ if entorno is None else entorno
    indicada = (entorno.get("XEIRON_RAIZ") or "").strip()
    if indicada:
        return indicada if _es_raiz(indicada) else None
    carpeta = os.path.dirname(os.path.abspath(aqui or __file__))
    for _ in range(5):                                   # mcp_server/mcpb/server -> raíz del repositorio
        if _es_raiz(carpeta):
            return carpeta
        carpeta = os.path.dirname(carpeta)
    return None


def buscar_python(raiz: str) -> str:
    sub = os.path.join("Scripts", "python.exe") if os.name == "nt" else os.path.join("bin", "python")
    venv = os.path.join(raiz, ".venv", sub)
    return venv if os.path.exists(venv) else sys.executable


def main() -> int:
    raiz = buscar_raiz()
    if raiz is None:
        sys.stderr.write("No encuentro el proyecto XEIRON (falta mcp_server/server.py). Indica su carpeta en la "
                         "configuración de la extensión o en la variable XEIRON_RAIZ.\n")
        return 1
    return subprocess.call([buscar_python(raiz), "-m", "mcp_server.server"], cwd=raiz)


if __name__ == "__main__":
    sys.exit(main())
