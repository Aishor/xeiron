# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Añade XEIRON como servidor MCP a Codex (%CODEX_HOME% o ~/.codex/config.toml). No pisa un bloque existente
y guarda copia del config.toml anterior. Solo biblioteca estándar."""
from __future__ import annotations

import os
import re
import shutil
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def bloque(raiz: Path = RAIZ) -> str:
    """El bloque de codex.ejemplo.toml con la carpeta real de este proyecto."""
    plantilla = (raiz / "mcp_server" / "codex.ejemplo.toml").read_text(encoding="utf-8")
    cuerpo = plantilla[plantilla.index("[mcp_servers.xeiron]"):]
    ruta = raiz.as_posix().replace('"', '\\"')
    if not (raiz / ".venv" / "Scripts" / "python.exe").exists():
        cuerpo = cuerpo.replace('command = "C:/ruta/a/xeiron/.venv/Scripts/python.exe"',
                                f'command = "{Path(sys.executable).as_posix()}"')
    return cuerpo.replace("C:/ruta/a/xeiron", ruta)


def instalar(config: Path, raiz: Path = RAIZ) -> str:
    anterior = config.read_text(encoding="utf-8") if config.exists() else ""
    if re.search(r"^\s*\[mcp_servers\.[\"']?xeiron[\"']?[\].]", anterior, re.M):
        return f"XEIRON ya está en {config}: no cambio nada. Para reinstalar, borra su bloque y repite."
    copia = ""
    if anterior:
        destino = config.with_name(f"{config.name}.antes-de-xeiron-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(config, destino)
        copia = f"\nCopia del anterior: {destino}"
    config.parent.mkdir(parents=True, exist_ok=True)
    separador = "" if not anterior else ("\n" if anterior.endswith("\n") else "\n\n")
    config.write_text(anterior + separador + bloque(raiz), encoding="utf-8")
    return f"XEIRON añadido a {config}{copia}\nCierra Codex del todo (también el icono de la bandeja) y ábrelo de nuevo."


if __name__ == "__main__":
    casa = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    print(instalar(casa / "config.toml"))
