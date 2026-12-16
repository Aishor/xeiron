# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""El agente no puede usar git para leer o escribir fuera de su carpeta de trabajo."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_server import agente

CLASE = next(c for c in vars(agente).values() if isinstance(c, type) and "_validar_comando" in vars(c))


def validar(comando):
    return CLASE._validar_comando(SimpleNamespace(python="py"), comando)


@pytest.mark.parametrize("comando", [
    "git diff --no-index a.txt b.txt", "git diff --no-ind a b", "git diff C:/x/.env a.txt", "git diff /etc/passwd a",
    "git diff ../fuera.txt a.txt", "git diff sub/../../fuera a", "git diff ~/x a", "git diff C:\\x\\y a",
    "git diff --output=x", "git log --outp=x", "git diff -O../orden", "git show --ext-diff",
])
def test_git_rechaza_salir_de_la_carpeta(comando):
    with pytest.raises(agente.ErrorHerramienta):
        validar(comando)


@pytest.mark.parametrize("comando", ["git status", "git diff", "git diff HEAD~1 -- src/a.py", "git log --oneline -5",
                                     "git log main..HEAD", "git show HEAD:src/a.py", "git diff --stat"])
def test_git_de_lectura_normal_sigue_funcionando(comando):
    assert validar(comando)[:2] == ["git", "--no-pager"]
