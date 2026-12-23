# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""El panel no comparte puerto con otro y avisa si el que está abierto es de una versión anterior."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp_server import panel, panel_auto


def test_dos_paneles_no_comparten_puerto():
    s = panel.ServidorPanel(("127.0.0.1", 0), panel.Manejador)
    try:
        with pytest.raises(OSError):
            panel.ServidorPanel(s.server_address, panel.Manejador).server_close()
    finally:
        s.server_close()


@pytest.mark.parametrize("abierta,lanza,avisa", [(None, True, False), ("", False, True), ("vieja", False, True), ("ACTUAL", False, False)])
def test_avisa_del_panel_antiguo(monkeypatch, capsys, abierta, lanza, avisa):
    lanzados = []
    monkeypatch.setattr(panel_auto, "leer_config", lambda: {"activar": True, "navegador": False})
    monkeypatch.setattr(panel_auto, "_lanzar", lambda *a: lanzados.append(a))
    monkeypatch.setattr(panel_auto, "_version_abierta", lambda url: panel_auto.version() if abierta == "ACTUAL" else abierta)
    panel_auto.levantar_si_procede("127.0.0.1", 8080)
    assert bool(lanzados) is lanza and ("versión anterior" in capsys.readouterr().out) is avisa
