# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# mcp_server/__init__.py
# -*- coding: utf-8 -*-
"""XEIRON MCP Server — Herramientas para agentes IA (Claude Code, etc.)."""

# Ajustes del usuario (mcp_server/config.json): se vuelcan al entorno ANTES de que server/agente/memoria/panel
# lean sus variables. El entorno ya definido manda sobre el fichero.
from mcp_server import ajustes as _ajustes

_ajustes.aplicar()
