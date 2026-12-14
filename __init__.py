# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Punto de entrada para ComfyUI: al clonar este repositorio en ComfyUI/custom_nodes/ se registran los nodos de
Plugin_ComfyUI y se deja el paquete `nucleo` importable."""
import os
import sys

_RAIZ = os.path.dirname(os.path.abspath(__file__))
if _RAIZ not in sys.path:
    sys.path.insert(0, _RAIZ)

if __package__:  # cargado por ComfyUI como paquete; si no (p. ej. pytest en una carpeta con guion) solo deja `nucleo` importable
    from .Plugin_ComfyUI import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402
else:
    NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = {}, {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
