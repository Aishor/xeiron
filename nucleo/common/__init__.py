# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
nucleo.common — Componentes comunes y especificación de formato XEIRON.
"""
from .constants import (
    MAGIC, FMT_MAJOR, FMT_MINOR, FILE_EXTENSION, FORMAT_NAME, FORMAT_FULLNAME,
    Flags, QuantFmt, LoadMode, BridgeRole, BridgeProjType, BridgeNorm,
    XEIRON_VERSION_STRING,
)
from .structs import (
    GlobalHeader, TileDescriptor, TensorEntry, BridgeConnector,
    align_up, pad_to_align,
)
from .reader import XeironReader

__all__ = [
    "MAGIC", "FMT_MAJOR", "FMT_MINOR", "FILE_EXTENSION",
    "FORMAT_NAME", "FORMAT_FULLNAME", "XEIRON_VERSION_STRING",
    "Flags", "QuantFmt", "LoadMode",
    "BridgeRole", "BridgeProjType", "BridgeNorm",
    "GlobalHeader", "TileDescriptor", "TensorEntry", "BridgeConnector",
    "XeironReader",
    "align_up", "pad_to_align",
]
