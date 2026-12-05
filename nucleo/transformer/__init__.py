# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
XEIRON — Mesh Hyper-Quantization 5
API pública del paquete transformer.
"""
try:
    from nucleo.common.constants import (
        MAGIC, FMT_MAJOR, FMT_MINOR, FILE_EXTENSION, FORMAT_NAME, FORMAT_FULLNAME,
        Flags, QuantFmt, LoadMode, BridgeRole, BridgeProjType, BridgeNorm,
        XEIRON_VERSION_STRING,
    )
    from nucleo.common.structs import (
        GlobalHeader, TileDescriptor, TensorEntry, BridgeConnector,
        align_up, pad_to_align,
    )
    from nucleo.common.reader import XeironReader
except ImportError:
    from nucleo.common.constants import (
        MAGIC, FMT_MAJOR, FMT_MINOR, FILE_EXTENSION, FORMAT_NAME, FORMAT_FULLNAME,
        Flags, QuantFmt, LoadMode, BridgeRole, BridgeProjType, BridgeNorm,
        XEIRON_VERSION_STRING,
    )
    from nucleo.common.structs import (
        GlobalHeader, TileDescriptor, TensorEntry, BridgeConnector,
        align_up, pad_to_align,
    )
    from nucleo.common.reader import XeironReader

from .bridge import XeironBridge, BridgeLink

__all__ = [
    # Formato
    "MAGIC", "FMT_MAJOR", "FMT_MINOR", "FILE_EXTENSION",
    "FORMAT_NAME", "FORMAT_FULLNAME", "XEIRON_VERSION_STRING",
    # Enums / constantes
    "Flags", "QuantFmt", "LoadMode",
    "BridgeRole", "BridgeProjType", "BridgeNorm",
    # Structs
    "GlobalHeader", "TileDescriptor", "TensorEntry", "BridgeConnector",
    # Clases principales
    "XeironReader",
    "XeironBridge", "BridgeLink",
    # Utilidades
    "align_up", "pad_to_align",
]

__version__ = XEIRON_VERSION_STRING
