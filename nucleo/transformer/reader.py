# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Re-exportación unificada de XeironReader desde nucleo.common.reader.
"""
try:
    from nucleo.common.reader import *
    from nucleo.common.reader import XeironReader
except ImportError:
    from nucleo.common.reader import *
    from nucleo.common.reader import XeironReader
