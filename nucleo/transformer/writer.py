# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Re-exportación unificada de XeironWriter desde nucleo.common.writer.
"""
try:
    from nucleo.common.writer import *
    from nucleo.common.writer import XeironWriter
except ImportError:
    from nucleo.common.writer import *
    from nucleo.common.writer import XeironWriter
