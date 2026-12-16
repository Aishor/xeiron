# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Las pruebas no deben apuntar usos en la base de datos de verdad."""
import os
import tempfile

os.environ["XEIRON_ESTADISTICAS"] = os.path.join(tempfile.mkdtemp(), "estadisticas.db")
