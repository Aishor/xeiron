#!/usr/bin/env sh
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com
# Checks every .xeiron next to this script (or the files/folders given as arguments). See verify_xeiron.py.
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
for PY in python3 python; do
    if "$PY" -I -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1; then
        # -I: isolated mode, so no module is loaded from the downloaded folder
        exec "$PY" -I "$DIR/verify_xeiron.py" "$@"
    fi
done
echo "ERROR: Python 3.8 or newer was not found. Install it from https://www.python.org/downloads/"
exit 2
