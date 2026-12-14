@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
rem Checks every .xeiron next to this script (or the files/folders given as arguments). See verify_xeiron.py.
setlocal
set "PY="
py -3 -I -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>&1 && set "PY=py -3"
if not defined PY python -I -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>&1 && set "PY=python"
if not defined PY (
    echo ERROR: Python 3.8 or newer was not found. Install it from https://www.python.org/downloads/
    set "RC=2"
    goto :end
)
rem -I: isolated mode, so no module is loaded from the downloaded folder
%PY% -I "%~dp0verify_xeiron.py" %*
set "RC=%ERRORLEVEL%"
:end
echo.
if not defined XEIRON_NO_PAUSE pause
exit /b %RC%
