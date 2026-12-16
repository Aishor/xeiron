@echo off
chcp 65001 >nul
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
rem Doble clic: anade XEIRON a Codex (app de escritorio y CLI).
set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -X utf8 "%~dp0instalar_codex.py"
pause
