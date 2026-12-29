@echo off
chcp 65001 >nul
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
REM -------------------------------------------------------------
REM  XEIRON - Crea en el escritorio el acceso directo "XEIRON", con su icono.
REM  Al abrirlo: panel en su propia ventana y modelo encendido (se puede quitar en Ajustes).
REM -------------------------------------------------------------
pushd "%~dp0..\.."
set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
) else if exist "..\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%CD%\..\.venv\Scripts\python.exe"
)
"%PYTHON_EXE%" -m mcp_server.app --acceso
popd
pause
