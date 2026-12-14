@echo off
chcp 65001 >nul
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
setlocal EnableDelayedExpansion

REM -------------------------------------------------------------
REM  XEIRON Panel - Monitor web del servidor (GPU, VRAM, tok/s, modelos)
REM  Proceso independiente del servidor MCP. Abre http://PANEL_HOST:PANEL_PORT/
REM  Requiere el servidor XEIRON en marcha (launch_server.bat) para ver datos de modelos.
REM -------------------------------------------------------------

REM -- Parametros editables (ROL 2.3) --
if not defined PANEL_HOST set "PANEL_HOST=127.0.0.1"
if not defined PANEL_PORT set "PANEL_PORT=8765"
if not defined XEIRON_SERVER_URL set "XEIRON_SERVER_URL=http://127.0.0.1:8080"
if not defined INTERVALO set "INTERVALO=2"
if not defined HISTORIAL set "HISTORIAL=900"

REM -- Navegar a la raiz del repositorio xeiron --
pushd "%~dp0..\.."

REM -- Asegurar PYTHONPATH --
if defined PYTHONPATH (
    set "PYTHONPATH=%CD%;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%CD%"
)

REM -- Resolver interprete de Python (mismo patron que launch_server.bat) --
set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
    echo [*] Entorno virtual: .venv
) else if exist "..\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%CD%\..\.venv\Scripts\python.exe"
    echo [*] Entorno virtual: ..\.venv
)

echo [panel] Python : !PYTHON_EXE!
echo [panel] Web    : http://%PANEL_HOST%:%PANEL_PORT%/
echo [panel] XEIRON : %XEIRON_SERVER_URL%
echo.

"!PYTHON_EXE!" -m mcp_server.panel --host %PANEL_HOST% --port %PANEL_PORT% --xeiron-url %XEIRON_SERVER_URL% --intervalo %INTERVALO% --historial %HISTORIAL% %*
if errorlevel 1 (
    echo [panel] FALLO. Codigo %errorlevel%.
)

echo.
echo [panel] Detenido.
popd
pause
