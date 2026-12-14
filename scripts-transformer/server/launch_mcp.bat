@echo off
setlocal EnableDelayedExpansion

REM -------------------------------------------------------------
REM  XEIRON MCP Server - Script de arranque
REM  Servidor MCP para integracion con agentes IA (Claude Code, etc.)
REM -------------------------------------------------------------

REM -- Parametros editables --
set "XEIRON_SERVER_URL=http://127.0.0.1:8080"

REM -- Navegar a la raiz del repositorio xeiron --
pushd "%~dp0..\.."

REM -- Asegurar PYTHONPATH --
if defined PYTHONPATH (
    set "PYTHONPATH=%CD%;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%CD%"
)

REM -- Resolver interprete de Python --
set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
    call ".venv\Scripts\activate.bat"
    echo [*] Entorno virtual activado: .venv
) else if exist "..\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%CD%\..\.venv\Scripts\python.exe"
    call "..\.venv\Scripts\activate.bat"
    echo [*] Entorno virtual activado: ..\.venv
)

echo [*] Arrancando servidor MCP XEIRON...
echo     Python   : !PYTHON_EXE!
echo     Conecta  : %XEIRON_SERVER_URL%
echo.

"!PYTHON_EXE!" -m mcp_server.server %*

echo.
echo [*] Servidor MCP detenido.
popd
pause
