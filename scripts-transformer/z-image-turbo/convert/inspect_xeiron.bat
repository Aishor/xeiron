@echo off
chcp 65001 >nul
setlocal
REM SPDX-License-Identifier: GPL-3.0-only
REM Copyright (C) 2026 Axel Rocholl Gullón
REM Parte de XEIRON. Software libre bajo GNU GPL v3 (ver LICENSE). Licencia comercial: xeiron.forge@gmail.com
REM  Muestra la cabecera, el certificado de calidad y la integridad de un .xeiron:  inspect_xeiron.bat ruta\fichero.xeiron
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
for %%i in ("%~dp0..\..\..\") do set "ROOT_DIR=%%~fi"
cd /d "%ROOT_DIR%"
set "PYTHON_EXEC=%ROOT_DIR%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXEC%" set "PYTHON_EXEC=python"
set "PYTHONPATH=%ROOT_DIR%"
if not defined TRITON_DEFAULT_FP_FUSION set "TRITON_DEFAULT_FP_FUSION=1"
if "%~1"=="" ( echo Uso: %~nx0 ruta\fichero.xeiron & exit /b 1 )
"%PYTHON_EXEC%" -u nucleo\transformer\tools\xeiron.py info "%~1"
"%PYTHON_EXEC%" -u nucleo\transformer\tools\inspect_xeiron.py "%~1"
exit /b 0
