@echo off
REM SPDX-License-Identifier: GPL-3.0-only
REM Copyright (C) 2026 Axel Rocholl Gullón
REM
REM Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
REM Licencia comercial: xeiron.forge@gmail.com
chcp 65001 >nul
setlocal
REM Servidor XEIRON en automatico: contexto, vision y borrador salen de la ficha de cada modelo y de la VRAM libre.
REM Automatic mode: context, vision and draft follow each model's settings and the free VRAM.
REM Uso / Usage: launch_server_auto.bat [modelo] [opciones del servidor]
cd /d "%~dp0..\.."
set "MODELO=%~1"
if "%MODELO%"=="" set "MODELO=Muse-Glimmer-1.5-30B-A3-S"
set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=.venv\Scripts\python.exe"
if exist ".venv-muse\Scripts\python.exe" set "PYTHON_EXE=.venv-muse\Scripts\python.exe"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PYTHONPATH=%CD%"
set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
if not defined CUDA_VISIBLE_DEVICES set "CUDA_VISIBLE_DEVICES=0"
set "XEIRON_VARIANT=auto"
set "XEIRON_CTX=auto"
set "XEIRON_VISION=auto"
if not defined XEIRON_DEFAULT_MAX_TOKENS set "XEIRON_DEFAULT_MAX_TOKENS=8192"
"%PYTHON_EXE%" -m nucleo.transformer.server.main --host 127.0.0.1 --auto-load "%MODELO%" %2 %3 %4 %5 %6 %7 %8 %9
