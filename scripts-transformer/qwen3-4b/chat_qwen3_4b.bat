@echo off
chcp 65001 >nul
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
setlocal EnableExtensions
REM -------------------------------------------------------------
REM  Chat con Qwen3-4B en formato .xeiron (codificador de texto de Z-Image-Turbo), decodificado con CUDA Graph + GEMV INT8.
REM  Medido en RTX 5070 Ti: ~235 tok/s tras el calentamiento, pico ~3,1 GB de VRAM (A4-L).
REM
REM  Variables (opcionales):
REM     XEIRON_FILE = fichero .xeiron  (por defecto models-export\qwen3-4b-z-image-turbo-textencoder-xeiron\Z-Image-Turbo-TextEncoder-A4-L.xeiron)
REM     XEIRON_BASE = carpeta con config.json y tokenizer de Qwen3-4B (por defecto models\Qwen3-4B)
REM  Un prompt suelto en vez del chat:  chat_qwen3_4b.bat --prompt "Hola"
REM  Cierra antes cualquier servidor XEIRON que tenga la GPU ocupada.
REM -------------------------------------------------------------
for %%i in ("%~dp0..\..") do set "ROOT_DIR=%%~fi"
cd /d "%ROOT_DIR%"
set "PY=%ROOT_DIR%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "PYTHONUTF8=1"
set "TRITON_DEFAULT_FP_FUSION=1"
if not defined XEIRON_FILE set "XEIRON_FILE=%ROOT_DIR%\models-export\qwen3-4b-z-image-turbo-textencoder-xeiron\Z-Image-Turbo-TextEncoder-A4-L.xeiron"
if not defined XEIRON_BASE set "XEIRON_BASE=%ROOT_DIR%\models\Qwen3-4B"
if not exist "%XEIRON_FILE%" ( echo [ERROR] No existe %XEIRON_FILE% ^(define XEIRON_FILE^) & exit /b 1 )
if not exist "%XEIRON_BASE%\config.json" ( echo [ERROR] Falta %XEIRON_BASE%\config.json ^(define XEIRON_BASE^) & exit /b 1 )

if "%~1"=="" (
    "%PY%" -u nucleo\transformer\tools\generate_qwen_xeiron.py --xeiron-path "%XEIRON_FILE%" --base-model-path "%XEIRON_BASE%" --interactive --graph --no-thinking
) else (
    "%PY%" -u nucleo\transformer\tools\generate_qwen_xeiron.py --xeiron-path "%XEIRON_FILE%" --base-model-path "%XEIRON_BASE%" --graph --no-thinking --temperature 0 %*
)
