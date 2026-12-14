@echo off
chcp 65001 >nul
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
setlocal EnableExtensions
REM -------------------------------------------------------------
REM  Qwen3-VL-4B en formato .xeiron (codificador de Krea-2-Turbo con torre de vision): responde a un texto o describe una imagen.
REM  Es una comprobacion con la cache dinamica de transformers (~4 tok/s, pico ~3 GB de VRAM con A4-L), no el camino rapido de Qwen3-4B.
REM
REM  Uso:  chat_qwen3_vl_4b.bat "Explica que es un codificador de texto."
REM        chat_qwen3_vl_4b.bat "Describe la imagen en dos frases." foto.png
REM  Variables (opcionales):
REM     XEIRON_FILE = fichero .xeiron COMPLETO, con torre de vision (por defecto models-export\qwen3-4b-vl-krea-2-turbo-textencoder-xeiron\Krea-2-Turbo-TextEncoder-VL-A4-L.xeiron)
REM     XEIRON_BASE = carpeta con config.json y tokenizer del Qwen3-VL-4B (por defecto models\Qwen3-VL-4B)
REM  Cierra antes cualquier servidor XEIRON que tenga la GPU ocupada.
REM -------------------------------------------------------------
for %%i in ("%~dp0..\..") do set "ROOT_DIR=%%~fi"
cd /d "%ROOT_DIR%"
set "PY=%ROOT_DIR%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "PYTHONUTF8=1"
set "TRITON_DEFAULT_FP_FUSION=1"
if not defined XEIRON_FILE set "XEIRON_FILE=%ROOT_DIR%\models-export\qwen3-4b-vl-krea-2-turbo-textencoder-xeiron\Krea-2-Turbo-TextEncoder-VL-A4-L.xeiron"
if not defined XEIRON_BASE set "XEIRON_BASE=%ROOT_DIR%\models\Qwen3-VL-4B"
if "%~1"=="" ( echo Uso: %~nx0 "prompt" [imagen] & exit /b 1 )
if not exist "%XEIRON_FILE%" ( echo [ERROR] No existe %XEIRON_FILE% ^(define XEIRON_FILE^) & exit /b 1 )
if not exist "%XEIRON_BASE%\config.json" ( echo [ERROR] Falta %XEIRON_BASE%\config.json ^(define XEIRON_BASE^) & exit /b 1 )

if "%~2"=="" (
    "%PY%" -u nucleo\transformer\tools\generate_qwen3_vl_xeiron.py --xeiron-path "%XEIRON_FILE%" --base-model-path "%XEIRON_BASE%" --prompt %1
) else (
    "%PY%" -u nucleo\transformer\tools\generate_qwen3_vl_xeiron.py --xeiron-path "%XEIRON_FILE%" --base-model-path "%XEIRON_BASE%" --prompt %1 --imagen %2
)
