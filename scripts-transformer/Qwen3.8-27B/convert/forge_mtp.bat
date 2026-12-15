@echo off
chcp 65001 >nul
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

:: ===============================================================================
::  XEIRON: Forjador de la capa MTP de Qwen3.8-27B (.XEIRON separados del modelo)
::  Genera 4 ficheros en models-export\qwen3.8_27b\mtp\:
::     Qwen3.8-27B-MTP-A4-S.xeiron  (0.23 GB)   Qwen3.8-27B-MTP-A6-S.xeiron  (0.33 GB)
::     Qwen3.8-27B-MTP-A8-S.xeiron  (0.44 GB)   Qwen3.8-27B-MTP-bf16.xeiron (0.85 GB)
::  La MTP va FUERA del .xeiron del modelo: asi no engorda el fichero ni obliga a cargar sus
::  bits, y se combina a gusto (sin MTP, o con MTP en bf16/8/6/4 bits).
::  Receta = la del cuerpo del modelo: asimetrico + 8 anillos + Hadamard 64 + bloque 256.
::  Uso: forge_mtp.bat [--bits 4,6,8,bf16]       (por defecto, los cuatro)
::  Se usa con:  set MTP_BITS=4  y  generate_qwen_xeiron.py --mtp-bits 4
:: ===============================================================================

for %%i in ("%~dp0..\..\..\") do set "ROOT_DIR=%%~fi"
set "PYTHON_EXEC=%ROOT_DIR%\.venv\Scripts\python.exe"
if not defined TRITON_DEFAULT_FP_FUSION set "TRITON_DEFAULT_FP_FUSION=1"
if not exist "%PYTHON_EXEC%" (
    set "PYTHON_EXEC=python"
    echo [WARN] .venv no encontrado, usando python global del sistema.
)
if not exist "%ROOT_DIR%\models\Qwen3.8-27B-text\mtp\mtp_head.safetensors" (
    echo [ERROR] Falta models\Qwen3.8-27B-text\mtp\mtp_head.safetensors
    echo Extraela con: python nucleo\transformer\tools\extraer_qwen_texto.py --src "%ROOT_DIR%\models\Qwen3.8-27B" --dst "%ROOT_DIR%\models\Qwen3.8-27B-text" --mtp-out "%ROOT_DIR%\models\Qwen3.8-27B-text\mtp\mtp_head.safetensors"
    pause
    exit /b 1
)
if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs"

"%PYTHON_EXEC%" -u "%ROOT_DIR%\nucleo\transformer\tools\forjar_mtp_xeiron.py" %*
if %ERRORLEVEL% neq 0 (
    echo [ERROR] La forja de la MTP ha fallado. Revisa la traza superior.
) else (
    echo [OK] MTP forjada en %ROOT_DIR%\models-export\qwen3.8_27b\mtp
)
pause
