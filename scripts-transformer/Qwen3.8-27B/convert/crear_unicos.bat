@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
:: =============================================================================
:: Qwen3.8-27B: ficheros UNICOS (texto + MTP 4b + vision 4b calibrada). El MTP y la vision se activan o no al cargar.
:: models-export\qwen3.8_27b_OLD\Qwen3.8-27B-<var>[-MTP].xeiron (borrados) + vision_4b.xeiron -> models-export\qwen3.8_27b\Qwen3.8-27B-<var>.xeiron
:: Copia bytes y verifica cada tensor; sin GPU. No sobrescribe ni toca los de origen. No firma.
:: Para repetirlo hay que forjar antes el texto e integrar la MTP (integrar_mtp_todas.bat).
:: =============================================================================
setlocal
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
cd /d "%ROOT_DIR%"
set "PY=%ROOT_DIR%\.venv\Scripts\python.exe"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not defined VISION_BITS set "VISION_BITS=4"
set "DIR=%ROOT_DIR%\models-export\qwen3.8_27b_OLD"
set "OUT=%ROOT_DIR%\models-export\qwen3.8_27b"
set "BASE=%ROOT_DIR%\models\Qwen3.8-27B-vision"
set "VIS=%ROOT_DIR%\models-work\calibracion\q27\vision\vision_%VISION_BITS%b.xeiron"
if not exist "%OUT%" mkdir "%OUT%"
call :uno A3-S Qwen3.8-27B-A3-S-MTP || exit /b 1
call :uno A3-L Qwen3.8-27B-A3-L-MTP || exit /b 1
call :uno A3-G16 Qwen3.8-27B-A3-G16 || exit /b 1
call :uno A4-S Qwen3.8-27B-A4-S-MTP || exit /b 1
echo [OK] Terminado
exit /b 0

:uno
set "SAL=%OUT%\Qwen3.8-27B-%1.xeiron"
if exist "%SAL%" (
    echo [SALTA] Ya existe %SAL%
    exit /b 0
)
echo === %1 ===
"%PY%" -u nucleo\transformer\tools\integrar_mtp_xeiron.py "%DIR%\%2.xeiron" "%VIS%" "%SAL%" --tipo vision --base-vision "%BASE%"
if errorlevel 1 (
    echo [ERROR] Fallo en %1
    if exist "%SAL%" ren "%SAL%" "Qwen3.8-27B-%1.xeiron.roto"
    exit /b 1
)
exit /b 0
