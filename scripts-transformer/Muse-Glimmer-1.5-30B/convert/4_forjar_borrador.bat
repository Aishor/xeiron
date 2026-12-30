@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
:: Muse-Glimmer, paso 4: borrador DFlash-2 a 3 bits (selector y convoluciones a 6), sin H. El original, meta-models/Muse-Glimmer-1.5-30B-assistant,
:: en models\Muse-Glimmer-1.5-30B-assistant.
setlocal
chcp 65001 >nul
for %%i in ("%~dp0..\..\..") do set "R=%%~fi"
cd /d "%R%"
set "PYTHONUTF8=1"
set "PYTHONPATH=%R%"
set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
if not defined CUDA_VISIBLE_DEVICES set "CUDA_VISIBLE_DEVICES=0"
set "TRITON_DEFAULT_FP_FUSION=1"
set "PY=%R%\.venv\Scripts\python.exe"
set "MODELO=models\Muse-Glimmer-1.5-30B"
if not exist "%PY%" (echo [ERROR] Falta el entorno .venv: ejecuta setup.bat & exit /b 1)
if not exist "%MODELO%\config.json" (echo [ERROR] Falta el modelo original en %MODELO% & exit /b 1)
set "ORI=models\Muse-Glimmer-1.5-30B-assistant"
set "OUT=models-export\muse-glimmer-1.5-30b\partes"
if not exist "%ORI%\model.safetensors" (echo [ERROR] Falta el borrador en %ORI% & exit /b 1)
if not exist "%OUT%" mkdir "%OUT%"
if exist "%OUT%\borrador_3b.xeiron" (echo [ERROR] Ya existe %OUT%\borrador_3b.xeiron & exit /b 1)
"%PY%" -u nucleo\transformer\tools\compiler.py "%ORI%" "%OUT%\borrador.xeiron" --bits 3b --block-size 256 --formato clifford_polar --asimetrico --sub-blocks 8 --hadamard --profile models-work\Setup_files\layer_profile_muse_dflash2_3b.json --receta dflash2-asim-sub8 --modelo-nombre Muse-Glimmer-1.5-30B-DFlash2 --arquitectura DFlash2DraftModel --fuente-repo meta-models/Muse-Glimmer-1.5-30B-assistant --licencia-base apache-2.0 || exit /b 1
