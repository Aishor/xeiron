@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
:: Muse-Glimmer, paso 3: torre de vision a 4 bits con su propia H. Pon tus imagenes en models-work\muse_vision\imagenes_calib
:: (unas 150 variadas: fotos, capturas, documentos) y otras distintas en imagenes_valid para la comprobacion.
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
set "W=models-work\muse_vision"
set "OUT=models-export\muse-glimmer-1.5-30b\partes"
if not exist "%W%\imagenes_calib" (echo [ERROR] Faltan las imagenes en %W%\imagenes_calib & exit /b 1)
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%W%\torre_bf16\model.safetensors" "%PY%" -u nucleo\transformer\tools\vision_muse.py extraer --src "%MODELO%" --dst "%W%\torre_bf16" || exit /b 1
if not exist "%W%\H\visual.head.pt" "%PY%" -u -W ignore nucleo\transformer\tools\vision_muse.py capturar --base "%W%\torre_bf16" --imagenes "%W%\imagenes_calib" --out "%W%\H" || exit /b 1
if not exist "%OUT%\vision_4b.xeiron" "%PY%" -u nucleo\transformer\tools\compiler.py "%W%\torre_bf16" "%OUT%\vision.xeiron" --bits 4b --block-size 256 --aaft-epochs 0 --parallel-workers 1 --formato clifford_polar --profile models-work\Setup_files\layer_profile_muse_glimmer_30b_vision.json --asimetrico --sub-blocks 8 --gptq-h-dir "%W%\H" --gptq-hadamard 64 --gptq-act-order --gptq-damp 0.01 --receta v6-gptq-had64-vision-4b --modelo-nombre Muse-Glimmer-1.5-30B --arquitectura MuseGlimmerVisionModel --rol vision --fuente-repo meta-models/Muse-Glimmer-1.5-30B --licencia-base apache-2.0 || exit /b 1
if exist "%W%\imagenes_valid" "%PY%" -u -W ignore nucleo\transformer\tools\vision_muse.py evaluar --base "%W%\torre_bf16" --imagenes "%W%\imagenes_valid" --xeiron "%OUT%\vision_4b.xeiron" --json-out "%W%\sqnr_vision_4b.json" || exit /b 1
echo [OK] %OUT%\vision_4b.xeiron
