@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
:: Muse-Glimmer, paso 2: parte de texto con GPTQ por planos y bits por tensor.   Uso: 2_forjar_texto.bat A2-S|A2-L|A3-S|A3-L|A4-S|A4-L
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
set "V=%~1"
set "B="
for %%V in (A2-S A2-L A3-S A3-L A4-S A4-L) do if /i "%V%"=="%%V" set "B=%%V"
if not defined B (echo Uso: %~nx0 A2-S, A2-L, A3-S, A3-L, A4-S o A4-L & exit /b 1)
set "V=%B%"
set "B=%V:~1,1%b"
set "H=models-work\calibracion\H_muse_glimmer_30b_2M"
set "OUT=models-export\muse-glimmer-1.5-30b\partes"
set "FINAL=%OUT%\Muse-Glimmer-1.5-30B-%V%.xeiron"
if exist "%FINAL%" (echo [ERROR] Ya existe %FINAL%; no se sobrescribe & exit /b 1)
if not exist "%H%\model.language_model.layers.51.pt" (echo [ERROR] Falta la H en %H%: ejecuta antes 1_calibrar.bat & exit /b 1)
if not exist "%OUT%" mkdir "%OUT%"
"%PY%" -u nucleo\transformer\tools\compiler.py "%MODELO%" "%OUT%\forja-%V%.xeiron" --bits %B% --block-size 256 --formato clifford_polar --asimetrico --sub-blocks 8 --profile "models-work\Setup_files\layer_profile_muse_glimmer_30b_%V%.json" --gptq-h-dir "%H%" --gptq-hadamard 64 --gptq-act-order --gptq-damp 0.1 --receta v7-gptq-had64-d01-calib2M-vbr --modelo-nombre Muse-Glimmer-1.5-30B --arquitectura MuseGlimmerForConditionalGeneration --fuente-repo meta-models/Muse-Glimmer-1.5-30B --licencia-base apache-2.0 || exit /b 1
move "%OUT%\forja-%V%_%B%.xeiron" "%FINAL%" >nul || exit /b 1
"%PY%" -m nucleo.transformer.tools.xeiron verificar "%FINAL%" || exit /b 1
"%PY%" -m nucleo.transformer.tools.xeiron info "%FINAL%"
