@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
:: Muse-Glimmer, paso 6 (opcional): enrejado sin centro sobre el fichero del paso 5, que no se toca. 11 GB de VRAM libres. Reanudable.
:: Uso: 6_enrejado.bat A3-S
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
if "%V%"=="" (echo Uso: %~nx0 A3-S & exit /b 1)
set "DIR=models-export\muse-glimmer-1.5-30b"
"%PY%" -u -W ignore -m nucleo.transformer.tools.forjar_enrejado_muse "%DIR%\Muse-Glimmer-1.5-30B-%V%.xeiron" "%DIR%\Muse-Glimmer-1.5-30B-%V%-enrejado.xeiron" --base "%MODELO%" --h-dir models-work\calibracion\H_muse_glimmer_30b_2M --vision-base models-work\muse_vision\torre_bf16 --vision-h models-work\muse_vision\H --vueltas 2 || exit /b 1
"%PY%" -m nucleo.transformer.tools.xeiron verificar "%DIR%\Muse-Glimmer-1.5-30B-%V%-enrejado.xeiron"
