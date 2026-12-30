@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
:: Muse-Glimmer, paso 5: un solo fichero con texto, vision y borrador. Sin GPU.   Uso: 5_unir.bat A3-S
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
set "FINAL=%DIR%\Muse-Glimmer-1.5-30B-%V%.xeiron"
if exist "%FINAL%" (echo [ERROR] Ya existe %FINAL%; no se sobrescribe & exit /b 1)
"%PY%" -u nucleo\transformer\tools\integrar_mtp_xeiron.py "%DIR%\partes\Muse-Glimmer-1.5-30B-%V%.xeiron" "%DIR%\partes\vision_4b.xeiron" "%DIR%\partes\medio-%V%.xeiron" --tipo vision --base-vision models-work\muse_vision\torre_bf16 || exit /b 1
"%PY%" -u nucleo\transformer\tools\integrar_mtp_xeiron.py "%DIR%\partes\medio-%V%.xeiron" "%DIR%\partes\borrador_3b.xeiron" "%FINAL%" --tipo dflash || exit /b 1
del "%DIR%\partes\medio-%V%.xeiron"
if exist "%DIR%\partes\medio-%V%.xeiron.sha_ok" del "%DIR%\partes\medio-%V%.xeiron.sha_ok"
echo [OK] %FINAL%
