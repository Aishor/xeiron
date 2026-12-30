@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
:: Muse-Glimmer, paso 1: textos de calibracion, dos capturas de H (1 M de tokens cada una) y su suma. GPU, varias horas.
:: Cada captura ocupa unos 105 GB y la suma otros 105 GB. Reanudable: lo ya hecho se salta. Al terminar puedes borrar las carpetas _A y _B.
:: Antes: los .parquet de eaddario/imatrix-calibration (Hugging Face) en models-work\calibracion_textos\eaddario.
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
set "TXT=models-work\calibracion_textos"
set "H=models-work\calibracion\H_muse_glimmer_30b"
if not exist "%TXT%\calib_muse_B.bin" "%PY%" -u -m nucleo.transformer.tools.calibracion_muse textos --modelo "%MODELO%" --parquet "%TXT%\eaddario" --out "%TXT%" || exit /b 1
for %%T in (A B) do (
    if not exist "%H%_%%T\model.language_model.layers.51.pt" "%PY%" -u -W ignore -m nucleo.transformer.tools.muse_glimmer_capas capturar-h --base "%MODELO%" --tokens-bin "%TXT%\calib_muse_%%T.bin" --ventanas 1024 --guardar-estado-cada 13 --out "%H%_%%T" || exit /b 1
)
"%PY%" -u -m nucleo.transformer.tools.calibracion_muse fusionar "%H%_A" "%H%_B" "%H%_2M" || exit /b 1
echo [OK] Calibracion en %H%_2M
