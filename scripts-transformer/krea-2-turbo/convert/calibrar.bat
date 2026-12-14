@echo off
chcp 65001 >nul
setlocal
REM SPDX-License-Identifier: GPL-3.0-only
REM Copyright (C) 2026 Axel Rocholl Gullón
REM Parte de XEIRON. Software libre bajo GNU GPL v3 (ver LICENSE). Licencia comercial: xeiron.forge@gmail.com
REM -------------------------------------------------------------------------------------------------
REM  Krea-2-Turbo: calibracion de activaciones para la forja (paso previo a forge.bat)
REM
REM  1) calcula los embeddings de los 32 prompts de calibracion (models-work\custom_prompts\prompts-calib32.txt)
REM  2) pasa esos prompts por el modelo DENSO original y guarda la energia media de la entrada de cada capa lineal
REM     en models-work\calibracion\krea2_calib32_diag.pt
REM  forge.bat usa ese fichero para pesar el error de cuantizacion por canal (codificador ponderado).
REM  Necesita el modelo original en models\Krea-2-Turbo y el codificador de texto en models\Krea-2-Turbo\text_encoder\model.safetensors.
REM  Usa la GPU. Los prompts de calibracion son DISTINTOS de los de la evaluacion.
REM  Krea-2-Turbo denso en BF16 no cabe en 16 GB: se captura con --cpu-offload (lento). Si ya tienes un .xeiron de 8 bits,
REM  puedes capturar con el: define XEIRON_CAPTURA=ruta\al\fichero.xeiron y se usa en lugar del modelo denso.
REM -------------------------------------------------------------------------------------------------
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
for %%i in ("%~dp0..\..\..\") do set "ROOT_DIR=%%~fi"
cd /d "%ROOT_DIR%"
set "PYTHON_EXEC=%ROOT_DIR%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXEC%" set "PYTHON_EXEC=python"
set "PYTHONPATH=%ROOT_DIR%"
if not defined TRITON_DEFAULT_FP_FUSION set "TRITON_DEFAULT_FP_FUSION=1"
set "MODELO=%ROOT_DIR%\models\Krea-2-Turbo"
set "TE_PATH=%ROOT_DIR%\models\Krea-2-Turbo\text_encoder\model.safetensors"
set "PROMPTS=%ROOT_DIR%\models-work\custom_prompts\prompts-calib32.txt"
set "EMB=%ROOT_DIR%\models-work\embeddings Krea-2-calib32"
set "SALIDA=%ROOT_DIR%\models-work\calibracion\krea2_calib32_diag.pt"
for %%F in ("%MODELO%" "%TE_PATH%" "%PROMPTS%") do if not exist %%F ( echo [ERROR] No existe %%~F & exit /b 1 )
if not exist "%ROOT_DIR%\models-work\calibracion" mkdir "%ROOT_DIR%\models-work\calibracion"

set "N_EMB=0"
if exist "%EMB%" for /f %%n in ('dir /b "%EMB%\*_embeds.pt" 2^>nul ^| find /c /v ""') do set "N_EMB=%%n"
if not "%N_EMB%"=="0" goto :capturar
echo [*] Calculando los embeddings de calibracion...
"%PYTHON_EXEC%" -u nucleo\transformer\tools\precompute_embeddings.py --model-dir "%MODELO%" --out-dir "%EMB%" --te-path "%TE_PATH%" --model-arch krea --tier deep --prompts-file "%PROMPTS%" --max-sequence-length 1024
if errorlevel 1 ( echo [ERROR] Fallo el calculo de embeddings & exit /b 1 )

:capturar
set "XEIRON_GEMM_INT8=0"
set "XEIRON_FUSION=0"
set "FUENTE=--model-dir "%MODELO%" --cpu-offload "
if defined XEIRON_CAPTURA set "FUENTE=--model-dir "%MODELO%" --xeiron "%XEIRON_CAPTURA%""
echo [*] Capturando activaciones...
"%PYTHON_EXEC%" -u -m nucleo.transformer.tools.capturar_activaciones_z_image --arch krea2 --modo calib %FUENTE% --embeds-dir "%EMB%" --capas todas --sin-gram --steps 8 --cfg 0.0 --seed 1000 --out "%SALIDA%"
if errorlevel 1 ( echo [ERROR] Fallo la captura & exit /b 1 )
echo [OK] Calibracion guardada en %SALIDA%
exit /b 0
