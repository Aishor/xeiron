@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
setlocal enabledelayedexpansion
chcp 65001 >nul 2>&1

:: =============================================================================
:: Krea-2-Turbo, receta GPTQ (port de Z-Image-Turbo) -- 1 de 2: CALIBRACION
::   PASO 1  embeddings de los 32 prompts de calibracion (disjuntos de los 95 del tribunal de Krea)
::   PASO 2  captura de la H completa de los 28 bloques (un fichero por bloque, ~1,5 GB cada uno; ~42 GB en total)
::           El baseline bf16 (25,6 GB) no cabe en 16 GB: se captura con el .xeiron A7-S del lote V4 (11,6 GB), como en
::           Krea-2-Raw con el 8b. El error del 7b frente al denso es pequeno para estimar E[x x^T].
:: Despues: forja-gptq-lote.bat. Se puede cortar (Ctrl+C) y relanzar: lo hecho se conserva.
:: =============================================================================

if "%INTERNAL_RUN%"=="1" goto :main

for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMddHHmmss"') do set dt=%%I
set "TIMESTAMP=%dt:~2,6%_%dt:~8,4%"
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs"
set "LOG_FILE=%ROOT_DIR%\logs\calibracion_gptq_krea_2_turbo_%TIMESTAMP%.txt"
set INTERNAL_RUN=1
call "%~f0" %* 2>&1 | powershell -Command "$input | Tee-Object -FilePath '%LOG_FILE%'"
pause
goto :eof

:main
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
cd /d "%ROOT_DIR%"
title XEIRON - Krea-2-Turbo GPTQ: calibracion

set "PYTHON_EXEC=%ROOT_DIR%\.venv\Scripts\python.exe"
set "PYTHONPATH=%ROOT_DIR%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
set "TRITON_CACHE_DIR=%ROOT_DIR%\.triton_cache"
set "TRITON_PRINT_AUTOTUNING=0"
set "TRITON_DEFAULT_FP_FUSION=1"

set "MODELO=%ROOT_DIR%\models\Krea-2-Turbo"
set "TE_PATH=%ROOT_DIR%\models\Krea-2-Turbo\text_encoder\model.safetensors"
:: Mismos 32 prompts de calibracion que Z-Image y Krea-2-Raw (0 coincidencias con prompts-krea2-turbo.txt)
set "PROMPTS_CALIB=%ROOT_DIR%\models-work\custom_prompts\prompts-z-image-calib32.txt"
set "EMB_CALIB=%ROOT_DIR%\models-work\embeddings Krea-2-calib32"
set "H_DIR=%ROOT_DIR%\models-work\calibracion\H_krea_2_turbo_calib32"
:: Transformer de la captura. Si la VRAM se desborda a memoria compartida (va ~6x mas lento), usar el A6-S (10,1 GB).
set "XEIRON_CAPTURA=%ROOT_DIR%\models-export\krea-2-turbo-xeiron_V4\Krea-2-Turbo-A7-S.xeiron"
:: Bloques por pasada de captura: 1 = ~1,5 GB de H + 11,6 GB del .xeiron. No subir: 2 bloques rozan los 16 GB.
set "BLOQUES_POR_PASADA=1"

echo ===============================================================================
echo   XEIRON: Krea-2-Turbo - CALIBRACION para la receta GPTQ (1 de 2)
echo   Log: %LOG_FILE%
echo   Tiempo estimado: paso 1 ~5 min, paso 2 varias horas (28 pasadas x 32 prompts x 8 pasos; sin medir)
echo ===============================================================================

for %%F in ("%MODELO%" "%TE_PATH%" "%PROMPTS_CALIB%" "%XEIRON_CAPTURA%") do (
    if not exist %%F (
        echo [ERROR] No existe: %%F
        goto :eof
    )
)

:: ---------------------------------------------------------------------------
echo.
echo === PASO 1/2: embeddings de calibracion (%date% %time%) ===
set "N_EMB=0"
if exist "%EMB_CALIB%" for /f %%n in ('dir /b "%EMB_CALIB%\*_embeds.pt" 2^>nul ^| find /c /v ""') do set "N_EMB=%%n"
if !N_EMB! GEQ 32 (
    echo [SALTA] Ya hay !N_EMB! embeddings en "%EMB_CALIB%"
) else (
    "%PYTHON_EXEC%" -u "%ROOT_DIR%\nucleo\transformer\tools\precompute_embeddings.py" ^
        --model-dir "%MODELO%" ^
        --out-dir "%EMB_CALIB%" ^
        --te-path "%TE_PATH%" ^
        --model-arch krea ^
        --tier deep ^
        --prompts-file "%PROMPTS_CALIB%" ^
        --max-sequence-length 1024
    if errorlevel 1 (
        echo [ERROR] Fallo el calculo de embeddings
        goto :eof
    )
)

:: ---------------------------------------------------------------------------
echo.
echo === PASO 2/2: captura de H de los 28 bloques (%date% %time%) ===
echo [*] Transformer: "%XEIRON_CAPTURA%", sin kernels fusionados ni GEMM int8 ^(XEIRON_FUSION=0^)
set "XEIRON_GEMM_INT8=0"
set "XEIRON_FUSION=0"
"%PYTHON_EXEC%" -u -m nucleo.transformer.tools.capturar_activaciones_z_image ^
    --arch krea2 --modo calib ^
    --model-dir "%MODELO%" ^
    --xeiron "%XEIRON_CAPTURA%" ^
    --embeds-dir "%EMB_CALIB%" ^
    --capas todas ^
    --por-bloque "%H_DIR%" ^
    --bloques-por-pasada %BLOQUES_POR_PASADA% ^
    --steps 8 --cfg 0.0 --seed 1000
if errorlevel 1 (
    echo [ERROR] Fallo la captura de H. Si fue falta de memoria, baja BLOQUES_POR_PASADA y relanza: lo capturado se conserva.
    goto :eof
)

echo.
echo ===============================================================================
echo [OK] Calibracion completa: "%H_DIR%"
echo   Siguiente: forja-gptq-lote.bat
echo   Fin: %date% %time%
echo ===============================================================================
goto :eof
