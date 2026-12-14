@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com

setlocal enabledelayedexpansion

:: Inferencia de Krea-2-Turbo con un .xeiron a elegir (GEMM XEIRON int8 + atencion cuDNN)
:: Genera todos los prompts de la lista con embeddings precomputados.

if "%INTERNAL_RUN%"=="1" goto :main

:: Uso: INF-<modelo>.bat [variante] [opciones de batch_tribunal]    Ejemplo: INF-<modelo>.bat A5-L --limit 1
:: Sin variante se muestra un menu con los .xeiron disponibles.
set "VARIANTE="
set "EXTRA_ARGS="
set "PRIMERO=%~1"
if not defined PRIMERO goto :args_fin
if "!PRIMERO:~0,1!"=="-" goto :args
set "VARIANTE=%~1"
shift /1
:args
if "%~1"=="" goto :args_fin
set EXTRA_ARGS=!EXTRA_ARGS! %1
shift /1
goto :args
:args_fin

for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
set "SEL_FILE=%TEMP%\xeiron_%RANDOM%%RANDOM%.txt"
"%ROOT_DIR%\.venv\Scripts\python.exe" "%ROOT_DIR%\nucleo\transformer\tools\elegir_xeiron.py" "%ROOT_DIR%\models-export\krea-2-turbo-xeiron" "%SEL_FILE%" %VARIANTE%
if errorlevel 1 (
    pause
    exit /b 1
)
set /p XEIRON_SEL=<"%SEL_FILE%"
del "%SEL_FILE%"

for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMddHHmmss"') do set dt=%%I
set YY=%dt:~2,2%
set MM=%dt:~4,2%
set DD=%dt:~6,2%
set HH=%dt:~8,2%
set MIN=%dt:~10,2%
set TIMESTAMP=%YY%%MM%%DD%_%HH%%MIN%

for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
set "LOG_DIR=%ROOT_DIR%\logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
set "LOG_FILE=%LOG_DIR%\INF_%TIMESTAMP%.txt"

set INTERNAL_RUN=1
call "%~f0" 2>&1 | powershell -Command "$input | Tee-Object -FilePath '%LOG_FILE%'"

pause
goto :eof

:main
echo ===============================================================================
echo      XEIRON: INFERENCIA - Krea-2-Turbo XEIRON (GEMM int8 + atencion cuDNN)
echo ===============================================================================
echo.

for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"

:: Parámetros configurables y de lote
set "BASE_OUT=%ROOT_DIR%\outputs\Krea-2-Turbo"
set "LAST_BATCH=000"
for /d %%F in ("%BASE_OUT%\INF_*") do (
    set "FOLDER_NAME=%%~nxF"
    set "NUM=!FOLDER_NAME:INF_=!"
    set "NUM=00!NUM!"
    set "NUM=!NUM:~-3!"
    if 1!NUM! GTR 1!LAST_BATCH! set "LAST_BATCH=!NUM!"
)
set /a NEXT_NUM=1!LAST_BATCH! - 1000 + 1
set "NEXT_BATCH=00!NEXT_NUM!"
set "NEXT_BATCH=!NEXT_BATCH:~-3!"

if "!LAST_BATCH!" NEQ "000" (
    if not exist "%BASE_OUT%\INF_!LAST_BATCH!\_COMPLETED" (
        echo [INFO] INF_!LAST_BATCH!
        set "NEXT_BATCH=!LAST_BATCH!"
    )
)

set "OUT_DIR=%BASE_OUT%\INF_!NEXT_BATCH!"
echo [*] Modelo: %XEIRON_SEL%
set "BASE_MODEL=%ROOT_DIR%\models\Krea-2-Turbo"
set "EMBEDS_DIR=%ROOT_DIR%\models-work\embeddings Krea-2-Turbo"
set "PROMPTS_FILE=%ROOT_DIR%\models-work\custom_prompts\prompts-krea2-turbo.txt"

set "STEPS=8"
set "SEED=42"
set "CFG=0.0"
set "WIDTH=1024"
set "HEIGHT=1024"

:: Entorno virtual
set "PYTHON_EXEC=%ROOT_DIR%\.venv\Scripts\python.exe"
:: GEMM XEIRON int8 (Code_Triton/gemm_xeiron.py, _Docs/produccion/GEMM_XEIRON_int8.md): 1 = nuestro kernel en los tensor cores int8,
:: 0 = ruta bf16 de siempre. GX = grupo de la escala de x: 64 (recomendado) o 256. Se puede fijar fuera del .bat.
if not defined XEIRON_GEMM_INT8 set "XEIRON_GEMM_INT8=1"
if not defined XEIRON_GEMM_GX set "XEIRON_GEMM_GX=64"
echo [*] GEMM XEIRON int8: %XEIRON_GEMM_INT8% ^(GX=%XEIRON_GEMM_GX%^)
set "PYTHONPATH=%ROOT_DIR%"
if not defined TRITON_DEFAULT_FP_FUSION set "TRITON_DEFAULT_FP_FUSION=1"

:: Optimizacion: cache AOT de kernels Triton JIT (elimina el warmup lento del primer prompt)
set "TRITON_CACHE_DIR=%ROOT_DIR%\.triton_cache"
set "TRITON_PRINT_AUTOTUNING=0"
if not exist "%TRITON_CACHE_DIR%" mkdir "%TRITON_CACHE_DIR%"

:: Sintesis bajo demanda con cache: cada capa sintetiza W una sola vez (velocidad baseline, arranque instantaneo)
:: set "XEIRON_CACHE_MODE=first"

"%PYTHON_EXEC%" -u "%ROOT_DIR%\nucleo\transformer\tools\batch_tribunal.py" ^
    --src-dir "%BASE_MODEL%" ^
    --prompts-file "%PROMPTS_FILE%" ^
    --out-dir "%OUT_DIR%" ^
    --embeds-dir "%EMBEDS_DIR%" ^
    --model-arch krea ^
    --xeiron-models "%XEIRON_SEL%" ^
    --fallar-si-no-carga ^
    --width %WIDTH% ^
    --height %HEIGHT% ^
    --steps %STEPS% ^
    --seed %SEED% ^
    --cfg %CFG% ^
    --limit 0 ^
    --no-verify-sha ^
    --skip-vae ^
    --save-vae ^
    --vae-path "%BASE_MODEL%\vae\diffusion_pytorch_model.safetensors" ^
    %EXTRA_ARGS%

if %ERRORLEVEL% neq 0 (
    echo [ERROR] La inferencia ha fallado
    goto :eof
)

echo done > "%OUT_DIR%\_COMPLETED"
echo [OK] Inferencia completada: %OUT_DIR%
