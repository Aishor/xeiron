@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com

setlocal enabledelayedexpansion

:: Tribunal para Z-Image-Turbo XEIRON v9.5 - Evaluación Completa
:: Compara baseline BF16 vs XEIRON (A4-S a A8-S)

if "%INTERNAL_RUN%"=="1" goto :main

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
set "LOG_FILE=%LOG_DIR%\tribunal_z_image_%TIMESTAMP%.txt"

set INTERNAL_RUN=1
call "%~f0" %* 2>&1 | powershell -Command "$input | Tee-Object -FilePath '%LOG_FILE%'"

pause
goto :eof

:main
:: Por defecto UN solo lanzamiento: pasada 1 SIN fusion y pasada 2 CON fusion, en el mismo lote.
:: (TRIBUNAL_MODO=sinfusion o fusion ejecuta solo una de las dos; completo = comportamiento antiguo)
if not defined TRIBUNAL_MODO set "TRIBUNAL_MODO=ambos"
if /i "%TRIBUNAL_MODO%"=="ambos" (
    echo [*] Tribunal en un solo lanzamiento: pasada 1 SIN fusion y pasada 2 CON fusion, en el mismo lote
    set "TRIBUNAL_MODO=sinfusion"
    call "%~f0" %*
    if errorlevel 1 (
        echo [ERROR] La pasada sin fusion fallo: no se ejecuta la pasada con fusion
        exit /b 1
    )
    set "TRIBUNAL_MODO=fusion"
    call "%~f0" %*
    exit /b !errorlevel!
)
echo ===============================================================================
echo      xeiron: Tribunal Supremo - Z-Image-Turbo Clifford R4
echo      Evaluacion: Baseline vs XEIRON (A4-S a A8-S) vs GGUF
echo ===============================================================================
echo.

for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"

:: Parámetros configurables y de lote
set "BASE_OUT=%ROOT_DIR%\outputs\Z-Image-Turbo"
set "LAST_BATCH=00"
for /d %%F in ("%BASE_OUT%\Tribunal_Batch_*") do (
    set "FOLDER_NAME=%%~nxF"
    set "NUM=!FOLDER_NAME:Tribunal_Batch_=!"
    set "NUM=!NUM:~0,2!"
    if 1!NUM! GTR 1!LAST_BATCH! set "LAST_BATCH=!NUM!"
)
set /a NEXT_NUM=1!LAST_BATCH! - 100 + 1
set "NEXT_BATCH=0!NEXT_NUM!"
set "NEXT_BATCH=!NEXT_BATCH:~-2!"

if "!LAST_BATCH!" NEQ "00" (
    if not exist "%BASE_OUT%\Tribunal_Batch_!LAST_BATCH!\_COMPLETED" (
        echo [INFO] Reanudando lote incompleto: Tribunal_Batch_!LAST_BATCH!
        set "NEXT_BATCH=!LAST_BATCH!"
    )
)

set "OUT_DIR=%BASE_OUT%\Tribunal_Batch_!NEXT_BATCH!"
set "BASE_MODEL=%ROOT_DIR%\models\Z-Image-Turbo"
:: Baseline bf16 en tres ficheros sueltos (transformer con la config incrustada + scheduler_config.json al lado, y VAE con su .json)
set "BASE_BF16=%ROOT_DIR%\models\bf16_z-image-turbo\bf16_z-image-turbo.safetensors"
set "VAE_BF16=%ROOT_DIR%\models\vae\vae-baseline-Z-Image-Turbo.safetensors"
set "XEIRON_DIR=%ROOT_DIR%\models-export\z-image-turbo-xeiron"
set "XEIRON_A4_S=%XEIRON_DIR%\Z-Image-Turbo-A4-S.xeiron"
set "XEIRON_A4_L=%XEIRON_DIR%\Z-Image-Turbo-A4-L.xeiron"
set "XEIRON_A5_S=%XEIRON_DIR%\Z-Image-Turbo-A5-S.xeiron"
set "XEIRON_A5_L=%XEIRON_DIR%\Z-Image-Turbo-A5-L.xeiron"
set "XEIRON_A6_S=%XEIRON_DIR%\Z-Image-Turbo-A6-S.xeiron"
set "XEIRON_A6_L=%XEIRON_DIR%\Z-Image-Turbo-A6-L.xeiron"
set "XEIRON_A7_S=%XEIRON_DIR%\Z-Image-Turbo-A7-S.xeiron"
set "XEIRON_A7_L=%XEIRON_DIR%\Z-Image-Turbo-A7-L.xeiron"
set "XEIRON_A8_S=%XEIRON_DIR%\Z-Image-Turbo-A8-S.xeiron"
set "GGUF_DIR=%ROOT_DIR%\models\gguf_z-image-turbo"
set "GGUF_Q4_K_M=%GGUF_DIR%\z-image-turbo-Q4_K_M.gguf"
set "GGUF_Q5_K_M=%GGUF_DIR%\z-image-turbo-Q5_K_M.gguf"
set "GGUF_Q6_K=%GGUF_DIR%\z-image-turbo-Q6_K.gguf"
set "GGUF_Q8_0=%GGUF_DIR%\z-image-turbo-Q8_0.gguf"
set "EMBEDS_DIR=%ROOT_DIR%\models-work\embeddings Z-Image-Turbo"
set "PROMPTS_FILE=%ROOT_DIR%\models-work\custom_prompts\prompts-z-image-turbo.txt"

set "STEPS=8"
set "SEED=4386"
set "CFG=0.0"
set "WIDTH=1024"
set "HEIGHT=1024"
set "LIMIT=5"

:: Modo del tribunal (variable TRIBUNAL_MODO; los lanzadores tribunal_A_sinfusion.bat y tribunal_B_fusion.bat la fijan):
::   completo   legado: baseline y GGUF sin fusion, XEIRON con fusion, sin etiquetas
::   sinfusion  A: baseline + XEIRON + GGUF, los TRES sin fusion  -> carpetas sin sufijo, en un lote nuevo
::   fusion     B: baseline + XEIRON + GGUF, los TRES con fusion  -> carpetas con sufijo -fusion, en el MISMO lote que dejo A
:: La fusion acelera tambien a baseline y GGUF. Solo las carpetas con fusion llevan etiqueta; no existe "_sinfusion".
if not defined TRIBUNAL_MODO set "TRIBUNAL_MODO=completo"
set "FUS_BASE=0"
if /i "%TRIBUNAL_MODO%"=="fusion" set "FUS_BASE=1"
echo [*] Modo del tribunal: %TRIBUNAL_MODO%
:: TRIBUNAL_LOTE=reusar: las dos pasadas usan el ULTIMO lote y se saltan lo ya hecho (sirve para anadir un GGUF nuevo)
if /i "%TRIBUNAL_LOTE%"=="reusar" (
    if not "!LAST_BATCH!"=="00" (
        set "OUT_DIR=%BASE_OUT%\Tribunal_Batch_!LAST_BATCH!"
        echo [INFO] TRIBUNAL_LOTE=reusar: se usa el lote existente !OUT_DIR!
    )
)
if /i "%TRIBUNAL_MODO%"=="fusion" (
    if "!LAST_BATCH!"=="00" (
        echo [ERROR] El modo fusion anade carpetas -fusion al lote que dejo el modo sinfusion y no hay ningun lote. Ejecuta antes tribunal_A_sinfusion.bat
        exit /b 1
    )
    set "OUT_DIR=%BASE_OUT%\Tribunal_Batch_!LAST_BATCH!"
    echo [INFO] Modo fusion: se anade al lote existente !OUT_DIR!
)

:: Entorno virtual
set "PYTHON_EXEC=%ROOT_DIR%\.venv\Scripts\python.exe"
set "PYTHONPATH=%ROOT_DIR%"
if not defined TRITON_DEFAULT_FP_FUSION set "TRITON_DEFAULT_FP_FUSION=1"

:: Optimizacion: cache AOT de kernels Triton JIT
set "TRITON_CACHE_DIR=%ROOT_DIR%\.triton_cache"
set "TRITON_PRINT_AUTOTUNING=0"
:: GEMM XEIRON int8 (Code_Triton/gemm_xeiron.py): 1 = nuestro kernel en los tensor cores int8 (~1,6-1,7x por paso), 0 = ruta bf16 de siempre.
:: GX = grupo de la escala de x: 64 (recomendado, sobre todo en 6b) o 256 (algo mas rapido, vale en 4b). Se puede fijar fuera del .bat.
if not defined XEIRON_GEMM_INT8 set "XEIRON_GEMM_INT8=1"
if not defined XEIRON_GEMM_GX set "XEIRON_GEMM_GX=64"
echo [*] GEMM XEIRON int8 (solo fase XEIRON): %XEIRON_GEMM_INT8% ^(GX=%XEIRON_GEMM_GX%^)
if not exist "%TRITON_CACHE_DIR%" mkdir "%TRITON_CACHE_DIR%"

echo.
:: Baseline sin kernels fusionados propios: diffusers original
set "XEIRON_FUSION=%FUS_BASE%"
echo === FASE 1: BASELINE (BF16 Original) ===
echo [*] Kernels fusionados propios: XEIRON_FUSION=%XEIRON_FUSION% ^(0 = diffusers original^)
"%PYTHON_EXEC%" -u "%ROOT_DIR%\nucleo\transformer\tools\batch_tribunal.py" ^
    --src-dir "%BASE_BF16%" ^
    --vae-path "%VAE_BF16%" ^
    --out-dir "%OUT_DIR%" ^
    --embeds-dir "%EMBEDS_DIR%" ^
    --model-arch z_image ^
    --width %WIDTH% ^
    --height %HEIGHT% ^
    --steps %STEPS% ^
    --seed %SEED% ^
    --cfg %CFG% ^
    --limit "%LIMIT%" ^
    --baseline ^
    --skip-vae ^
    --save-vae ^
    --prompts-file "%PROMPTS_FILE%" ^
    --no-verify-sha ^
    --trace ^
    %*

if %ERRORLEVEL% neq 0 (
    echo [ERROR] Tribunal baseline falló
    exit /b 1
)

echo.
set "XEIRON_FUSION=1"
if /i "%TRIBUNAL_MODO%"=="sinfusion" set "XEIRON_FUSION=0"
echo === FASE 2: XEIRON (A4-S a A8-S, 9 variantes) ===
echo [*] Kernels fusionados propios: modo %TRIBUNAL_MODO% ^(XEIRON_FUSION=%XEIRON_FUSION%^)
"%PYTHON_EXEC%" -u "%ROOT_DIR%\nucleo\transformer\tools\batch_tribunal.py" ^
    --src-dir "%BASE_MODEL%" ^
    --out-dir "%OUT_DIR%" ^
    --embeds-dir "%EMBEDS_DIR%" ^
    --model-arch z_image ^
    --xeiron-models "%XEIRON_A4_S%" "%XEIRON_A4_L%" "%XEIRON_A5_S%" "%XEIRON_A5_L%" "%XEIRON_A6_S%" "%XEIRON_A6_L%" "%XEIRON_A7_S%" "%XEIRON_A7_L%" "%XEIRON_A8_S%" ^
    --width %WIDTH% ^
    --height %HEIGHT% ^
    --steps %STEPS% ^
    --seed %SEED% ^
    --cfg %CFG% ^
    --limit "%LIMIT%" ^
    --skip-vae ^
    --save-vae ^
    --prompts-file "%PROMPTS_FILE%" ^
    --no-verify-sha ^
    --trace ^
    %*

if %ERRORLEVEL% neq 0 (
    echo [ERROR] Tribunal XEIRON falló
    exit /b 1
)

echo.
:: GGUF: sin fusion salvo en el lote -fusion
set "XEIRON_FUSION=%FUS_BASE%"
:: Q4_K_M es la referencia de 4 bits actual; Q4_0 se mantiene como contraste. Solo se incluye lo que exista en disco.
set "GGUF_LIST="
for %%G in ("%GGUF_Q4_K_M%" "%GGUF_Q5_K_M%" "%GGUF_Q6_K%" "%GGUF_Q8_0%") do (
    if exist %%G (set GGUF_LIST=!GGUF_LIST! %%G) else (echo [WARN] No existe %%~nxG, se omite)
)
if "!GGUF_LIST!"=="" (echo [ERROR] No hay ningun GGUF en %GGUF_DIR% ^& exit /b 1)
echo === FASE 3: GGUF (Llama.cpp quantizations) ===
echo [*] Kernels fusionados propios: XEIRON_FUSION=%XEIRON_FUSION% ^(0 = diffusers original^)
"%PYTHON_EXEC%" -u "%ROOT_DIR%\nucleo\transformer\tools\batch_tribunal.py" ^
    --src-dir "%BASE_MODEL%" ^
    --out-dir "%OUT_DIR%" ^
    --embeds-dir "%EMBEDS_DIR%" ^
    --model-arch z_image ^
    --gguf-models %GGUF_LIST% ^
    --width %WIDTH% ^
    --height %HEIGHT% ^
    --steps %STEPS% ^
    --seed %SEED% ^
    --cfg %CFG% ^
    --limit "%LIMIT%" ^
    --skip-vae ^
    --save-vae ^
    --prompts-file "%PROMPTS_FILE%" ^
    --no-verify-sha ^
    --trace ^
    %*

if %ERRORLEVEL% neq 0 (
    echo [ERROR] Tribunal GGUF falló
    exit /b 1
)


echo.
echo ===============================================================================
echo [OK] Tribunal completado exitosamente
echo Resultados en: %OUT_DIR%
echo Log completo en: %LOG_FILE%
echo ===============================================================================
echo done > "%OUT_DIR%\_COMPLETED"
:: call tribunal-mdl.bat
exit /b 0
