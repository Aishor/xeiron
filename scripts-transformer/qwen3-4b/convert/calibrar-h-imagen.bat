@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
setlocal enabledelayedexpansion
chcp 65001 >nul 2>&1

:: =============================================================================
:: Qwen3-4B (text-encoder de Z-Image-Turbo) -- CALIBRACION ponderada (H diagonal por canal) con PROMPTS DE IMAGEN
::   PASO 1  forja provisional a 8b (proveedor de activaciones; el bf16 no se usa porque el hook vive en LinearCliffordPolar)
::   PASO 2  captura de h_diag ROTADA (para forjar con Hadamard) y SIN ROTAR (para forjar sin Hadamard; receta de produccion del 27B)
:: Texto: los 32 prompts de calibracion de Z-Image/Krea2 (disjuntos de los del tribunal).
:: Despues: forjar con  compiler.py ... --calib-h <fichero>.pt --pond-p 1.0 --pond-lam 0.1 --pond-lam-ffn-hid 0.3
::   (con el _sinrot.pt: SIN --hadamard; con el rotado: con --hadamard 64). Medir SQNR de salida con el script de validacion.
:: Se puede cortar y relanzar: lo hecho se conserva.
:: =============================================================================

if "%INTERNAL_RUN%"=="1" goto :main
for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMddHHmmss"') do set dt=%%I
set "TIMESTAMP=%dt:~2,6%_%dt:~8,4%"
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs"
set "LOG_FILE=%ROOT_DIR%\logs$7_%TIMESTAMP%.txt"
set INTERNAL_RUN=1
call "%~f0" %* 2>&1 | powershell -Command "$input | Tee-Object -FilePath '%LOG_FILE%'"
pause
goto :eof

:main
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
cd /d "%ROOT_DIR%"
set "PYTHON_EXEC=%ROOT_DIR%\.venv\Scripts\python.exe"
set "PYTHONPATH=%ROOT_DIR%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
set "TRITON_CACHE_DIR=%ROOT_DIR%\.triton_cache"
set "TRITON_DEFAULT_FP_FUSION=1"

set "BASE=%ROOT_DIR%\models\Qwen3-4B"
set "PROFILE=%ROOT_DIR%\models-work\Setup_files\layer_profile_qwen3_4b.json"
set "TEXTO=%ROOT_DIR%\models-work\custom_prompts\prompts-calib32.txt"
set "PROV_DIR=%ROOT_DIR%\models-work\calibracion\prov_qwen3_4b"
set "PROV="
for %%F in ("%PROV_DIR%\*_8b.xeiron") do set "PROV=%%F"
set "OUT_ROT=%ROOT_DIR%\models-work\calibracion\qwen3_4b_h_imagen_calib.pt"
set "OUT_SIN=%ROOT_DIR%\models-work\calibracion\qwen3_4b_h_imagen_calib_sinrot.pt"
:: Ventana corta: son prompts de imagen (~100 tokens). 32 prompts -> unas pocas ventanas de 256.
set "CTX=256"
set "CHUNKS=64"

for %%F in ("%BASE%" "%PROFILE%" "%TEXTO%") do (
    if not exist %%F (
        echo [ERROR] No existe: %%F
        goto :eof
    )
)

echo === PASO 1/2: xeiron provisional 8b (%date% %time%) ===
if exist "%PROV_DIR%\*_8b.xeiron" (
    echo [SALTA] Ya existe "%PROV%"
) else (
    if not exist "%PROV_DIR%" mkdir "%PROV_DIR%"
    "%PYTHON_EXEC%" -u "%ROOT_DIR%\nucleo\transformer\tools\compiler.py" "%BASE%" "%PROV_DIR%\qwen3_4b.xeiron" ^
        --bits 8b --block-size 64 --aaft-epochs 0 --parallel-workers 1 --formato clifford_polar --profile "%PROFILE%" ^
        --hadamard --hadamard-group-bajo 64 --hadamard-group-alto 64 --hadamard-umbral-bits 4
    if errorlevel 1 ( echo [ERROR] Fallo la forja provisional & goto :eof )
)
for %%F in ("%PROV_DIR%\*_8b.xeiron") do set "PROV=%%F"
if not exist "%PROV%" ( echo [ERROR] No aparece "%PROV%" ^(revisa el nombre que dejo el compilador en "%PROV_DIR%"^) & goto :eof )

echo.
echo === PASO 2/2: captura de H (%date% %time%) ===
if exist "%OUT_ROT%" ( echo [SALTA] "%OUT_ROT%" ) else (
    "%PYTHON_EXEC%" -u -m nucleo.transformer.tools.capturar_activaciones_llm_h --xeiron "%PROV%" --base "%BASE%" --texto "%TEXTO%" --ctx %CTX% --chunks %CHUNKS% --out "%OUT_ROT%"
    if errorlevel 1 ( echo [ERROR] Fallo la captura rotada & goto :eof )
)
if exist "%OUT_SIN%" ( echo [SALTA] "%OUT_SIN%" ) else (
    "%PYTHON_EXEC%" -u -m nucleo.transformer.tools.capturar_activaciones_llm_h --xeiron "%PROV%" --base "%BASE%" --texto "%TEXTO%" --ctx %CTX% --chunks %CHUNKS% --sin-rotar --out "%OUT_SIN%"
    if errorlevel 1 ( echo [ERROR] Fallo la captura sin rotar & goto :eof )
)
echo.
echo [OK] H listas: "%OUT_ROT%" y "%OUT_SIN%"
echo   Fin: %date% %time%
goto :eof
