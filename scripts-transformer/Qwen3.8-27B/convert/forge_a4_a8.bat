@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
:: =============================================================================
:: Qwen3.8-27B: variantes A4-S, A4-L, A5-S, A6-S, A7-S y A8-S (sin MTP) con la
:: receta GPTQ de produccion (v6-gptq-had64-d01): compensacion por planos con la
:: H completa + Hadamard 64 + act-order + damp 0,1, bloque 256, asimetrico,
:: 8 anillos, codificador ponderado (embed/lm_head sin H).
::   A4-S..A8-S : bits uniformes N (embed_tokens y lm_head incluidos)
::   A4-L       : reparto A3-L + 1 bit (tope 8)
:: Cada forja se copia a models-export\qwen3.8_27b con el nombre leido del TOC.
:: Se puede cortar y relanzar (salta lo ya hecho). No firma. Sin PPL: a partir de
:: A4 el modelo no cabe en 16 GB; el SQNR de peso queda en el TOC.
:: Cerrar antes la ventana del servidor XEIRON (usa la GPU). ~15-25 min por variante.
:: Uso: forge_a4_a8.bat [ids...]   (por defecto: a4s a4l a5s a6s a7s a8s)
:: =============================================================================
if "%INTERNAL_RUN%"=="1" goto :main
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs"
for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyMMdd_HHmm"') do set "TIMESTAMP=%%I"
set "LOG_FILE=%ROOT_DIR%\logs\forge_qwen3.8_27b_a4_a8_%TIMESTAMP%.txt"
set INTERNAL_RUN=1
call "%~f0" %* 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%LOG_FILE%'"
pause
goto :eof

:main
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
cd /d "%ROOT_DIR%"
set "PY=%ROOT_DIR%\.venv\Scripts\python.exe"
set "PYTHONPATH=%ROOT_DIR%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
set "TRITON_CACHE_DIR=%ROOT_DIR%\.triton_cache"
set "TRITON_DEFAULT_FP_FUSION=1"

set "BASE=%ROOT_DIR%\models\Qwen3.8-27B-text"
set "CALIB_H=%ROOT_DIR%\models-work\calibracion\qwen3.8_27b_h_calib_sinrot.pt"
set "GPTQ_H=%ROOT_DIR%\models-work\calibracion\q27\H_calib"
set "WORK=%ROOT_DIR%\models-work\calibracion\q27\a4_a8"
set "DEST=%ROOT_DIR%\models-export\qwen3.8_27b"

for %%F in ("%PY%" "%BASE%\config.json" "%CALIB_H%" "%GPTQ_H%" "%DEST%") do (
    if not exist %%F (
        echo [ERROR] No existe: %%F
        exit /b 1
    )
)
if not exist "%WORK%" mkdir "%WORK%"

set "LISTA=%*"
if "%LISTA%"=="" set "LISTA=a4s a4l a5s a6s a7s a8s"
for %%V in (%LISTA%) do (
    call :variante %%V
    if errorlevel 1 exit /b 1
)
echo.
echo [OK] Terminado: %date% %time%
exit /b 0

:variante
set "ID=%1"
set "N=%ID:~1,1%"
set "VAR=A%N%-%ID:~2,1%"
if /i "%VAR:~-1%"=="s" (set "VAR=%VAR:~0,-1%S") else (set "VAR=%VAR:~0,-1%L")
set "OUT=%WORK%\%ID%_%N%b.xeiron"
echo.
echo === %VAR% (%N%b) %date% %time% ===
if exist "%DEST%\Qwen3.8-27B-%VAR%.xeiron" (
    echo [SALTA] Ya existe Qwen3.8-27B-%VAR%.xeiron
    exit /b 0
)
if exist "%OUT%" (
    echo [SALTA] Forja ya hecha: "%OUT%"
) else (
    "%PY%" -u nucleo\transformer\tools\compiler.py "%BASE%" "%WORK%\%ID%.xeiron" --bits %N%b --block-size 256 --aaft-epochs 0 --parallel-workers 1 --formato clifford_polar --profile "%ROOT_DIR%\models-work\Setup_files\layer_profile_qwen3.8_27b_%ID%.json" --asimetrico --sub-blocks 8 --calib-h "%CALIB_H%" --pond-p 1.0 --pond-lam 0.1 --pond-lam-ffn-hid 0.3 --gptq-h-dir "%GPTQ_H%" --gptq-hadamard 64 --gptq-act-order --gptq-damp 0.1 --receta v6-gptq-had64-d01-%ID% --modelo-nombre Qwen3.8-27B --arquitectura Qwen3_5ForCausalLM
    if errorlevel 1 (
        echo [ERROR] Fallo la forja %VAR%
        if exist "%OUT%" ren "%OUT%" "%ID%_%N%b.xeiron.roto"
        exit /b 1
    )
)
if not exist "%OUT%" (
    echo [ERROR] No aparece "%OUT%"
    exit /b 1
)
"%PY%" -u -m nucleo.transformer.tools.publicar_variante_xeiron --xeiron "%OUT%" --destino "%DEST%" --modelo Qwen3.8-27B --esperada %VAR%
if errorlevel 1 exit /b 1
exit /b 0
