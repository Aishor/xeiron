@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
:: =============================================================================
:: Qwen3-4B: variantes A3-S, A3-L, A4-S y A6-L con la receta del A4-L (v6-gptq-h-mixta-vd6):
:: compensacion por planos (H mixta texto+imagen) + Hadamard 64 + act-order,
:: damp 0.01, bloque 256, asimetrico, 8 anillos. Aqui: mapas de bits por tensor
:: generados por nucleo\transformer\tools\generar_bits_qwen3_4b.py (bpw estimado: A3-S 3,35; A3-L 3,72; A4-S 4,35; A6-L 6,74). A3 EXPERIMENTAL. Por cada variante: forja, PPL y copia a models-export
:: con el nombre leido del TOC. Se puede cortar y relanzar. No firma.
:: Cerrar antes la ventana del servidor XEIRON (usa la GPU). Unos minutos por variante.
:: =============================================================================
if "%INTERNAL_RUN%"=="1" goto :main
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs"
for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyMMdd_HHmm"') do set "TIMESTAMP=%%I"
set "LOG_FILE=%ROOT_DIR%\logs\forge_qwen3_4b_nuevas_%TIMESTAMP%.txt"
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

set "BASE=%ROOT_DIR%\models\Qwen3-4B"
set "H_DIR=%ROOT_DIR%\models-work\calibracion\H_llm_mix"
set "CORPUS=%ROOT_DIR%\models-work\ppl\corpus_ppl.txt"
set "WORK=%ROOT_DIR%\models-work\calibracion\llm4b_lote"
set "DEST=%ROOT_DIR%\models-export\qwen3-4b-z-image-turbo-textencoder-xeiron"

for %%F in ("%PY%" "%BASE%\config.json" "%H_DIR%\model.layers.0.pt" "%CORPUS%" "%DEST%") do (
    if not exist %%F (
        echo [ERROR] No existe: %%F
        exit /b 1
    )
)
if not exist "%WORK%" mkdir "%WORK%"

call :variante 3 a3s A3-S
if errorlevel 1 exit /b 1
call :variante 3 a3l A3-L
if errorlevel 1 exit /b 1
call :variante 4 a4s A4-S
if errorlevel 1 exit /b 1
call :variante 6 a6l A6-L
if errorlevel 1 exit /b 1
echo.
echo [OK] Terminado: %date% %time%
exit /b 0

:variante
set "B=%1"
set "ID=%2"
set "VAR=%3"
set "OUT=%WORK%\%ID%_%B%b.xeiron"
set "PPLJ=%WORK%\ppl_%ID%.json"
echo.
echo === %VAR% (%B%b) %date% %time% ===
if exist "%DEST%\Z-Image-Turbo-TextEncoder-%VAR%.xeiron" (
    echo [SALTA] Ya existe Z-Image-Turbo-TextEncoder-%VAR%.xeiron
    exit /b 0
)
if exist "%OUT%" (
    echo [SALTA] Forja ya hecha: "%OUT%"
) else (
    "%PY%" -u nucleo\transformer\tools\compiler.py "%BASE%" "%WORK%\%ID%.xeiron" --bits %B%b --block-size 256 --aaft-epochs 0 --parallel-workers 1 --formato clifford_polar --profile "%ROOT_DIR%\models-work\Setup_files\layer_profile_qwen3_4b_%ID%.json" --hadamard --hadamard-group-bajo 64 --hadamard-group-alto 0 --hadamard-umbral-bits 4 --gptq-h-dir "%H_DIR%" --gptq-hadamard 64 --gptq-act-order --gptq-damp 0.01 --asimetrico --sub-blocks 8 --receta v6-gptq-h-mixta-%ID% --modelo-nombre Qwen3-4B --arquitectura Qwen3ForCausalLM --fuente-repo Qwen/Qwen3-4B --licencia-base apache-2.0 --descripcion "Qwen3-4B %VAR%: compensacion por planos + Hadamard 64, bloque 256, 8 anillos, mapa de bits por tensor (base %B%b); H calibrada con texto general + prompts de imagen"
    if errorlevel 1 (
        echo [ERROR] Fallo la forja %VAR%
        if exist "%OUT%" ren "%OUT%" "%ID%_%B%b.xeiron.roto"
        exit /b 1
    )
)
if not exist "%OUT%" (
    echo [ERROR] No aparece "%OUT%"
    exit /b 1
)
"%PY%" -u nucleo\transformer\tools\ppl_estilo_llama.py --xeiron "%OUT%" --base "%BASE%" --texto "%CORPUS%" --ctx 1024 --chunks 40 --json-out "%PPLJ%"
if errorlevel 1 (
    echo [ERROR] Fallo la perplejidad %VAR%
    exit /b 1
)
"%PY%" -u -m nucleo.transformer.tools.publicar_variante_xeiron --xeiron "%OUT%" --destino "%DEST%" --modelo Qwen3-4B --esperada %VAR% --ppl-json "%PPLJ%"
if errorlevel 1 exit /b 1
exit /b 0
