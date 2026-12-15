@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
:: =============================================================================
:: Qwen3.8-27B: forja de la TORRE DE VISION (visual.*, 333 tensores, 0,92 GB en bf16) a 4, 6 y 8 bits.
:: Bloque 256, asimetrico, 8 anillos, calibrada en todos los tensores: compensacion por planos con act-order. Los bloques (1152 y 4304 de
:: ancho, no multiplos de 256) usan transmutar_gptq_polar_flujo; Hadamard 64, o 16 en los de 4304.
:: H propia con 150 imagenes (imagenes_vision_calib); evaluacion con 25 distintas (imagenes_vision_valid). pos_embed en bf16.
:: Pasos: extraer -> capturar H -> forjar -> evaluar. Salta lo ya hecho. Despues: crear_unicos.bat.
:: Cerrar antes la ventana del servidor XEIRON. Usa solo la GPU 0.
:: =============================================================================
if "%INTERNAL_RUN%"=="1" goto :main
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs"
for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyMMdd_HHmm"') do set "TIMESTAMP=%%I"
set "LOG_FILE=%ROOT_DIR%\logs\forge_qwen3.8_27b_vision_%TIMESTAMP%.txt"
set INTERNAL_RUN=1
call "%~f0" %* 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%LOG_FILE%'"
goto :eof

:main
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
cd /d "%ROOT_DIR%"
set "PY=%ROOT_DIR%\.venv\Scripts\python.exe"
set "PYTHONPATH=%ROOT_DIR%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "CUDA_VISIBLE_DEVICES=0"
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
set "TRITON_CACHE_DIR=%ROOT_DIR%\.triton_cache"
set "TRITON_DEFAULT_FP_FUSION=1"

set "SRC=%ROOT_DIR%\models\Qwen3.8-27B"
set "BASE=%ROOT_DIR%\models\Qwen3.8-27B-vision"
set "CAL=%ROOT_DIR%\models-work\calibracion"
set "WORK=%CAL%\q27\vision"
set "H_DIR=%WORK%\H"
if not exist "%WORK%" mkdir "%WORK%"

if not exist "%BASE%\model.safetensors" (
    "%PY%" -u nucleo\transformer\tools\extraer_qwen_vision.py --src "%SRC%" --dst "%BASE%"
    if errorlevel 1 exit /b 1
)
if not exist "%H_DIR%\visual.merger.pt" (
    "%PY%" -u nucleo\transformer\tools\vision_qwen3_5.py capturar --base "%BASE%" --imagenes "%CAL%\imagenes_vision_calib" --out "%H_DIR%"
    if errorlevel 1 exit /b 1
)
for %%B in (4 6 8) do (
    if exist "%WORK%\vision_%%Bb.xeiron" (
        echo [SALTA] vision_%%Bb.xeiron
    ) else (
        echo === vision %%Bb %date% %time% ===
        "%PY%" -u nucleo\transformer\tools\compiler.py "%BASE%" "%WORK%\vision.xeiron" --bits %%Bb --block-size 256 --aaft-epochs 0 --parallel-workers 1 --formato clifford_polar --profile "%ROOT_DIR%\models-work\Setup_files\layer_profile_qwen3.8_27b_vision.json" --asimetrico --sub-blocks 8 --gptq-h-dir "%H_DIR%" --gptq-hadamard 64 --gptq-act-order --gptq-damp 0.01 --receta v6-gptq-had64-vision-%%Bb --modelo-nombre Qwen3.8-27B --arquitectura Qwen3_5VisionModel --rol vision --fuente-repo Qwen/Qwen3.8-27B --fuente-revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --licencia-base apache-2.0
        if errorlevel 1 exit /b 1
    )
)
"%PY%" -u nucleo\transformer\tools\vision_qwen3_5.py evaluar --base "%BASE%" --imagenes "%CAL%\imagenes_vision_valid" --xeiron "%WORK%\vision_4b.xeiron" "%WORK%\vision_6b.xeiron" "%WORK%\vision_8b.xeiron" --json-out "%WORK%\sqnr_vision.json"
if errorlevel 1 exit /b 1
echo [OK] Terminado: %date% %time%
exit /b 0
