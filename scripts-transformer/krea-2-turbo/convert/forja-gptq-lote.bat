@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
setlocal enabledelayedexpansion
chcp 65001 >nul 2>&1

:: =============================================================================
:: Krea-2-Turbo, receta GPTQ (port de Z-Image-Turbo) -- 2 de 2: FORJA de las 9 variantes A4-S..A8-S
::   GPTQ por planos + Hadamard 64 + act-order con la H de calibrar-gptq.bat (debe haberse ejecutado antes).
::   Sobre la receta v4 del lote V4 (perfiles de models-work\Setup_files\lote_krea, alpha fijo 2).
:: AVISO: Hadamard 64 rota la activacion en inferencia. En Z-Image cuesta ~0-4 %; en Krea2 no esta medido. Medir it/s en el tribunal.
:: Las variantes ya forjadas se saltan: se puede cortar (Ctrl+C) y relanzar.
:: =============================================================================

if "%INTERNAL_RUN%"=="1" goto :main

for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMddHHmmss"') do set dt=%%I
set "TIMESTAMP=%dt:~2,6%_%dt:~8,4%"
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs"
set "LOG_FILE=%ROOT_DIR%\logs\forja_gptq_krea_2_turbo_%TIMESTAMP%.txt"
set INTERNAL_RUN=1
call "%~f0" %* 2>&1 | powershell -Command "$input | Tee-Object -FilePath '%LOG_FILE%'"
pause
goto :eof

:main
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
cd /d "%ROOT_DIR%"
title XEIRON - Krea-2-Turbo GPTQ: 9 forjas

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
set "H_DIR=%ROOT_DIR%\models-work\calibracion\H_krea_2_turbo_calib32"
set "SETUP=%ROOT_DIR%\models-work\Setup_files\lote_krea"
set "CALIB_DIAG=%ROOT_DIR%\models-work\calibracion\krea2_calib32_diag.pt"
set "LOTE=%ROOT_DIR%\models-export\krea_2_turbo_lote_gptq"
set "SALIDA=%ROOT_DIR%\models-export\krea-2-turbo-xeiron-gptq"

echo ===============================================================================
echo   XEIRON: Krea-2-Turbo - FORJA con la receta GPTQ (2 de 2)
echo   Log: %LOG_FILE%
echo   Tiempo estimado: sin medir en Krea2 (el ajuste GPTQ usa el kernel Triton; el lote V4 sin GPTQ tardo ~5-10 min por variante)
echo ===============================================================================

for %%F in ("%MODELO%" "%CALIB_DIAG%" "%SETUP%") do (
    if not exist %%F (
        echo [ERROR] No existe: %%F
        goto :eof
    )
)

:: La captura de H debe estar completa (28 bloques): sin ella, esos bloques se forjarian con el codificador normal
set "N_H=0"
if exist "%H_DIR%" for /f %%n in ('dir /b "%H_DIR%\*.pt" 2^>nul ^| find /c /v ""') do set "N_H=%%n"
if !N_H! LSS 28 (
    echo [ERROR] Captura de H incompleta: !N_H! de 28 bloques en "%H_DIR%"
    echo   Ejecuta antes calibrar-gptq.bat
    goto :eof
)
echo [OK] Captura de H: !N_H! bloques en "%H_DIR%"

:: ---------------------------------------------------------------------------
echo.
echo === FORJA de las 9 variantes (%date% %time%) ===
if not exist "%SALIDA%" mkdir "%SALIDA%"
set "FALLOS="
set /a I=0
for %%C in (A4-S A5-S A6-S A7-S A8-S A4-L A5-L A6-L A7-L) do (
    set /a I+=1
    call :forjar %%C !I!
)
echo.
echo ===============================================================================
if defined FALLOS (
    echo [AVISO] Variantes con error: !FALLOS!
) else (
    echo [OK] 9 variantes forjadas en "%SALIDA%"
)
echo   Sin firmar: firmalas con xeiron_v31.py firmar antes de publicar.
echo   Fin: %date% %time%
echo ===============================================================================
goto :eof

:forjar
set "C=%~1"
set "N=%C:~1,1%"
set "FINAL=%SALIDA%\Krea-2-Turbo-%C%.xeiron"
echo.
echo -------------------------------------------------------------------------------
echo   [%~2/9] %C% (%N%b) - %date% %time%
echo -------------------------------------------------------------------------------
if exist "%FINAL%" (
    echo [SALTA] Ya existe "%FINAL%"
    goto :eof
)
if not exist "%LOTE%\%C%" mkdir "%LOTE%\%C%"
"%PYTHON_EXEC%" -u "%ROOT_DIR%\nucleo\transformer\tools\compiler.py" "%MODELO%\transformer" "%LOTE%\%C%\krea_2_turbo.xeiron" ^
    --bits %N%b --block-size 256 --aaft-epochs 0 --parallel-workers 1 --formato clifford_polar ^
    --profile "%SETUP%\layer_profile_krea_2_turbo_%C%.json" ^
    --hadamard --hadamard-group-bajo 64 --hadamard-group-alto 0 --hadamard-umbral-bits 3 ^
    --asimetrico --calib-h "%CALIB_DIAG%" --pond-p 1.0 --pond-lam 0.1 --pond-lam-ffn-hid 0.3 ^
    --gptq-h-dir "%H_DIR%" --gptq-hadamard 64 --gptq-act-order --gptq-damp 0.01 ^
    --receta v5-gptq --modelo-nombre Krea-2-Turbo --licencia-base krea-2-community-license
if errorlevel 1 (
    echo [ERROR] Fallo la forja de %C%
    set "FALLOS=!FALLOS! %C%"
    goto :eof
)
move /y "%LOTE%\%C%\krea_2_turbo_%N%b.xeiron" "%FINAL%" >nul
if errorlevel 1 (
    echo [ERROR] No se pudo mover el .xeiron de %C%
    set "FALLOS=!FALLOS! %C%"
    goto :eof
)
echo [OK] %C% -^> "%FINAL%"
goto :eof
