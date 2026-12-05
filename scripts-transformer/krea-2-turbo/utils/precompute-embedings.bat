@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com

title [XEIRON] Precompute Krea-2-Turbo Embeddings
cls

rem Moverse a la raiz del proyecto
cd /d "%~dp0\..\..\.."

echo =======================================================================
echo [*] XEIRON: Precalculando Embeddings de Krea-2-Turbo
echo =======================================================================

rem Borrar los embeddings antiguos si existen para forzar la regeneracion
echo [*] Limpiando cache antigua...
if exist "models-work\embeddings Krea-2-Turbo\*.pt" (
    del /q "models-work\embeddings Krea-2-Turbo\*.pt"
)

rem Localizar el interprete de Python del entorno virtual
set PYTHON_EXEC=python
if exist ".venv\Scripts\python.exe" (
    set PYTHON_EXEC=".venv\Scripts\python.exe"
    echo [OK] Entorno Virtual .venv localizado.
) else (
    echo [WARN] No se detecto .venv local.
)

rem --- CONFIGURACION ---
set PROMPTS_FILE=models-work\custom_prompts\prompts-krea2-turbo.txt
set MODEL_ARCH=krea
set TE_PATH=models\Krea-2-Turbo\text_encoder\model.safetensors

set PROMPTS_ARG=
if not "%PROMPTS_FILE%"=="" (
    set PROMPTS_ARG=--prompts-file "%PROMPTS_FILE%"
)

echo [*] Ejecutando precomputacion de embeddings para Krea-2-Turbo...
"%PYTHON_EXEC%" "nucleo\transformer\tools\precompute_embeddings.py" ^
    --model-dir "models\Krea-2-Turbo" ^
    --out-dir "models-work\embeddings Krea-2-Turbo" ^
    --te-path "%TE_PATH%" ^
    --model-arch "%MODEL_ARCH%" ^
    --tier deep %PROMPTS_ARG% ^
    --max-sequence-length 1024

echo.
if %ERRORLEVEL% NEQ 0 (
    echo [FALLO] Ocurrio un error al generar los embeddings de Krea-2-Turbo.
) else (
    echo [EXITO] Nuevos embeddings generados y guardados.
)

pause
exit /b %ERRORLEVEL%
