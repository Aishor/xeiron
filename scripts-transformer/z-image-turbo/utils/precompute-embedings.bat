@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com

title [XEIRON] Precompute Z-Image-Turbo Embeddings
cls

rem Moverse a la raiz del proyecto
cd /d "%~dp0\..\..\.."

echo =======================================================================
echo [*] XEIRON: Regenerando Embeddings de Z-Image-Turbo
echo =======================================================================

rem Borrar los embeddings antiguos si existen para forzar la regeneracion
echo [*] Limpiando cache antigua...
if exist "models-work\embeddings Z-Image-Turbo\*.pt" (
    del /q "models-work\embeddings Z-Image-Turbo\*.pt"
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
rem Archivo de prompts personalizado (txt o json). Dejar vacio para usar los por defecto.
set PROMPTS_FILE=models-work\custom_prompts\prompts-z-image-turbo.txt
set OUT_DIR=models-work\embeddings Z-Image-Turbo
set MODEL_ARCH=z_image

set PROMPTS_ARG=
if not "%PROMPTS_FILE%"=="" (
    set PROMPTS_ARG=--prompts-file "%PROMPTS_FILE%"
)

echo [*] Ejecutando precomputacion...
"%PYTHON_EXEC%" "nucleo\transformer\tools\precompute_embeddings.py" ^
    --model-dir "models\Z-Image-Turbo" ^
    --out-dir "%OUT_DIR%" ^
    --model-arch "%MODEL_ARCH%" ^
    --tier deep %PROMPTS_ARG% ^
    --max-sequence-length 1024

echo.
if %ERRORLEVEL% NEQ 0 (
    echo [FALLO] Ocurrio un error al generar los embeddings.
) else (
    echo [EXITO] Nuevos embeddings generados y guardados.
    if not "%PROMPTS_FILE%"=="" (
        if exist "%PROMPTS_FILE%" (
            copy /y "%PROMPTS_FILE%" "%OUT_DIR%\" >nul
            echo [OK] Copiado %PROMPTS_FILE% a %OUT_DIR%
        )
    )
)

pause
exit /b %ERRORLEVEL%
