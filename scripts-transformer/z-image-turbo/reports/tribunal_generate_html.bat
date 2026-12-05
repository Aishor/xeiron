@echo off
chcp 65001 >nul 2>&1
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com

setlocal enabledelayedexpansion

title XEIRON - Generador de Reportes HTML

:: Configuracion de parametros y rutas operativas
set "BASE=%~dp0..\..\.."
set "VENV=%BASE%\.venv\Scripts\activate.bat"
set "PYTHON=%BASE%\.venv\Scripts\python.exe"
set "SCRIPT_PY=%BASE%\nucleo\transformer\Module_Image\src\analysis\generate_html_report.py"

echo ============================================================
echo   LANZADOR DE REPORTES HTML - TRIBUNAL TRITON
echo ============================================================
echo.

set "TARGET_DIR="
:: set "EXTRA_ARGS=--skip-trace --skip-quality"

:parse_args
if "%~1"=="" goto done_args
set "ARG=%~1"
if "!ARG:~0,1!"=="-" (
    set "EXTRA_ARGS=!EXTRA_ARGS! !ARG!"
) else (
    set "TARGET_DIR=!ARG!"
)
shift
goto parse_args

:done_args

if defined TARGET_DIR (
    if not exist "!TARGET_DIR!" (
        if exist "%BASE%\outputs\Z-Image-Turbo\!TARGET_DIR!" (
            set "TARGET_DIR=%BASE%\outputs\Z-Image-Turbo\!TARGET_DIR!"
        ) else (
            echo [ERROR] La carpeta especificada no existe: !TARGET_DIR!
            pause
            exit /b 1
        )
    )
)

if "!TARGET_DIR!"=="" (
    echo [*] No se especifico carpeta destino manual.
    echo [*] Buscando la ultima ejecucion de Tribunal_Batch_...
    
    set "LAST_BATCH=000"
    for /d %%F in ("%BASE%\outputs\Z-Image-Turbo\Tribunal_Batch_*") do (
        set "FOLDER_NAME=%%~nxF"
        set "NUM=!FOLDER_NAME:Tribunal_Batch_=!"
        set "NUM=00!NUM!"
        set "NUM=!NUM:~-3!"
        if 1!NUM! GTR 1!LAST_BATCH! (
            set "LAST_BATCH=!NUM!"
            set "TARGET_DIR=%%F"
        )
    )
    
    if "!TARGET_DIR!"=="" (
        echo [*] Buscando en formato INF_...
        set "LAST_BATCH=000"
        for /d %%F in ("%BASE%\outputs\Z-Image-Turbo\INF_*") do (
            set "FOLDER_NAME=%%~nxF"
            set "NUM=!FOLDER_NAME:INF_=!"
            set "NUM=00!NUM!"
            set "NUM=!NUM:~-3!"
            if 1!NUM! GTR 1!LAST_BATCH! (
                set "LAST_BATCH=!NUM!"
                set "TARGET_DIR=%%F"
            )
        )
    )
    
    if "!TARGET_DIR!"=="" (
        echo [ERROR] No se encontraron carpetas Tribunal_Batch_XX ni INF_XXX en outputs\Z-Image-Turbo.
        pause
        exit /b 1
    )
)

echo.
echo Copiando archivos MSE para los modelos Xeiron...
:: Admite la nomenclatura nueva (Z-Image-Turbo-A5-S) y la antigua (z_image_turbo_4b)
for /d %%M in ("!TARGET_DIR!\Z-Image-Turbo-A*" "!TARGET_DIR!\z_image_turbo_*") do (
    set "M_NAME=%%~nxM"
    set "M_BASE=!M_NAME:-MDL=!"
    set "M_BASE=!M_BASE:-EMA=!"
    set "DEST_DIR=%%M\reports"
    set "MSE_SRC="
    for %%S in ("%BASE%\models-export\z-image-turbo-xeiron\!M_BASE!_mse.txt" "%BASE%\models-export\z_image_turbo\!M_BASE!_mse.txt") do (
        if exist "%%~S" if not defined MSE_SRC set "MSE_SRC=%%~S"
    )
    if defined MSE_SRC (
        if not exist "!DEST_DIR!" mkdir "!DEST_DIR!"
        copy /y "!MSE_SRC!" "!DEST_DIR!\" >nul
        echo   [+] Copiado !M_BASE!_mse.txt a !DEST_DIR!
    ) else (
        echo   [i] Sin _mse.txt para !M_BASE! ^(se omite^)
    )
)

set "PROMPTS_ARG="
if exist "%BASE%\models-work\custom_prompts\prompts-z-image-turbo.txt" (
    set "PROMPTS_ARG=--prompts-file "%BASE%\models-work\custom_prompts\prompts-z-image-turbo.txt""
)

echo.
echo ============================================================
echo Generando Reporte HTML...
echo ============================================================
call "%VENV%"
if not exist "%SCRIPT_PY%" (
    echo [ERROR] No se encontro el generador: %SCRIPT_PY%
    pause
    exit /b 1
)
"%PYTHON%" "%SCRIPT_PY%" "!TARGET_DIR!" !EXTRA_ARGS! !PROMPTS_ARG!

echo.
echo Proceso finalizado. El reporte index.html se ha guardado en:
echo !TARGET_DIR!
echo.
pause

