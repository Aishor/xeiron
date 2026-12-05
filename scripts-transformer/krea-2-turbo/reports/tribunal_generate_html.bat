@echo off
chcp 65001 >nul 2>&1
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com

setlocal enabledelayedexpansion

title XEIRON - Generador de Reportes HTML (Krea-2-Turbo)

:: Configuracion de parametros y rutas operativas
set "BASE=%~dp0..\..\.."
set "VENV=%BASE%\.venv\Scripts\activate.bat"
set "PYTHON=%BASE%\.venv\Scripts\python.exe"
set "SCRIPT_PY=%BASE%\nucleo\transformer\Module_Image\src\analysis\generate_html_report.py"

echo ============================================================
echo   LANZADOR DE REPORTES HTML - TRIBUNAL KREA-2-TURBO
echo ============================================================
echo.

set "TARGET_DIR="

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
        if exist "%BASE%\outputs\Krea-2-Turbo\!TARGET_DIR!" (
            set "TARGET_DIR=%BASE%\outputs\Krea-2-Turbo\!TARGET_DIR!"
        ) else (
            echo [ERROR] La carpeta especificada no existe: !TARGET_DIR!
            pause
            exit /b 1
        )
    )
)

if "!TARGET_DIR!"=="" (
    echo [*] No se especifico carpeta destino manual.
    echo [*] Buscando la ultima ejecucion de Tribunal_Batch...
    
    set "LAST_BATCH=00"
    for /d %%F in ("%BASE%\outputs\Krea-2-Turbo\Tribunal_Batch_*") do (
        set "FOLDER_NAME=%%~nxF"
        set "NUM=!FOLDER_NAME:Tribunal_Batch_=!"
        set "NUM=00!NUM!"
        set "NUM=!NUM:~-2!"
        if 1!NUM! GTR 1!LAST_BATCH! (
            set "LAST_BATCH=!NUM!"
            set "TARGET_DIR=%%F"
        )
    )

    if "!TARGET_DIR!"=="" (
        echo [*] Buscando en formato Tribunal_XEIRON_...
        set "LAST_BATCH=00"
        for /d %%F in ("%BASE%\outputs\Krea-2-Turbo\Tribunal_XEIRON_*_Batch_*") do (
            set "TARGET_DIR=%%F"
        )
    )

    if "!TARGET_DIR!"=="" (
        echo [ERROR] No se encontraron carpetas Tribunal_Batch_XX en outputs\Krea-2-Turbo.
        pause
        exit /b 1
    )
)

echo.
echo Copiando archivos MSE para los modelos Krea-2-Turbo...
for /d %%M in ("!TARGET_DIR!\krea_2_turbo_*") do (
    set "M_NAME=%%~nxM"
    set "MSE_SRC=%BASE%\models-export\krea-2-turbo-xeiron\!M_NAME!_mse.txt"
    set "DEST_DIR=%%M\reports"
    if exist "!MSE_SRC!" (
        if not exist "!DEST_DIR!" mkdir "!DEST_DIR!"
        copy /y "!MSE_SRC!" "!DEST_DIR!\" >nul
        echo   [+] Copiado !M_NAME!_mse.txt a !DEST_DIR!
    )
)

set "PROMPTS_ARG="
if exist "%BASE%\models-work\custom_prompts\prompts-krea2-turbo.txt" (
    set "PROMPTS_ARG=--prompts-file "%BASE%\models-work\custom_prompts\prompts-krea2-turbo.txt""
) else if exist "%BASE%\models-work\Setup_files\custom_prompts.txt" (
    set "PROMPTS_ARG=--prompts-file "%BASE%\models-work\Setup_files\custom_prompts.txt""
)

echo.
echo Generando reporte para: !TARGET_DIR!
call "%VENV%"
"%PYTHON%" "%SCRIPT_PY%" "!TARGET_DIR!" !EXTRA_ARGS! !PROMPTS_ARG!

echo.
echo Proceso finalizado. El reporte index.html se ha guardado en:
echo !TARGET_DIR!
echo.
pause

