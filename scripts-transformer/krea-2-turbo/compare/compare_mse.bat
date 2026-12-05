@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com

setlocal enabledelayedexpansion

echo ===============================================================================
echo      XEIRON: Analisis de Calidad Matematica (MSE / SQNR) - Paralelo
echo      Krea-2-Turbo - Modelos: todos los .xeiron de models-export\krea-2-turbo-xeiron y todos los .gguf de models\gguf-Krea-2-Turbo
echo ===============================================================================
echo.

for %%i in ("%~dp0..\..\..") do set "BASE=%%~fi"
set "SRC_MODEL=%BASE%\models\Krea-2-Turbo\transformer"
set "MODELS_DIR=%BASE%\models-export\krea-2-turbo-xeiron"
set "GGUF_MODELS_DIR=%BASE%\models\gguf-Krea-2-Turbo"
set "PYTHON=%BASE%\.venv\Scripts\python.exe"

set "PYTHONPATH=%BASE%"

echo [*] Carpeta de modelos XEIRON            : %MODELS_DIR%
echo [*] Carpeta de GGUF                    : %GGUF_MODELS_DIR%
echo [*] Modelo Base (Fuente)               : %SRC_MODEL%
echo.
echo Iniciando proceso paralelo...
echo.

set "MAX_JOBS=2"
set "LOCK_DIR=%TEMP%\compare_mse_locks_%RANDOM%"
mkdir "%LOCK_DIR%" 2>nul

:: XEIRON de produccion (junto a cada .xeiron: <nombre>_mse.txt y _mse.json). Todos los *.xeiron de la carpeta.
for %%F in ("%MODELS_DIR%\*.xeiron") do (
    call :wait_for_slot
    echo ===============================================================================
    echo Lanzando Modelo XEIRON: %%~nxF
    echo Guardando reporte en: %%~dpnF_mse.txt
    echo ===============================================================================
    echo. > "%LOCK_DIR%\%%~nxF.lock"
    echo @echo off > "%LOCK_DIR%\%%~nxF_run.bat"
    echo "%PYTHON%" -u "%BASE%\nucleo\transformer\tools\compare_mse.py" --src-dir "%SRC_MODEL%" --xeiron-model "%%~F" --json-out "%%~dpnF_mse.json" %* ^> "%%~dpnF_mse.txt" 2^>^&1 >> "%LOCK_DIR%\%%~nxF_run.bat"
    echo del "%LOCK_DIR%\%%~nxF.lock" >> "%LOCK_DIR%\%%~nxF_run.bat"
    start /B "" "%LOCK_DIR%\%%~nxF_run.bat"
)

:: GGUF de comparacion (junto a cada .gguf: <nombre>_mse.txt y _mse.json)
for %%F in ("%GGUF_MODELS_DIR%\*.gguf") do (
    call :wait_for_slot
    echo ===============================================================================
    echo Lanzando Modelo GGUF: %%~nxF
    echo Guardando reporte en: %%~dpnF_mse.txt
    echo ===============================================================================
    echo. > "%LOCK_DIR%\%%~nxF.lock"
    echo @echo off > "%LOCK_DIR%\%%~nxF_run.bat"
    echo "%PYTHON%" -u "%BASE%\nucleo\transformer\tools\compare_mse.py" --src-dir "%SRC_MODEL%" --xeiron-model "%%~F" --json-out "%%~dpnF_mse.json" %* ^> "%%~dpnF_mse.txt" 2^>^&1 >> "%LOCK_DIR%\%%~nxF_run.bat"
    echo del "%LOCK_DIR%\%%~nxF.lock" >> "%LOCK_DIR%\%%~nxF_run.bat"
    start /B "" "%LOCK_DIR%\%%~nxF_run.bat"
)
echo.
echo Esperando a que finalicen todas las validaciones en paralelo (puede tardar un poco)...
:wait_loop
set "active_jobs=0"
if exist "%LOCK_DIR%\*.lock" (
    for %%L in ("%LOCK_DIR%\*.lock") do set /a active_jobs+=1
)
if !active_jobs! GTR 0 (
    timeout /t 5 >nul
    goto :wait_loop
)
rmdir "%LOCK_DIR%" >nul 2>&1

echo ===============================================================================
echo [OK] Analisis MSE y SQNR completado para todos los modelos en paralelo.
echo Cada modelo (.xeiron y .gguf) tiene su _mse.txt y _mse.json a su lado.
echo ===============================================================================
pause
goto :eof

:wait_for_slot
set "active_jobs=0"
if exist "%LOCK_DIR%\*.lock" (
    for %%L in ("%LOCK_DIR%\*.lock") do set /a active_jobs+=1
)
if !active_jobs! GEQ %MAX_JOBS% (
    timeout /t 2 >nul
    goto :wait_for_slot
)
goto :eof
