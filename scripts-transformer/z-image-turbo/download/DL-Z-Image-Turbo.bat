@echo off
chcp 65001 >nul
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com

rem Descarga el repositorio completo Tongyi-MAI/Z-Image-Turbo (unos 33 GB) en models\Z-Image-Turbo.
rem Si se corta, vuelve a ejecutarlo: continua donde se quedo. Los argumentos extra van a "hf download" (p. ej. --dry-run).
setlocal
title [XEIRON] Descargar Z-Image-Turbo
cd /d "%~dp0\..\..\.."
set "HF=.venv\Scripts\hf.exe"
if not exist "%HF%" (
    echo [ERROR] No existe %HF%. Ejecuta primero setup.bat
    pause
    exit /b 1
)
echo [*] Descargando Tongyi-MAI/Z-Image-Turbo completo en models\Z-Image-Turbo  ^(unos 33 GB^)
"%HF%" download Tongyi-MAI/Z-Image-Turbo --local-dir "models\Z-Image-Turbo" %*
if errorlevel 1 (
    echo [ERROR] La descarga ha fallado.
    pause
    exit /b 1
)
echo %* | findstr /i /c:"--dry-run" >nul && (
    echo [OK] Simulacro terminado: no se ha descargado nada.
) || (
    echo [OK] Z-Image-Turbo descargado en models\Z-Image-Turbo
)
pause
exit /b 0
