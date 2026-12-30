@echo off
chcp 65001 >nul
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com

rem Descarga el repositorio completo krea/Krea-2-Turbo (unos 62 GB) en models\Krea-2-Turbo.
rem Si se corta, vuelve a ejecutarlo: continua donde se quedo. Los argumentos extra van a "hf download" (p. ej. --dry-run).
setlocal
title [XEIRON] Descargar Krea-2-Turbo
cd /d "%~dp0\..\..\.."
set "HF=.venv\Scripts\hf.exe"
if not exist "%HF%" (
    echo [ERROR] No existe %HF%. Ejecuta primero setup.bat
    pause
    exit /b 1
)
echo [*] Descargando krea/Krea-2-Turbo completo en models\Krea-2-Turbo  ^(unos 62 GB^)
echo [*] Repositorio de acceso restringido: acepta su licencia en https://huggingface.co/krea/Krea-2-Turbo
echo     e inicia sesion una vez con: .venv\Scripts\hf.exe auth login
"%HF%" download krea/Krea-2-Turbo --local-dir "models\Krea-2-Turbo" %*
if errorlevel 1 (
    echo [ERROR] La descarga ha fallado.
    echo         Comprueba que has aceptado la licencia y que has iniciado sesion.
    pause
    exit /b 1
)
echo %* | findstr /i /c:"--dry-run" >nul && (
    echo [OK] Simulacro terminado: no se ha descargado nada.
) || (
    echo [OK] Krea-2-Turbo descargado en models\Krea-2-Turbo
)
pause
exit /b 0
