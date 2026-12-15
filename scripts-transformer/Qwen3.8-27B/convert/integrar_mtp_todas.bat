@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
:: =============================================================================
:: Qwen3.8-27B: crea la version con la MTP 4b integrada de cada variante sin MTP
:: (A3-S, A3-L, A4-S, A4-L, A5-S, A6-S, A7-S, A8-S) -> Qwen3.8-27B-<var>-MTP.xeiron.
:: Copia bytes (integrar_mtp_xeiron.py), sin GPU y sin recuantizar; verifica que cada
:: tensor sea identico a su origen. No sobrescribe: salta lo ya hecho. No firma.
:: Cada fichero tarda unos minutos (hash SHA-256 de origen y destino) y ocupa 12-28 GB.
:: Uso: integrar_mtp_todas.bat [variantes...]   (por defecto las 8)
:: =============================================================================
setlocal
for %%i in ("%~dp0..\..\..") do set "ROOT_DIR=%%~fi"
cd /d "%ROOT_DIR%"
set "PY=%ROOT_DIR%\.venv\Scripts\python.exe"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "DIR=%ROOT_DIR%\models-export\qwen3.8_27b"
set "MTP=%DIR%\mtp\Qwen3.8-27B-MTP-A4-S.xeiron"
if not exist "%MTP%" (
    echo [ERROR] No existe la MTP 4b: %MTP%
    exit /b 1
)
set "LISTA=%*"
if "%LISTA%"=="" set "LISTA=A3-S A3-L A4-S A4-L A5-S A6-S A7-S A8-S"
for %%V in (%LISTA%) do (
    if not exist "%DIR%\Qwen3.8-27B-%%V.xeiron" (
        echo [ERROR] Falta el cuerpo Qwen3.8-27B-%%V.xeiron
        exit /b 1
    )
    if exist "%DIR%\Qwen3.8-27B-%%V-MTP.xeiron" (
        echo [SALTA] Ya existe Qwen3.8-27B-%%V-MTP.xeiron
    ) else (
        echo.
        echo === %%V + MTP 4b  %date% %time% ===
        "%PY%" -u nucleo\transformer\tools\integrar_mtp_xeiron.py "%DIR%\Qwen3.8-27B-%%V.xeiron" "%MTP%" "%DIR%\Qwen3.8-27B-%%V-MTP.xeiron"
        if errorlevel 1 (
            echo [ERROR] Fallo la integracion en %%V
            if exist "%DIR%\Qwen3.8-27B-%%V-MTP.xeiron" ren "%DIR%\Qwen3.8-27B-%%V-MTP.xeiron" "Qwen3.8-27B-%%V-MTP.xeiron.roto"
            exit /b 1
        )
    )
)
echo.
echo [OK] Terminado: %date% %time%
exit /b 0
