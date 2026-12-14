@echo off
chcp 65001 >nul
setlocal
REM SPDX-License-Identifier: GPL-3.0-only
REM Copyright (C) 2026 Axel Rocholl Gullón
REM Parte de XEIRON. Software libre bajo GNU GPL v3 (ver LICENSE). Licencia comercial: xeiron.forge@gmail.com
REM -------------------------------------------------------------------------------------------------
REM  Z-Image-Turbo: forja de los .xeiron (cuantizacion polar sobre el toroide plano de Clifford)
REM
REM  Entrada : models\Z-Image-Turbo\transformer   (el modelo original, solo el transformer)
REM  Salida  : models-export\z_image_turbo\z_image_turbo_4b.xeiron, _6b.xeiron y _8b.xeiron (SIN FIRMAR)
REM  Antes   : calibrar.bat (genera models-work\calibracion\z_image_calib32_diag.pt; sin el, la forja se niega a seguir)
REM
REM  Recetas:
REM   4 y 6 bits : reparto de bits por tensor segun sensibilidad medida (perfil v4), reparto asimetrico,
REM                anillos anidados y codificador ponderado por la calibracion.
REM   8 bits     : reparto por sensibilidad (perfil v2), sin las demas mejoras.
REM  El nombre final de publicacion (A4-S, A4-L...) lo da el promedio de bits por peso que imprime el compilador.
REM  Los ficheros salen sin firma: un .xeiron sin firmar se carga igual; el lector solo avisa.
REM -------------------------------------------------------------------------------------------------
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
for %%i in ("%~dp0..\..\..\") do set "ROOT_DIR=%%~fi"
cd /d "%ROOT_DIR%"
set "PYTHON_EXEC=%ROOT_DIR%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXEC%" set "PYTHON_EXEC=python"
set "PYTHONPATH=%ROOT_DIR%"
if not defined TRITON_DEFAULT_FP_FUSION set "TRITON_DEFAULT_FP_FUSION=1"
set "INPUT_MODEL=%ROOT_DIR%\models\Z-Image-Turbo\transformer"
set "OUTPUT_MODEL=%ROOT_DIR%\models-export\z_image_turbo\z_image_turbo.xeiron"
set "PROFILE_A=%ROOT_DIR%\models-work\Setup_files\layer_profile_z_image_turbo_v4.json"
set "PROFILE_8B=%ROOT_DIR%\models-work\Setup_files\layer_profile_z_image_turbo_v2.json"
set "CALIB_H=%ROOT_DIR%\models-work\calibracion\z_image_calib32_diag.pt"
set "BLOCK_SIZE=256"
for %%F in ("%INPUT_MODEL%" "%PROFILE_A%" "%PROFILE_8B%" "%CALIB_H%") do if not exist %%F ( echo [ERROR] No existe %%~F ^(¿has ejecutado calibrar.bat?^) & exit /b 1 )
if not exist "%ROOT_DIR%\models-export\z_image_turbo" mkdir "%ROOT_DIR%\models-export\z_image_turbo"

echo [*] Forjando 4b,6b...
"%PYTHON_EXEC%" -u nucleo\transformer\tools\compiler.py "%INPUT_MODEL%" "%OUTPUT_MODEL%" --bits 4b,6b --block-size %BLOCK_SIZE% --profile "%PROFILE_A%" --formato clifford_polar --hadamard --hadamard-group-bajo 64 --hadamard-group-alto 0 --hadamard-umbral-bits 3 --asimetrico --calib-h "%CALIB_H%" --pond-p 1.0 --pond-lam 0.1 --pond-lam-ffn-hid 0.3 --receta v4 --modelo-nombre Z-Image-Turbo --fuente-repo Tongyi-MAI/Z-Image-Turbo --licencia-base "Apache-2.0" %*
if errorlevel 1 ( echo [ERROR] Fallo la forja de 4b,6b & exit /b 1 )

echo [*] Forjando 8b...
"%PYTHON_EXEC%" -u nucleo\transformer\tools\compiler.py "%INPUT_MODEL%" "%OUTPUT_MODEL%" --bits 8b --block-size %BLOCK_SIZE% --profile "%PROFILE_8B%" --formato clifford_polar --hadamard --hadamard-group-bajo 64 --hadamard-group-alto 0 --hadamard-umbral-bits 3 --receta v2 --modelo-nombre Z-Image-Turbo --fuente-repo Tongyi-MAI/Z-Image-Turbo --licencia-base "Apache-2.0" %*
if errorlevel 1 ( echo [ERROR] Fallo la forja de 8b & exit /b 1 )
echo [OK] Forja terminada. Ficheros en models-export\z_image_turbo\
exit /b 0
