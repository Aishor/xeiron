@echo off
chcp 65001 >nul
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com

setlocal

:: ===========================================================================
::  XEIRON: crea el entorno virtual .venv e instala las dependencias.
::  Variables opcionales (definelas antes de ejecutar):
::    PY_VER       version de Python que busca con el lanzador "py" (por defecto 3.14;
::                 si no existe usa el "python" del sistema)
::    TORCH_INDEX  indice de PyTorch (por defecto CUDA 13.0, la que usamos; cu128 para CUDA 12.8)
:: ===========================================================================
set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
if not defined PY_VER set "PY_VER=3.14"
if not defined TORCH_INDEX set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
cd /d "%ROOT_DIR%"
set "VENV=%ROOT_DIR%\.venv"
set "PYTHON_EXEC=%VENV%\Scripts\python.exe"
if not defined TRITON_DEFAULT_FP_FUSION set "TRITON_DEFAULT_FP_FUSION=1"

echo ===============================================================================
echo   XEIRON: instalacion del entorno
echo   Raiz   : %ROOT_DIR%
echo   Entorno: %VENV%
echo   Torch  : %TORCH_INDEX%
echo ===============================================================================

if exist "%PYTHON_EXEC%" (
    echo [OK] .venv ya existe, se reutiliza.
) else (
    py -%PY_VER% -m venv "%VENV%" 2>nul
    if not exist "%PYTHON_EXEC%" (
        echo [WARN] No hay Python %PY_VER% con el lanzador "py"; se usa "python" del sistema.
        python -m venv "%VENV%"
    )
)
if not exist "%PYTHON_EXEC%" (
    echo [ERROR] No se pudo crear el entorno virtual. Instala Python 3.10 o superior.
    exit /b 1
)

"%PYTHON_EXEC%" -m pip install --upgrade pip
if errorlevel 1 goto :error

echo.
echo [*] PyTorch y torchvision desde %TORCH_INDEX%
"%PYTHON_EXEC%" -m pip install torch torchvision --index-url %TORCH_INDEX%
if errorlevel 1 goto :error

echo.
echo [*] Dependencias
"%PYTHON_EXEC%" -m pip install -r "%ROOT_DIR%\requirements.txt"
if errorlevel 1 goto :error

echo.
echo [*] Paquete nucleo (modo editable)
"%PYTHON_EXEC%" -m pip install -e "%ROOT_DIR%"
if errorlevel 1 goto :error

echo.
echo [*] Comprobacion
"%PYTHON_EXEC%" -W ignore -c "import sys, torch, triton, diffusers; import nucleo.transformer.diffusers_loader; print('Python', sys.version.split()[0], '| torch', torch.__version__, '| triton', triton.__version__, '| diffusers', diffusers.__version__); print('CUDA disponible:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
if errorlevel 1 goto :error

echo.
echo ===============================================================================
echo [OK] Entorno listo. Siguiente paso: README.md (seccion Uso).
echo ===============================================================================
pause
exit /b 0

:error
echo.
echo [ERROR] La instalacion fallo. Revisa la traza superior.
pause
exit /b 1
