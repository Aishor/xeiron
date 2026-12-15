@echo off
chcp 65001 >nul
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
setlocal

:: Configurar codificacion UTF-8 para Python y entorno
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

:: Instancia interna redirecciona logs
if "%INTERNAL_RUN%"=="1" goto :main

for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMddHHmmss"') do set dt=%%I
set YY=%dt:~2,2%
set MM=%dt:~4,2%
set DD=%dt:~6,2%
set HH=%dt:~8,2%
set MIN=%dt:~10,2%
set TIMESTAMP=%YY%%MM%%DD%_%HH%%MIN%

for %%i in ("%~dp0..\..\..\") do set "ROOT_DIR=%%~fi"
set "LOG_DIR=%ROOT_DIR%\logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
set "LOG_FILE=%LOG_DIR%\forge_qwen3.8_27b_a3l_%TIMESTAMP%.txt"

set INTERNAL_RUN=1
call "%~f0" %* 2>&1 | powershell -NoProfile -Command "$OutputEncoding = [Console]::OutputEncoding = [Console]::InputEncoding = [System.Text.UTF8Encoding]::new(); $input | Tee-Object -FilePath '%LOG_FILE%'"

pause
goto :eof

:main
echo ===============================================================================
echo      XEIRON: Forjador VBR (.XEIRON) - Qwen3.8-27B (submodelo de texto)
echo      VBR solo espacio de peso (sc_optimize_weightspace, base 3.0 bits + capas finales, variante A3-L)
echo      + anillos anidados (sub-blocks 8) + reparto asimetrico + codificador PONDERADO sin Hadamard
echo.
echo      IMPORTANTE: esto NO usa sensibilidad de salida real todavia (bloqueada
echo      por el tiempo de offload). Cuando esa
echo      medicion termine, reoptimizar con sc_optimize_z_image_rings.py y volver
echo      a forjar con este mismo .bat apuntando al nuevo tensor_bits_paths.
echo ===============================================================================
echo.

for %%i in ("%~dp0..\..\..\") do set "ROOT_DIR=%%~fi"

set "INPUT_MODEL=%ROOT_DIR%\models\Qwen3.8-27B-text"
:: compiler.py anade el sufijo _3b; al terminar se renombra a Qwen3.8-27B-A3-L.xeiron.
set "OUTPUT_MODEL=%ROOT_DIR%\models-export\qwen3.8_27b\Qwen3.8-27B-A3-L.xeiron"
set "BITS=3b"
set "BLOCK_SIZE=256"
set "PROFILE=%ROOT_DIR%\models-work\Setup_files\layer_profile_qwen3.8_27b_a3l.json"
:: Codificador PONDERADO SIN Hadamard (produccion).
:: Importancia por canal SIN rotar, capturada con: capturar_activaciones_llm_h.py --sin-rotar (texto de calibracion distinto del de evaluacion).
set "CALIB_H=%ROOT_DIR%\models-work\calibracion\qwen3.8_27b_h_calib_sinrot.pt"
:: RECETA GPTQ: GPTQ por planos con la H COMPLETA de cada capa (capturar_h_llm_xeiron.py, 100 ventanas de 1024 de calib_texto_qwen3.8_27b),
:: + Hadamard 64 + act-order + amortiguacion 0,1. Medido en 7 capas (45 tensores, texto de validacion distinto): +2,5 dB de error de salida sobre el
:: ponderado de produccion a 3b y 4b; down_proj necesita amortiguacion 0,1 (con 0,01 sobreajusta y pierde en capas tempranas). Los tensores SIN H
:: (lm_head, embed_tokens) siguen con el ponderado sin Hadamard.
set "GPTQ_H=%ROOT_DIR%\models-work\calibracion\q27\H_calib"

set "PYTHON_EXEC=%ROOT_DIR%\.venv\Scripts\python.exe"
if not defined TRITON_DEFAULT_FP_FUSION set "TRITON_DEFAULT_FP_FUSION=1"
if not exist "%PYTHON_EXEC%" (
    set "PYTHON_EXEC=python"
    echo [WARN] .venv no encontrado, usando python global del sistema.
) else (
    echo [OK] Entorno Virtual .venv localizado: %PYTHON_EXEC%
)

if not exist "%INPUT_MODEL%" (
    echo [ERROR] No se encontro el submodelo de solo texto: %INPUT_MODEL%
    echo Genera primero con: python nucleo\transformer\tools\extraer_qwen_texto.py ^
    echo     --src "%ROOT_DIR%\models\Qwen3.8-27B" --dst "%INPUT_MODEL%" ^
    echo     --mtp-out "%INPUT_MODEL%\mtp\mtp_head.safetensors"
    pause
    exit /b 1
)
if not exist "%PROFILE%" (
    echo [ERROR] No se encontro el perfil VBR: %PROFILE%
    echo Genera primero la curva de peso y el reparto de bits ^(sc_optimize_weightspace.py^).
    pause
    exit /b 1
)

echo [INFO] Motor    : Clifford Torus R^4 Polar (compiler.py), VBR solo-peso
echo [INFO] Variante : %BITS% (nominal; el reparto real por tensor sale del perfil)
echo [INFO] Input    : %INPUT_MODEL%
echo [INFO] Output   : %OUTPUT_MODEL%
echo [INFO] Perfil   : %PROFILE%
echo [INFO] Log      : %LOG_FILE%
echo.

"%PYTHON_EXEC%" -u "%ROOT_DIR%\nucleo\transformer\tools\compiler.py" ^
    "%INPUT_MODEL%" ^
    "%OUTPUT_MODEL%" ^
    --bits %BITS% ^
    --block-size %BLOCK_SIZE% ^
    --profile "%PROFILE%" ^
    --formato clifford_polar ^
    --asimetrico --sub-blocks 8 ^
    --calib-h "%CALIB_H%" --pond-p 1.0 --pond-lam 0.1 --pond-lam-ffn-hid 0.3 ^
    --gptq-h-dir "%GPTQ_H%" --gptq-hadamard 64 --gptq-act-order --gptq-damp 0.1 ^
    --receta v6-gptq-had64-d01-a3l --modelo-nombre Qwen3.8-27B --arquitectura Qwen3_5ForCausalLM ^
    %*

if %ERRORLEVEL% neq 0 (
    echo [ERROR] La forja A3-L ha fallado. Revisa la traza superior.
    exit /b 1
)
set "FINAL=%ROOT_DIR%\models-export\qwen3.8_27b\Qwen3.8-27B-A3-L.xeiron"
set "FORJADO=%ROOT_DIR%\models-export\qwen3.8_27b\Qwen3.8-27B-A3-L_3b.xeiron"
"%PYTHON_EXEC%" -c "import sys,re; h=open(sys.argv[1],'rb').read(1048576); sys.exit(0 if re.search(rb'\x22variante\x22\s*:\s*\x22A3-L\x22',h) else 1)" "%FORJADO%"
if errorlevel 1 (
    echo [ERROR] La cabecera no indica A3-L. El fichero se queda como %FORJADO%
    exit /b 1
)
if exist "%FINAL%" (
    echo [AVISO] Ya existe %FINAL%. No se sobrescribe; la forja nueva queda en %FORJADO%
    exit /b 0
)
move "%FORJADO%" "%FINAL%" >nul
echo [OK] A3-L forjado: %FINAL%
echo Log: %LOG_FILE%
