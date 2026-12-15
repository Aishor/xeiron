@echo off
chcp 65001 >nul
rem SPDX-License-Identifier: GPL-3.0-only
rem Copyright (C) 2026 Axel Rocholl Gullón
rem
rem Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
rem Licencia comercial: xeiron.forge@gmail.com
setlocal EnableDelayedExpansion

REM -------------------------------------------------------------
REM  XEIRON Server - Script de arranque
REM  Servidor unificado de inferencia local (API OpenAI / Ollama / XEIRON / WebSocket)
REM
REM  Por defecto sirve Qwen3.8-27B (VBR 3.0b, produccion) con las mismas optimizaciones
REM  que el chat de produccion: GEMV CUDA INT8 + CUDA Graph + MTP especulativo + KV a 4 bits.
REM  Compatible con Cline (VS Code): llamadas a herramientas (tool_calls) incluidas.
REM
REM  Cada parametro puede cambiarse editando este fichero o definiendolo antes en el entorno:
REM     set XEIRON_VARIANT=normal && launch_server.bat
REM  Cualquier argumento extra se pasa al servidor (p. ej. --api-key X, --thinking).
REM -------------------------------------------------------------

REM -- Ajustes del usuario: mcp_server\config.json (seccion "servidor"). El entorno manda sobre el fichero; sin Python en el PATH se ignora --
for /f "usebackq delims=" %%L in (`python "%~dp0..\..\mcp_server\ajustes.py" --bat 2^>nul`) do %%L

REM -- Red: solo local por defecto. Para exponerlo en la red: XEIRON_HOST=0.0.0.0 (y define XEIRON_API_KEY) --
if not defined XEIRON_HOST set "XEIRON_HOST=127.0.0.1"
if not defined XEIRON_PORT set "XEIRON_PORT=8080"

REM -- Modelo que se carga al arrancar (ids en GET /v1/models). Vacio = no cargar nada hasta la primera peticion --
REM    Qwen3.8-27B-A3-G16 : produccion (MTP en 4b dentro del fichero)     qwen3.8-27b-vbr2p5-2b : mas pequeno y rapido
if not defined XEIRON_AUTO_LOAD set "XEIRON_AUTO_LOAD=Qwen3.8-27B-A3-G16"

REM -- Decodificacion: normal | mtp | kv4 | mtp-kv4 (MTP y KV4 solo Qwen3.8-27B; en otro modelo cae a normal) --
REM    mtp     : decodificacion especulativa con la capa MTP del modelo (~44 -> ~74 tok/s)
REM    kv4     : cache KV a 4 bits, ~4x mas contexto en la misma VRAM
if not defined XEIRON_VARIANT set "XEIRON_VARIANT=mtp-kv4"
REM -- Contexto total (prompt + generacion). Un agente como Cline necesita 64K o mas. Medido en 16 GB: 98304 cabe (92K tokens de prompt = 138 s de prefill, pico 15.9 de 16.3 GB); 122880 NO (el prefill desborda la VRAM) --
REM -- Qwen3.8-27B-A3-G16 medido 2026-12-04 (medir_limites.bat): mtp-kv4 81920 pico 15.41 de 15.92 GiB, 72 tok/s; 90112 cabe con 0.37 GiB de margen; kv4 sin MTP 98304 a 40 tok/s --
if not defined XEIRON_CTX set "XEIRON_CTX=81920"
REM -- Borradores MTP por ciclo (0..3). 2 es el valor validado --
if not defined XEIRON_MTP_K set "XEIRON_MTP_K=2"

REM -- Vision (solo ficheros que la llevan dentro): off | demanda (pesos en RAM, a la GPU solo al codificar) | residente --
if not defined XEIRON_VISION set "XEIRON_VISION=off"

if not defined XEIRON_MAX_VRAM_GB set "XEIRON_MAX_VRAM_GB=15.0"
if not defined XEIRON_MAX_SEQ_LEN set "XEIRON_MAX_SEQ_LEN=8192"
REM -- Tokens maximos por respuesta si el cliente no indica max_tokens (Cline no lo envia: 512 cortaria ediciones de archivos) --
if not defined XEIRON_DEFAULT_MAX_TOKENS set "XEIRON_DEFAULT_MAX_TOKENS=8192"
REM -- GEMM XEIRON en los tensor cores int8 para el PREFILL (>16 tokens; el decode no cambia): prefill de 2048 tokens ~3.7x
REM    mas rapido en el 27B, PPL +0.13 %. 0 = apagar y volver a la ruta bf16 --
if not defined XEIRON_GEMM_INT8 set "XEIRON_GEMM_INT8=1"
REM -- Fusion de kernels de Qwen3.5 (decode ~+15..85%% segun variante. 0 = apagar --
if not defined XEIRON_FUSION_Q35 set "XEIRON_FUSION_Q35=1"
REM -- Equipo con dos GPU: el servidor solo usa la 5070 Ti (cuda:0); la GTX 1070 del monitor no la soporta torch --
if not defined CUDA_VISIBLE_DEVICES set "CUDA_VISIBLE_DEVICES=0"
REM -- Mismo ajuste con el que se midieron las cifras de produccion --
if not defined TRITON_DEFAULT_FP_FUSION set "TRITON_DEFAULT_FP_FUSION=1"
REM -- Reutilizar el prefijo del prompt entre peticiones (solo kv4): turnos de agente de ~10 s a ~1 s. 0 = desactivar --
if not defined XEIRON_PREFIX_CACHE set "XEIRON_PREFIX_CACHE=1"
REM -- Panel web (http://127.0.0.1:8765): por defecto se levanta con el servidor y se abre en el navegador. Se activa o
REM    desactiva desde el propio panel (configs\panel.json); si descomentas estas lineas, mandan sobre el panel --
REM set "XEIRON_PANEL=0"
REM set "XEIRON_PANEL_NAVEGADOR=0"
REM set "XEIRON_API_KEY=mi-clave-secreta"
REM set "XEIRON_THINKING=1"

set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PYTHONIOENCODING=utf-8"

REM -- Segunda pasada: la ejecucion real, con la salida duplicada a logs\ --
if "%INTERNAL_RUN%"=="1" goto :main

for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyMMdd_HHmm"') do set "TIMESTAMP=%%t"
for %%i in ("%~dp0..\..") do set "ROOT_DIR=%%~fi"
if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs"
set "LOG_FILE=%ROOT_DIR%\logs\xeiron_server_%TIMESTAMP%.txt"

set "INTERNAL_RUN=1"
call "%~f0" %* 2>&1 | powershell -NoProfile -Command "$OutputEncoding = [Console]::OutputEncoding = [Console]::InputEncoding = [System.Text.UTF8Encoding]::new(); $input | Tee-Object -FilePath '%LOG_FILE%'"
pause
goto :eof

:main
REM -- Navegar a la raiz del repositorio xeiron --
pushd "%~dp0..\.."

REM -- Asegurar que la raiz este en PYTHONPATH --
if defined PYTHONPATH (
    set "PYTHONPATH=%CD%;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%CD%"
)

REM -- Resolver interprete de Python --
set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
    call ".venv\Scripts\activate.bat"
    echo [*] Entorno virtual activado: .venv
) else if exist "..\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%CD%\..\.venv\Scripts\python.exe"
    call "..\.venv\Scripts\activate.bat"
    echo [*] Entorno virtual activado: ..\.venv
)

echo.
echo ===============================================================
echo   XEIRON Server - Arrancando...
echo   Directorio : %CD%
echo   Python     : !PYTHON_EXE!
echo   Direccion  : http://%XEIRON_HOST%:%XEIRON_PORT%/v1
echo   Modelo     : %XEIRON_AUTO_LOAD%
echo   Variante   : %XEIRON_VARIANT%  (contexto %XEIRON_CTX%, MTP K=%XEIRON_MTP_K%, vision %XEIRON_VISION%)
echo   VRAM max   : %XEIRON_MAX_VRAM_GB% GB
echo ===============================================================
echo.
echo   Cline ^> Settings ^> API Provider "OpenAI Compatible"
echo     Base URL : http://%XEIRON_HOST%:%XEIRON_PORT%/v1
echo     Model ID : %XEIRON_AUTO_LOAD%
echo     Context Window Size : %XEIRON_CTX%
echo.

"!PYTHON_EXE!" -m nucleo.transformer.server.main --port %XEIRON_PORT% --host %XEIRON_HOST% --max-vram-gb %XEIRON_MAX_VRAM_GB% --max-seq-len %XEIRON_MAX_SEQ_LEN% %*

echo.
echo [*] Servidor XEIRON detenido.
popd
