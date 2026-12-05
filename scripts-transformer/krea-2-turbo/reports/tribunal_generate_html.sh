#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# Informe HTML del tribunal de Krea-2-Turbo.
# Uso: tribunal_generate_html.sh [carpeta] [args extra]
set -uo pipefail

# --- Entorno de Linux ---
ROOT_DIR="$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)"
PYTHON_EXEC="$ROOT_DIR/.venv-linux/bin/python"
if [ ! -x "$PYTHON_EXEC" ]; then
    echo "[ERROR] Falta $PYTHON_EXEC. Ejecuta primero: $ROOT_DIR/instalar_venv_linux.sh" >&2
    exit 1
fi
# Ajustes locales opcionales de una instalacion: XEIRON_MODELS_DIR, etc.
[ -f "$ROOT_DIR/.xeiron_env" ] && source "$ROOT_DIR/.xeiron_env"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1   # sin esto, con tee la salida de Python no se ve hasta el final
export TRITON_DEFAULT_FP_FUSION="${TRITON_DEFAULT_FP_FUSION:-1}"
export XEIRON_GEMM_INT8="${XEIRON_GEMM_INT8:-1}"
export XEIRON_GEMM_GX="${XEIRON_GEMM_GX:-64}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ROOT_DIR/.triton_cache_linux}"   # aparte del de Windows
export TRITON_PRINT_AUTOTUNING=0
mkdir -p "$TRITON_CACHE_DIR" "$ROOT_DIR/logs"

# Duplica la salida a logs/<nombre>_<fecha>.txt (equivale al Tee-Object de los .bat).
iniciar_log() {
    LOG_FILE="$ROOT_DIR/logs/$1_$(date +%y%m%d_%H%M).txt"
    exec > >(tee -a "$LOG_FILE") 2>&1
}

# Carpeta de modelos base: la del repo. Se puede forzar con XEIRON_MODELS_DIR.
XEIRON_MODELS_DIR="${XEIRON_MODELS_DIR:-$ROOT_DIR/models}"
MODELS_DIR="$XEIRON_MODELS_DIR"

# Salidas de Linux en su propia carpeta, para no mezclarlas con las de Windows (outputs/).
OUTPUTS_DIR="${XEIRON_OUTPUTS_DIR:-$ROOT_DIR/outputs-linux}"
mkdir -p "$OUTPUTS_DIR"

# glibc: tensores grandes por mmap para que free() devuelva la RAM al sistema (evita crecimiento entre rondas).
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-1048576}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-1048576}"

PROMPTS="$ROOT_DIR/models-work/custom_prompts/prompts-krea2-turbo.txt"
cd "$ROOT_DIR"
iniciar_log "informe_krea_2_turbo"
SCRIPT_PY="$ROOT_DIR/nucleo/transformer/Module_Image/src/analysis/generate_html_report.py"
TARGET=""; EXTRA=()
for a in "$@"; do case "$a" in -*) EXTRA+=("$a") ;; *) TARGET="$a" ;; esac; done
SALIDAS="$OUTPUTS_DIR/Krea-2-Turbo"
if [ -n "$TARGET" ] && [ ! -d "$TARGET" ]; then
    [ -d "$SALIDAS/$TARGET" ] && TARGET="$SALIDAS/$TARGET" || { echo "[ERROR] La carpeta no existe: $TARGET"; exit 1; }
fi
ultimo() { local d best=""; for d in "$SALIDAS"/$1/; do [ -d "$d" ] && best="${d%/}"; done; echo "$best"; }  # el glob ya viene ordenado
if [ -z "$TARGET" ]; then
    echo "[*] Buscando la ultima ejecucion en $SALIDAS ..."
    TARGET="$(ultimo 'Tribunal_Batch_*')"
    [ -z "$TARGET" ] && TARGET="$(ultimo 'Tribunal_XEIRON_*_Batch_*')"
    [ -z "$TARGET" ] && { echo "[ERROR] No hay tribunales en $SALIDAS"; exit 1; }
fi
echo; echo "Copiando archivos MSE para los modelos de Krea-2-Turbo..."
for m in "$TARGET"/Krea-2-Turbo-A*/; do
    [ -d "$m" ] || continue
    m="${m%/}"
    nombre="$(basename "$m")"; base="${nombre//-MDL/}"; base="${base//-EMA/}"
    src="$ROOT_DIR/models-export/krea-2-turbo-xeiron/${base}_mse.txt"
    if [ -e "$src" ]; then mkdir -p "$m/reports"; cp -f "$src" "$m/reports/"; echo "  [+] Copiado ${base}_mse.txt a $m/reports"; fi
done
PROMPTS_ARG=()
if [ -e "$PROMPTS" ]; then PROMPTS_ARG=(--prompts-file "$PROMPTS")
elif [ -e "$ROOT_DIR/models-work/Setup_files/custom_prompts.txt" ]; then
    PROMPTS_ARG=(--prompts-file "$ROOT_DIR/models-work/Setup_files/custom_prompts.txt"); fi
echo; echo "Generando reporte HTML para: $TARGET"
[ -e "$SCRIPT_PY" ] || { echo "[ERROR] No se encontro el generador: $SCRIPT_PY"; exit 1; }
"$PYTHON_EXEC" "$SCRIPT_PY" "$TARGET" "${EXTRA[@]}" "${PROMPTS_ARG[@]}"
echo; echo "Proceso finalizado. El reporte index.html se ha guardado en: $TARGET"
