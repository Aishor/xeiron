#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# MSE / SQNR de todos los .xeiron y .gguf de Z-Image-Turbo, de uno en uno.
# Uso: compare_mse.sh [args extra para compare_mse.py]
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
mkdir -p "$TRITON_CACHE_DIR"

# Carpeta de modelos base: la del repo. Se puede forzar con XEIRON_MODELS_DIR.
XEIRON_MODELS_DIR="${XEIRON_MODELS_DIR:-$ROOT_DIR/models}"
MODELS_DIR="$XEIRON_MODELS_DIR"

# Salidas de Linux en su propia carpeta, para no mezclarlas con las de Windows (outputs/).
OUTPUTS_DIR="${XEIRON_OUTPUTS_DIR:-$ROOT_DIR/outputs-linux}"
mkdir -p "$OUTPUTS_DIR"

# glibc: tensores grandes por mmap para que free() devuelva la RAM al sistema (evita crecimiento entre rondas).
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-1048576}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-1048576}"

SRC="$MODELS_DIR/Z-Image-Turbo/transformer"
XEIRON_DIR="$ROOT_DIR/models-export/z-image-turbo-xeiron"
GGUF_DIR="$ROOT_DIR/models/gguf_z-image-turbo"; [ -d "$GGUF_DIR" ] || GGUF_DIR="$MODELS_DIR/gguf_z-image-turbo"
cd "$ROOT_DIR"
echo "[*] Analisis de calidad matematica (MSE / SQNR) - XEIRON y GGUF (de uno en uno)"
for f in "$XEIRON_DIR"/*.xeiron "$GGUF_DIR"/*.gguf; do
    [ -e "$f" ] || { echo "[AVISO] No hay ficheros $f"; continue; }
    base="${f%.*}"
    echo "==============================================================================="
    echo "Analizando: $(basename "$f")  ->  ${base}_mse.txt"
    "$PYTHON_EXEC" -u nucleo/transformer/tools/compare_mse.py --src-dir "$SRC" \
        --xeiron-model "$f" --json-out "${base}_mse.json" "$@" > "${base}_mse.txt" 2>&1 \
        || echo "[ERROR] Fallo $(basename "$f"): ver ${base}_mse.txt"
done
echo "[OK] Analisis MSE y SQNR terminado. Cada modelo tiene su _mse.txt y _mse.json a su lado." 
