#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# Precalculo de embeddings de Z-Image-Turbo.
# Con LIMPIAR=1 borra antes los .pt viejos.
# Uso: precompute-embedings.sh [args extra]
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

BASE_MODEL="$MODELS_DIR/Z-Image-Turbo"
EMBEDS_DIR="$ROOT_DIR/models-work/embeddings Z-Image-Turbo"
PROMPTS="$ROOT_DIR/models-work/custom_prompts/prompts-z-image-turbo.txt"
cd "$ROOT_DIR"
# El .bat borra antes los .pt viejos. Esa carpeta se comparte con Windows: solo se limpia si LIMPIAR=1.
if [ "${LIMPIAR:-0}" = 1 ]; then echo "[*] Limpiando cache antigua..."; rm -f "$EMBEDS_DIR"/*.pt; fi
PROMPTS_ARG=(); [ -e "$PROMPTS" ] && PROMPTS_ARG=(--prompts-file "$PROMPTS")
echo "[*] XEIRON: precalculando embeddings de Z-Image-Turbo"
"$PYTHON_EXEC" nucleo/transformer/tools/precompute_embeddings.py \
    --model-dir "$BASE_MODEL" --out-dir "$EMBEDS_DIR" \
    --model-arch z_image --tier deep "${PROMPTS_ARG[@]}" --max-sequence-length 1024 "$@"
rc=$?
if [ $rc -ne 0 ]; then echo "[FALLO] Error al generar los embeddings."; exit $rc; fi
echo "[EXITO] Nuevos embeddings generados y guardados."
if [ -e "$PROMPTS" ]; then cp -f "$PROMPTS" "$EMBEDS_DIR/"; echo "[OK] Copiado models-work/custom_prompts/prompts-z-image-turbo.txt a $EMBEDS_DIR"; fi
