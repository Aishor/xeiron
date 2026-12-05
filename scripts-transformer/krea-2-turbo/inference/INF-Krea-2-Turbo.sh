#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# Inferencia de Krea-2-Turbo con un .xeiron.
# Uso: INF-Krea-2-Turbo.sh [variante] [args extra para batch_tribunal.py]
# Sin variante (A5-L, A7-S, ...) se muestra un menu con los .xeiron disponibles.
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

# Siguiente carpeta INF_NNN (reutiliza la ultima si no tiene _COMPLETED), igual que los .bat.
siguiente_lote() {
    local base="$1" last="000" d n
    for d in "$base"/INF_*/; do
        [ -d "$d" ] || continue
        n="${d%/}"; n="${n##*INF_}"; n=$(printf '%03d' "$((10#$n))")
        [ "$n" \> "$last" ] && last="$n"
    done
    if [ "$last" != "000" ] && [ ! -e "$base/INF_$last/_COMPLETED" ]; then
        echo "[INFO] Reanudando INF_$last" >&2; echo "$base/INF_$last"
    else
        echo "$base/INF_$(printf '%03d' "$((10#$last + 1))")"
    fi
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

VARIANTE=""; if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then VARIANTE="$1"; shift; fi
BASE_MODEL="$MODELS_DIR/Krea-2-Turbo"
PROMPTS="$ROOT_DIR/models-work/custom_prompts/prompts-krea2-turbo.txt"
SEL_FILE="$(mktemp)"
"$PYTHON_EXEC" "$ROOT_DIR/nucleo/transformer/tools/elegir_xeiron.py" \
    "$ROOT_DIR/models-export/krea-2-turbo-xeiron" "$SEL_FILE" $VARIANTE || { rm -f "$SEL_FILE"; exit 1; }
XEIRON="$(cat "$SEL_FILE")"; rm -f "$SEL_FILE"
NOMBRE="$(basename "$XEIRON" .xeiron)"
EMBEDS_DIR="$ROOT_DIR/models-work/embeddings Krea-2-Turbo"
for f in "$XEIRON" "$BASE_MODEL"; do
    [ -e "$f" ] || { echo "[ERROR] No existe: $f" >&2; exit 1; }
done
iniciar_log "INF_${NOMBRE}"
OUT_DIR="$(siguiente_lote "$OUTPUTS_DIR/Krea-2-Turbo")"
echo "==============================================================================="
echo "     XEIRON: INFERENCIA - Krea-2-Turbo $NOMBRE (GEMM int8 + atencion cuDNN)"
echo "==============================================================================="
echo "[*] GEMM XEIRON int8: $XEIRON_GEMM_INT8 (GX=$XEIRON_GEMM_GX)"
echo "[*] Salida: $OUT_DIR"
"$PYTHON_EXEC" -u "$ROOT_DIR/nucleo/transformer/tools/batch_tribunal.py" \
    --src-dir "$BASE_MODEL" --prompts-file "$PROMPTS" --out-dir "$OUT_DIR" \
    --embeds-dir "$EMBEDS_DIR" --model-arch krea --xeiron-models "$XEIRON" --fallar-si-no-carga \
    --width 1024 --height 1024 --steps 8 --seed 42 --cfg 0.0 \
    --limit 0 --no-verify-sha --skip-vae \
    --save-vae --vae-path "$MODELS_DIR/Krea-2-Turbo/vae/diffusion_pytorch_model.safetensors" "$@"
rc=$?
if [ $rc -ne 0 ]; then echo "[ERROR] La inferencia ha fallado (codigo $rc)"; exit $rc; fi
echo done > "$OUT_DIR/_COMPLETED"
echo "[OK] Inferencia completada: $OUT_DIR"
