#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# Tribunal (baseline BF16 vs XEIRON A4-S..A8-S vs GGUF) de Krea-2-Turbo. Port del tribunal.bat: mantener ambos en paso.
# Uso: tribunal.sh [ambos|sinfusion|fusion|completo] [args extra para batch_tribunal.py]
# Variables opcionales: TRIBUNAL_MODO, TRIBUNAL_LOTE=reusar, TRIBUNAL_XEIRON_TAGS, TRIBUNAL_GGUF_QS, TRIBUNAL_KREA_OFFLOAD=1|0.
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

# Si el modelo no esta en MODELS_DIR se prefiere models/ del repo.
[ -d "$MODELS_DIR/Krea-2-Turbo" ] || { [ -d "$ROOT_DIR/models/Krea-2-Turbo" ] && MODELS_DIR="$ROOT_DIR/models"; }
MODO="${TRIBUNAL_MODO:-}"
# El primer argumento puede ser el modo (o 0/1 de los lanzadores viejos): se consume siempre, y solo manda si TRIBUNAL_MODO esta vacio.
case "${1:-}" in
    ambos|sinfusion|fusion|completo) [ -z "$MODO" ] && MODO="$1"; shift ;;
    0) [ -z "$MODO" ] && MODO="ambos"; shift ;;
    1) [ -z "$MODO" ] && MODO="fusion"; shift ;;
esac
[ -z "$MODO" ] && MODO="ambos"

# ambos = dos lanzamientos en el mismo lote (como el .bat): primero sinfusion, luego fusion.
if [ "$MODO" = "ambos" ]; then
    echo "[*] Tribunal en un solo lanzamiento: pasada 1 SIN fusion y pasada 2 CON fusion, en el mismo lote"
    TRIBUNAL_MODO=sinfusion bash "$0" "$@" || { echo "[ERROR] La pasada sin fusion fallo: no se ejecuta la pasada con fusion"; exit 1; }
    TRIBUNAL_MODO=fusion bash "$0" "$@"
    exit $?
fi
export TRIBUNAL_MODO="$MODO"   # batch_tribunal.py lo lee para el sufijo -fusion de las carpetas

FUS_BASE=0; [ "$MODO" = "fusion" ] && FUS_BASE=1
CARPETA="Krea-2-Turbo"; ARCH="krea"; PFX="krea_2_turbo"
GGUF_SUB="gguf-Krea-2-Turbo"; GGUF_PFX="krea2_turbo"
PROMPTS="$ROOT_DIR/models-work/custom_prompts/prompts-krea2-turbo.txt"
SEED=4386; LIMIT=0
BASE_SRC="$MODELS_DIR/$CARPETA"
EXTRA=(--vae-path "$MODELS_DIR/$CARPETA/vae/diffusion_pytorch_model.safetensors")
# Con offload no hay fusion ("illegal memory access"). Sin definir TRIBUNAL_KREA_OFFLOAD se decide por la VRAM de la GPU 0.
if [ -z "${TRIBUNAL_KREA_OFFLOAD:-}" ]; then
    vram=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1)
    TRIBUNAL_KREA_OFFLOAD=0; [ "${vram:-0}" -lt 20000 ] && TRIBUNAL_KREA_OFFLOAD=1
    echo "[*] VRAM detectada: ${vram:-?} MiB -> TRIBUNAL_KREA_OFFLOAD=$TRIBUNAL_KREA_OFFLOAD"
fi
if [ "$TRIBUNAL_KREA_OFFLOAD" = 1 ]; then BASE_EXTRA=(--cpu-offload --low-vram); FUSION_BASE=0
else BASE_EXTRA=(); FUSION_BASE="$FUS_BASE"; fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
BASE_MODEL="$MODELS_DIR/$CARPETA"
EMBEDS_DIR="$ROOT_DIR/models-work/embeddings $CARPETA"
GGUF_DIR="$ROOT_DIR/models/$GGUF_SUB"; [ -d "$GGUF_DIR" ] || GGUF_DIR="$MODELS_DIR/$GGUF_SUB"
STEPS=8; CFG=0.0; WIDTH=1024; HEIGHT=1024

iniciar_log "tribunal_${PFX}_${MODO}"

# Lote: siguiente Tribunal_Batch_NN; reanuda el ultimo si no tiene _COMPLETED; fusion anade al ultimo.
BASE_OUT="$OUTPUTS_DIR/$CARPETA"
last="00"
for d in "$BASE_OUT"/Tribunal_Batch_*/; do
    [ -d "$d" ] || continue
    n="${d%/}"; n="${n##*Tribunal_Batch_}"; n="${n:0:2}"; n=$(printf '%02d' "$((10#$n))")
    [ "$n" \> "$last" ] && last="$n"
done
if [ "$last" != "00" ] && [ ! -e "$BASE_OUT/Tribunal_Batch_$last/_COMPLETED" ]; then
    echo "[INFO] Reanudando lote incompleto: Tribunal_Batch_$last"; NEXT="$last"
else
    NEXT=$(printf '%02d' "$((10#$last + 1))")
fi
OUT_DIR="$BASE_OUT/Tribunal_Batch_$NEXT"
if [ "${TRIBUNAL_LOTE:-}" = "reusar" ] && [ "$last" != "00" ]; then
    OUT_DIR="$BASE_OUT/Tribunal_Batch_$last"; echo "[INFO] TRIBUNAL_LOTE=reusar: se usa el lote existente $OUT_DIR"
fi
if [ "$MODO" = "fusion" ]; then
    [ "$last" != "00" ] || { echo "[ERROR] El modo fusion anade carpetas -fusion al lote que dejo sinfusion y no hay ningun lote. Ejecuta antes el modo sinfusion"; exit 1; }
    OUT_DIR="$BASE_OUT/Tribunal_Batch_$last"; echo "[INFO] Modo fusion: se anade al lote existente $OUT_DIR"
fi

# Variantes XEIRON: models-export/<modelo>-xeiron/<Modelo>-A<bits>-<S|L>.xeiron
XEIRONS=()
XEIRON_DIR="$ROOT_DIR/models-export/krea-2-turbo-xeiron"
for tag in ${TRIBUNAL_XEIRON_TAGS:-A4-S A4-L A5-S A5-L A6-S A6-L A7-S A7-L A8-S}; do
    f="$XEIRON_DIR/${CARPETA}-$tag.xeiron"
    [ -e "$f" ] && XEIRONS+=("$f") || echo "[WARN] No existe $(basename "$f"), se omite"
done
GGUFS=()
for q in ${TRIBUNAL_GGUF_QS:-Q4_K_M Q5_K_M Q6_K Q8_0}; do
    f="$GGUF_DIR/${GGUF_PFX}-$q.gguf"
    [ -e "$f" ] && GGUFS+=("$f") || echo "[WARN] No existe $(basename "$f"), se omite"
done
[ -d "$BASE_MODEL" ] || { echo "[ERROR] No existe el modelo base: $BASE_MODEL" >&2; exit 1; }

echo "==============================================================================="
echo "     XEIRON: Tribunal Supremo - $CARPETA  (modo: $MODO)"
echo "     Evaluacion: Baseline vs XEIRON (${#XEIRONS[@]} variantes) vs GGUF (${#GGUFS[@]})"
echo "==============================================================================="
echo "[*] GEMM XEIRON int8 (solo fase XEIRON): $XEIRON_GEMM_INT8 (GX=$XEIRON_GEMM_GX)"
echo "[*] Modelos base : $MODELS_DIR"
echo "[*] Salida       : $OUT_DIR"

fase() { # <titulo> <XEIRON_FUSION> <src-dir> <args especificos...>
    local titulo="$1" fus="$2" src="$3"; shift 3
    echo; export XEIRON_FUSION="$fus"
    echo "=== $titulo ==="
    echo "[*] Kernels fusionados propios: $([ "$fus" = 1 ] && echo SI || echo NO) (XEIRON_FUSION=$fus)"
    "$PYTHON_EXEC" -u "$ROOT_DIR/nucleo/transformer/tools/batch_tribunal.py" \
        --src-dir "$src" --out-dir "$OUT_DIR" --embeds-dir "$EMBEDS_DIR" \
        --model-arch "$ARCH" --width "$WIDTH" --height "$HEIGHT" --steps "$STEPS" \
        --seed "$SEED" --cfg "$CFG" --limit "$LIMIT" --skip-vae --save-vae \
        --prompts-file "$PROMPTS" --no-verify-sha --trace "$@"
}

# FASE 1: baseline. En Krea no existe en la pasada con fusion (usa offload).
if [ "$MODO" = "fusion" ] && [ "$TRIBUNAL_KREA_OFFLOAD" = 1 ]; then
    echo "=== FASE 1: BASELINE omitida en modo fusion (usa --cpu-offload, incompatible con los kernels fusionados; ya esta en el lote sin fusion)"
else
    [ -e "$BASE_SRC" ] || { echo "[ERROR] No existe el baseline: $BASE_SRC" >&2; exit 1; }
    fase "FASE 1: BASELINE (BF16 Original)" "$FUSION_BASE" "$BASE_SRC" \
        --baseline "${EXTRA[@]}" "${BASE_EXTRA[@]}" "$@" \
        || { echo "[ERROR] Tribunal baseline fallo"; exit 1; }
fi

# FASE 2: un proceso por modelo: en Linux la RAM liberada tras una ronda no vuelve al sistema y la siguiente
# carga (varios modelos seguidos en un proceso) acababa en OOM. Los lotes se reanudan solos: se saltan las rondas hechas.
KFUS=1; [ "$MODO" = "sinfusion" ] && KFUS=0
for k in "${XEIRONS[@]}"; do
    fase "FASE 2: XEIRON $(basename "$k" .xeiron)" "$KFUS" "$BASE_MODEL" "${EXTRA[@]}" --xeiron-models "$k" "$@" \
        || { echo "[ERROR] Tribunal XEIRON fallo ($k)"; exit 1; }
done

# FASE 3: GGUF, sin fusion salvo en la pasada fusion.
if [ ${#GGUFS[@]} -gt 0 ]; then
    for g in "${GGUFS[@]}"; do
        fase "FASE 3: GGUF $(basename "$g" .gguf)" "$FUS_BASE" "$BASE_MODEL" "${EXTRA[@]}" --gguf-models "$g" "$@" \
            || { echo "[ERROR] Tribunal GGUF fallo ($g)"; exit 1; }
    done
else
    echo "[ERROR] No hay ningun GGUF en $GGUF_DIR"; exit 1
fi

echo
echo "==============================================================================="
echo "[OK] Tribunal $CARPETA ($MODO) completado. Resultados en: $OUT_DIR"
echo "Log completo en: $LOG_FILE"
echo "==============================================================================="
echo done > "$OUT_DIR/_COMPLETED"
