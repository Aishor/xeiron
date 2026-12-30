#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# Descarga el repositorio completo Tongyi-MAI/Z-Image-Turbo (unos 33 GB) en models/Z-Image-Turbo.
# Si se corta, vuelve a ejecutarlo: continua donde se quedo. Los argumentos extra van a "hf download" (p. ej. --dry-run).
set -uo pipefail
ROOT_DIR="$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)"
HF="$ROOT_DIR/.venv-linux/bin/hf"
[ -x "$HF" ] || { echo "[ERROR] Falta $HF. Ejecuta primero: $ROOT_DIR/instalar_venv_linux.sh" >&2; exit 1; }
DEST="${XEIRON_MODELS_DIR:-$ROOT_DIR/models}/Z-Image-Turbo"
echo "[*] Descargando Tongyi-MAI/Z-Image-Turbo completo en $DEST (unos 33 GB)"
if ! "$HF" download Tongyi-MAI/Z-Image-Turbo --local-dir "$DEST" "$@"; then
    echo "[ERROR] La descarga ha fallado." >&2
    exit 1
fi
case " $* " in
    *" --dry-run "*) echo "[OK] Simulacro terminado: no se ha descargado nada." ;;
    *) echo "[OK] Z-Image-Turbo descargado en $DEST" ;;
esac
