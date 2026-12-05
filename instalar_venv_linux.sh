#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# =============================================================================
#  XEIRON: instalador del entorno virtual para Linux
#  Crea .venv-linux (el .venv del repo es de Windows y no sirve aqui) con las
#  mismas versiones clave que el venv de Windows: torch 2.14.0+cu130, Python 3.14.
#  Cubre Z-Image-Turbo y Krea-2-Turbo.
#
#  Uso:  ./instalar_venv_linux.sh            (crea o actualiza)
#        VENV_DIR=.otro ./instalar_venv_linux.sh
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT/.venv-linux}"
PY_VERSION="${PY_VERSION:-3.14}"
TORCH_VERSION="${TORCH_VERSION:-2.14.0}"
CUDA_TAG="${CUDA_TAG:-cu130}"
TORCH_INDEX="https://download.pytorch.org/whl/$CUDA_TAG"
UV_DIR="$ROOT/.tools/uv"

echo "[*] Raiz  : $ROOT"
echo "[*] Venv  : $VENV_DIR"
echo "[*] Torch : $TORCH_VERSION+$CUDA_TAG (Python $PY_VERSION)"

# --- 1. uv (el Python del sistema no trae pip ni ensurepip) -----------------
if command -v uv >/dev/null 2>&1; then
    UV="$(command -v uv)"
elif [ -x "$UV_DIR/uv" ]; then
    UV="$UV_DIR/uv"
else
    echo "[*] Descargando uv a $UV_DIR ..."
    mkdir -p "$UV_DIR"
    curl -fsSL "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz" \
        | tar -xz --strip-components=1 -C "$UV_DIR"
    UV="$UV_DIR/uv"
fi
echo "[OK] uv: $("$UV" --version)"

# --- 2. venv ----------------------------------------------------------------
if [ ! -x "$VENV_DIR/bin/python" ]; then
    "$UV" venv --python "$PY_VERSION" "$VENV_DIR"
fi
PY="$VENV_DIR/bin/python"
export VIRTUAL_ENV="$VENV_DIR"

# --- 3. torch + torchvision (CUDA 13, soporta Blackwell sm_120) -------------
"$UV" pip install --python "$PY" \
    --index-url "$TORCH_INDEX" --extra-index-url "https://pypi.org/simple" \
    --index-strategy unsafe-best-match \
    "torch==$TORCH_VERSION" torchvision

# --- 4. dependencias del proyecto (versiones del venv de Windows) -----------
CONSTRAINTS="$(mktemp)"
trap 'rm -f "$CONSTRAINTS"' EXIT
cat > "$CONSTRAINTS" <<'EOF'
transformers==5.14.1
diffusers==0.39.0
accelerate==1.14.0
safetensors==0.8.0
numpy==2.4.4
EOF

"$UV" pip install --python "$PY" -c "$CONSTRAINTS" \
    -r "$ROOT/requirements.txt"

# --- 4b. Triton compila kernels en tiempo de ejecucion: necesita gcc y Python.h ---
PYINC="$("$PY" -c 'import sysconfig;print(sysconfig.get_paths()["include"])')"
if ! command -v "${CC:-gcc}" >/dev/null 2>&1 || [ ! -e "$PYINC/Python.h" ]; then
    echo "[AVISO] Faltan gcc y/o las cabeceras de Python (necesarios para los kernels Triton)."
    echo "        Instala con:  sudo apt install build-essential python${PY_VERSION}-dev"
fi

# --- 5. verificacion --------------------------------------------------------
echo "[*] Verificando ..."
PYTHONPATH="$ROOT" "$PY" - <<'EOF'
import torch, triton, transformers, diffusers, safetensors, gguf
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| triton", triton.__version__)
print("transformers", transformers.__version__, "| diffusers", diffusers.__version__)
assert torch.cuda.is_available(), "CUDA no disponible"
print("GPU:", torch.cuda.get_device_name(0), "| sm", torch.cuda.get_device_capability(0))
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite((x @ x).float()).all()
import nucleo.transformer
print("nucleo.transformer OK")
EOF
echo "[OK] Entorno listo. Activar con: source $VENV_DIR/bin/activate"
