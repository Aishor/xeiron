# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
xeiron_loader_onthefly.py
===============================================================================
Inyector de Capas Clifford Polar / Hexagonal A_2 al Vuelo (Zero-Inflate / Low-VRAM)
===============================================================================
Sustituye dinámicamente las instancias nn.Linear por LinearCliffordPolar (o
LinearHexagonalA2 si el tensor viene en ese formato -- ver hexagonal_a2_vs_clifford_closed
en memoria, no se usa en producción pero el reader/dequantizer lo soportan),
reduciendo el consumo de VRAM al bit-depth real por parámetro (VBR).

Delega en `Code_Triton.dequantizer.cargar_modelo`, que es la ÚNICA implementación
mantenida de este parcheo (soporta esqueletos en device 'meta', VBR mixto por
tensor, key_prefix para checkpoints con prefijo distinto al árbol de módulos).
Este módulo NO debe reimplementar esa lógica -- ya divergió una vez (nombres
`clifford_torus_r4` / `LinearCliffordTorus` que dejaron de existir cuando el
formato pasó a `clifford_polar_w{2..8}` / `LinearCliffordPolar`, dejando a los
tres callers de este archivo rotos hasta que se corrigió el 2026-09-06).
"""

from __future__ import annotations
import gc
import torch
import torch.nn as nn
from pathlib import Path

from nucleo.transformer.Code_Triton.dequantizer import (
    cargar_modelo,
    LinearCliffordPolar,
    LinearHexagonalA2,
)


def patch_transformer_with_clifford_polar(
    model: nn.Module,
    xeiron_path: str,
    device: str = "cuda",
    verbose: bool = True,
    key_prefix: str = "",
) -> int:
    """
    Recorre el modelo y sustituye cada nn.Linear cuantizado por LinearCliffordPolar
    (o LinearHexagonalA2 según `quant_fmt` por tensor) y restaura los passthrough.

    Devuelve el número de capas cuantizadas inyectadas.
    """
    if verbose:
        print(f"[*] [Clifford Loader] Inyectando tensores analíticos desde: {Path(xeiron_path).name}")

    cargar_modelo(model, xeiron_path, device=device, key_prefix=key_prefix)

    patched_count = 0
    total_params = 0
    for module in model.modules():
        if isinstance(module, (LinearCliffordPolar, LinearHexagonalA2)):
            patched_count += 1
            total_params += module.in_features * module.out_features

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if verbose:
        vram_alloc = torch.cuda.memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
        print(f"[OK] {patched_count} capas inyectadas (Clifford Polar / Hexagonal A_2).")
        print(f"     Parámetros cuantizados gobernados : {total_params / 1e9:.2f} B")
        print(f"     VRAM ocupada por pesos            : {vram_alloc:.2f} MB")

    return patched_count


# Alias retrocompatible con el nombre que usaba el ComfyUI plugin antes de la
# corrección -- mismo comportamiento, nombre distinto.
patch_dit_with_xeiron_onthefly = patch_transformer_with_clifford_polar
