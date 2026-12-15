# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
sc_rfn_probe_z_image.py
===============================================================================
XEIRON: Curva real de error de cuantizacion por tensor (estilo EXL3 sc_rfn_probe.py)
===============================================================================
A diferencia de EXL3 (cuya cuantizacion LDLQ es iterativa y cara de sondear, por
eso extrapolan una curva "amplitud se divide a la mitad por bit"), nuestro
cuantizador Clifford Polar es analitico puro: transmutar_capa_clifford_polar()
ya devuelve mse_quant exacto para cualquier bit-depth entero, sin necesidad de
generar nada ni tocar la GPU en un bucle de difusion. Esto permite medir la
curva real rfn(K) tensor por tensor, en vez de asumir una forma generica.

rfn (norma de Frobenius relativa del error) se deriva de mse_quant:
    rfn = sqrt(mse_quant * N) / ||W||        (N = numel del tensor)

Salida: JSON {tensor: {bits: rfn_real}} para bits en --bits-grid (default 2..8).
Alimenta, junto con sc_measure_z_image.py (sensibilidad downstream por rfn),
al optimizador sc_optimize_z_image.py.

Uso:
    python -m nucleo.transformer.tools.sc_rfn_probe_z_image \\
        --model-dir models/Z-Image-Turbo \\
        --profile models-work/Setup_files/layer_profile_z_image_turbo.json \\
        --out models-work/sensibilidad/z_image_turbo_rfn_curva.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nucleo.transformer.tools.compiler import transmutar_capa_clifford_polar
from nucleo.transformer.tools.sc_measure_z_image import _cargar_reglas_bypass, _es_candidato


def medir_curva_rfn(
    model_dir: Path,
    profile_path: Optional[str],
    bits_grid: list,
    block_size: int,
    out_path: Path,
    sub_blocks: int = 0,
    asym: bool = False,
) -> None:
    profile_rules = _cargar_reglas_bypass(profile_path)
    archivos = sorted(glob.glob(os.path.join(str(model_dir / "transformer"), "*.safetensors")))
    if not archivos:
        archivos = sorted(glob.glob(os.path.join(str(model_dir), "*.safetensors")))

    resultados: Dict[str, Any] = {}
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            resultados = json.load(f).get("results", {})
        print(f"  [*] Reanudando: {len(resultados)} tensores ya medidos en {out_path.name}")

    t_ini = time.time()
    n_hecho = 0
    n_total_est = 238  # cifra de referencia (Z-Image-Turbo, perfil actual); solo para el ETA impreso, no bloqueante

    for f_path in archivos:
        with safe_open(f_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                tensor_base = f.get_tensor(k)
                if not _es_candidato(k, tensor_base, profile_rules):
                    continue
                if k in resultados:
                    continue

                norma_w = tensor_base.float().norm().item()
                por_bits = {}
                for bits in bits_grid:
                    res = transmutar_capa_clifford_polar(tensor_base, bits=bits, block_size=block_size, layer_name=k, sub_blocks=sub_blocks, asym=asym)
                    n_elem = tensor_base.numel()
                    rfn = math.sqrt(max(res["mse_quant"], 0.0) * n_elem) / max(norma_w, 1e-12)
                    por_bits[str(bits)] = {"rfn": rfn, "sqnr_db": res["sqnr_db"]}

                resultados[k] = {"numel": tensor_base.numel(), "shape": list(tensor_base.shape), "por_bits": por_bits}
                n_hecho += 1

                if n_hecho % 20 == 0:
                    transcurrido = time.time() - t_ini
                    eta = transcurrido / max(n_hecho, 1) * (n_total_est - n_hecho)
                    print(f"    [{n_hecho}/{n_total_est}] {k[:50]:<50} ({transcurrido:.0f}s, ETA {eta:.0f}s)")
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(out_path, "w", encoding="utf-8") as fo:
                        json.dump({"modelo": str(model_dir), "bits_grid": bits_grid, "block_size": block_size, "results": resultados}, fo, indent=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fo:
        json.dump({"modelo": str(model_dir), "bits_grid": bits_grid, "block_size": block_size, "sub_blocks": sub_blocks, "asym": asym, "results": resultados}, fo, indent=2)
    print(f"\n  [OK] Curva rfn medida para {len(resultados)} tensores -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Curva real de error de cuantizacion (rfn) por tensor y bit-depth")
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--profile", type=str, default=None)
    ap.add_argument("--bits-grid", type=str, default="2,3,4,5,6,7,8")
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--asimetrico", action="store_true",
                    help="Reparto asimetrico r=th-2 tambien en 2/3/5/7 bits (formato w{N}a); mide la curva de ese formato")
    ap.add_argument("--sub-blocks", type=int, default=0, choices=[0, 2, 4, 8, 16],
                    help="Anillos anidados (escala de 4 bits por sub-bloque) al medir la curva; 0 = sin anillos")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    bits_grid = [int(x) for x in args.bits_grid.split(",")]

    print("=" * 90)
    print("  CURVA REAL DE ERROR DE CUANTIZACION (rfn por bit-depth) -- Z-IMAGE-TURBO")
    print("=" * 90)
    print(f"  Bit-depths sondeados: {bits_grid}")
    print()

    medir_curva_rfn(
        model_dir=Path(args.model_dir),
        profile_path=args.profile,
        bits_grid=bits_grid,
        block_size=args.block_size,
        sub_blocks=args.sub_blocks,
        asym=args.asimetrico,
        out_path=Path(args.out),
    )


if __name__ == "__main__":
    main()
