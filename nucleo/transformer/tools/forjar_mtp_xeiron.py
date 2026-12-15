# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Forja la capa MTP de Qwen3.8-27B a ficheros .xeiron SEPARADOS del modelo (4b, 6b, 8b y bf16).

La MTP va fuera del .xeiron del modelo porque se usa en combinaciones (con o sin MTP, con distinto K) y asi no
engorda el fichero ni obliga a cargar sus bits. Receta = la del cuerpo del modelo: reparto asimetrico, 8 anillos
anidados, Hadamard 64, bloque 256, cuantizador de produccion `compilar_modelo_clifford_variante`.
'bf16' escribe los mismos tensores sin cuantizar (contenedor .xeiron con todo passthrough, mismo cargador).

Salida: <out>/Qwen3.8-27B-MTP-{A4-S,A6-S,A8-S,bf16}.xeiron (NOMENCLATURA_XEIRON.md)
Uso: python forjar_mtp_xeiron.py [--entrada models/Qwen3.8-27B-text/mtp] [--salida models-export/qwen3.8_27b/mtp]
                               [--bits 4,6,8,bf16]"""
import sys, argparse, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--entrada", default="models/Qwen3.8-27B-text/mtp", help="carpeta con mtp_head.safetensors")
ap.add_argument("--salida", default="models-export/qwen3.8_27b/mtp")
ap.add_argument("--bits", default="4,6,8,bf16")
a = ap.parse_args()
entrada, salida = ROOT / a.entrada, ROOT / a.salida
salida.mkdir(parents=True, exist_ok=True)
ST = entrada / "mtp_head.safetensors"
if not ST.exists():
    sys.exit(f"[ERROR] No existe {ST}. Extraela con extraer_qwen_texto.py (--mtp-out).")


def forjar_bf16(destino: Path):
    from safetensors import safe_open
    from nucleo.common.writer import XeironWriter
    w = XeironWriter(str(destino))
    with safe_open(str(ST), framework="pt", device="cpu") as f:
        for k in f.keys():
            w.add_passthrough(k, f.get_tensor(k))
    w.save()


for b in [x.strip().lower() for x in a.bits.split(",") if x.strip()]:
    destino = salida / ("Qwen3.8-27B-MTP-bf16.xeiron" if b == "bf16" else f"Qwen3.8-27B-MTP-A{b.replace('b', '')}-S.xeiron")
    print(f"\n=== MTP {b} -> {destino} ===", flush=True)
    if b == "bf16":
        forjar_bf16(destino)
    else:
        from nucleo.transformer.tools.compiler import compilar_modelo_clifford_variante
        compilar_modelo_clifford_variante(
            input_path=str(entrada), output_path=str(destino), bits=int(b.replace("b", "")), block_size=256,
            formato="clifford_polar", sub_blocks=8, asimetrico=True,
            hadamard=True, hadamard_group_bajo=64, hadamard_group_alto=64, hadamard_umbral_bits=4)
    print(f"[OK] {destino.name}: {os.path.getsize(destino) / 1e6:.1f} MB", flush=True)
