# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
sc_optimize_weightspace.py
===============================================================================
Asignacion de bits por tensor usando SOLO la curva real de error de
cuantizacion en espacio de peso (sc_rfn_probe_z_image.py) -- sin el factor de
sensibilidad downstream S_t que usa sc_optimize_z_image.py (ese factor viene
de sc_measure_z_image.py, que necesita un forward pass real del modelo con
prompts/activaciones; para MiniMax-H3 no existe todavia un pipeline de
generacion funcional, asi que esa medicion no esta disponible).

Esto NO es el VBR completo que se uso en Krea2/Z-Image-Turbo -- es una
version mas debil que minimiza directamente el error de reconstruccion de
PESO (rfn^2 * numel), sin saber que capas importan mas para la calidad final
de la imagen/video. Sigue siendo un criterio real (no una heuristica de
"proteger las primeras capas" inventada), pero es estrictamente menos
informado que el VBR con sensibilidad medida.

Greedy exacto (separable convexo): parte de min_bits para todos los tensores
y sube 1 bit al que mas reduce rfn^2*numel por bit de almacenamiento gastado,
hasta agotar el presupuesto.

Uso:
    python -m nucleo.transformer.tools.sc_optimize_weightspace \\
        --rfn-curva models-work/sensibilidad/minimax_h3_rfn_curva.json \\
        --target-bits 5.0 --min-bits 3 --max-bits 8 \\
        --out models-work/sensibilidad/minimax_h3_tensor_bits_6b_vbr.json
"""
from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path
from typing import Any, Dict


def main():
    ap = argparse.ArgumentParser(description="Asignacion de bits por tensor (solo espacio de peso, sin sensibilidad downstream)")
    ap.add_argument("--rfn-curva", type=str, required=True)
    ap.add_argument("--target-bits", type=float, required=True)
    ap.add_argument("--min-bits", type=int, default=3)
    ap.add_argument("--max-bits", type=int, default=8)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    with open(args.rfn_curva, "r", encoding="utf-8") as f:
        rfn_data = json.load(f)["results"]

    keys = list(rfn_data.keys())

    def loss_en(key: str, bits: int) -> float:
        r = rfn_data[key]["por_bits"].get(str(bits))
        if r is None:
            return float("inf")
        return r["rfn"] ** 2  # error de reconstruccion de peso (rfn^2 ~ MSE relativo)

    numel_de = {k: rfn_data[k]["numel"] for k in keys}
    sum_numel = sum(numel_de.values())
    budget = int(args.target_bits * sum_numel)

    k_asignado = {k: args.min_bits for k in keys}
    spent = args.min_bits * sum_numel
    if spent > budget:
        raise ValueError(f"target_bits={args.target_bits} menor que min_bits={args.min_bits}")

    heap = []
    for k in keys:
        if args.min_bits < args.max_bits:
            gain = loss_en(k, args.min_bits) - loss_en(k, args.min_bits + 1)
            heapq.heappush(heap, (-gain / numel_de[k], k, args.min_bits + 1))

    while heap:
        neg_densidad, k, siguiente_bits = heapq.heappop(heap)
        if spent + numel_de[k] > budget:
            continue
        k_asignado[k] = siguiente_bits
        spent += numel_de[k]
        if siguiente_bits < args.max_bits:
            gain = loss_en(k, siguiente_bits) - loss_en(k, siguiente_bits + 1)
            heapq.heappush(heap, (-gain / numel_de[k], k, siguiente_bits + 1))

    bits_logrados = spent / sum_numel
    print(f" -- Bits/peso objetivo: {args.target_bits}  |  logrado: {bits_logrados:.4f}")
    from collections import Counter
    dist = Counter(k_asignado.values())
    print(" -- Distribucion de bit-depths:")
    for b in sorted(dist):
        print(f"      {b}b: {dist[b]} tensores")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "meta": {
                "target_bits": args.target_bits,
                "bits_logrado": bits_logrados,
                "min_bits": args.min_bits,
                "max_bits": args.max_bits,
                "n_tensores": len(k_asignado),
                "criterio": "espacio_de_peso_solo_sin_sensibilidad_downstream",
                "fuente_rfn_curva": args.rfn_curva,
            },
            "tensor_bits": k_asignado,
        }, f, indent=2)
    print(f"\n [OK] Guardado en: {out_path}")


if __name__ == "__main__":
    main()
