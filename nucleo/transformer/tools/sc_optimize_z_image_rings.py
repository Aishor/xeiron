# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
sc_optimize_z_image_rings.py
===============================================================================
XEIRON: asignacion de bits POR TENSOR con ANILLOS ANIDADOS opcionales (VBR v3).

Igual que sc_optimize_z_image.py (mismo modelo de perdida loss = S_t * rfn^alpha_t, mismos S y
alpha ajustados de la sensibilidad medida), con dos cambios:

1. Cada tensor elige entre OPCIONES (bits, anillos): sin anillos (coste = bits) o con `--sub-blocks`
   anillos (coste = bits + 4*sub_blocks/block_size, p.ej. +0.125 con 8 anillos y bloque 256). Cada opcion
   usa su curva rfn REAL (`--rfn-curva` sin anillos, `--rfn-curva-anillos` con anillos), medida con
   sc_rfn_probe_z_image.py. Medido: los anillos ganan ~+1.6 dB a 4b y 6b (r_bits < th_bits) pero solo
   ~+0.3 dB a 3/5/7/8b, donde no compensan su coste; por eso la eleccion es por tensor y por bit-depth.

2. La eleccion NO es un greedy "sube 1 bit" (la curva coste-error con anillos deja de ser convexa: 5b
   queda por encima de la recta 4b+anillos -> 6b+anillos). Se resuelve por multiplicador de Lagrange
   (biseccion sobre lambda, opcion optima por tensor) y despues se rellena el presupuesto sobrante con
   mejoras individuales por densidad marginal. Con `--sin-anillos` se restringe a las opciones sin anillos
   (misma optimizacion, solo curva nueva): aisla el efecto de REFRESCAR la curva del efecto de los anillos.

Presupuesto (`--target-bits`) = bits de CARGA por peso promedio sobre el conjunto optimizado, incluyendo el
coste de los anillos, es decir el MISMO tamano de fichero que la asignacion de referencia.

Salida: JSON {"meta", "tensor_bits", "tensor_sub_blocks"} que lee compiler.py via `tensor_bits_paths`.

Uso:
    python -m nucleo.transformer.tools.sc_optimize_z_image_rings \\
        --sensibilidad models-work/sensibilidad/z_image_turbo_sensibilidad.json \\
        --rfn-curva models-work/sensibilidad/z_image_turbo_rfn_curva_b256.json \\
        --rfn-curva-anillos models-work/sensibilidad/z_image_turbo_rfn_curva_b256_sub8.json \\
        --target-bits 4.875 --min-bits 4 --max-bits 8 --sub-blocks 8 --block-size 256 \\
        --comparar-con models-work/sensibilidad/z_image_turbo_tensor_bits_4b_v2.json \\
        --out models-work/sensibilidad/z_image_turbo_tensor_bits_4b_v3_anillos.json
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple


def ajustar_alpha_S(sens: Dict[str, Any]) -> Tuple[float, float]:
    """Mismo ajuste que sc_optimize_z_image.py: alpha por cociente de los 2 niveles medidos, S media geometrica."""
    niveles = sorted(sens["levels"], key=lambda l: -l["rfn_real"])
    l_hi, l_lo = niveles[0], niveles[-1]
    if l_hi["mse"] <= 0 or l_lo["mse"] <= 0 or l_hi["rfn_real"] == l_lo["rfn_real"]:
        alpha = 2.0
    else:
        alpha = math.log(l_hi["mse"] / l_lo["mse"]) / math.log(l_hi["rfn_real"] / l_lo["rfn_real"])
        alpha = max(alpha, 0.1)
    s_hi = l_hi["mse"] / max(l_hi["rfn_real"], 1e-9) ** alpha
    s_lo = l_lo["mse"] / max(l_lo["rfn_real"], 1e-9) ** alpha
    return alpha, math.sqrt(max(s_hi, 1e-30) * max(s_lo, 1e-30))


def ajustar_S_diferencia(sens: Dict[str, Any], alpha: float = 2.0) -> Tuple[float, float]:
    """alpha FIJO y S por DIFERENCIA entre los dos niveles medidos: mse(r) = F + S*r^alpha  ->  S = (mse_hi - mse_lo)/(r_hi^a - r_lo^a).
    Resta el suelo numerico F del pipeline bf16, que aplana la pendiente medida (alpha ajustado ~1 en vez de 2) y, al extrapolar a
    rfn pequenos (6b: rfn ~0.03, medido a 0.15-0.29), infla la importancia de los tensores con alpha bajo. Mismo arreglo que MiniMax-H3."""
    niveles = sorted(sens["levels"], key=lambda l: -l["rfn_real"])
    l_hi, l_lo = niveles[0], niveles[-1]
    den = l_hi["rfn_real"] ** alpha - l_lo["rfn_real"] ** alpha
    S = (l_hi["mse"] - l_lo["mse"]) / den if den > 0 else 0.0
    if S <= 0:  # diferencia dentro del ruido: cota inferior a partir del nivel alto
        S = 0.1 * l_hi["mse"] / max(l_hi["rfn_real"], 1e-9) ** alpha
    return alpha, S


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sensibilidad", required=True)
    ap.add_argument("--rfn-curva", required=True, help="Curva rfn SIN anillos (sc_rfn_probe_z_image.py --block-size 256)")
    ap.add_argument("--rfn-curva-anillos", default=None, help="Curva rfn CON anillos (misma sonda con --sub-blocks N)")
    ap.add_argument("--sub-blocks", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--sin-anillos", action="store_true", help="Solo opciones sin anillos (aisla el efecto de refrescar la curva)")
    ap.add_argument("--target-bits", type=float, required=True)
    ap.add_argument("--min-bits", type=int, default=4)
    ap.add_argument("--max-bits", type=int, default=8)
    ap.add_argument("--comparar-con", default=None, help="JSON tensor_bits de referencia: se evalua su perdida con la curva nueva")
    ap.add_argument("--rfn-curva-ref", default=None,
                    help="Curva rfn con la que evaluar la referencia (p.ej. la simetrica sin anillos cuando la nueva es asimetrica); "
                         "por defecto la misma que --rfn-curva")
    ap.add_argument("--alpha-fijo", type=float, default=None,
                    help="alpha fijo (p.ej. 2) con S por diferencia (resta el suelo bf16); por defecto alpha ajustado por tensor")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sens = {r["key"]: r for r in json.load(open(args.sensibilidad, encoding="utf-8"))["results"]}
    rfn0 = json.load(open(args.rfn_curva, encoding="utf-8"))["results"]
    rfn1 = {}
    usar_anillos = not args.sin_anillos
    if usar_anillos:
        if not args.rfn_curva_anillos:
            raise SystemExit("Falta --rfn-curva-anillos (o usa --sin-anillos)")
        rfn1 = json.load(open(args.rfn_curva_anillos, encoding="utf-8"))["results"]
    keys = sorted(set(sens) & set(rfn0) & (set(rfn1) if usar_anillos else set(rfn0)))
    print(f" -- Tensores con sensibilidad y curvas: {len(keys)}")
    coste_anillos = 4.0 * args.sub_blocks / args.block_size if usar_anillos else 0.0
    print(f" -- Anillos: {'SI' if usar_anillos else 'NO'}  (coste {coste_anillos:.3f} bits/peso, {args.sub_blocks} anillos, bloque {args.block_size})")

    numel: Dict[str, int] = {}
    alpha_S: Dict[str, Tuple[float, float]] = {}
    opciones: Dict[str, List[Tuple[int, int, float, float]]] = {}  # (bits, sub, coste, perdida)
    for k in keys:
        alpha, S = ajustar_S_diferencia(sens[k], args.alpha_fijo) if args.alpha_fijo else ajustar_alpha_S(sens[k])
        alpha_S[k] = (alpha, S)
        numel[k] = int(rfn0[k]["numel"])
        ops = []
        for b in range(args.min_bits, args.max_bits + 1):
            r0 = rfn0[k]["por_bits"].get(str(b))
            if r0 is not None:
                ops.append((b, 0, float(b), S * r0["rfn"] ** alpha))
            if usar_anillos:
                r1 = rfn1[k]["por_bits"].get(str(b))
                if r1 is not None:
                    ops.append((b, args.sub_blocks, b + coste_anillos, S * r1["rfn"] ** alpha))
        opciones[k] = ops

    N = sum(numel.values())
    presupuesto = args.target_bits * N

    def elegir(lam: float) -> Dict[str, int]:
        """Opcion optima por tensor para el multiplicador lam (perdida + lam*numel*coste)."""
        sel = {}
        for k in keys:
            sel[k] = min(range(len(opciones[k])), key=lambda i: opciones[k][i][3] + lam * numel[k] * opciones[k][i][2])
        return sel

    def gasto(sel: Dict[str, int]) -> float:
        return sum(numel[k] * opciones[k][sel[k]][2] for k in keys)

    # biseccion sobre lambda (log): lam grande -> opciones baratas; lam pequeno -> opciones caras
    lo, hi = 1e-14, 1e4
    for _ in range(200):
        lam = math.sqrt(lo * hi)
        if gasto(elegir(lam)) > presupuesto:
            lo = lam
        else:
            hi = lam
    sel = elegir(hi)

    # relleno del presupuesto sobrante: mejora individual con mejor densidad (reduccion de perdida / coste extra)
    restante = presupuesto - gasto(sel)
    while True:
        mejor = None
        for k in keys:
            cur = opciones[k][sel[k]]
            for j, op in enumerate(opciones[k]):
                dc = (op[2] - cur[2]) * numel[k]
                dl = cur[3] - op[3]
                if dc > 0 and dc <= restante and dl > 0:
                    dens = dl / dc
                    if mejor is None or dens > mejor[0]:
                        mejor = (dens, k, j, dc)
        if mejor is None:
            break
        _, k, j, dc = mejor
        sel[k] = j
        restante -= dc

    bits_final = {k: opciones[k][sel[k]][0] for k in keys}
    sub_final = {k: opciones[k][sel[k]][1] for k in keys}
    coste_total = gasto(sel) / N
    L1 = sum(opciones[k][sel[k]][3] for k in keys)
    print(f" -- Coste de carga/peso: objetivo {args.target_bits} | logrado {coste_total:.4f}")
    dist = Counter((bits_final[k], sub_final[k]) for k in keys)
    print(" -- Distribucion (bits, anillos): " + ", ".join(f"{b}b{'+anillos' if s else ''}: {c}" for (b, s), c in sorted(dist.items())))

    if args.comparar_con:
        ref = json.load(open(args.comparar_con, encoding="utf-8"))["tensor_bits"]
        rfn_ref = json.load(open(args.rfn_curva_ref, encoding="utf-8"))["results"] if args.rfn_curva_ref else rfn0
        L0, falta = 0.0, 0
        for k in keys:
            b = int(ref.get(k, args.min_bits))
            r_ref = rfn_ref[k]["por_bits"].get(str(b)) if k in rfn_ref else None
            if r_ref is None:
                falta += 1
                continue
            L0 += alpha_S[k][1] * r_ref["rfn"] ** alpha_S[k][0]
        dref = Counter(int(ref[k]) for k in keys if k in ref)
        print(" -- Referencia (" + Path(args.comparar_con).name + "): " + ", ".join(f"{b}b: {c}" for b, c in sorted(dref.items())))
        print(f" -- Perdida prevista con la curva NUEVA: referencia {L0:.4f} -> nueva {L1:.4f} "
              f"({100 * (1 - L1 / L0):+.1f}% menos; {10 * math.log10(L0 / L1):+.2f} dB de energia de error de salida)"
              + (f"  [{falta} tensores de la referencia sin opcion]" if falta else ""))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({
        "meta": {
            "criterio": "vbr_v3_lagrange_anillos" if usar_anillos else "vbr_v3_lagrange_sin_anillos",
            "target_bits": args.target_bits, "coste_logrado": coste_total, "min_bits": args.min_bits, "max_bits": args.max_bits,
            "anillos": usar_anillos, "sub_blocks": args.sub_blocks if usar_anillos else 0, "block_size": args.block_size,
            "n_tensores": len(keys), "fuente_sensibilidad": args.sensibilidad,
            "fuente_rfn_curva": args.rfn_curva, "fuente_rfn_curva_anillos": args.rfn_curva_anillos,
        },
        "tensor_bits": bits_final,
        "tensor_sub_blocks": sub_final,
    }, open(out, "w", encoding="utf-8"), indent=2)
    print(f"\n [OK] Asignacion guardada en: {out}")


if __name__ == "__main__":
    main()
