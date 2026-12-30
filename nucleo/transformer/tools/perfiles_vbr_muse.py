# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Repartos de bits de Muse-Glimmer (perfil + bits por tensor) para cada variante, en models-work/Setup_files.

Orden de subida de bits, segun lo medido sobre el de 3 bits: atencion, FFN del ultimo tercio, FFN del segundo, puerta de atencion y FFN del
primero. Dentro de cada paso, de la capa mas profunda hacia arriba. Los ficheros ya estan en el repositorio: esto los regenera, o sirve de
base para otro objetivo de bits.
Uso: python -m nucleo.transformer.tools.perfiles_vbr_muse [--out carpeta]"""
import argparse
import json
from pathlib import Path

PARAMS, D, VOCAB, NL = 27854780928, 6656, 202048, 52
PRE = "model.language_model.layers."
EMB, LM = "model.language_model.embed_tokens.weight", "lm_head.weight"
FORMA = {"self_attn.q_proj": 4096 * D, "self_attn.k_proj": 256 * D, "self_attn.v_proj": 256 * D, "self_attn.o_proj": D * 4096,
         "self_attn.gate_proj": 4096 * D, "mlp.gate_proj": 19968 * D, "mlp.up_proj": 19968 * D, "mlp.down_proj": D * 19968}
AT = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
PUERTA, DOWN, GU = ["self_attn.gate_proj"], ["mlp.down_proj"], ["mlp.gate_proj", "mlp.up_proj"]
T1, T2, T3 = range(0, 17), range(17, 35), range(35, NL)
ORDEN = [(AT, range(NL)), (DOWN, T3), (GU, T3), (DOWN, T2), (GU, T2), (PUERTA, range(NL)), (DOWN, T1), (GU, T1)]

# version: (bits base, bits embedding, bits lm_head, bpw objetivo)
VERSIONES = {"A2-S": (2, 4, 4, 2.44), "A2-L": (2, 4, 4, 2.73), "A3-S": (3, 4, 4, 3.45), "A3-L": (3, 6, 6, 3.89), "A4-S": (4, 5, 6, 4.4985), "A4-L": (4, 6, 6, 4.80)}


def bpw(bits):
    """+0,25 bits por peso de escalas; las normas en bf16 pesan menos de 0,001."""
    n = {k: (FORMA[k.split(".", 4)[4].removesuffix(".weight")] if k.startswith(PRE) else VOCAB * D) for k in bits}
    return sum(n[k] * (b + 0.25) for k, b in bits.items()) / PARAMS


def reparto(base, b_emb, b_lm, objetivo):
    bits = {f"{PRE}{i}.{f}.weight": base for i in range(NL) for f in FORMA}
    bits[EMB], bits[LM] = b_emb, b_lm
    for familias, capas in ORDEN:
        for i in reversed(capas):
            if bpw(bits) >= objetivo - 0.004:
                return bits
            for f in familias:
                bits[f"{PRE}{i}.{f}.weight"] = base + 1
    return bits


def perfil(v, base):
    capas = {k: {"mode": "excluir"} for k in ("vision_tower", "vision_adapter", "vision_projection")}
    capas |= {k: {"mode": "cuantizar"} for k in ("embed_tokens", "lm_head")}
    return {"global": {"mode": "auto", "target_bits": float(base)}, "layers": capas,
            "tensor_bits_paths": {f"{base}b": f"muse_glimmer_30b_bits_{v}.json"}}


def main():
    ap = argparse.ArgumentParser(description="Repartos de bits de Muse-Glimmer")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[3] / "models-work" / "Setup_files")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for v, (base, be, bl, obj) in VERSIONES.items():
        bits = reparto(base, be, bl, obj)
        t = {"tensor_bits": bits, "tensor_sub_blocks": {EMB: 8, LM: 8}}
        (out / f"muse_glimmer_30b_bits_{v}.json").write_text(json.dumps(t, indent=1), encoding="utf-8", newline="\n")
        (out / f"layer_profile_muse_glimmer_30b_{v}.json").write_text(json.dumps(perfil(v, base), indent=1), encoding="utf-8", newline="\n")
        n = sum(1 for k, b in bits.items() if k.startswith(PRE) and b > base)
        print(f"{v}: base {base}b, {n}/{NL * len(FORMA)} tensores a {base + 1}b, {bpw(bits):.3f} bpw, {bpw(bits) * PARAMS / 8e9:.2f} GB")


if __name__ == "__main__":
    main()
