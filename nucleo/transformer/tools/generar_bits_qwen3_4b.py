# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Genera los mapas de bits por tensor de las variantes de Qwen3-4B y estima su bpw real.

Modelo de coste: bpw_real ~= bits medios por peso + SOBRECOSTE (cabecera de bloque, escalas de
sub-bloque y capas que se quedan en bf16). SOBRECOSTE se calibra con el A4-L publicado (4,69 bpw):
con su mapa (4b, v_proj/down_proj a 6b en 18 capas, embed a 6b) da 0,25.
Uso: python -m nucleo.transformer.tools.generar_bits_qwen3_4b [--escribir]
"""
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SENS = ROOT / "models-work" / "sensibilidad"
PERFIL = ROOT / "models-work" / "Setup_files"
N_CAPAS, H, KV, HD, INTER, VOCAB = 36, 2560, 8, 128, 9728, 151936
PARAMS = {
    "embed": VOCAB * H,
    "q_proj": H * 32 * HD, "k_proj": H * KV * HD, "v_proj": H * KV * HD, "o_proj": 32 * HD * H,
    "gate_proj": H * INTER, "up_proj": H * INTER, "down_proj": H * INTER,
}
RUTA = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
        "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}
SOBRECOSTE = 0.25
# Capas "con mas bits" del A4-L publicado (regla use_more_bits de llama.cpp).
_vd6 = json.load(open(SENS / "llm_bits_llm4b_Hmix_vd6.json"))["tensor_bits"]
CAPAS_MAS = sorted(int(k.split(".")[2]) for k in _vd6 if k.endswith("v_proj.weight"))

# receta = (bits base, bits embed, bits v/down en todas las capas, bits v/down en CAPAS_MAS)
RECETAS = {
    "a4l_ref": (4, 6, 4, 6),   # control: el A4-L publicado
    "a3s": (3, 5, 3, 3),
    "a3l": (3, 5, 4, 5),
    "a4s": (4, 5, 4, 4),
    "a6l": (6, 6, 8, 8),
}

def mapa(rec):
    base, emb, vd, vd_mas = RECETAS[rec]
    tb = {"model.embed_tokens.weight": emb}
    for i in range(N_CAPAS):
        b = vd_mas if i in CAPAS_MAS else vd
        for g in ("v_proj", "down_proj"):
            tb[f"model.layers.{i}.{RUTA[g]}.{g}.weight"] = b
    return base, {k: v for k, v in tb.items() if v != base}

def bpw(rec):
    base, tb = mapa(rec)
    tot = bits = 0
    def add(n, b):
        nonlocal tot, bits
        tot += n; bits += n * b
    add(PARAMS["embed"], tb.get("model.embed_tokens.weight", base))
    for i in range(N_CAPAS):
        for g, rt in RUTA.items():
            add(PARAMS[g], tb.get(f"model.layers.{i}.{rt}.{g}.weight", base))
    return bits / tot + SOBRECOSTE

def nombre(x):
    e = int(x); return f"A{e}-{'S' if x - e < 0.5 else 'L'}"

def escribir_krea2(rec):
    """Mapas y perfiles del codificador de Krea2: solo texto (model.*) y completo (language_model.*)."""
    base, tb = mapa(rec)
    for tag, pref, plantilla, extra in (
        ("te", "model.", "layer_profile_krea2_te_a4l.json", False),
        ("completo", "language_model.", "layer_profile_krea2_completo_a6s.json", True),
    ):
        tbp = {k.replace("model.", pref, 1): v for k, v in tb.items()}
        emb = pref + "embed_tokens.weight"
        ruta = SENS / f"llm_bits_krea2_{tag}_{rec}.json"
        json.dump({"tensor_bits": tbp, "tensor_sub_blocks": {emb: 8}}, open(ruta, "w"), indent=1)
        p = json.load(open(PERFIL / plantilla, encoding="utf-8"))
        p["global"]["target_bits"] = float(base)
        p["tensor_bits_paths"] = {f"{base}b": str(ruta).replace("\\", "/")}
        json.dump(p, open(PERFIL / f"layer_profile_krea2_{tag}_{rec}.json", "w", encoding="utf-8"), indent=4, ensure_ascii=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--escribir", action="store_true")
    ap.add_argument("--krea2", action="store_true", help="escribe ademas los mapas/perfiles del codificador de Krea2"); a = ap.parse_args()
    print(f"capas con mas bits ({len(CAPAS_MAS)}): {CAPAS_MAS}")
    for rec in RECETAS:
        x = bpw(rec); print(f"{rec:8s} bpw estimado {x:.2f} -> {nombre(x)}")
        if a.escribir and rec != "a4l_ref":
            base, tb = mapa(rec)
            json.dump({"tensor_bits": tb, "tensor_sub_blocks": {"model.embed_tokens.weight": 8}},
                      open(SENS / f"llm_bits_qwen3_4b_{rec}.json", "w"), indent=1)
            p = json.load(open(PERFIL / "layer_profile_qwen3_4b_a6s.json", encoding="utf-8"))
            p["global"]["target_bits"] = float(base)
            p["tensor_bits_paths"] = {f"{base}b": str(SENS / f"llm_bits_qwen3_4b_{rec}.json").replace("\\", "/")}
            json.dump(p, open(PERFIL / f"layer_profile_qwen3_4b_{rec}.json", "w", encoding="utf-8"), indent=4, ensure_ascii=False)
        if a.krea2 and rec in ("a3s", "a3l", "a4s"):
            escribir_krea2(rec)
