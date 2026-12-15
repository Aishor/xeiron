# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
capturar_h_vision.py
===============================================================================
Captura la H COMPLETA (K x K) = E[x x^T] de la entrada de cada capa lineal de la TORRE DE VISION de un Qwen3-VL (modelo completo bf16)
para el codificador GPTQ por planos (compiler.py --gptq-h-dir). Un fichero por bloque, con el formato de capturar_h_llm_completa.py:
    visual.blocks.N.pt                   {"grupos": {"attn_in": {"H"}, "attn_out_in", "ffn_in", "ffn_hid_in"}, "meta": {...}}
    visual.deepstack_merger_list.N.pt    {"grupos": {"merger_fc1_in", "merger_fc2_in"}}
    visual.merger.pt                     idem
Solo se ejecuta `model.visual` (no el LLM): se le pasan imagenes reales (carpeta de PNG), redimensionadas a --lado x --lado.
La H es de la entrada SIN rotar; el codificador aplica el Hadamard por su cuenta.
===============================================================================
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="directorio del modelo completo (config.json + model.safetensors, Qwen3VLModel)")
    ap.add_argument("--imagenes", required=True, help="carpeta con PNG/JPG de calibracion")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lado", type=int, default=576, help="lado al que se redimensiona cada imagen (multiplo de 32)")
    ap.add_argument("--max-imagenes", type=int, default=0)
    a = ap.parse_args()

    from PIL import Image
    from transformers import AutoModel, Qwen2VLImageProcessor

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ficheros = sorted(p for p in Path(a.imagenes).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if a.max_imagenes:
        ficheros = ficheros[:a.max_imagenes]
    if not ficheros:
        sys.exit(f"[ERROR] sin imagenes en {a.imagenes}")
    model = AutoModel.from_pretrained(a.base, dtype=torch.bfloat16).to("cuda").eval()
    vis = model.visual
    vc = model.config.vision_config
    proc = Qwen2VLImageProcessor(patch_size=vc.patch_size, merge_size=vc.spatial_merge_size, temporal_patch_size=vc.temporal_patch_size,
                                 image_mean=[0.5] * 3, image_std=[0.5] * 3, do_resize=False)

    # modulos objetivo -> (fichero, grupo)
    obj = {}
    for i in range(len(vis.blocks)):
        b = f"visual.blocks.{i}"
        obj[f"blocks.{i}.attn.qkv"] = (b, "attn_in")
        obj[f"blocks.{i}.attn.proj"] = (b, "attn_out_in")
        obj[f"blocks.{i}.mlp.linear_fc1"] = (b, "ffn_in")
        obj[f"blocks.{i}.mlp.linear_fc2"] = (b, "ffn_hid_in")
    for i in range(len(vis.deepstack_merger_list)):
        b = f"visual.deepstack_merger_list.{i}"
        obj[f"deepstack_merger_list.{i}.linear_fc1"] = (b, "merger_fc1_in")
        obj[f"deepstack_merger_list.{i}.linear_fc2"] = (b, "merger_fc2_in")
    obj["merger.linear_fc1"] = ("visual.merger", "merger_fc1_in")
    obj["merger.linear_fc2"] = ("visual.merger", "merger_fc2_in")

    acc, cnt, hooks = {}, {}, []
    mods = dict(vis.named_modules())
    for nombre in obj:
        if nombre not in mods:
            sys.exit(f"[ERROR] el modulo visual.{nombre} no existe")

        def _hook(m, args, nombre=nombre):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            h = x.T @ x
            if nombre in acc:
                acc[nombre] += h
            else:
                acc[nombre] = h
            cnt[nombre] = cnt.get(nombre, 0) + x.shape[0]
        hooks.append(mods[nombre].register_forward_pre_hook(_hook))

    t0 = time.time()
    with torch.no_grad():
        for n, f in enumerate(ficheros, 1):
            im = Image.open(f).convert("RGB").resize((a.lado, a.lado), Image.BICUBIC)
            r = proc(images=[im], return_tensors="pt")
            vis(r["pixel_values"].to("cuda", torch.bfloat16), grid_thw=r["image_grid_thw"].to("cuda"))
            if n % 25 == 0 or n == len(ficheros):
                print(f"[{n}/{len(ficheros)}] {time.time() - t0:.0f} s", flush=True)
    for h in hooks:
        h.remove()

    por_fichero: dict = {}
    for nombre, (fich, grupo) in obj.items():
        por_fichero.setdefault(fich, {})[grupo] = {"H": (acc[nombre] / cnt[nombre]).cpu()}
    for fich, grupos in por_fichero.items():
        k = next(v for n, (f, g) in obj.items() if f == fich for v in [cnt[n]])
        torch.save({"grupos": grupos, "meta": {"tokens": k, "imagenes": len(ficheros), "lado": a.lado, "base": a.base}}, out / f"{fich}.pt")
    print(f"[OK] {len(por_fichero)} ficheros en {out} | {len(ficheros)} imagenes | tokens por bloque {cnt['blocks.0.attn.qkv']}, merger {cnt['merger.linear_fc1']}")


if __name__ == "__main__":
    main()
