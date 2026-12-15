# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
capturar_activaciones_llm_h.py
===============================================================================
Captura la importancia por canal de ENTRADA de cada capa lineal cuantizada de un LLM .xeiron para el CODIFICADOR PONDERADO
(`compiler.py --calib-h`, ver xeiron_codificador_ponderado).

Diferencias con capturar_activaciones_z_image.py:
- Es por TENSOR (clave = nombre del peso), no por grupos de bloque.
- Se captura la entrada DESPUES de la rotacion de Hadamard por grupos, que es lo que multiplica a los pesos guardados
  (W se guarda como W@H; el forward calcula (x@H) @ W'^T). Con Hadamard el canal j del peso guardado corresponde al canal j de la
  entrada ROTADA, no al de la entrada original; por eso la captura rota con el mismo `hadamard_group` de cada capa.
- Se usa el propio modelo .xeiron (cuantizado) como proveedor de activaciones: el bf16 de 27B (54 GB) no cabe en 16 GB.

Salida (.pt): {"meta": {...}, "tensores": {nombre_peso: {"h_diag": (K,) E[x_rot^2], "hadamard_group": g, "n": tokens}}}

Uso:
    python -m nucleo.transformer.tools.capturar_activaciones_llm_h \
        --xeiron models-export/qwen3.8_27b/qwen3.8_27b_vbr3p0_3b.xeiron --base models/Qwen3.8-27B-text \
        --texto models-work/custom_prompts/OLD/calib_texto_qwen3.8_27b.txt --ctx 512 --chunks 48 --offset-chunks 0 \
        --out models-work/calibracion/qwen3.8_27b_h_calib.pt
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

from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar, _rotar_hadamard  # noqa: E402
from nucleo.transformer.tools.generate_qwen_xeiron import cargar_modelo_xeiron  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xeiron", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--texto", required=True)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=48)
    ap.add_argument("--offset-chunks", type=int, default=0, help="salta N ventanas (para separar calibracion de validacion)")
    ap.add_argument("--sin-rotar", action="store_true", help="captura la entrada SIN rotar (para forjar sin Hadamard); hadamard_group=0")
    ap.add_argument("--chat", action="store_true", help="antepone a cada ventana el marco de chat del modelo (Gemma: BOS + turno del modelo)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok, modelo = cargar_modelo_xeiron(args.xeiron, args.base, device="cuda")
    dev = next(p for p in modelo.parameters() if p.device.type == "cuda").device

    acum: dict[str, torch.Tensor] = {}
    cuenta: dict[str, int] = {}
    grupo: dict[str, int] = {}

    def _hook_de(nombre: str, hg: int):
        def hook(mod, inputs):
            x = inputs[0].detach().to(torch.bfloat16)
            if hg and hg > 0:
                x = _rotar_hadamard(x, hg)
            x = x.reshape(-1, x.shape[-1]).float()
            s = (x * x).sum(dim=0)
            if nombre in acum:
                acum[nombre] += s
            else:
                acum[nombre] = s
            cuenta[nombre] = cuenta.get(nombre, 0) + x.shape[0]
        return hook

    hooks = []
    for nombre, mod in modelo.named_modules():
        if isinstance(mod, LinearCliffordPolar):
            hg = 0 if args.sin_rotar else int(getattr(mod, "hadamard_group", 0) or 0)
            if getattr(mod, "act_scale", None) is not None:
                print(f"[!] {nombre}: act_scale presente; su canal no coincide con el del peso, se omite")
                continue
            grupo[nombre + ".weight"] = hg
            hooks.append(mod.register_forward_pre_hook(_hook_de(nombre + ".weight", hg)))
    print(f"[*] Hooks en {len(hooks)} capas lineales cuantizadas")

    ids = tok(Path(args.texto).read_text(encoding="utf-8"), return_tensors="pt", add_special_tokens=False).input_ids[0]
    pref: list[int] = []
    if args.chat:
        r = tok.apply_chat_template([{"role": "user", "content": "Escribe un texto academico sobre cuantizacion de redes neuronales."}],
                                    add_generation_prompt=True, tokenize=True)
        pref = list(r["input_ids"] if hasattr(r, "keys") else r)
    ctx_txt = args.ctx - len(pref)
    n_ventanas = ids.numel() // ctx_txt
    ini = args.offset_chunks
    fin = min(ini + args.chunks, n_ventanas)
    print(f"[*] Texto: {ids.numel()} tokens, {n_ventanas} ventanas de {args.ctx}; usando {ini}..{fin - 1}")
    t0 = time.time()
    with torch.no_grad():
        for i in range(ini, fin):
            ventana = torch.tensor([pref + ids[i * ctx_txt:(i + 1) * ctx_txt].tolist()]).to(dev)
            modelo(input_ids=ventana, use_cache=False)
            if (i - ini) % 8 == 0:
                print(f"    ventana {i - ini + 1}/{fin - ini}  ({time.time() - t0:.0f} s)")
    for h in hooks:
        h.remove()

    tensores = {k: {"h_diag": (acum[k] / cuenta[k]).cpu(), "hadamard_group": grupo[k], "n": cuenta[k]} for k in acum}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": {"xeiron": args.xeiron, "texto": args.texto, "ctx": args.ctx, "ventanas": [ini, fin],
                         "tokens": (fin - ini) * args.ctx, "rotado": not args.sin_rotar}, "tensores": tensores}, args.out)
    # Resumen de desigualdad: fraccion de energia en el 1 % de canales mas fuertes (cuanto mayor, mas ganancia posible)
    top = []
    for k, v in tensores.items():
        h = v["h_diag"]
        q = max(1, h.numel() // 100)
        top.append(float(h.topk(q).values.sum() / h.sum()))
    t = torch.tensor(top)
    print(f"[OK] {len(tensores)} tensores guardados en {args.out}")
    print(f"     energia en el 1% de canales mas fuertes: mediana {t.median():.2f}, p10 {t.quantile(0.1):.2f}, p90 {t.quantile(0.9):.2f}  "
          f"(uniforme = 0.01)")


if __name__ == "__main__":
    main()
