# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
describir_imagen_qwen27b.py
===============================================================================
Comprobacion funcional de un Qwen3.8-27B-VL-*.xeiron: codifica una imagen con la torre de vision del propio fichero, la libera y genera
texto con el LLM (posiciones MRoPE 3D, cache dinamica de transformers, decodificacion voraz). Es una prueba, NO el camino rapido: sin
CUDA Graph, sin MTP y sin kv4. En el servidor: --vision (vision_runtime.py).

Uso: python describir_imagen_qwen27b.py --xeiron F --base-texto DIR --base-vision DIR --imagen a.png [b.png ...] [--prompt "..."]
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xeiron", required=True)
    ap.add_argument("--base-texto", required=True)
    ap.add_argument("--base-vision", required=True)
    ap.add_argument("--imagen", nargs="+", required=True)
    ap.add_argument("--prompt", default="Describe esta imagen en dos frases.")
    ap.add_argument("--lado", type=int, default=448)
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--sin-imagen", action="store_true", help="control: misma pregunta sin imagen")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    from transformers import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    from nucleo.transformer.tools.generate_qwen_xeiron import cargar_modelo_xeiron
    from nucleo.transformer.tools.vision_qwen3_5 import cargar_xeiron, pasar, procesador

    c = json.loads((Path(a.base_vision) / "config.json").read_text(encoding="utf-8"))
    m, vc = cargar_xeiron(a.base_vision, a.xeiron)
    proc = procesador(a.base_vision, vc)
    vis = [pasar(m, proc, f, a.lado).cpu() for f in a.imagen]
    del m
    torch.cuda.empty_cache()
    r = cargar_modelo_xeiron(a.xeiron, a.base_texto, device="cuda")
    modelo, tok = (r[0], r[1]) if hasattr(r[0], "forward") else (r[1], r[0])
    modelo.eval()
    n_lado = a.lado // vc.patch_size
    falso = SimpleNamespace(config=SimpleNamespace(vision_config=vc))
    falso.get_vision_position_ids = lambda *x, **k: Qwen3_5Model.get_vision_position_ids(falso, *x, **k)
    emb = modelo.get_input_embeddings()
    fin = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    res = []
    for f, v in zip(a.imagen, vis):
        img = "" if a.sin_imagen else "<|vision_start|>" + "<|image_pad|>" * v.shape[0] + "<|vision_end|>"
        txt = f"<|im_start|>user\n{img}{a.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        mask = ids == c["image_token_id"]
        e = emb(ids).to("cuda", torch.bfloat16).clone()
        if not a.sin_imagen:
            if int(mask.sum()) != v.shape[0]:
                sys.exit(f"[ERROR] {int(mask.sum())} huecos de imagen y {v.shape[0]} vectores de vision")
            e[mask] = v.to("cuda", e.dtype)
        grid = None if a.sin_imagen else torch.tensor([[1, n_lado, n_lado]], device="cuda")
        pos, delta = Qwen3_5Model.get_rope_index(falso, ids, mask.long(), image_grid_thw=grid)
        n = ids.shape[1]
        pos = torch.cat([torch.arange(n, device="cuda").view(1, 1, -1), pos], 0)
        cache = DynamicCache(config=modelo.config)
        sal, t0 = [], time.time()
        for _ in range(a.max_tokens):
            h = modelo.model(inputs_embeds=e, position_ids=pos, past_key_values=cache, use_cache=True).last_hidden_state[:, -1:]
            s = int(modelo.lm_head(h)[0, -1].float().argmax())
            if s in fin:
                break
            sal.append(s)
            e = emb(torch.tensor([[s]], device="cuda")).to("cuda", torch.bfloat16)
            p = n + int(delta[0, 0])
            pos = torch.tensor([n, p, p, p], device="cuda").view(4, 1, 1)
            n += 1
        dt = time.time() - t0
        t = tok.decode(sal, skip_special_tokens=True)
        res.append({"imagen": Path(f).name, "respuesta": t, "tokens": len(sal), "s": round(dt, 2)})
        print(f"\n[{Path(f).name}] {len(sal)} tokens en {dt:.1f} s\n{t}", flush=True)
    print(f"\n[VRAM pico {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB]")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
