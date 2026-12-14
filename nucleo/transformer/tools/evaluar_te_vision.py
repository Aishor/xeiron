# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
evaluar_te_vision.py
===============================================================================
Mide un codificador de Krea-2-Turbo COMPLETO (.xeiron de Qwen3VLModel: texto + torre de vision) contra el bf16:
  * TEXTO: SQNR de la salida que consume Krea2 (12 capas apiladas, sin el prefijo de sistema) en los prompts de validacion, contra la
    referencia bf16 de evaluar_te_salida --pipeline krea2 (--ref-texto).
  * VISION: SQNR de la salida de la torre de vision (merger final + 3 deepstack) en imagenes de validacion que NO estan en la calibracion.
La referencia de vision se calcula aqui con el modelo bf16 (y se guarda en --ref-vision para no repetirla).
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _sqnr(r: torch.Tensor, q: torch.Tensor) -> float:
    return 10 * math.log10(r.double().pow(2).sum().item() / max((r - q).double().pow(2).sum().item(), 1e-30))


def _salida_vision(model, proc, imagenes, lado):
    from PIL import Image
    vis = model.visual
    cap: dict = {}
    hooks = []
    for n, m in vis.named_modules():
        if n == "merger" or n.startswith("deepstack_merger_list.") and n.count(".") == 1:
            hooks.append(m.register_forward_hook(lambda mod, i, o, n=n: cap.__setitem__(n, o.detach().float().cpu())))
    res = []
    with torch.no_grad():
        for f in imagenes:
            cap.clear()
            im = Image.open(f).convert("RGB").resize((lado, lado), Image.BICUBIC)
            r = proc(images=[im], return_tensors="pt")
            vis(r["pixel_values"].to("cuda", torch.bfloat16), grid_thw=r["image_grid_thw"].to("cuda"))
            res.append({k: v.clone() for k, v in cap.items()})
    for h in hooks:
        h.remove()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="directorio del modelo completo bf16 (config, tokenizer, model.safetensors)")
    ap.add_argument("--xeiron", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--ref-texto", required=True)
    ap.add_argument("--imagenes", required=True, help="carpeta de imagenes de VALIDACION")
    ap.add_argument("--ref-vision", required=True, help=".pt con la salida de vision bf16 (se crea si no existe)")
    ap.add_argument("--lado", type=int, default=576)
    ap.add_argument("--limit-texto", type=int, default=0)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModel, AutoTokenizer, Qwen2VLImageProcessor
    from nucleo.transformer.tools.evaluar_te_salida import _KREA_CAPAS, _KREA_PREFIJO_TOK, _entradas

    imgs = sorted(p for p in Path(a.imagenes).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not imgs:
        sys.exit("[ERROR] sin imagenes de validacion")
    cfg = AutoConfig.from_pretrained(a.base)
    vc = cfg.vision_config
    proc = Qwen2VLImageProcessor(patch_size=vc.patch_size, merge_size=vc.spatial_merge_size, temporal_patch_size=vc.temporal_patch_size,
                                 image_mean=[0.5] * 3, image_std=[0.5] * 3, do_resize=False)
    rv = Path(a.ref_vision)
    if rv.exists():
        ref_v = torch.load(rv, weights_only=False)
    else:
        m = AutoModel.from_pretrained(a.base, dtype=torch.bfloat16).to("cuda").eval()
        ref_v = _salida_vision(m, proc, imgs, a.lado)
        torch.save(ref_v, rv)
        del m
        torch.cuda.empty_cache()
        print(f"[OK] referencia de vision bf16 guardada: {rv} ({len(ref_v)} imagenes)")
    if len(ref_v) != len(imgs):
        sys.exit(f"[ERROR] la referencia tiene {len(ref_v)} imagenes y hay {len(imgs)} en {a.imagenes}: borra {rv}")

    from nucleo.transformer.Code_Triton.dequantizer import cargar_modelo as _cargar_modelo_ceq11
    tok = AutoTokenizer.from_pretrained(a.base)
    with init_empty_weights():
        modelo = AutoModel.from_config(cfg, dtype=torch.bfloat16)
    _cargar_modelo_ceq11(modelo, a.xeiron, device="cuda", verify_sha=True, stream_layers=False, embed_en_cpu=False)
    modelo.eval()
    for mod in modelo.modules():
        for n, b in list(mod._buffers.items()):
            if b is not None and b.device.type == "cpu":
                mod._buffers[n] = b.to("cuda")
    if any(p.is_meta for p in modelo.parameters()):
        sys.exit("[ERROR] quedan parametros en 'meta' tras cargar el .xeiron: " + ", ".join(n for n, p in modelo.named_parameters() if p.is_meta)[:300])

    # ---- texto
    prompts = [l.strip() for l in Path(a.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = torch.load(a.ref_texto, weights_only=False)["refs"]
    if a.limit_texto:
        prompts = prompts[:a.limit_texto]
    st = []
    with torch.no_grad():
        for i, p in enumerate(prompts):
            ids = _entradas(tok, p, "krea2", "cuda")
            hs = modelo.language_model(input_ids=ids, output_hidden_states=True).hidden_states
            q = torch.stack([hs[j][0] for j in _KREA_CAPAS], dim=1)[_KREA_PREFIJO_TOK:].float().cpu()
            st.append(_sqnr(refs[i].float(), q))
    # ---- vision
    qv = _salida_vision(modelo, proc, imgs, a.lado)
    sv = {}
    for k in ref_v[0]:
        sv[k] = [_sqnr(ref_v[i][k], qv[i][k]) for i in range(len(imgs))]
    res = {"texto_sqnr_medio_db": sum(st) / len(st), "texto_sqnr_min_db": min(st), "n_prompts": len(st), "n_imagenes": len(imgs),
           "vision_sqnr_medio_db": {k: sum(v) / len(v) for k, v in sv.items()}, "vision_sqnr_min_db": {k: min(v) for k, v in sv.items()}}
    print(json.dumps(res, indent=1))
    if a.json_out:
        json.dump(res, open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
