# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
vision_qwen3_5.py
===============================================================================
Torre de vision de Qwen3.5/3.8 (Qwen3_5VisionModel) suelta, sin cargar el LLM (el 27B en bf16 no cabe en la GPU). Dos modos:
  capturar : H completa (K x K) de la entrada de cada capa lineal, en el formato de capturar_h_vision.py (compiler.py --gptq-h-dir).
  evaluar  : SQNR y coseno de la salida (merger, lo que consume el LLM) de uno o varios .xeiron con `visual.*` contra el bf16, con imagenes
             de VALIDACION distintas de las de calibracion.
Base = directorio de extraer_qwen_vision.py (claves `visual.*`).
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


class TorreVision(nn.Module):
    """Contenedor con la torre en `.visual`: los nombres de modulo coinciden con las claves del .xeiron."""

    def __init__(self, vision_config):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
        self.visual = Qwen3_5VisionModel._from_config(vision_config, dtype=torch.bfloat16)


def _config(base: str):
    from transformers import AutoConfig
    return AutoConfig.from_pretrained(base).vision_config


def procesador(base: str, vc):
    from transformers import Qwen2VLImageProcessor
    p = json.loads((Path(base) / "preprocessor_config.json").read_text(encoding="utf-8"))
    return Qwen2VLImageProcessor(patch_size=vc.patch_size, merge_size=vc.spatial_merge_size, temporal_patch_size=vc.temporal_patch_size,
                                 image_mean=p["image_mean"], image_std=p["image_std"], do_resize=False)


def cargar_bf16(base: str) -> tuple:
    from safetensors.torch import load_file
    vc = _config(base)
    m = TorreVision(vc)
    m.load_state_dict(load_file(str(Path(base) / "model.safetensors")), strict=True)
    return m.to("cuda").eval(), vc


def cargar_xeiron(base: str, xeiron: str) -> tuple:
    """Carga solo `visual.*`; sirve tanto para la torre suelta como para un .xeiron -VL integrado."""
    from nucleo.common.reader import XeironReader
    from nucleo.transformer.Code_Triton.dequantizer import cargar_modelo
    vc = _config(base)
    m = TorreVision(vc)
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(float("nan"))                 # si algun tensor no llega del fichero, la salida sale NaN y se ve
    r = XeironReader(xeiron, verify_sha256=False)
    faltan = [n for n, _ in m.named_parameters() if not r.has_tensor(n)]
    r.close()
    if faltan:
        sys.exit(f"[ERROR] faltan {len(faltan)} tensores de vision en {xeiron}: {faltan[:3]}")
    m = m.to("cuda")
    cargar_modelo(m, xeiron, device="cuda", verify_sha=False)
    return m.eval(), vc


def _imagenes(carpeta: str) -> list:
    fs = sorted(p for p in Path(carpeta).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not fs:
        sys.exit(f"[ERROR] sin imagenes en {carpeta}")
    return fs


def pasar(m, proc, fichero, lado: int) -> torch.Tensor:
    from PIL import Image
    im = Image.open(fichero).convert("RGB").resize((lado, lado), Image.BICUBIC)
    r = proc(images=[im], return_tensors="pt")
    with torch.no_grad():
        return m.visual(r["pixel_values"].to("cuda", torch.bfloat16), grid_thw=r["image_grid_thw"].to("cuda")).pooler_output


def capturar(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m, vc = cargar_bf16(a.base)
    proc = procesador(a.base, vc)
    obj = {}
    for i in range(len(m.visual.blocks)):
        for mod, g in (("attn.qkv", "attn_in"), ("attn.proj", "attn_out_in"), ("mlp.linear_fc1", "ffn_in"), ("mlp.linear_fc2", "ffn_hid_in")):
            obj[f"visual.blocks.{i}.{mod}"] = (f"visual.blocks.{i}", g)
    obj["visual.merger.linear_fc1"] = ("visual.merger", "merger_fc1_in")
    obj["visual.merger.linear_fc2"] = ("visual.merger", "merger_fc2_in")
    mods, acc, cnt = dict(m.named_modules()), {}, {}

    def gancho(nombre):
        def _h(_m, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            h = x.T @ x
            acc[nombre] = acc[nombre] + h if nombre in acc else h
            cnt[nombre] = cnt.get(nombre, 0) + x.shape[0]
        return _h
    hooks = [mods[n].register_forward_pre_hook(gancho(n)) for n in obj]
    fs, t0 = _imagenes(a.imagenes), time.time()
    for f in fs:
        pasar(m, proc, f, a.lado)
    for h in hooks:
        h.remove()
    por: dict = {}
    for n, (fich, g) in obj.items():
        H = acc[n] / cnt[n]
        if not torch.isfinite(H).all():
            sys.exit(f"[ERROR] H no finita en {n}")
        por.setdefault(fich, {})[g] = {"H": H.cpu()}
    for fich, grupos in por.items():
        torch.save({"grupos": grupos, "meta": {"imagenes": len(fs), "lado": a.lado, "base": a.base}}, out / f"{fich}.pt")
    print(f"[OK] {len(por)} ficheros en {out} | {len(fs)} imagenes en {time.time() - t0:.0f} s | filas bloque 0 {cnt['visual.blocks.0.attn.qkv']}, "
          f"merger {cnt['visual.merger.linear_fc1']}")


def evaluar(a) -> None:
    fs = _imagenes(a.imagenes)
    m, vc = cargar_bf16(a.base)
    proc = procesador(a.base, vc)
    ref = [pasar(m, proc, f, a.lado).float().cpu() for f in fs]
    del m
    torch.cuda.empty_cache()
    res = {}
    for x in a.xeiron:
        m, _ = cargar_xeiron(a.base, x)
        s, c = [], []
        for f, r in zip(fs, ref):
            q = pasar(m, proc, f, a.lado).float().cpu()
            s.append(10 * math.log10(r.double().pow(2).sum().item() / max((r - q).double().pow(2).sum().item(), 1e-30)))
            c.append(torch.nn.functional.cosine_similarity(r, q, dim=-1).mean().item())
        res[Path(x).name] = {"sqnr_medio_db": sum(s) / len(s), "sqnr_min_db": min(s), "coseno_medio": sum(c) / len(c), "imagenes": len(fs)}
        print(Path(x).name, json.dumps(res[Path(x).name]), flush=True)
        del m
        torch.cuda.empty_cache()
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="modo", required=True)
    c = sp.add_parser("capturar")
    c.add_argument("--out", required=True)
    e = sp.add_parser("evaluar")
    e.add_argument("--xeiron", nargs="+", required=True)
    e.add_argument("--json-out", default=None)
    for p in (c, e):
        p.add_argument("--base", required=True)
        p.add_argument("--imagenes", required=True)
        p.add_argument("--lado", type=int, default=576, help="multiplo de 32")
    a = ap.parse_args()
    (capturar if a.modo == "capturar" else evaluar)(a)


if __name__ == "__main__":
    main()
