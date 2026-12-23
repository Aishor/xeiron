# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Torre de vision de Muse-Glimmer (torre + adaptador + proyeccion) como `visual.*`: extraccion,
captura de H para el codificador GPTQ y evaluacion de un .xeiron frente a bf16.
Uso: vision_muse.py extraer  --src <Muse-Glimmer> --dst <carpeta>
     vision_muse.py capturar --base <carpeta> --imagenes D --out H
     vision_muse.py evaluar  --base <carpeta> --imagenes D --xeiron f.xeiron [...] [--json-out r.json]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# prefijo del checkpoint -> prefijo en el .xeiron
_CLAVES = (("model.vision_tower.", "visual."), ("model.vision_adapter.", "visual.adapter."),
           ("model.vision_projection.", "visual.head.projection."))


def extraer(a) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file
    src, dst = Path(a.src), Path(a.dst)
    mapa = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    salida = {}
    for shard in sorted({v for k, v in mapa.items() if k.startswith(tuple(p for p, _ in _CLAVES))}):
        with safe_open(str(src / shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                for viejo, nuevo in _CLAVES:
                    if k.startswith(viejo):
                        salida[nuevo + k[len(viejo):]] = f.get_tensor(k)
    dst.mkdir(parents=True, exist_ok=True)
    save_file(salida, str(dst / "model.safetensors"), metadata={"format": "pt"})
    for n in ("config.json", "processor_config.json"):
        shutil.copy2(src / n, dst / n)
    print(f"[OK] {len(salida)} tensores, {sum(t.numel() for t in salida.values()) / 1e6:.1f} M parametros -> {dst}")


class TorreMuse(nn.Module):
    """Contenedor cuyos nombres de modulo coinciden con las claves `visual.*` del .xeiron."""

    def __init__(self, cfg):
        super().__init__()
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerVisionAdapter, MuseGlimmerVisionModel
        self.visual = MuseGlimmerVisionModel._from_config(cfg.vision_config)
        self.visual.adapter = MuseGlimmerVisionAdapter(cfg)
        self.visual.head = nn.ModuleDict({"projection": nn.Linear(cfg.projector_hidden_size, cfg.text_config.hidden_size, bias=False)})
        for x in self.parameters():               # solo los pesos: las tablas de posiciones (buffers) se quedan en fp32
            x.data = x.data.to(torch.bfloat16)


def _config(base: str):
    from transformers import AutoConfig
    return AutoConfig.from_pretrained(base)


def cargar_bf16(base: str):
    from safetensors.torch import load_file
    m = TorreMuse(_config(base))
    faltan, sobran = m.load_state_dict(load_file(str(Path(base) / "model.safetensors")), strict=False)
    if faltan or sobran:
        sys.exit(f"[ERROR] claves de vision: faltan {faltan[:3]}, sobran {sobran[:3]}")
    return m.to("cuda").eval()


def cargar_xeiron(base: str, xeiron: str):
    """Carga solo `visual.*`; vale para la torre suelta y para un .xeiron completo."""
    from nucleo.common.reader import XeironReader
    from nucleo.transformer.Code_Triton.dequantizer import cargar_modelo
    m = TorreMuse(_config(base))
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(float("nan"))                 # si un tensor no llega del fichero, la salida sale NaN y se ve
    r = XeironReader(xeiron, verify_sha256=False)
    faltan = [n for n, _ in m.named_parameters() if not r.has_tensor(n)]
    r.close()
    if faltan:
        sys.exit(f"[ERROR] faltan {len(faltan)} tensores de vision en {xeiron}: {faltan[:3]}")
    m = m.to("cuda")
    cargar_modelo(m, xeiron, device="cuda", verify_sha=False)
    return m.eval()


def _ficheros(carpeta: str) -> list:
    fs = sorted(p for p in Path(carpeta).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not fs:
        sys.exit(f"[ERROR] sin imagenes en {carpeta}")
    return fs


def pasar(m, proc, fichero, lado: int, tipo=torch.bfloat16) -> torch.Tensor:
    from PIL import Image
    im = Image.open(fichero).convert("RGB").resize((lado, lado), Image.BICUBIC)
    r = proc(images=[im], return_tensors="pt")
    with torch.no_grad():
        h = m.visual(r["pixel_values"].to("cuda", tipo), grid_thw=r["image_grid_thw"].to("cuda")).last_hidden_state
        return m.visual.head["projection"](m.visual.adapter(h))


def _procesador(base: str):
    from transformers import AutoImageProcessor
    return AutoImageProcessor.from_pretrained(base)


def capturar(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m, proc = cargar_bf16(a.base), _procesador(a.base)
    obj = {}
    for i in range(len(m.visual.layers)):
        for mod, g in (("attn.q_proj", "attn_in"), ("attn.proj", "attn_out_in"), ("mlp.fc1", "ffn_in"), ("mlp.fc2", "ffn_hid_in")):
            obj[f"visual.layers.{i}.{mod}"] = (f"visual.layers.{i}", g)
    for mod, fich, g in (("adapter.fc1", "visual.adapter", "fc1_in"), ("adapter.fc2", "visual.adapter", "fc2_in"),
                         ("head.projection", "visual.head", "projection_in")):
        obj[f"visual.{mod}"] = (fich, g)
    mods = dict(m.named_modules())
    fs = _ficheros(a.imagenes)
    fichs = list(dict.fromkeys(f for f, _ in obj.values()))
    for ini in range(0, len(fichs), a.tanda):          # por tandas: las H de todos los bloques a la vez (~17 GB) no caben en la GPU
        tanda = set(fichs[ini:ini + a.tanda])
        nombres = [n for n, (f, _) in obj.items() if f in tanda]
        acc, cnt = {}, {}

        def gancho(nombre):
            def _h(_m, args):
                x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
                h = x.T @ x
                acc[nombre] = acc[nombre] + h if nombre in acc else h
                cnt[nombre] = cnt.get(nombre, 0) + x.shape[0]
            return _h
        hooks = [mods[n].register_forward_pre_hook(gancho(n)) for n in nombres]
        for f in fs:
            pasar(m, proc, f, a.lado)
        for h in hooks:
            h.remove()
        por: dict = {}
        for n in nombres:
            fich, g = obj[n]
            H = acc.pop(n) / cnt[n]
            if not torch.isfinite(H).all():
                sys.exit(f"[ERROR] H no finita en {n}")
            por.setdefault(fich, {})[g] = {"H": H.cpu()}
            del H
        for fich, grupos in por.items():
            torch.save({"grupos": grupos, "meta": {"imagenes": len(fs), "lado": a.lado, "base": a.base}}, out / f"{fich}.pt")
        torch.cuda.empty_cache()
        print(f"[{min(ini + a.tanda, len(fichs))}/{len(fichs)}] bloques con H", flush=True)
    print(f"[OK] {len(fichs)} ficheros de H en {out}")


def evaluar(a) -> None:
    fs = _ficheros(a.imagenes)
    proc = _procesador(a.base)
    m = cargar_bf16(a.base)
    # La referencia es fp32: el propio original en bf16 ya se aleja ~11 dB de ella (coseno 0,981), y es el techo de lo forjado.
    en_bf16 = [pasar(m, proc, f, a.lado).float().cpu() for f in fs]
    m.float()
    ref = [pasar(m, proc, f, a.lado, torch.float32).float().cpu() for f in fs]
    del m
    torch.cuda.empty_cache()
    res = {}
    for x in [None] + a.xeiron:                        # None = el original en bf16
        m = cargar_xeiron(a.base, x) if x else None
        s, c = [], []
        for f, r in zip(fs, ref):
            q = pasar(m, proc, f, a.lado).float().cpu() if x else en_bf16[len(s)]
            s.append(10 * math.log10(r.double().pow(2).sum().item() / max((r - q).double().pow(2).sum().item(), 1e-30)))
            c.append(torch.nn.functional.cosine_similarity(r, q, dim=-1).mean().item())
        por_tipo = {t: sum(v for v, f in zip(s, fs) if f.name.startswith(t)) / max(1, sum(f.name.startswith(t) for f in fs))
                    for t in ("render", "texto")}
        nombre = Path(x).name if x else "original-bf16"
        res[nombre] = {"sqnr_medio_db": sum(s) / len(s), "sqnr_min_db": min(s), "coseno_medio": sum(c) / len(c),
                             "sqnr_por_tipo_db": por_tipo, "imagenes": len(fs), "bytes": Path(x).stat().st_size if x else None}
        print(nombre, json.dumps(res[nombre]), flush=True)
        del m
        torch.cuda.empty_cache()
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="modo", required=True)
    x = sp.add_parser("extraer")
    x.add_argument("--src", required=True)
    x.add_argument("--dst", required=True)
    c = sp.add_parser("capturar")
    c.add_argument("--out", required=True)
    c.add_argument("--tanda", type=int, default=10)
    e = sp.add_parser("evaluar")
    e.add_argument("--xeiron", nargs="+", required=True)
    e.add_argument("--json-out", default=None)
    for p in (c, e):
        p.add_argument("--base", required=True)
        p.add_argument("--imagenes", required=True)
        p.add_argument("--lado", type=int, default=560, help="multiplo de 28")
    a = ap.parse_args()
    {"extraer": extraer, "capturar": capturar, "evaluar": evaluar}[a.modo](a)


if __name__ == "__main__":
    main()
