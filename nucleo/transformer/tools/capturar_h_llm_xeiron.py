# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
capturar_h_llm_xeiron.py
===============================================================================
Captura, usando un LLM .xeiron como PROVEEDOR de activaciones (el bf16 del 27B, 54 GB, no cabe en 16 GB), la entrada de las proyecciones de las capas elegidas:

  --modo calib : H completa (K x K) = E[x x^T] por grupo de entrada (la que usa el GPTQ por planos), un fichero `model.layers.N.pt` por capa
  --modo valid : muestras de la entrada (n filas, fp16) por grupo, para MEDIR el error de salida en tokens que no se usaron al calibrar

Grupos (Qwen3.5/3.8 hibrido: atencion lineal GDN en 48 capas y atencion completa en 16; MLP en todas). Entradas compartidas:
  attn_in      : linear_attn.in_proj_qkv (= in_proj_z, a, b)  |  self_attn.q_proj (= k_proj, v_proj)
  attn_out_in  : linear_attn.out_proj                          |  self_attn.o_proj
  ffn_in       : mlp.gate_proj (= up_proj)
  ffn_hid_in   : mlp.down_proj
La entrada se captura ANTES de la rotacion de Hadamard del modulo (el GPTQ aplica la suya). El forward se corta justo despues de la ultima capa de la pasada.

    python -m nucleo.transformer.tools.capturar_h_llm_xeiron --xeiron X.xeiron --base DIR --modo calib --texto A.txt --capas 1,3,20,31 \
        --capas-por-pasada 2 --ventanas 120 --out models-work/calibracion/q27/H_calib
===============================================================================
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[3]
for p in (str(_ROOT), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

REPRESENTANTES = {
    "attn_in": ("linear_attn.in_proj_qkv", "self_attn.q_proj"),
    "attn_out_in": ("linear_attn.out_proj", "self_attn.o_proj"),
    "ffn_in": ("mlp.gate_proj",),
    "ffn_hid_in": ("mlp.down_proj",),
}


class _Corte(Exception):
    pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xeiron", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--modo", choices=["calib", "valid"], required=True)
    ap.add_argument("--texto", action="append", required=True)
    ap.add_argument("--ventana", type=int, default=1024)
    ap.add_argument("--ventanas", type=int, default=100, help="numero de ventanas a usar")
    ap.add_argument("--offset-ventanas", type=int, default=0)
    ap.add_argument("--capas", required=True, help="lista de capas separadas por comas")
    ap.add_argument("--capas-por-pasada", type=int, default=2)
    ap.add_argument("--filas-valid", type=int, default=4096)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from nucleo.transformer.tools.generate_qwen_xeiron import cargar_modelo_xeiron
    from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar
    tok, m = cargar_modelo_xeiron(a.xeiron, a.base, device="cuda")
    base = m.model if hasattr(m, "model") else m
    ids_t = torch.cat([tok(Path(f).read_text(encoding="utf-8", errors="ignore"), return_tensors="pt", add_special_tokens=False).input_ids[0]
                       for f in a.texto])
    n_v = min(a.ventanas, ids_t.numel() // a.ventana - a.offset_ventanas)
    ventanas = [ids_t[(a.offset_ventanas + i) * a.ventana:(a.offset_ventanas + i + 1) * a.ventana].unsqueeze(0).cuda() for i in range(n_v)]
    print(f"[*] {ids_t.numel()} tokens de texto -> {n_v} ventanas de {a.ventana} (offset {a.offset_ventanas})")
    mods = {n: mod for n, mod in m.named_modules() if isinstance(mod, LinearCliffordPolar)}
    capas = [int(x) for x in a.capas.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pend = [c for c in capas if not (out / f"model.layers.{c}.pt").exists()]
    print(f"[*] capas {capas}; por capturar: {pend}")
    gen = torch.Generator("cpu").manual_seed(0)
    t0 = time.time()
    for i0 in range(0, len(pend), a.capas_por_pasada):
        grupo = pend[i0:i0 + a.capas_por_pasada]
        ultima = max(grupo)
        acum: dict = {}
        cuenta: dict = {}
        hooks = []

        def _hook(c: int, g: str, ultimo_grupo: bool):
            def fn(mod, inputs):
                x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                k = (c, g)
                if a.modo == "calib":
                    if k not in acum:
                        acum[k] = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float32, device=x.device)
                        cuenta[k] = 0
                    for r in range(0, x.shape[0], 1024):
                        xg = x[r:r + 1024].float()
                        acum[k].addmm_(xg.T, xg)
                    cuenta[k] += x.shape[0]
                else:
                    sel = torch.randperm(x.shape[0], generator=gen)[:max(1, a.filas_valid // n_v)].to(x.device)
                    acum.setdefault(k, []).append(x[sel].to(torch.float16).cpu())
                if ultimo_grupo and c == ultima:
                    raise _Corte()
            return fn

        for c in grupo:
            for g, sufijos in REPRESENTANTES.items():
                nombre = next((f"model.layers.{c}.{s}" for s in sufijos if f"model.layers.{c}.{s}" in mods), None)
                if nombre is None:
                    raise RuntimeError(f"capa {c}: ninguna de {sufijos} es un LinearCliffordPolar del .xeiron")
                hooks.append(mods[nombre].register_forward_pre_hook(_hook(c, g, g == "ffn_hid_in")))
        with torch.no_grad():
            for w in ventanas:
                try:
                    base(input_ids=w, use_cache=False)
                except _Corte:
                    pass
        for h in hooks:
            h.remove()
        for c in grupo:
            if a.modo == "calib":
                datos = {g: {"H": (acum[(c, g)] / cuenta[(c, g)]).cpu(), "n": cuenta[(c, g)]} for g in REPRESENTANTES}
            else:
                datos = {g: {"X": torch.cat(acum[(c, g)], 0)} for g in REPRESENTANTES}
            torch.save({"grupos": datos, "meta": {"capa": c, "modo": a.modo, "ventanas": n_v, "offset": a.offset_ventanas}}, out / f"model.layers.{c}.pt")
        acum.clear()
        torch.cuda.empty_cache()
        print(f"    capas {grupo} listas ({time.time() - t0:.0f} s)", flush=True)
    print(f"[OK] {a.modo} en {out}")


if __name__ == "__main__":
    main()
