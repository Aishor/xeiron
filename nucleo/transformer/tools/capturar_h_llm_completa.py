# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
capturar_h_llm_completa.py
===============================================================================
Captura la H COMPLETA (K x K) = E[x x^T] de la entrada de cada grupo lineal de un LLM denso (bf16) para el codificador GPTQ por
planos (`compiler.py --gptq-h-dir`, codec_afinado.transmutar_gptq_polar). Es el equivalente para LLM de
capturar_activaciones_z_image.py --por-bloque: un fichero `model.layers.N.pt` por capa con
    {"grupos": {"attn_in": {"H": (K,K)}, "attn_out_in": ..., "ffn_in": ..., "ffn_hid_in": ...}, "meta": {...}}
La H es de la entrada SIN rotar; el codificador aplica el Hadamard por su cuenta (--gptq-hadamard).

Usa el modelo denso bf16 (cabe en 16 GB). Se procesan `--capas-por-pasada` capas por pasada y se corta el forward justo despues
de la ultima capa de la pasada. Cada prompt se envuelve con la plantilla de chat con la que el pipeline de imagen consume el LLM.

Uso:
    python -m nucleo.transformer.tools.capturar_h_llm_completa --base models/Qwen3-4B \
        --prompts models-work/custom_prompts/prompts-z-image-calib32.txt [--prompts otro.txt ...] \
        [--excluir validacion.txt] --out models-work/calibracion/H_qwen3_4b_te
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

# grupo de entrada -> modulo que lo representa (q/k/v comparten entrada; gate/up tambien)
GRUPOS = {"attn_in": "self_attn.q_proj", "attn_out_in": "self_attn.o_proj", "ffn_in": "mlp.gate_proj", "ffn_hid_in": "mlp.down_proj"}


class _Corte(Exception):
    pass


def _leer_lineas(ficheros, excluir: set[str]) -> list[str]:
    vistos, salida = set(), []
    for f in ficheros:
        for l in Path(f).read_text(encoding="utf-8").splitlines():
            l = l.strip()
            if l and l not in excluir and l not in vistos:
                vistos.add(l)
                salida.append(l)
    return salida


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="directorio del LLM denso (safetensors + tokenizer)")
    ap.add_argument("--prompts", action="append", default=[], help="fichero con un prompt por linea (se envuelve con la plantilla de chat); repetible")
    ap.add_argument("--texto", action="append", default=[], help="fichero de TEXTO CONTINUO (sin plantilla): se trocea en ventanas de --ventana tokens; repetible")
    ap.add_argument("--ventana", type=int, default=1024, help="tokens por ventana de --texto")
    ap.add_argument("--max-ventanas", type=int, default=0, help="tope de ventanas de --texto (0 = todas)")
    ap.add_argument("--excluir", action="append", default=[], help="fichero cuyas lineas se excluyen (validacion); repetible")
    ap.add_argument("--out", required=True, help="directorio de salida (un .pt por capa)")
    ap.add_argument("--capas-por-pasada", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--sin-plantilla", action="store_true", help="no envolver con la plantilla de chat")
    ap.add_argument("--plantilla", choices=["chat", "krea2"], default="chat",
                    help="chat: plantilla de chat de Qwen3 (Z-Image); krea2: prefijo/sufijo de sistema de Krea2, los mismos de evaluar_te_salida --pipeline krea2")
    ap.add_argument("--pesar-tokens", choices=["ninguno", "rms", "sin_tok0"], default="ninguno",
                    help="rms: cada token pesa 1/rms(hidden_states[-2] del token)^2 (el DiT normaliza cada token con RMSNorm: el error de un token de "
                         "norma enorme, como el primero, casi no cuenta); sin_tok0: se descarta solo el primer token de cada prompt")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.base)
    excl = set()
    for f in args.excluir:
        excl |= {l.strip() for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()}
    lineas = _leer_lineas(args.prompts, excl)

    def _formato(p: str) -> str:
        if args.sin_plantilla:
            return p
        if args.plantilla == "krea2":
            from nucleo.transformer.tools.evaluar_te_salida import _KREA_PREFIX, _KREA_SUFFIX
            return _KREA_PREFIX + p + _KREA_SUFFIX
        msgs = [{"role": "user", "content": p}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    secuencias = [tok(_formato(p), return_tensors="pt", add_special_tokens=False).input_ids[:, : args.max_tokens] for p in lineas]
    n_prompts_seq = len(secuencias)
    if args.texto:
        ids_t = []
        for f in args.texto:
            ids_t.append(tok(Path(f).read_text(encoding="utf-8", errors="ignore"), return_tensors="pt", add_special_tokens=False).input_ids[0])
        todo = torch.cat(ids_t)
        n_v = todo.numel() // args.ventana
        if args.max_ventanas:
            n_v = min(n_v, args.max_ventanas)
        for i in range(n_v):
            secuencias.append(todo[i * args.ventana:(i + 1) * args.ventana].unsqueeze(0))
        print(f"[*] texto continuo: {todo.numel()} tokens -> {n_v} ventanas de {args.ventana}")
    n_tok = sum(s.shape[1] for s in secuencias)
    print(f"[*] {len(lineas)} prompts ({len(excl)} lineas excluidas) + {len(secuencias) - n_prompts_seq} ventanas de texto, {n_tok} tokens")

    modelo = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16).cuda().eval()
    capas = modelo.model.layers
    n_capas = len(capas)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = next(modelo.parameters()).device

    pesos_tok = [None] * len(secuencias)
    if args.pesar_tokens != "ninguno":
        cap = {}

        def _h34(mod, inp, out):
            cap["h"] = (out[0] if isinstance(out, tuple) else out).detach()
            raise _Corte()

        for j, sq in enumerate(secuencias):
            if args.pesar_tokens == "sin_tok0":
                w = torch.ones(sq.shape[1])
                w[0] = 0.0
            else:
                hk = capas[34].register_forward_hook(_h34)
                with torch.no_grad():
                    try:
                        modelo(input_ids=sq.to(modelo.device), use_cache=False)
                    except _Corte:
                        pass
                hk.remove()
                w = 1.0 / cap["h"][0].float().pow(2).mean(-1).clamp(min=1e-12).cpu()
            pesos_tok[j] = w
        media = torch.cat(pesos_tok).mean()
        pesos_tok = [w / media for w in pesos_tok]          # escala global arbitraria: media 1
        print(f"[*] pesos por token ({args.pesar_tokens}): min {min(float(w.min()) for w in pesos_tok):.3g} "
              f"max {max(float(w.max()) for w in pesos_tok):.3g}")
    actual = {"w": None}

    pendientes = [i for i in range(n_capas) if not (out / f"model.layers.{i}.pt").exists()]
    print(f"[*] {n_capas} capas; {len(pendientes)} por capturar")
    t0 = time.time()
    for a in range(0, len(pendientes), args.capas_por_pasada):
        grupo_capas = pendientes[a:a + args.capas_por_pasada]
        ultima = grupo_capas[-1]
        gram: dict[tuple[int, str], torch.Tensor] = {}
        cuenta: dict[tuple[int, str], int] = {}
        hooks = []

        def _hook(i: int, g: str):
            def fn(mod, inputs):
                x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                sw = None
                if actual["w"] is not None:
                    sw = actual["w"].to(x.device).sqrt().unsqueeze(1)
                k = (i, g)
                if k not in gram:
                    gram[k] = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float32, device=x.device)
                    cuenta[k] = 0
                for r in range(0, x.shape[0], 1024):
                    xg = x[r:r + 1024].float()
                    if sw is not None:
                        xg = xg * sw[r:r + 1024]
                    gram[k].addmm_(xg.T, xg)
                cuenta[k] += x.shape[0] if sw is None else float(actual["w"].sum())
                if i == ultima and g == "ffn_hid_in":
                    raise _Corte()
            return fn

        for i in grupo_capas:
            mods = dict(capas[i].named_modules())
            for g, suf in GRUPOS.items():
                hooks.append(mods[suf].register_forward_pre_hook(_hook(i, g)))
        with torch.no_grad():
            for j, s in enumerate(secuencias):
                actual["w"] = pesos_tok[j]
                try:
                    modelo(input_ids=s.to(dev), use_cache=False)
                except _Corte:
                    pass
        for h in hooks:
            h.remove()
        for i in grupo_capas:
            datos = {g: {"H": (gram[(i, g)] / cuenta[(i, g)]).cpu(), "n": cuenta[(i, g)]} for g in GRUPOS}
            torch.save({"grupos": datos, "meta": {"capa": i, "tokens": n_tok, "prompts": len(lineas), "base": args.base}},
                       out / f"model.layers.{i}.pt")
        del gram
        torch.cuda.empty_cache()
        print(f"    capas {grupo_capas[0]}..{ultima} listas ({time.time() - t0:.0f} s)", flush=True)
    print(f"[OK] H completa en {out}")


if __name__ == "__main__":
    main()
