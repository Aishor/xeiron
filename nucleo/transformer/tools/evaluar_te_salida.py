# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
evaluar_te_salida.py
===============================================================================
Evalua un text encoder LLM (.xeiron) con LA SALIDA QUE CONSUME EL PIPELINE DE IMAGEN, no con last_hidden_state:

  --pipeline z_image : plantilla de chat de Qwen3 con enable_thinking=True; salida = hidden_states[-2] (todos los tokens reales)
  --pipeline krea2   : plantilla de sistema de Krea2; salida = 12 capas apiladas hidden_states[2,5,...,35] sin los 34 tokens de prefijo
                       (position_ids acumulados; sin padding, que no consume posiciones)

Dos procesos (cargar el denso y el .xeiron en el mismo proceso dio NaN por reutilizacion de memoria CUDA):
  1) referencia:  python -m nucleo.transformer.tools.evaluar_te_salida --base DIR --prompts F --ref-out ref.pt
  2) .xeiron:      python -m nucleo.transformer.tools.evaluar_te_salida --base DIR --prompts F --ref-out ref.pt --xeiron X.xeiron --json-out r.json

Metricas (por prompt y agregadas): SQNR de la salida (dB), coseno medio, y el mismo SQNR EXCLUYENDO el primer token (en un LLM el
primer token concentra activaciones masivas y domina la norma). Se informa tambien la perplejidad no: no es la salida consumida.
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

_KREA_PREFIX = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
                "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n")
_KREA_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
_KREA_CAPAS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
_KREA_PREFIJO_TOK = 34


def _rms_peso_z_image():
    """Peso de la RMSNorm que Z-Image aplica a cada token del encoder (cap_embedder.0) antes de proyectarlo; (D,) o None."""
    import json as _j
    from safetensors import safe_open
    d = _ROOT / "models" / "Z-Image-Turbo" / "transformer"
    try:
        f = _j.loads((d / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]["cap_embedder.0.weight"]
        with safe_open(str(d / f), "pt") as h:
            return h.get_tensor("cap_embedder.0.weight").float()
    except Exception:
        return None


def _rmsnorm(x, w, eps=1e-5):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


def _entradas(tok, prompt: str, pipeline: str, device):
    if pipeline == "z_image":
        txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                      enable_thinking=True)
        ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids
    else:
        ids = tok(_KREA_PREFIX + prompt, return_tensors="pt", add_special_tokens=False).input_ids
        suf = tok(_KREA_SUFFIX, return_tensors="pt", add_special_tokens=False).input_ids
        ids = torch.cat([ids, suf], dim=1)
    return ids.to(device)


@torch.no_grad()
def _salida(modelo, ids, pipeline: str):
    base = modelo.model if hasattr(modelo, "model") and hasattr(modelo.model, "layers") else modelo
    hs = base(input_ids=ids, output_hidden_states=True).hidden_states
    if pipeline == "z_image":
        return hs[-2][0].float().cpu()
    ap = torch.stack([hs[i][0] for i in _KREA_CAPAS], dim=1)[_KREA_PREFIJO_TOK:]   # (T, 12, D)
    return ap.float().cpu()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="directorio del LLM denso (tokenizer y referencia)")
    ap.add_argument("--pipeline", choices=["z_image", "krea2"], default="z_image")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ref-out", required=True)
    ap.add_argument("--xeiron", default=None)
    ap.add_argument("--gguf", default=None, help="evalua un GGUF con el puente propio (generate_qwen_gguf.cargar_modelo_gguf)")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--fusion", action="store_true", help="kernels fusionados de fusion_qwen3_te.py")
    args = ap.parse_args()
    if args.fusion:
        from nucleo.transformer import fusion_qwen3_te
        fusion_qwen3_te.activar(forzar=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = [l.strip() for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        prompts = prompts[:args.limit]
    tok = AutoTokenizer.from_pretrained(args.base)

    if args.xeiron is None and args.gguf is None:
        m = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16).cuda().eval()
        refs = [_salida(m, _entradas(tok, p, args.pipeline, "cuda"), args.pipeline).to(torch.bfloat16) for p in prompts]
        Path(args.ref_out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"pipeline": args.pipeline, "prompts": prompts, "refs": refs}, args.ref_out)
        print(f"[OK] referencia de {len(refs)} prompts -> {args.ref_out}")
        return

    from nucleo.transformer.tools.generate_qwen_xeiron import cargar_modelo_xeiron
    sys.path.insert(0, str(Path(__file__).resolve().parent))   # generate_qwen_gguf importa generate_qwen_xeiron por nombre suelto
    from nucleo.transformer.tools.generate_qwen_gguf import cargar_modelo_gguf
    args.xeiron = args.xeiron or args.gguf
    r = torch.load(args.ref_out, weights_only=False)
    assert r["pipeline"] == args.pipeline and r["prompts"] == prompts, "la referencia no corresponde a estos prompts/pipeline"
    _, m = (cargar_modelo_gguf(args.gguf, args.base, device="cuda") if args.gguf else cargar_modelo_xeiron(args.xeiron, args.base, device="cuda"))
    dev = next(p for p in m.parameters() if p.device.type == "cuda").device
    filas, e_ref, e_err, e_ref1, e_err1 = [], 0.0, 0.0, 0.0, 0.0
    w_rms = _rms_peso_z_image() if args.pipeline == "z_image" else None
    for p, ref in zip(prompts, r["refs"]):
        q = _salida(m, _entradas(tok, p, args.pipeline, dev), args.pipeline)
        ref = ref.float()
        err = (ref - q).pow(2).sum().item()
        nr = ref.pow(2).sum().item()
        nr1 = ref[1:].pow(2).sum().item()
        err1 = (ref[1:] - q[1:]).pow(2).sum().item()
        cos = torch.nn.functional.cosine_similarity(ref.reshape(ref.shape[0], -1), q.reshape(q.shape[0], -1), dim=-1).mean().item()
        extra = {}
        if args.pipeline == "z_image":     # error por token DESPUES de la RMSNorm del DiT (solo importa la direccion de cada token)
            rr, qq = _rmsnorm(ref, w_rms), _rmsnorm(q, w_rms)
            et = (rr - qq).pow(2).sum(-1) / rr.pow(2).sum(-1)
            extra = {"sqnr_tok_db": -10 * math.log10(et.mean().item()), "sqnr_tok_sin0_db": -10 * math.log10(et[1:].mean().item()),
                     "sqnr_tok_p5_db": -10 * math.log10(et.quantile(0.95).item())}
        filas.append({**extra, "sqnr_db": 10 * math.log10(nr / max(err, 1e-30)), "sqnr_sin_tok0_db": 10 * math.log10(nr1 / max(err1, 1e-30)),
                      "cos": cos})
        e_ref += nr; e_err += err; e_ref1 += nr1; e_err1 += err1
    n = len(filas)
    res = {"xeiron": args.xeiron, "pipeline": args.pipeline, "n_prompts": n,
           "tamano_gb": Path(args.xeiron).stat().st_size / 1e9,
           "sqnr_medio_db": sum(f["sqnr_db"] for f in filas) / n,
           "sqnr_sin_tok0_medio_db": sum(f["sqnr_sin_tok0_db"] for f in filas) / n,
           "sqnr_agregado_db": 10 * math.log10(e_ref / max(e_err, 1e-30)),
           "sqnr_sin_tok0_agregado_db": 10 * math.log10(e_ref1 / max(e_err1, 1e-30)),
           "cos_medio": sum(f["cos"] for f in filas) / n,
           "sqnr_min_db": min(f["sqnr_db"] for f in filas)}
    if "sqnr_tok_db" in filas[0]:
        res["sqnr_tok_db"] = sum(f["sqnr_tok_db"] for f in filas) / n
        res["sqnr_tok_sin0_db"] = sum(f["sqnr_tok_sin0_db"] for f in filas) / n
        res["sqnr_tok_p5_db"] = sum(f["sqnr_tok_p5_db"] for f in filas) / n
    print(json.dumps(res, indent=1))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps({"resumen": res, "prompts": filas}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
