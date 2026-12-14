# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
embeds_krea2_te_xeiron.py
===============================================================================
Genera embeddings de Krea2 con un codificador .xeiron en el MISMO formato que los de `precompute_embeddings.py` (prompt_embeds
(1, 1024, 12, 2560) + prompt_embeds_mask), para poder pasarlos a batch_tribunal.py --embeds-dir y generar con el mismo DiT que con el
codificador bf16. Parte de los embeddings bf16 ya guardados: copia cada fichero y sustituye solo las posiciones reales (mascara)
por la salida del .xeiron (12 capas apiladas, sin los 34 tokens de prefijo; igual que evaluar_te_salida --pipeline krea2).
Comprueba por prompt que el resultado se parece al bf16 (SQNR minimo) para no escribir embeddings desalineados.
===============================================================================
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xeiron", default=None)
    ap.add_argument("--desde-ref", default=None, help="en vez de un .xeiron, usa la referencia bf16 propia (ref .pt de evaluar_te_salida --pipeline krea2)")
    ap.add_argument("--base", required=True, help="directorio solo-texto con tokenizer/config (models/Krea2-TextEncoder-text)")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--src-embeds", required=True, help="embeddings bf16 de partida")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tok-err-max", type=float, default=0.05,
                    help="comprobacion de alineacion: mediana del error relativo por token frente al bf16 guardado (la SQNR global no sirve: 1-3 tokens "
                         "con activaciones masivas difieren entre implementaciones bf16 y dominan el error)")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from nucleo.transformer.tools.evaluar_te_salida import _entradas, _salida
    from nucleo.transformer.tools.generate_qwen_xeiron import cargar_modelo_xeiron

    prompts = [l.strip() for l in Path(a.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        prompts = prompts[:a.limit]
    src = Path(a.src_embeds)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if bool(a.xeiron) == bool(a.desde_ref):
        sys.exit("[ERROR] indica exactamente uno de --xeiron o --desde-ref")
    if a.desde_ref:
        refs = torch.load(a.desde_ref, weights_only=False)["refs"]
    else:
        tok = AutoTokenizer.from_pretrained(a.base)
        _, m = cargar_modelo_xeiron(a.xeiron, a.base, device="cuda")
        dev = next(p for p in m.parameters() if p.device.type == "cuda").device
    sq = []
    for i, p in enumerate(prompts, start=1):
        cand = sorted(src.glob(f"prompt_{i:03d}_*_embeds.pt"))
        if not cand:
            sys.exit(f"[ERROR] falta el embedding bf16 del prompt {i} en {src}")
        d = torch.load(cand[0], map_location="cpu", weights_only=False)
        emb, mask = d["prompt_embeds"], d["prompt_embeds_mask"][0]
        idx = mask.nonzero().flatten()
        q = refs[i - 1].float() if a.desde_ref else _salida(m, _entradas(tok, p, "krea2", dev), "krea2")   # (T, 12, D) float
        if q.shape[0] != idx.numel():
            sys.exit(f"[ERROR] prompt {i}: {q.shape[0]} tokens del .xeiron frente a {idx.numel()} de la mascara")
        r = emb[0, idx].float()
        s = 10 * math.log10(r.pow(2).sum().item() / max((r - q).pow(2).sum().item(), 1e-30))
        rel = ((r - q).pow(2).sum((1, 2)) / r.pow(2).sum((1, 2)).clamp(min=1e-30))
        med = rel.median().item()
        if med > a.tok_err_max:
            sys.exit(f"[ERROR] prompt {i}: mediana de error relativo por token {med:.3f} (max {a.tok_err_max}): embeddings desalineados, no se escribe")
        sq.append(s)
        nuevo = emb.clone()
        nuevo[0, idx] = q.to(emb.dtype)
        d["prompt_embeds"] = nuevo
        torch.save(d, out / cand[0].name)
        print(f"[{i:3d}/{len(prompts)}] {cand[0].name[:40]:40s} SQNR global {s:5.2f} dB | err/token mediana {med:.4f}", flush=True)
    print(f"[OK] {len(sq)} embeddings en {out} | SQNR medio {sum(sq)/len(sq):.2f} dB, min {min(sq):.2f}")


if __name__ == "__main__":
    main()
