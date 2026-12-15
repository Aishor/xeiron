# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Perplexidad de un .xeiron con la MISMA metodologia que `llama-perplexity` (para compararla con un GGUF sobre el mismo texto):
ventanas contiguas de n tokens desde el principio del fichero; en cada una solo se puntuan las predicciones de la segunda mitad
(la primera mitad es contexto). Asi el numero es directamente comparable con `llama-perplexity -f texto -c n --chunks N`.
Uso: python ppl_estilo_llama.py --xeiron X.xeiron --texto tu_texto.txt [--ctx 1024] [--chunks 40]
                                [--json-out r.json]"""
import sys, math, argparse, json, time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "nucleo" / "transformer" / "tools"))
from generate_qwen_xeiron import cargar_modelo_xeiron

ap = argparse.ArgumentParser()
ap.add_argument("--xeiron", default=None)
ap.add_argument("--denso", default=None, help="evalua el modelo denso bf16 de este directorio (referencia)")
ap.add_argument("--base", default="models/Qwen3.8-27B-text")
ap.add_argument("--texto", default="tu_texto.txt")
ap.add_argument("--ctx", type=int, default=1024)
ap.add_argument("--chunks", type=int, default=40)
ap.add_argument("--json-out", default=None)
a = ap.parse_args()

if a.denso:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / a.denso))
    m = AutoModelForCausalLM.from_pretrained(str(ROOT / a.denso), dtype=torch.bfloat16).cuda().eval()
else:
    tok, m = cargar_modelo_xeiron(str(ROOT / a.xeiron), str(ROOT / a.base), device="cuda")
ids = tok(open(ROOT / a.texto, encoding="utf-8").read(), add_special_tokens=False).input_ids
n_chunks = min(a.chunks, len(ids) // a.ctx)
print(f"{len(ids)} tokens en el texto; {n_chunks} ventanas de {a.ctx}", flush=True)
nll, n, t0 = 0.0, 0, time.perf_counter()
por_ventana = []
with torch.no_grad():
    for c in range(n_chunks):
        x = torch.tensor([ids[c * a.ctx:(c + 1) * a.ctx]], device="cuda")
        lg = m(x, use_cache=False).logits[0].float()
        mitad = a.ctx // 2
        lp = F.log_softmax(lg[mitad:-1], -1)
        _v = -lp.gather(1, x[0, mitad + 1:, None]).sum().item()
        nll += _v
        por_ventana.append(_v / lp.shape[0])
        n += lp.shape[0]
        del lg, lp
        if (c + 1) % 5 == 0:
            print(f"  ventana {c + 1}/{n_chunks}  PPL acumulada {math.exp(nll / n):.4f}", flush=True)
ppl = math.exp(nll / n)
print(f"\nPPL = {ppl:.4f} sobre {n} tokens puntuados ({time.perf_counter() - t0:.0f} s)")
if a.json_out:
    Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"xeiron": a.xeiron or a.denso, "ctx": a.ctx, "ventanas": n_chunks, "tokens_puntuados": n, "ppl": ppl, "nll_por_ventana": por_ventana,
               "tamano_gb": ((ROOT / a.xeiron).stat().st_size / 1e9) if a.xeiron else None}, open(a.json_out, "w"), indent=1)
