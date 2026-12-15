# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
validar_krea2_te_xeiron.py
===============================================================================
Validacion real (no sintetica): compara el last_hidden_state que produce el
.xeiron del text-encoder de Krea-2-Turbo, inyectado via dequantizer.cargar_modelo,
contra el modelo denso BF16 original, sobre prompts REALES de imagen (los mismos
que usa Krea2 en produccion) -- no ruido inyectado, no un solo prompt de sonda.

A diferencia de sc_measure_qwen_llm.py (que inyecta ruido controlado para medir
sensibilidad POR TENSOR), este script mide la fidelidad AGREGADA del .xeiron ya
forjado, exactamente como lo veria el transformer de difusion de Krea2-Turbo
al consumir estos embeddings como condicionamiento.

Uso:
    python validar_krea2_te_xeiron.py \
        --model-dir models/Krea2-TextEncoder-text \
        --xeiron-path models-export/krea2_qwen_te/krea2_qwen_te_vbr_4b.xeiron \
        --prompts-file models-work/custom_prompts/prompts-krea2-turbo.txt \
        --limit 10
"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--xeiron-path", default=None,
                     help="Si se omite, modo 'referencia': captura y guarda el hidden_state denso en --ref-out y termina.")
    ap.add_argument("--ref-out", default=None, help="Ruta .pt donde guardar/leer las referencias densas")
    ap.add_argument("--prompts-file", required=True)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--json-out", default=None, help="Ruta para guardar resumen + por-prompt en JSON")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from transformers import AutoModel, AutoTokenizer, AutoConfig

    lineas = [l.strip() for l in open(args.prompts_file, "r", encoding="utf-8") if l.strip()][:args.limit]
    print(f"[*] {len(lineas)} prompts reales de {args.prompts_file}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)

    if args.xeiron_path is None:
        # MODO REFERENCIA: proceso aislado, solo el denso. Necesario porque cargar
        # el denso y el .xeiron en el MISMO proceso Python produce NaN en el .xeiron
        # tras liberar la VRAM del denso (reutilizacion de memoria CUDA recien
        # liberada) -- verificado: cada modelo por separado, en su propio proceso,
        # no da NaN nunca; solo aparece en la carga secuencial dentro del mismo
        # proceso. Mismo tipo de bug de memoria ya visto hoy (to_empty), causa
        # distinta -- aqui se evita por completo aislando en procesos separados.
        print(f"[*] Modo REFERENCIA. Cargando modelo denso desde: {args.model_dir}")
        modelo_denso = AutoModel.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16).to(args.device)
        modelo_denso.eval()
        referencias = []
        with torch.no_grad():
            for p in lineas:
                inputs = tokenizer(p, return_tensors="pt", truncation=True, max_length=args.max_length).to("cpu")
                out = modelo_denso(**{k: v.to(args.device) for k, v in inputs.items()}).last_hidden_state.detach().float().cpu()
                referencias.append({"input_ids": inputs["input_ids"], "attention_mask": inputs.get("attention_mask"), "hidden_state": out})
        torch.save({"prompts": lineas, "referencias": referencias}, args.ref_out)
        print(f"[OK] Referencias guardadas en: {args.ref_out}")
        return

    # MODO XEIRON: proceso aislado, solo el .xeiron, lee las referencias ya guardadas.
    # CRITICO: usar AutoModelForCausalLM, NO AutoModel. El .xeiron guarda las claves
    # con prefijo "model." (convencion de *ForCausalLM, que tiene un submodulo real
    # ".model"). AutoModel da el Qwen3Model "pelado" (embed_tokens/layers.N SIN
    # prefijo "model."), asi que dequantizer.cargar_modelo() no encuentra NINGUNA
    # clave (getattr-chain y named_modules() fallan en silencio para todo el
    # arbol), dejando el modelo entero en los valores por defecto que accelerate
    # materializa (cero, sin crashear) -- produce last_hidden_state = 0.0 exacto
    # en todas las posiciones, un bug real de este script, no de la cuantizacion.
    from transformers import AutoModelForCausalLM
    from accelerate import init_empty_weights
    config = AutoConfig.from_pretrained(args.model_dir)
    with init_empty_weights():
        modelo_xeiron_causal = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)

    try:
        from nucleo.transformer.Code_Triton.dequantizer import cargar_modelo as _cargar_modelo_ceq11
    except ImportError:
        from nucleo.transformer.Code_Triton.dequantizer import cargar_modelo as _cargar_modelo_ceq11

    _cargar_modelo_ceq11(modelo_xeiron_causal, args.xeiron_path, device=args.device, verify_sha=True)
    if getattr(modelo_xeiron_causal.config, "tie_word_embeddings", False):
        modelo_xeiron_causal.tie_weights()
    modelo_xeiron_causal.eval()
    modelo_xeiron = modelo_xeiron_causal.model  # Qwen3Model interno, mismo objeto que da last_hidden_state
    print("[OK] .xeiron inyectado.")

    datos = torch.load(args.ref_out, map_location="cpu", weights_only=False)
    lineas = datos["prompts"]
    referencias = datos["referencias"]

    mses, coss, sqnrs = [], [], []
    por_prompt = []
    with torch.no_grad():
        for ref_item, p in zip(referencias, lineas):
            inputs = {"input_ids": ref_item["input_ids"].to(args.device)}
            if ref_item.get("attention_mask") is not None:
                inputs["attention_mask"] = ref_item["attention_mask"].to(args.device)
            salida = modelo_xeiron(**inputs).last_hidden_state.detach().float().cpu()
            ref = ref_item["hidden_state"]
            if torch.isnan(salida).any():
                print(f"  [!] NaN en la salida XEIRON para: {p[:60]}")
                por_prompt.append({"prompt": p, "nan": True})
                continue
            mse = F.mse_loss(salida, ref).item()
            cos = F.cosine_similarity(salida.flatten().unsqueeze(0), ref.flatten().unsqueeze(0)).item()
            sig = ref.pow(2).mean().item()
            import math
            sqnr = 10 * math.log10(sig / max(mse, 1e-20))
            mses.append(mse); coss.append(cos); sqnrs.append(sqnr)
            por_prompt.append({"prompt": p, "mse": mse, "cos": cos, "sqnr_db": sqnr,
                                "tokens": int(ref_item["input_ids"].shape[1])})
            print(f"  {p[:60]:<60} mse={mse:.4e} cos={cos:.5f} sqnr={sqnr:.2f}dB")

    print("\n" + "=" * 80)
    print(f"  RESUMEN: {len(mses)}/{len(lineas)} prompts reales de Krea2, last_hidden_state denso vs XEIRON")
    resumen = {}
    if mses:
        resumen = {
            "mse_medio": sum(mses) / len(mses), "cos_medio": sum(coss) / len(coss),
            "sqnr_medio_db": sum(sqnrs) / len(sqnrs), "sqnr_min_db": min(sqnrs), "sqnr_max_db": max(sqnrs),
        }
        print(f"  MSE medio  : {resumen['mse_medio']:.4e}")
        print(f"  Cos medio  : {resumen['cos_medio']:.5f}")
        print(f"  SQNR medio : {resumen['sqnr_medio_db']:.2f} dB  (min={resumen['sqnr_min_db']:.2f}, max={resumen['sqnr_max_db']:.2f})")
    print("=" * 80)

    if args.json_out:
        import json as _json
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            _json.dump({"xeiron_path": args.xeiron_path, "resumen": resumen, "preguntas": por_prompt},
                        f, indent=2, ensure_ascii=False)
        print(f"  [OK] Resultados guardados en: {out_p}")


if __name__ == "__main__":
    main()
