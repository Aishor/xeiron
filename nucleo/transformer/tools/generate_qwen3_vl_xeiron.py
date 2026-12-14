# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
generate_qwen3_vl_xeiron.py
===============================================================================
Genera texto con un Qwen3-VL-4B en formato .xeiron (codificador completo con torre de vision), solo texto o describiendo una imagen.

Los .xeiron del codificador de Krea-2-Turbo guardan el Qwen3VLModel (texto + vision) SIN cabeza de lenguaje: Qwen3-VL-4B comparte la
matriz de embeddings con la salida (tie_word_embeddings), asi que aqui la cabeza es embed_tokens.weight^T. Decodificacion voraz o con
temperatura, con la cache dinamica de transformers (sin CUDA Graph: es una herramienta de comprobacion, no el camino rapido de Qwen3-4B).

Uso:
  python generate_qwen3_vl_xeiron.py --xeiron-path <fichero.xeiron> --base-model-path <carpeta con config.json y tokenizer>
         --prompt "Explica que es un codificador de texto." [--imagen foto.png] [--max-tokens 128]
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


def cargar_vl(xeiron: str, base: str):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModel, AutoTokenizer, Qwen2VLImageProcessor
    from nucleo.transformer.Code_Triton.dequantizer import cargar_modelo

    cfg = AutoConfig.from_pretrained(base)
    tok = AutoTokenizer.from_pretrained(base)
    vc = cfg.vision_config
    proc = Qwen2VLImageProcessor(patch_size=vc.patch_size, merge_size=vc.spatial_merge_size, temporal_patch_size=vc.temporal_patch_size,
                                 image_mean=[0.5] * 3, image_std=[0.5] * 3, do_resize=False)
    with init_empty_weights():
        m = AutoModel.from_config(cfg, dtype=torch.bfloat16)
    cargar_modelo(m, xeiron, device="cuda", verify_sha=True, stream_layers=False, embed_en_cpu=False)
    for mod in m.modules():
        for n, b in list(mod._buffers.items()):
            if b is not None and b.device.type == "cpu":
                mod._buffers[n] = b.to("cuda")
    if any(p.is_meta for p in m.parameters()):
        sys.exit("[ERROR] quedan parametros en 'meta' tras cargar el .xeiron")
    return m.eval(), cfg, tok, proc


def _entrada(cfg, tok, proc, prompt: str, imagen: str | None, lado: int):
    from PIL import Image
    extra: dict = {}
    contenido = prompt
    if imagen:
        im = Image.open(imagen).convert("RGB").resize((lado, lado), Image.BICUBIC)
        r = proc(images=[im], return_tensors="pt")
        n_tok = int(r["image_grid_thw"].prod().item() // (cfg.vision_config.spatial_merge_size ** 2))
        contenido = "<|vision_start|>" + "<|image_pad|>" * n_tok + "<|vision_end|>" + prompt
        extra = {"pixel_values": r["pixel_values"].to("cuda", torch.bfloat16), "image_grid_thw": r["image_grid_thw"].to("cuda")}
    txt = f"<|im_start|>user\n{contenido}<|im_end|>\n<|im_start|>assistant\n"
    ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    if extra:
        extra["mm_token_type_ids"] = (ids == cfg.image_token_id).long()
    return ids, extra


@torch.no_grad()
def generar(m, cfg, tok, proc, prompt: str, imagen: str | None = None, max_tokens: int = 128, temperatura: float = 0.0, lado: int = 448):
    from transformers import DynamicCache
    ids, extra = _entrada(cfg, tok, proc, prompt, imagen, lado)
    cabeza = m.language_model.embed_tokens.weight                      # (V, D): cabeza atada a los embeddings
    fin = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    cache = DynamicCache(config=cfg.text_config)
    salida: list[int] = []
    t0 = time.time()
    for paso in range(max_tokens):
        h = m(input_ids=ids, past_key_values=cache, use_cache=True, **extra).last_hidden_state[:, -1]
        logits = (h @ cabeza.t()).float()
        sig = int(logits.argmax(-1)) if temperatura <= 0 else int(torch.multinomial(torch.softmax(logits / temperatura, -1), 1))
        if sig in fin:
            break
        salida.append(sig)
        ids, extra = torch.tensor([[sig]], device="cuda"), {}
    dt = time.time() - t0
    return tok.decode(salida, skip_special_tokens=True), len(salida), dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xeiron-path", required=True)
    ap.add_argument("--base-model-path", required=True, help="carpeta con config.json y tokenizer del Qwen3-VL-4B")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--imagen", default=None, help="imagen a describir (opcional)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--lado", type=int, default=448, help="lado al que se reescala la imagen (multiplo de 32)")
    a = ap.parse_args()
    m, cfg, tok, proc = cargar_vl(a.xeiron_path, a.base_model_path)
    texto, n, dt = generar(m, cfg, tok, proc, a.prompt, a.imagen, a.max_tokens, a.temperature, a.lado)
    print(f"\n[Prompt]: {a.prompt}" + (f"  (imagen: {a.imagen})" if a.imagen else ""))
    print(f"[Respuesta XEIRON-VL]:\n{texto}")
    print(f"\n[{n} tokens en {dt:.2f}s | {n / max(dt, 1e-9):.1f} tok/s | VRAM pico {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB]")


if __name__ == "__main__":
    main()
