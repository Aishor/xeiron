# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
extraer_krea2_texto.py
===============================================================================
Extrae el submodulo de SOLO TEXTO del text-encoder multimodal de Krea-2-Turbo
(models/Krea-2-Turbo/text_encoder/model.safetensors, Qwen3VLModel: mismo
tamano de backbone de texto que Qwen3-4B -- hidden=2560, 36 capas -- pero
pesos propios, mas una torre de vision "visual.*" de ~1.1GB).

Por que: verificado en diffusers/pipelines/z_image/pipeline_z_image.py
(encode_prompt -> self.text_encoder(input_ids, ..., output_hidden_states=True),
SIN pixel_values) que la torre de vision nunca se ejecuta al codificar texto
en el pipeline real de Krea-2-Turbo -- es peso muerto para este uso, se
descarta por completo (no se guarda ni siquiera en bf16).

Renombra "language_model.X" -> "model.X" para que el resultado tenga
EXACTAMENTE la misma convencion de nombres que models/Qwen3-4B, permitiendo
reutilizar sin cambios compiler.py, el layer_profile, sc_measure_qwen_llm.py,
sc_rfn_probe_z_image.py, generate_qwen_xeiron.py, etc.

Uso:
    python extraer_krea2_texto.py \
        --src models/Krea-2-Turbo/text_encoder/model.safetensors \
        --dst models/Krea2-TextEncoder-text
"""
from __future__ import annotations

import os
import json
import argparse
from pathlib import Path
from collections import OrderedDict

from safetensors import safe_open
from safetensors.torch import save_file

MAX_SHARD_BYTES = 4_500_000_000


def renombrar_clave(k: str) -> str | None:
    if k.startswith("visual."):
        return None
    if k.startswith("language_model."):
        return "model." + k[len("language_model."):]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Ruta al model.safetensors multimodal de Krea2")
    ap.add_argument("--dst", required=True, help="Carpeta de salida (solo texto)")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    print(f"[*] Leyendo claves de: {src}")
    with safe_open(str(src), framework="pt", device="cpu") as f:
        claves_origen = list(f.keys())

        por_conservar = []
        for k in claves_origen:
            nueva = renombrar_clave(k)
            if nueva is not None:
                por_conservar.append((k, nueva))

        n_descartadas = len(claves_origen) - len(por_conservar)
        print(f"[*] Claves de texto a conservar: {len(por_conservar)} (de {len(claves_origen)} totales, "
              f"{n_descartadas} descartadas -- torre de vision, nunca usada en codificacion de texto)")

        nuevo_weight_map = {}
        shard_idx = 1
        buffer = {}
        buffer_bytes = 0
        total_bytes = 0

        def _flush(forzar_nombre=None):
            nonlocal buffer, buffer_bytes, shard_idx
            if not buffer:
                return
            nombre = forzar_nombre or f"model-{shard_idx:05d}-of-PLACEHOLDER.safetensors"
            ruta = dst / nombre
            save_file(buffer, str(ruta), metadata={"format": "pt"})
            for k in buffer:
                nuevo_weight_map[k] = nombre
            print(f"    -> {nombre}  ({buffer_bytes/1e9:.2f} GB, {len(buffer)} tensores)")
            buffer = {}
            buffer_bytes = 0
            shard_idx += 1

        for k_orig, k_nueva in por_conservar:
            t = f.get_tensor(k_orig)
            nbytes = t.numel() * t.element_size()
            if buffer_bytes + nbytes > MAX_SHARD_BYTES and buffer:
                _flush()
            buffer[k_nueva] = t
            buffer_bytes += nbytes
            total_bytes += nbytes
        _flush()

    n_shards = shard_idx - 1
    weight_map_final = {}
    for i in range(1, n_shards + 1):
        viejo = f"model-{i:05d}-of-PLACEHOLDER.safetensors"
        nuevo = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        os.replace(dst / viejo, dst / nuevo)
    for k, v in nuevo_weight_map.items():
        i = int(v.split("-")[1])
        weight_map_final[k] = f"model-{i:05d}-of-{n_shards:05d}.safetensors"

    with open(dst / "model.safetensors.index.json", "w", encoding="utf-8") as fi:
        json.dump({"metadata": {"total_size": total_bytes}, "weight_map": weight_map_final}, fi, indent=2)

    # config.json de solo texto, a partir del text_config del original
    config_src_path = src.parent / "config.json"
    config_multimodal = json.loads(config_src_path.read_text(encoding="utf-8"))
    text_cfg = dict(config_multimodal["text_config"])
    text_cfg["architectures"] = ["Qwen3ForCausalLM"]
    text_cfg["model_type"] = "qwen3"
    if "transformers_version" in config_multimodal:
        text_cfg["transformers_version"] = config_multimodal["transformers_version"]
    if "dtype" not in text_cfg:
        text_cfg["dtype"] = "bfloat16"
    with open(dst / "config.json", "w", encoding="utf-8") as fc:
        json.dump(text_cfg, fc, indent=2)

    # Copiar tokenizer real de Krea2 (vive en models/Krea-2-Turbo/tokenizer/,
    # hermano de text_encoder/, no dentro de la misma carpeta)
    tokenizer_dir = src.parent.parent / "tokenizer"
    for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"):
        fpath = tokenizer_dir / fname
        if fpath.exists():
            import shutil
            shutil.copy(fpath, dst / fname)
            print(f"    -> copiado {fname}")

    print(f"[OK] Submodelo de texto guardado en: {dst}  ({total_bytes/1e9:.2f} GB, {n_shards} shards)")


if __name__ == "__main__":
    main()
