# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
extraer_qwen_texto.py
===============================================================================
Extrae el submodelo de SOLO TEXTO de un checkpoint multimodal Qwen3.5-family
(Qwen3_5ForConditionalGeneration), descartando la torre de vision y las capas
MTP, y renombrando las claves para que carguen directamente con la clase
text-only de transformers (Qwen3_5ForCausalLM / equivalente).

Por que hace falta: Qwen3_5ForCausalLM ya ignora al cargar cualquier clave que
empiece por "mtp." o "model.visual." (_keys_to_ignore_on_load_unexpected), pero
espera las claves de las capas de lenguaje como "model.layers.N...." y el
checkpoint original las tiene como "model.language_model.layers.N....". No
basta con cambiar la clase de carga: hay que reescribir los .safetensors.

Sin este paso, compiler.py (que es agnostico de arquitectura y cuantiza
cualquier tensor que no este marcado como bypass en el perfil) cuantizaria
tambien los ~330 tensores del transformer de vision, desperdiciando tiempo de
forja y espacio en el .xeiron final en pesos que nunca se van a usar en un
pipeline de solo texto.

Uso:
    python extraer_qwen_texto.py --src models/Qwen3.8-27B --dst models/Qwen3.8-27B-text
"""
from __future__ import annotations

import os
import re
import sys
import json
import shutil
import argparse
from pathlib import Path
from collections import OrderedDict

from safetensors import safe_open
from safetensors.torch import save_file

MAX_SHARD_BYTES = 4_500_000_000  # ~4.5GB por shard, similar al original

# Prefijos a descartar por completo (nunca se usan en un pipeline de solo texto)
PREFIJOS_DESCARTADOS = ("model.visual.", "mtp.")

# Renombrado de claves: quita el nivel "language_model" que Qwen3_5ForCausalLM
# no espera (su self.model es un Qwen3_5TextModel plano, prefijo "model.").
def renombrar_clave(k: str) -> str | None:
    if k.startswith(PREFIJOS_DESCARTADOS):
        return None
    if k == "lm_head.weight":
        return k
    if k.startswith("model.language_model."):
        return "model." + k[len("model.language_model."):]
    # Cualquier otra clave de nivel superior desconocida: se descarta con aviso
    return None


def construir_config_texto(config_multimodal: dict) -> dict:
    """Construye el config.json de solo texto a partir de text_config."""
    text_cfg = dict(config_multimodal["text_config"])
    text_cfg["architectures"] = ["Qwen3_5ForCausalLM"]
    # model_type ya viene como "qwen3_5_text" dentro de text_config; se deja tal cual.
    if "tie_word_embeddings" in config_multimodal and "tie_word_embeddings" not in text_cfg:
        text_cfg["tie_word_embeddings"] = config_multimodal["tie_word_embeddings"]
    if "transformers_version" in config_multimodal:
        text_cfg["transformers_version"] = config_multimodal["transformers_version"]
    if "dtype" not in text_cfg and "torch_dtype" not in text_cfg:
        text_cfg["dtype"] = "bfloat16"
    return text_cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Carpeta del checkpoint multimodal original")
    ap.add_argument("--dst", required=True, help="Carpeta de salida (solo texto)")
    ap.add_argument("--mtp-out", default=None,
                    help="Si se da, guarda aparte los tensores 'mtp.*' (cabeza de prediccion multi-token) en este .safetensors")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    idx_path = src / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map = idx["weight_map"]

    # 1) Resolver claves a conservar + su renombrado, agrupadas por shard origen
    por_shard_origen = OrderedDict()
    for k, shard in weight_map.items():
        nueva = renombrar_clave(k)
        if nueva is None:
            continue
        por_shard_origen.setdefault(shard, []).append((k, nueva))

    n_total = sum(len(v) for v in por_shard_origen.values())
    print(f"[*] Claves de texto a conservar: {n_total} (de {len(weight_map)} totales)")

    # 2) Leer todos los tensores conservados a memoria por lotes, escribiendo
    #    shards nuevos por tamano acumulado (no por shard original, para no
    #    arrastrar la fragmentacion del checkpoint multimodal).
    nuevo_weight_map = {}
    shard_idx = 1
    buffer = {}
    buffer_bytes = 0
    total_bytes = 0

    def _flush(forzar_nombre: str | None = None):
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

    for shard, pares in por_shard_origen.items():
        ruta_shard = src / shard
        with safe_open(str(ruta_shard), framework="pt", device="cpu") as f:
            for k_orig, k_nueva in pares:
                t = f.get_tensor(k_orig)
                nbytes = t.numel() * t.element_size()
                if buffer_bytes + nbytes > MAX_SHARD_BYTES and buffer:
                    _flush()
                buffer[k_nueva] = t
                buffer_bytes += nbytes
                total_bytes += nbytes
    _flush()

    n_shards = shard_idx - 1
    # Renombrar los shards con el conteo final correcto (model-0001-of-000N)
    weight_map_final = {}
    for i in range(1, n_shards + 1):
        viejo = f"model-{i:05d}-of-PLACEHOLDER.safetensors"
        nuevo = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        os.replace(dst / viejo, dst / nuevo)
    for k, v in nuevo_weight_map.items():
        i = int(v.split("-")[1])
        weight_map_final[k] = f"model-{i:05d}-of-{n_shards:05d}.safetensors"

    nuevo_idx = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map_final}
    (dst / "model.safetensors.index.json").write_text(
        json.dumps(nuevo_idx, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] {n_shards} shards escritos, {total_bytes/1e9:.2f} GB totales")

    if args.mtp_out:
        mtp = {}
        for k, shard in weight_map.items():
            if k.startswith("mtp."):
                with safe_open(str(src / shard), framework="pt", device="cpu") as f:
                    mtp[k] = f.get_tensor(k)
        Path(args.mtp_out).parent.mkdir(parents=True, exist_ok=True)
        save_file(mtp, args.mtp_out, metadata={"format": "pt"})
        mb = sum(t.numel() * t.element_size() for t in mtp.values()) / 1e6
        print(f"[OK] Cabeza MTP: {len(mtp)} tensores, {mb:.0f} MB -> {args.mtp_out}")

    # 3) config.json de solo texto
    config_mm = json.loads((src / "config.json").read_text(encoding="utf-8"))
    config_texto = construir_config_texto(config_mm)
    (dst / "config.json").write_text(
        json.dumps(config_texto, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] config.json de solo texto escrito (architectures={config_texto['architectures']})")

    # 4) Copiar ficheros de tokenizer/generacion tal cual (no dependen de vision)
    for nombre in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                    "generation_config.json", "merges.txt", "vocab.json",
                    "special_tokens_map.json", "LICENSE"):
        origen = src / nombre
        if origen.exists():
            shutil.copy2(origen, dst / nombre)
            print(f"[OK] copiado: {nombre}")

    print()
    print(f"[HECHO] Modelo de solo texto en: {dst}")


if __name__ == "__main__":
    main()
