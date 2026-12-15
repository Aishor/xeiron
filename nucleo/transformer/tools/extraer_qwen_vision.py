# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
extraer_qwen_vision.py
===============================================================================
Complemento de extraer_qwen_texto.py: saca SOLO la torre de vision (`model.visual.*`) de un checkpoint multimodal Qwen3.5-family
y la guarda como `visual.*` en un directorio propio, para forjarla aparte (compiler.py) e integrarla despues en los .xeiron de texto
(integrar_mtp_xeiron.py --tipo vision). No cambia ningun valor.

Uso: python extraer_qwen_vision.py --src <Qwen3.8-27B> --dst <Qwen3.8-27B-vision>
===============================================================================
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    mapa = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    claves = [k for k in mapa if k.startswith("model.visual.")]
    if not claves:
        sys.exit("[ERROR] el checkpoint no tiene model.visual.*")
    salida = {}
    for shard in sorted({mapa[k] for k in claves}):
        with safe_open(str(src / shard), framework="pt", device="cpu") as f:
            for k in claves:
                if mapa[k] == shard:
                    salida[k[len("model."):]] = f.get_tensor(k)
    dst.mkdir(parents=True, exist_ok=True)
    save_file(salida, str(dst / "model.safetensors"), metadata={"format": "pt"})
    for n in ("config.json", "preprocessor_config.json"):
        shutil.copy2(src / n, dst / n)
    print(f"[OK] {len(salida)} tensores, {sum(t.numel() for t in salida.values())/1e6:.1f} M parametros, "
          f"{sum(t.numel()*t.element_size() for t in salida.values())/1e9:.3f} GB -> {dst}")


if __name__ == "__main__":
    main()
