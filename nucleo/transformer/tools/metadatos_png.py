# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Metadatos de generacion dentro del PNG (como ComfyUI / A1111): quien abra la imagen ve como se renderizo.

Se escriben dos bloques de texto PNG (tEXt/iTXt):
  - "parameters": texto al estilo A1111 (lo leen Civitai, visores de metadatos y la pestana "PNG Info" de muchas UIs):
        <prompt>
        Negative prompt: <negativo>
        Steps: 30, Sampler: FlowMatchEuler, CFG scale: 4.0, Seed: 4386, Size: 1024x1024, Model: z_image_base_4b, ...
  - "xeiron": JSON completo (modelo, fichero, bits, motor, shift, tiempos...), legible por maquina.
No se escribe el bloque "workflow"/"prompt" de ComfyUI: es un grafo de nodos y aqui no hay grafo.

Flujo con --skip-vae (la imagen se decodifica al final del lote): get_or_generate guarda los metadatos en un JSON junto al
latente (`*_meta.json`) y el decodificador en lote los lee al guardar el PNG.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image
from PIL.PngImagePlugin import PngInfo


def _texto_a1111(m: Dict[str, Any]) -> str:
    lineas = [str(m.get("prompt", ""))]
    neg = m.get("negative_prompt")
    lineas.append(f"Negative prompt: {neg if neg else ''}")
    campos = [("Steps", m.get("steps")), ("Sampler", m.get("sampler")), ("CFG scale", m.get("cfg")), ("Seed", m.get("seed")),
              ("Size", f"{m.get('width')}x{m.get('height')}" if m.get("width") else None), ("Model", m.get("model")),
              ("Model hash", m.get("model_sha16")), ("Shift", m.get("shift")), ("Engine", m.get("engine")),
              ("Time", f"{m['time_s']:.2f}s" if isinstance(m.get("time_s"), (int, float)) else None)]
    lineas.append(", ".join(f"{k}: {v}" for k, v in campos if v not in (None, "")))
    return "\n".join(lineas)


def guardar_png(image: Image.Image, ruta, meta: Optional[Dict[str, Any]]) -> None:
    """Guarda `image` en `ruta` con los metadatos (si hay). Si meta es None, guarda sin metadatos."""
    if not meta:
        image.save(ruta)
        return
    info = PngInfo()
    info.add_text("parameters", _texto_a1111(meta))
    info.add_text("xeiron", json.dumps(meta, ensure_ascii=False, default=str))
    image.save(ruta, pnginfo=info)


def ruta_sidecar(latent_path) -> Path:
    p = Path(latent_path)
    return p.with_name(p.name.replace("_latent.pt", "_meta.json"))


def guardar_sidecar(latent_path, meta: Dict[str, Any]) -> None:
    with open(ruta_sidecar(latent_path), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1, default=str)


def leer_sidecar(latent_path) -> Optional[Dict[str, Any]]:
    p = ruta_sidecar(latent_path)
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def construir_meta(pipe, model_name: str, prompt: str, negative_prompt: str, steps: int, cfg: float, seed: int,
                   width: int, height: int, use_mdl: bool, res: Optional[Dict[str, Any]] = None,
                   extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    sched = getattr(pipe, "scheduler", None)
    cfg_sched = dict(getattr(sched, "config", {}) or {})
    tr = getattr(pipe, "transformer", None)
    meta = {
        "generator": "xeiron-fragua (XEIRON)",
        "prompt": prompt,
        "negative_prompt": negative_prompt or "",
        "steps": steps,
        "cfg": cfg,
        "seed": seed,
        "width": width,
        "height": height,
        "model": model_name,
        "sampler": type(sched).__name__.replace("Scheduler", "") if sched is not None else None,
        "shift": cfg_sched.get("shift"),
        "dynamic_shifting": cfg_sched.get("use_dynamic_shifting"),
        "transformer_class": type(tr).__name__ if tr is not None else None,
        "engine": "MDL" if use_mdl else "pipeline",
        "gemm_int8": os.environ.get("XEIRON_GEMM_INT8", "0"),
        "gemm_gx": os.environ.get("XEIRON_GEMM_GX"),
    }
    if res:
        for k in ("time_s", "vram_peak_gb"):
            if k in res:
                meta[k] = res[k]
    if extra:
        meta.update(extra)
    return {k: v for k, v in meta.items() if v is not None}
