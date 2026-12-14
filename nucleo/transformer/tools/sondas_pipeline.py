# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
sondas_pipeline.py
===============================================================================
Trayectorias de difusion para las herramientas de calibracion y sensibilidad (capturar_activaciones_z_image.py, sc_measure_z_image.py)
con el PIPELINE REAL de diffusers (ZImagePipeline / Krea2Pipeline), no con MDL:
  - mismo scheduler, mismo calendario de sigmas y mismo CFG que la inferencia de produccion (cond + g*(cond - uncond));
  - con la fusion de kernels (fusion_z_image / fusion_krea2) y el GEMM int8 cuando el transformer viene de un .xeiron.
MDL quedo fuera de produccion (mas lento y sin CFG real); con MDL la trayectoria de un modelo base (Z-Image-Base, Krea-2-Raw) se
generaba SIN guidance y a ~15 s/paso en Krea-2-Raw 8b frente a ~4 s/paso por esta ruta.

Uso:
    pipe = crear_pipeline(model_dir, transformer)
    generar(pipe, datos_pt, pasos, cfg, semilla, ancho, alto)        # datos_pt = dict de un *_embeds.pt de precompute_embeddings.py
===============================================================================
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import torch


def _activar_fusiones() -> None:
    for mod in ("fusion_z_image", "fusion_krea2"):
        try:
            __import__(f"nucleo.transformer.{mod}", fromlist=["activar"]).activar()
        except Exception as e:  # noqa: BLE001
            print(f"  [WARN] {mod} no disponible: {e}")


def crear_pipeline(model_dir: Path, transformer, device: str = "cuda"):
    """Pipeline de diffusers con ESTE transformer (xeiron o denso con offload), el VAE y el scheduler del modelo y sin text encoder
    (los embeddings vienen precalculados). El dispositivo de ejecucion se fija a `device` aunque el transformer viva en CPU con
    offload manual por bloques."""
    import diffusers
    from diffusers import FlowMatchEulerDiscreteScheduler

    model_dir = Path(model_dir)
    _activar_fusiones()
    idx = json.load(open(model_dir / "model_index.json", encoding="utf-8"))
    cls = getattr(diffusers, idx["_class_name"])
    vae_cls = getattr(diffusers, idx["vae"][1])
    # El VAE se queda en CPU: generar() pide output_type="latent" y nunca decodifica; el pipeline solo lee su config.
    # En la GPU restaba VRAM al transformer (Krea-2-Raw 8b ocupa 13.4 GB de 16).
    vae = vae_cls.from_pretrained(str(model_dir), subfolder="vae", torch_dtype=torch.bfloat16)
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(str(model_dir), subfolder="scheduler")
    params = inspect.signature(cls.__init__).parameters
    kw = dict(scheduler=sched, vae=vae, text_encoder=None, tokenizer=None, transformer=transformer)
    for k, v in idx.items():                      # Krea2: text_encoder_select_layers, is_distilled, patch_size
        if k in params and k not in kw:
            kw[k] = v
    pipe = cls(**kw)
    dev = torch.device(device)
    # _execution_device mira los modulos registrados: con el transformer en CPU (offload manual) devolveria CPU y los latentes se
    # crearian alli. Se fija en la INSTANCIA (subclase al vuelo) para no tocar la clase de diffusers.
    pipe.__class__ = type(cls.__name__ + "Sonda", (cls,), {"_execution_device": property(lambda self: dev)})
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _a(t, device, dtype=None):
    t = t.to(device=device) if dtype is None else t.to(device=device, dtype=dtype)
    return t


def kwargs_desde_embeds(pipe, data: dict, cfg: float, device: str = "cuda") -> dict:
    """Argumentos de pipe(...) a partir de un .pt de precompute_embeddings.py (misma logica que image_inference_engine)."""
    dtype = pipe.transformer.dtype if pipe.transformer.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    sig = inspect.signature(pipe.__call__).parameters
    p = _a(data["prompt_embeds"], device, dtype)
    kw = {}
    es_krea = "negative_prompt_embeds_mask" in sig
    if es_krea:
        if p.ndim == 3:
            p = p.unsqueeze(0)
        kw["prompt_embeds"] = p
        m = data.get("prompt_embeds_mask")
        if m is not None:
            m = _a(m, device)
            kw["prompt_embeds_mask"] = m.unsqueeze(0) if m.ndim == 1 else m
        if cfg > 0:
            if data.get("negative_prompt_embeds") is None or data.get("negative_prompt_embeds_mask") is None:
                raise RuntimeError("Krea2 con CFG: el .pt no trae negative_prompt_embeds(_mask) (precompute_embeddings.py --negative-prompt \"\")")
            n = _a(data["negative_prompt_embeds"], device, dtype)
            kw["negative_prompt_embeds"] = n.unsqueeze(0) if n.ndim == 3 else n
            nm = _a(data["negative_prompt_embeds_mask"], device)
            kw["negative_prompt_embeds_mask"] = nm.unsqueeze(0) if nm.ndim == 1 else nm
    else:                                          # Z-Image: listas de [seq, dim]
        p = p.unsqueeze(0) if p.ndim == 2 else p
        kw["prompt_embeds"] = list(p.unbind(0))
        if cfg > 0:
            n = data.get("negative_prompt_embeds")
            pm = data.get("prompt_embeds_mask")
            if n is None and torch.is_tensor(pm) and pm.ndim == 2 and pm.shape[-1] == p.shape[-1]:
                n = pm                             # .pt antiguos: el negativo guardado como prompt_embeds_mask
            if n is None:
                raise RuntimeError("CFG > 0 pero el .pt no trae negative_prompt_embeds (regenerar con precompute_embeddings.py)")
            n = _a(n, device, dtype)
            n = n.unsqueeze(0) if n.ndim == 2 else n
            kw["negative_prompt_embeds"] = list(n.unbind(0))
    return kw


@torch.no_grad()
def generar(pipe, data: dict, pasos: int, cfg: float, semilla: int, ancho: int = 1024, alto: int = 1024, device: str = "cuda"):
    """Una trayectoria completa (latentes, sin VAE). Devuelve los latentes finales."""
    from nucleo.transformer.atencion_sdpa import atencion_preferida
    kw = kwargs_desde_embeds(pipe, data, cfg, device)
    with atencion_preferida():
        out = pipe(num_inference_steps=pasos, guidance_scale=cfg, width=ancho, height=alto,
                   generator=torch.Generator("cpu").manual_seed(semilla), output_type="latent", **kw)
    return out.images


def llamadas_por_paso(pipe, cfg: float) -> int:
    """Llamadas a transformer.forward por paso: Krea2 hace cond y uncond por separado; Z-Image las junta en un lote."""
    es_krea = "negative_prompt_embeds_mask" in inspect.signature(pipe.__call__).parameters
    return 2 if (es_krea and cfg > 0) else 1


def es_krea(pipe) -> bool:
    return "negative_prompt_embeds_mask" in inspect.signature(pipe.__call__).parameters
