# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
diffusers_loader.py
===============================================================================
Montaje de un transformer de diffusers (Z-Image / Krea2) a partir de un .xeiron,
sin checkpoint base del transformer: esqueleto en 'meta'. Lo usa el plugin de ComfyUI.
===============================================================================
"""
from __future__ import annotations

import os
import json
from pathlib import Path

import torch

from nucleo.common.reader import XeironReader

_RAIZ_REPO = os.environ.get("XEIRON_ROOT") or str(Path(__file__).resolve().parents[2])


def _z_image_static_shift(xeiron_path: str) -> float:
    """Shift estatico real del scheduler de Z-Image, leido de scheduler_config.json
    cuando esta disponible -- Turbo (destilado, 8 pasos) usa shift=3.0, Base (no
    destilado, 28-50 pasos + CFG) usa shift=6.0, pese a ser la MISMA arquitectura
    (521 tensores identicos, ver _Docs/produccion/Z-Image_variantes.md). El .xeiron
    no trae el scheduler -- se infiere la variante por el nombre del fichero
    ("base"/"turbo") y se lee el valor real de la carpeta HF correspondiente;
    si no esta disponible (modelo no descargado), cae al valor conocido de esa
    variante en vez de asumir siempre Turbo."""
    es_base = "base" in Path(xeiron_path).name.lower()
    nombre_carpeta = "Z-Image-Base" if es_base else "Z-Image-Turbo"
    defecto = 6.0 if es_base else 3.0
    for raiz in (_RAIZ_REPO, os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", ".."))):
        cfg_path = os.path.join(raiz, "models", nombre_carpeta, "scheduler", "scheduler_config.json")
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    return float(json.load(f).get("shift", defecto))
            except Exception:
                break
    return defecto


def build_dit_skeleton_for_xeiron(xeiron_path: str, arch_tag: str = "auto"):
    """
    Construye el esqueleto DiT directamente desde la topología XEIRON sin requerir modelo base.

    Se devuelve en device 'meta' (SIN to_empty): cargar_modelo() sustituye las capas
    cuantizadas y materializa solo los tensores passthrough que siguen en meta.
    to_empty() materializaba el modelo denso (~10-12GB de RAM) con basura y destruía
    los buffers no persistentes.
    """
    reader = XeironReader(xeiron_path, verify_sha256=False)
    keys_str = " ".join(reader.keys()).lower()

    if arch_tag == "krea" or arch_tag == "krea2":
        is_krea = True
    elif arch_tag == "z_image" or arch_tag == "z-image":
        is_krea = False
    else:
        is_krea = ("intermediate_size" in keys_str or "axes_dims_rope" in keys_str or "krea" in str(xeiron_path).lower())

    if is_krea:
        print("[XEIRON] Topología detectada: Krea2Transformer2DModel (4.9B)")
        from diffusers import Krea2Transformer2DModel
        with torch.device('meta'):
            model = Krea2Transformer2DModel(
                in_channels=64,
                num_layers=28,
                num_refiner_text_blocks=2,
                num_attention_heads=48,
                num_key_value_heads=12,
                text_hidden_dim=2560,
                rope_theta=1000.0,
                axes_dims_rope=[32, 48, 48],
                attention_head_dim=128,
                intermediate_size=16384,
                num_layerwise_text_blocks=2,
                num_text_layers=12,
                text_intermediate_size=6912,
                text_num_attention_heads=20,
                text_num_key_value_heads=20,
                timestep_embed_dim=256,
                norm_eps=1e-05
            )
        return model, "krea"
    else:
        print("[XEIRON] Topología detectada: ZImageTransformer2DModel (6.2B)")
        from diffusers import ZImageTransformer2DModel
        with torch.device('meta'):
            model = ZImageTransformer2DModel(
                all_f_patch_size=[1],
                all_patch_size=[2],
                axes_dims=[32, 48, 48],
                axes_lens=[1536, 512, 512],
                cap_feat_dim=2560,
                dim=3840,
                in_channels=16,
                n_heads=30,
                n_kv_heads=30,
                n_layers=30,
                n_refiner_layers=2,
                norm_eps=1e-05,
                qk_norm=True,
                rope_theta=256.0,
                t_scale=1000.0
            )
        return model, "z_image"
