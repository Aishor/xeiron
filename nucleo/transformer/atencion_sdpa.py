# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
atencion_sdpa.py
===============================================================================
Backend de F.scaled_dot_product_attention para la difusion (Z-Image, Krea2, MiniMax-H3).

El PyTorch de Windows (2.14+cu130) no trae FlashAttention para la RTX 5070 Ti (sm_120): SDPA cae en EFFICIENT (36 TFLOPS, 7,3 ms por capa
de Z-Image a 1024x1024). cuDNN SI esta, y rinde 86 TFLOPS (3,05 ms), pero el orden de prioridad por defecto de PyTorch lo pone despues
de MATH. Medido de punta a punta en Z-Image: 1,106 -> 0,940 s por paso (4b), 1,074 -> 0,911 (bf16); misma calidad (PSNR del 4b frente
al bf16 19,22 dB con los dos backends). Cambiar de backend SI cambia las imagenes (~29,5 dB de PSNR entre las dos, ruido de redondeo
amplificado por la trayectoria): un tribunal debe generar baseline y variantes con el mismo backend.

XEIRON_ATENCION=cudnn (por defecto) | efficient (el comportamiento anterior). Si cuDNN no admite una llamada (mascara, GQA, forma), PyTorch
pasa al siguiente de la lista sin error.
===============================================================================
"""
from __future__ import annotations

import contextlib
import os

import torch


def atencion_preferida():
    """Contexto para envolver el forward del transformer: SDPA con prioridad cuDNN > Flash > Efficient > Math."""
    if os.environ.get("XEIRON_ATENCION", "cudnn").lower() != "cudnn" or not torch.cuda.is_available():
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
                       set_priority=True)
