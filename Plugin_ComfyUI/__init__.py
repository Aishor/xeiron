# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

from .nodes import XeironLoader, XeironSampler, XeironVAEDecode

NODE_CLASS_MAPPINGS = {
    "XeironLoader": XeironLoader,
    "XeironSampler": XeironSampler,
    "XeironVAEDecode": XeironVAEDecode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "XeironLoader": "XEIRON Loader (.xeiron)",
    "XeironSampler": "XEIRON Sampler",
    "XeironVAEDecode": "XEIRON VAE Decode"
}

# Text encoders Qwen3 en formato .xeiron (CLIP): un fallo aqui no debe tumbar el resto de nodos.
try:
    from .nodes_clip import NODE_CLASS_MAPPINGS as _CLIP_CLASSES, NODE_DISPLAY_NAME_MAPPINGS as _CLIP_NAMES
    NODE_CLASS_MAPPINGS.update(_CLIP_CLASSES)
    NODE_DISPLAY_NAME_MAPPINGS.update(_CLIP_NAMES)
except Exception as e:
    print(f"[XEIRON] [WARN] Nodos de CLIP no disponibles: {e}")

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
