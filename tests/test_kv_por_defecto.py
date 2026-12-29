# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Que cache KV elige el decodificador de Muse con borrador si no se pide ninguna."""
from types import SimpleNamespace

import torch

from nucleo.transformer.tools.decode_dflash_muse import kv_por_defecto


def test_eleccion(monkeypatch):
    muse = SimpleNamespace(head_dim=128, num_attention_heads=32, num_key_value_heads=2)
    otro = SimpleNamespace(head_dim=256, num_attention_heads=24, num_key_value_heads=4)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (12, 0))
    assert kv_por_defecto(muse) == "enr5" and kv_por_defecto(otro) == "bf16" and kv_por_defecto(muse, "cpu") == "bf16"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (7, 5))
    assert kv_por_defecto(muse) == "bf16"
