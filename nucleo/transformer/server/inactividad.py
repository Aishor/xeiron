# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# nucleo/transformer/server/inactividad.py
# -*- coding: utf-8 -*-
"""
Descarga de modelos por inactividad.

Sin importar torch: solo usa el reloj monotónico y los objetos que ya
tienen cargados el ModelManager y la InferenceQueue.
"""
from __future__ import annotations

import asyncio
import time


def a_descargar(cargados: dict[str, object], ocupado, ultimo_uso: dict, visto: dict, ahora: float, limite_s: float) -> list[str]:
    """Ids de modelos cargados que llevan >= limite_s sin uso y no están ocupados.

    `visto` guarda model_id -> (id(objeto), instante): se actualiza cuando el
    modelo aparece, cuando cambia el objeto cargado o cuando está ocupado.
    Los ids que ya no están cargados se quitan de `visto`.
    """
    if limite_s <= 0:
        return []
    for model_id, obj in cargados.items():
        actual = visto.get(model_id)
        if actual is None or actual[0] != id(obj) or ocupado(model_id):
            visto[model_id] = (id(obj), ahora)
    for model_id in list(visto):
        if model_id not in cargados:
            del visto[model_id]
    return [
        model_id
        for model_id in cargados
        if not ocupado(model_id)
        and ahora - max(visto[model_id][1], ultimo_uso.get(model_id, 0)) >= limite_s
    ]


async def vigilar(manager, queue, minutos, cada_s=15):
    """Descarga modelos inactivos cada `cada_s` segundos (bucle hasta cancelar)."""
    visto: dict = {}
    while True:
        try:
            if not manager._carga.locked():
                for model_id in a_descargar(
                    manager.loaded, queue.ocupado, queue.ultimo_uso, visto,
                    time.monotonic(), minutos * 60,
                ):
                    if not queue.ocupado(model_id):
                        await manager.unload_model(model_id)
                        print(f"[*] Descargado por inactividad: {model_id}")
        except Exception as e:
            print(f"[!] Error en vigilancia de inactividad: {e}")
        await asyncio.sleep(cada_s)
