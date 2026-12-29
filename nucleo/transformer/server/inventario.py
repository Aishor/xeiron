# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# -*- coding: utf-8 -*-
"""
Lista de modelos .xeiron para el panel cuando el servidor está apagado. No usa la GPU ni carga ningún modelo.

El panel no importa torch, así que lo ejecuta aparte y guarda el resultado (mcp_server/fichas.py). Usa el mismo lector que el
servidor: los dos ven los mismos modelos con las mismas capacidades.
Uso: python -m nucleo.transformer.server.inventario salida.json
"""
import dataclasses
import json
import sys
from pathlib import Path


def inventario(manager) -> list:
    from nucleo.transformer.server.model_manager import motor_propio, muestreo_por_defecto
    return [{"model_id": i.model_id, "type": i.model_type, "bits_per_weight": round(i.bits_per_weight, 2), "sqnr_db_avg": round(i.sqnr_db_avg, 1),
             "file_size_gb": round(i.file_size_bytes / 1024**3, 2), "sha256": i.sha256_short, "quality_certified": bool(i.quality_report),
             "loaded": False, "muestreo": muestreo_por_defecto(i), "razona": motor_propio(i) == "cascade3",
             "capacidades": dataclasses.asdict(i.capacidades) if i.capacidades else None} for i in manager.list_models()]


if __name__ == "__main__":
    from nucleo.transformer.server.config import ServerConfig
    from nucleo.transformer.server.model_manager import ModelManager
    config = ServerConfig()
    config.verbose = False                           # los iconos del listado no caben en todas las consolas
    Path(sys.argv[1]).write_text(json.dumps(inventario(ModelManager(config, None)), ensure_ascii=False), encoding="utf-8")
