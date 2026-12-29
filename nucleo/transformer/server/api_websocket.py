# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# nucleo/transformer/server/api_websocket.py
# -*- coding: utf-8 -*-
"""
WebSocket endpoint para streaming bidireccional con el frontend web.

Protocolo:
  Cliente → Servidor (JSON):
    {
      "action": "chat",
      "model_id": "qwen3-4b-vbr-4b",
      "messages": [{"role": "user", "content": "Hola"}],
      "max_tokens": 512,
      "temperature": 0.7
    }

  Servidor → Cliente (JSON por cada token):
    {"type": "token", "text": "Hola", "is_first": true}
    {"type": "token", "text": " mundo", "is_first": false}
    {"type": "done", "prompt_tokens": 10, "generated_tokens": 5, "tok_per_sec": 42.1, ...}

  Acciones soportadas: "chat", "load", "unload", "telemetry", "models"

Autenticación: si el servidor tiene API key, la conexión debe traerla en la cabecera
`Authorization: Bearer <clave>` o, para navegadores (que no pueden poner cabeceras en un WebSocket),
en `?api_key=<clave>`. Sin clave válida se cierra con el código 1008 antes de aceptarla.
Sin clave configurada solo se admiten webs de este equipo o la misma dirección del servidor (ver nucleo/red.py).
"""
from __future__ import annotations

import hmac
import json
import traceback
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from nucleo.red import host_admitido, origen_admitido
from nucleo.transformer.server.model_manager import muestreo

router = APIRouter(tags=["websocket"])

_manager = None
_queue = None
_telemetry = None


def init(manager, queue, telemetry):
    global _manager, _queue, _telemetry
    _manager = manager
    _queue = queue
    _telemetry = telemetry


def clave_valida(ws: WebSocket, clave) -> bool:
    """True si no hay API key configurada o la conexión trae la correcta (comparación en tiempo constante)."""
    if not clave:
        return True
    auth = ws.headers.get("authorization", "")
    dada = auth[7:] if auth.startswith("Bearer ") else ws.query_params.get("api_key", "")
    return hmac.compare_digest(dada.encode("utf-8"), clave.encode("utf-8"))


def peticion_propia(ws: WebSocket) -> bool:
    """Sin API key: CORS no protege los WebSocket, así que se miran aquí Host y Origin."""
    host = ws.headers.get("host")
    return host_admitido(host) and origen_admitido(ws.headers.get("origin"), host)


@router.websocket("/ws/chat")
async def websocket_chat(ws: WebSocket):
    """
    WebSocket principal para el frontend.
    Soporta múltiples acciones en la misma conexión.
    """
    clave = getattr(_manager.config, "api_key", None)
    if not clave_valida(ws, clave) or (not clave and not peticion_propia(ws)):
        await ws.close(code=1008)                      # violación de política: sin clave válida u origen ajeno
        return
    await ws.accept()
    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_json({"type": "error", "detail": "JSON inválido"})
                continue

            action = msg.get("action", "")
            try:
                if action == "chat":
                    await _handle_chat(ws, msg)
                elif action == "load":
                    await _handle_load(ws, msg)
                elif action == "unload":
                    await _handle_unload(ws, msg)
                elif action == "telemetry":
                    await _handle_telemetry(ws)
                elif action == "models":
                    await _handle_models(ws)
                else:
                    await ws.send_json({"type": "error", "detail": f"Acción desconocida: {action}"})
            except Exception as e:
                await ws.send_json({"type": "error", "detail": str(e),
                                    "traceback": traceback.format_exc()})

    except WebSocketDisconnect:
        pass


async def _handle_chat(ws: WebSocket, msg: dict):
    """Procesa una petición de chat con streaming token a token."""
    model_id = msg.get("model_id", "")
    messages = msg.get("messages", [])
    top_k = msg.get("top_k", 0)

    if not model_id:
        await ws.send_json({"type": "error", "detail": "model_id es obligatorio"})
        return

    # Auto-cargar modelo si no está cargado
    if not _manager.is_loaded(model_id):
        info = _manager.get_model_info(model_id)
        if info is None:
            await ws.send_json({"type": "error", "detail": f"Modelo no encontrado: {model_id}"})
            return
        await ws.send_json({"type": "status", "detail": f"Cargando modelo {model_id}..."})
        try:
            await _manager.load_model(model_id)
        except Exception as e:
            await ws.send_json({"type": "error", "detail": f"Error cargando: {e}"})
            return
        await ws.send_json({"type": "status", "detail": f"Modelo {model_id} cargado."})

    temperature, top_p, max_tokens = muestreo(_manager, model_id, msg.get("temperature"), msg.get("top_p"), msg.get("max_tokens"))

    # Streaming de tokens
    async for chunk in _queue.submit(model_id, messages, max_tokens, temperature, top_p, top_k):
        if chunk["is_last"]:
            await ws.send_json({
                "type": "done",
                "prompt_tokens": chunk.get("prompt_tokens", 0),
                "generated_tokens": chunk.get("generated_tokens", 0),
                "tok_per_sec": round(chunk.get("tok_per_sec", 0), 1),
                "ttft_ms": round(chunk.get("ttft_ms", 0), 1),
                "total_time_s": round(chunk.get("total_time_s", 0), 2),
                "vram_peak_mb": round(chunk.get("vram_peak_mb", 0), 1),
            })
        else:
            await ws.send_json({
                "type": "token",
                "text": chunk["text"],
                "is_first": chunk["is_first"],
            })


async def _handle_load(ws: WebSocket, msg: dict):
    """Carga un modelo en VRAM."""
    model_id = msg.get("model_id", "")
    if not model_id:
        await ws.send_json({"type": "error", "detail": "model_id es obligatorio"})
        return

    await ws.send_json({"type": "status", "detail": f"Cargando {model_id}..."})
    try:
        loaded = await _manager.load_model(model_id)
        await ws.send_json({
            "type": "loaded",
            "model_id": model_id,
            "vram_mb": round(loaded.vram_mb, 1),
        })
    except Exception as e:
        await ws.send_json({"type": "error", "detail": str(e)})


async def _handle_unload(ws: WebSocket, msg: dict):
    """Descarga un modelo de VRAM."""
    model_id = msg.get("model_id", "")
    success = await _manager.unload_model(model_id)
    if success:
        await ws.send_json({"type": "unloaded", "model_id": model_id})
    else:
        await ws.send_json({"type": "error", "detail": f"Modelo no cargado: {model_id}"})


async def _handle_telemetry(ws: WebSocket):
    """Envía snapshot de telemetría."""
    stats = _telemetry.stats_resumen()
    stats["loaded_models"] = _manager.loaded_model_ids()
    stats["type"] = "telemetry"
    await ws.send_json(stats)


async def _handle_models(ws: WebSocket):
    """Envía lista de modelos."""
    models = []
    for info in _manager.list_models():
        models.append({
            "model_id": info.model_id,
            "type": info.model_type,
            "bits_per_weight": round(info.bits_per_weight, 2),
            "sqnr_db": round(info.sqnr_db_avg, 1),
            "file_size_gb": round(info.file_size_bytes / (1024**3), 2),
            "loaded": _manager.is_loaded(info.model_id),
        })
    await ws.send_json({"type": "models", "models": models})
