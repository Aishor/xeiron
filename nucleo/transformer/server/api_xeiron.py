# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# nucleo/transformer/server/api_xeiron.py
# -*- coding: utf-8 -*-
"""
API nativa XEIRON — endpoints propios del ecosistema XEIRON.

Expone funcionalidad que no existe en las APIs OpenAI/Ollama:
  - Gestión explícita de modelos (carga/descarga de VRAM)
  - Certificados de calidad embebidos (.xeiron SQNR/MSE por capa)
  - Telemetría en vivo (VRAM, tok/s, latencia)
  - Arena de comparación (mismo prompt contra múltiples variantes)
  - Re-escaneo del directorio de modelos
"""
from __future__ import annotations

import json
import time
from typing import Optional, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

router = APIRouter(prefix="/xeiron", tags=["xeiron"])

_manager = None
_queue = None
_telemetry = None


def init(manager, queue, telemetry):
    global _manager, _queue, _telemetry
    _manager = manager
    _queue = queue
    _telemetry = telemetry


# ═══════════════════════════════════════════════════════════════════════
# MODELOS DE DATOS
# ═══════════════════════════════════════════════════════════════════════

class LoadRequest(BaseModel):
    """Lo que se deje en None usa la configuración del servidor. Si el modelo ya está cargado con otras opciones, se recarga."""
    model_id: str
    variant: Optional[str] = None      # normal | mtp | kv4 | mtp-kv4
    vision: Optional[str] = None       # off | demanda | residente
    ctx: Optional[int] = None

class UnloadRequest(BaseModel):
    model_id: str

class ArenaRequest(BaseModel):
    """Mismo prompt contra múltiples variantes del mismo modelo."""
    models: List[str]         # IDs de modelos a comparar (ej. ["qwen3-4b", "qwen3-6b", "qwen3-8b"])
    prompt: str
    system: Optional[str] = "Eres un asistente útil, preciso y conciso."
    max_tokens: int = 256
    temperature: float = 0.0


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINTS — MODELOS
# ═══════════════════════════════════════════════════════════════════════

@router.get("/models")
async def list_models():
    """
    Lista TODOS los .xeiron disponibles con metadatos ricos:
    bits/peso, SQNR certificado, tamaño, tipo, estado de carga.
    """
    models = []
    loaded_ids = set(_manager.loaded_model_ids())
    for info in _manager.list_models():
        models.append({
            "model_id": info.model_id,
            "type": info.model_type,
            "arch_model_type": info.arch_model_type,
            "pipeline_class": info.pipeline_class,
            "bits_per_weight": round(info.bits_per_weight, 2),
            "sqnr_db_avg": round(info.sqnr_db_avg, 1),
            "num_params": info.num_params,
            "file_size_bytes": info.file_size_bytes,
            "file_size_gb": round(info.file_size_bytes / (1024**3), 2),
            "sha256": info.sha256_short,
            "loaded": info.model_id in loaded_ids,
            "has_embedded_config": info.has_embedded_config,
            "quality_certified": bool(info.quality_report),
        })
    return {"models": models, "total": len(models)}


@router.get("/models/{model_id}")
async def model_detail(model_id: str):
    """Detalles completos de un modelo, incluyendo certificado de calidad por capa."""
    info = _manager.get_model_info(model_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Modelo no encontrado: {model_id}")

    return {
        "model_id": info.model_id,
        "type": info.model_type,
        "bits_per_weight": round(info.bits_per_weight, 2),
        "sqnr_db_avg": round(info.sqnr_db_avg, 1),
        "num_params": info.num_params,
        "file_size_gb": round(info.file_size_bytes / (1024**3), 2),
        "sha256": info.sha256_short,
        "loaded": _manager.is_loaded(model_id),
        "arch_metadata": info.arch_metadata,
        "quality_report": info.quality_report,
    }


@router.post("/load")
async def load_model(req: LoadRequest):
    """Carga un modelo LLM en VRAM. Solo para modelos de tipo 'llm'."""
    info = _manager.get_model_info(req.model_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Modelo no encontrado: {req.model_id}")

    op = dict(variante=req.variant, vision=req.vision, ctx=req.ctx)
    if _manager.necesita_recarga(req.model_id, **op) and _queue is not None and _queue.ocupado(req.model_id):
        raise HTTPException(status_code=409, detail="El modelo está generando: espera a que termine para cambiar sus opciones.")
    try:
        loaded = await _manager.load_model(req.model_id, **op)
        return {
            "status": "loaded",
            "model_id": req.model_id,
            "vram_mb": round(loaded.vram_mb, 1),
            "variant": loaded.variante,
            "vision": loaded.vision_modo,
            "ctx": loaded.ctx,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Error cargando modelo: {e}")


@router.post("/unload")
async def unload_model(req: UnloadRequest):
    """Descarga un modelo de VRAM para liberar recursos."""
    success = await _manager.unload_model(req.model_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Modelo no está cargado: {req.model_id}")
    return {"status": "unloaded", "model_id": req.model_id}


@router.post("/rescan")
async def rescan_models():
    """Re-escanea el directorio de modelos (útil si se añaden .xeiron nuevos)."""
    count = _manager.rescan()
    return {"status": "ok", "models_found": count}


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINTS — TELEMETRÍA
# ═══════════════════════════════════════════════════════════════════════

@router.get("/telemetry")
async def get_telemetry():
    """Telemetría en vivo: VRAM, GPU, tok/s, sesión activa."""
    stats = _telemetry.stats_resumen()
    stats["loaded_models"] = _manager.loaded_model_ids()
    stats["models"] = [_detalle_cargado(i, m) for i, m in list(getattr(_manager, "loaded", {}).items())]
    stats["queued"] = {i: _queue.en_espera(i) for i in stats["loaded_models"]} if _queue is not None else {}
    return stats


def _detalle_cargado(model_id, cargado) -> dict:
    """Variante, contexto y contadores propios del decodificador (MTP y cache de prefijo), si los tiene."""
    d = {"model_id": model_id, "variant": getattr(cargado, "variante", None), "ctx": getattr(cargado, "ctx", None),
         "vision": getattr(cargado, "vision_modo", "off"),
         "vram_mb": getattr(cargado, "vram_mb", None), "loaded_at": getattr(cargado, "loaded_at", None)}
    decoder = getattr(cargado, "decoder", None)
    mtp = getattr(decoder, "stats", None)
    if isinstance(mtp, dict) and mtp.get("ciclos"):
        d["mtp"] = {"cycles": mtp["ciclos"], "accepted": mtp["aceptados"],
                    "tokens_per_cycle": round((mtp["ciclos"] + mtp["aceptados"]) / mtp["ciclos"], 2)}
    prefijo = getattr(getattr(decoder, "_prefijo", None), "stats", None)
    if isinstance(prefijo, dict):
        d["prefix"] = {"requests": prefijo.get("peticiones", 0), "reused_requests": prefijo.get("reusadas", 0),
                       "reused_tokens": prefijo.get("tokens_reusados", 0), "total_tokens": prefijo.get("tokens_totales", 0)}
    return d


@router.get("/telemetry/history")
async def get_telemetry_history():
    """Histórico de las últimas sesiones de inferencia."""
    historial = _telemetry.historial()
    return {
        "sessions": [
            {
                "request_id": s.request_id,
                "model_id": s.model_id,
                "prompt_tokens": s.prompt_tokens,
                "generated_tokens": s.generated_tokens,
                "tok_per_sec": round(s.tok_per_sec, 1),
                "ttft_ms": round(s.ttft_ms, 1),
                "total_time_s": round(s.total_time_s, 2),
                "vram_peak_mb": round(s.vram_peak_mb, 1),
                "reused_tokens": s.reused_tokens,
                "prefill_tok_s": round(s.prefill_tok_s, 1),
                "finish_reason": s.finish_reason,
                "t": s.wall_start,
            }
            for s in historial
        ]
    }


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINTS — ARENA (Comparador lado a lado)
# ═══════════════════════════════════════════════════════════════════════

@router.post("/arena")
async def arena_compare(req: ArenaRequest):
    """
    Comparador tipo "Model Arena": mismo prompt contra N variantes.

    Carga cada modelo secuencialmente (la GPU no permite más de uno grande
    a la vez), ejecuta la inferencia, y devuelve los resultados con
    tok/s, VRAM y SQNR certificado de cada variante.

    NOTA: Al ser secuencial, el tiempo total es la suma de carga + inferencia
    de cada modelo. Esto es inherente a la limitación de VRAM.
    """
    if len(req.models) < 2:
        raise HTTPException(status_code=400, detail="Se requieren al menos 2 modelos para la arena.")
    if len(req.models) > 5:
        raise HTTPException(status_code=400, detail="Máximo 5 modelos por arena.")

    results = []
    messages = [
        {"role": "system", "content": req.system},
        {"role": "user", "content": req.prompt},
    ]

    for model_id in req.models:
        info = _manager.get_model_info(model_id)
        if info is None:
            results.append({"model_id": model_id, "error": "Modelo no encontrado"})
            continue
        if info.model_type != "llm":
            results.append({"model_id": model_id, "error": "Solo modelos LLM"})
            continue

        try:
            # Cargar modelo (descarga el anterior automáticamente si no cabe)
            await _manager.load_model(model_id)

            # Generar respuesta
            full_text = ""
            stats = {}
            async for chunk in _queue.submit(model_id, messages, req.max_tokens, req.temperature):
                if chunk["is_last"]:
                    stats = chunk
                else:
                    full_text += chunk["text"]

            results.append({
                "model_id": model_id,
                "response": full_text,
                "bits_per_weight": round(info.bits_per_weight, 2),
                "sqnr_db": round(info.sqnr_db_avg, 1),
                "tok_per_sec": round(stats.get("tok_per_sec", 0), 1),
                "ttft_ms": round(stats.get("ttft_ms", 0), 1),
                "total_time_s": round(stats.get("total_time_s", 0), 2),
                "vram_peak_mb": round(stats.get("vram_peak_mb", 0), 1),
                "generated_tokens": stats.get("generated_tokens", 0),
                "quality_certified": bool(info.quality_report),
            })

        except Exception as e:
            results.append({"model_id": model_id, "error": str(e)})

    return {
        "prompt": req.prompt,
        "results": results,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
    }
