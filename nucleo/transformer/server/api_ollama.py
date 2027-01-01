# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# nucleo/transformer/server/api_ollama.py
# -*- coding: utf-8 -*-
"""
Router compatible con la API de Ollama.

Superficie mínima compatible para que herramientas que hablan "Ollama"
(plugins de editores, extensiones de navegador, apps de chat) funcionen
apuntando aquí sin configuración especial.

Endpoints:
  - POST /api/generate   (prompt directo, NDJSON streaming)
  - POST /api/chat       (chat con historial, NDJSON streaming)
  - GET  /api/tags       (lista de modelos)
  - POST /api/show       (detalles de un modelo)

El streaming de Ollama usa NDJSON (newline-delimited JSON), no SSE.
"""
from __future__ import annotations

import json
import time
from typing import Any, List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from nucleo.common import autenticidad
from nucleo.transformer.server.model_manager import muestreo
from nucleo.transformer.server.api_openai import ChatMessage, _normalizar_mensajes, vision_activa
from nucleo.transformer.vision_runtime import ErrorImagen
from nucleo.transformer.server.tool_calls import ToolStreamSplitter, parse_tool_calls
from nucleo.transformer.server.inference_queue import ColaLlena

router = APIRouter(prefix="/api", tags=["ollama"])

# Referencias globales — se inyectan desde main.py
_manager = None
_queue = None


def init(manager, queue):
    global _manager, _queue
    _manager = manager
    _queue = queue


# ═══════════════════════════════════════════════════════════════════════
# MODELOS DE DATOS (formato Ollama)
# ═══════════════════════════════════════════════════════════════════════

class OllamaMessage(BaseModel):
    role: str
    content: Optional[str] = ""
    tool_calls: Optional[List[Any]] = None          # [{"function": {"name": ..., "arguments": {...}}}]
    tool_name: Optional[str] = None
    images: Optional[List[str]] = None              # base64; se omiten con un aviso si el modelo se cargó sin visión

class OllamaGenerateRequest(BaseModel):
    model: str
    prompt: str
    system: Optional[str] = None
    stream: Optional[bool] = True
    options: Optional[dict] = None

class OllamaChatRequest(BaseModel):
    model: str
    messages: List[OllamaMessage]
    stream: Optional[bool] = True
    options: Optional[dict] = None
    tools: Optional[List[dict]] = None
    think: Optional[bool] = None


def _max_tokens(opts: dict) -> Optional[int]:
    """num_predict de Ollama: ausente, -1 (sin limite) o -2 (llenar contexto) -> None: el valor de la ficha o el del servidor."""
    n = opts.get("num_predict")
    return n if isinstance(n, int) and n > 0 else None


def _ollama_tool_calls(llamadas: list) -> list:
    """tool_calls de OpenAI (arguments en texto JSON) -> formato Ollama (arguments como objeto)."""
    return [{"id": c["id"], "function": {"index": i, "name": c["function"]["name"],
                                          "arguments": json.loads(c["function"]["arguments"])}}
            for i, c in enumerate(llamadas)]

class OllamaShowRequest(BaseModel):
    model: str  # Cambio a solo model, name es alias
    name: Optional[str] = None


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════

@router.get("/tags")
async def list_tags():
    """GET /api/tags — lista modelos disponibles en formato Ollama."""
    models = []
    for info in _manager.list_llm_models():
        models.append({
            "name": info.model_id,
            "model": info.model_id,
            "modified_at": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()),
            "size": info.file_size_bytes,
            "digest": f"sha256:{info.sha256_short}" if info.sha256_short else "",
            "details": {
                "parent_model": "",
                "format": "xeiron",
                "family": info.arch_model_type or "unknown",
                "families": [info.arch_model_type] if info.arch_model_type else [],
                "parameter_size": _format_params(info.num_params),
                "quantization_level": f"CEQ11-{info.bits_per_weight:.0f}b",
            },
        })
    return {"models": models}


@router.post("/show")
async def show_model(req: OllamaShowRequest):
    """POST /api/show — detalles de un modelo específico."""
    model_name = req.name or req.model
    info = _manager.get_model_info(model_name)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Modelo no encontrado: {model_name}")

    cargado = _manager.get_loaded(info.model_id)
    return {
        "modelfile": f"# XEIRON Model: {info.model_id}\nFROM {info.xeiron_path}\n",
        "parameters": f"bits_per_weight {info.bits_per_weight:.1f}\nsqnr_db {info.sqnr_db_avg:.1f}",
        "template": "",
        # Los clientes recientes (Cline, Open WebUI) miran esto para decidir si usan llamadas a herramientas nativas
        "capabilities": (["completion", "tools"] if info.model_type == "llm" else ["completion"])
                        + (["vision"] if (cargado.vision is not None if cargado else info.has_vision and _manager.config.vision != "off") else []),
        "details": {
            "parent_model": "",
            "format": "xeiron",
            "family": info.arch_model_type,
            "families": [info.arch_model_type] if info.arch_model_type else [],
            "parameter_size": _format_params(info.num_params),
            "quantization_level": f"CEQ11-{info.bits_per_weight:.0f}b",
        },
        "model_info": {
            "general.architecture": info.arch_model_type,
            "general.file_type": "xeiron_ceq_v11",
            "general.parameter_count": info.num_params,
            "xeiron.bits_per_weight": info.bits_per_weight,
            "xeiron.sqnr_db": info.sqnr_db_avg,
            "xeiron.firma": autenticidad.estado(info.xeiron_path)["estado"],
            "xeiron.quality_certified": bool(info.quality_report),
            # contexto real del decodificador si el modelo esta cargado (si no, el maximo configurado)
            f"{info.arch_model_type or 'xeiron'}.context_length": cargado.ctx if cargado else _manager.config.ctx or _manager.config.max_seq_len,
        },
    }


@router.post("/generate")
async def generate(req: OllamaGenerateRequest):
    """POST /api/generate — prompt directo con streaming NDJSON."""
    # Auto-cargar modelo
    if not _manager.is_loaded(req.model):
        if _manager.get_model_info(req.model) is None:
            raise HTTPException(status_code=404, detail=f"Modelo no encontrado: {req.model}")
        try:
            await _manager.load_model(req.model)
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Error cargando modelo: {e}")

    messages = []
    if req.system:
        messages.append({"role": "system", "content": req.system})
    messages.append({"role": "user", "content": req.prompt})

    opts = req.options or {}
    temperature, top_p, max_tokens = muestreo(_manager, req.model, opts.get("temperature"), opts.get("top_p"), _max_tokens(opts))
    top_k = opts.get("top_k", 0)

    if req.stream:
        return StreamingResponse(
            _stream_ndjson_generate(req.model, messages, max_tokens, temperature, top_p, top_k),
            media_type="application/x-ndjson",
        )
    else:
        return await _complete_generate(req.model, messages, max_tokens, temperature, top_p, top_k)


@router.post("/chat")
async def chat(req: OllamaChatRequest):
    """POST /api/chat — chat con historial, streaming NDJSON."""
    if not _manager.is_loaded(req.model):
        if _manager.get_model_info(req.model) is None:
            raise HTTPException(status_code=404, detail=f"Modelo no encontrado: {req.model}")
        try:
            await _manager.load_model(req.model)
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Error cargando modelo: {e}")

    msgs = [ChatMessage(role=m.role, tool_calls=m.tool_calls, name=m.tool_name,
                        content=[{"type": "text", "text": m.content or ""}] + [{"type": "image", "image": i} for i in m.images])
            if m.images else m for m in req.messages]
    try:
        messages = _normalizar_mensajes(msgs, vision_activa(req.model))
    except ErrorImagen as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not any(m["role"] == "user" for m in messages):
        raise HTTPException(status_code=400, detail="La conversación necesita al menos un mensaje de usuario.")
    opts = req.options or {}
    temperature, top_p, max_tokens = muestreo(_manager, req.model, opts.get("temperature"), opts.get("top_p"), _max_tokens(opts))
    top_k = opts.get("top_k", 0)
    stop = opts.get("stop")
    stop = [stop] if isinstance(stop, str) else stop
    kw = dict(stop=stop, tools=req.tools or None, enable_thinking=req.think)

    if req.stream:
        return StreamingResponse(
            _stream_ndjson_chat(req.model, messages, max_tokens, temperature, top_p, top_k, **kw),
            media_type="application/x-ndjson",
        )
    else:
        return await _complete_chat(req.model, messages, max_tokens, temperature, top_p, top_k, **kw)


# ═══════════════════════════════════════════════════════════════════════
# STREAMING NDJSON (formato Ollama)
# ═══════════════════════════════════════════════════════════════════════

async def _stream_ndjson_generate(model, messages, max_tokens, temperature, top_p, top_k):
    """NDJSON streaming para /api/generate."""
    async for chunk in _queue.submit(model, messages, max_tokens, temperature, top_p, top_k):
        if chunk["is_last"]:
            final = {
                "model": model,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()),
                "response": "",
                "done": True,
                "done_reason": "stop",
                "total_duration": int(chunk.get("total_time_s", 0) * 1_000_000_000),
                "prompt_eval_count": chunk.get("prompt_tokens", 0),
                "eval_count": chunk.get("generated_tokens", 0),
                "eval_duration": int(chunk.get("total_time_s", 0) * 1_000_000_000),
            }
            yield json.dumps(final) + "\n"
        else:
            yield json.dumps({
                "model": model,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()),
                "response": chunk["text"],
                "done": False,
            }) + "\n"


async def _complete_generate(model, messages, max_tokens, temperature, top_p, top_k):
    """No-streaming para /api/generate."""
    full_text = ""
    stats = {}
    async for chunk in _queue.submit(model, messages, max_tokens, temperature, top_p, top_k):
        if chunk["is_last"]:
            stats = chunk
        else:
            full_text += chunk["text"]
    return {
        "model": model,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()),
        "response": full_text,
        "done": True,
        "done_reason": "stop",
        "total_duration": int(stats.get("total_time_s", 0) * 1_000_000_000),
        "prompt_eval_count": stats.get("prompt_tokens", 0),
        "eval_count": stats.get("generated_tokens", 0),
        "eval_duration": int(stats.get("total_time_s", 0) * 1_000_000_000),
    }


def _ahora() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())


async def _stream_ndjson_chat(model, messages, max_tokens, temperature, top_p, top_k,
                              stop=None, tools=None, enable_thinking=None):
    """NDJSON streaming para /api/chat. Con `tools`, el bloque <tool_call> del modelo no se emite como texto: sale como
    message.tool_calls (formato Ollama) justo antes del chunk final."""
    splitter = ToolStreamSplitter(activo=bool(tools))

    def linea(msg, **extra):
        return json.dumps({"model": model, "created_at": _ahora(), "message": {"role": "assistant", **msg},
                           "done": False, **extra}) + "\n"

    stats = {}
    try:
        async for chunk in _queue.submit(model, messages, max_tokens, temperature, top_p, top_k, stop,
                                         enable_thinking=enable_thinking, tools=tools, heartbeat_s=10.0):
            if chunk.get("heartbeat"):
                yield linea({"content": ""})              # chunk vacio valido: mantiene viva la conexion durante el prefill
                continue
            if chunk["is_last"]:
                stats = chunk
                break
            visible = splitter.feed(chunk["text"])
            if visible:
                yield linea({"content": visible})
    except Exception as e:                                # prompt demasiado largo, fallo del kernel...
        yield json.dumps({"error": str(e)}) + "\n"
        return

    resto = splitter.finish()
    if resto:
        yield linea({"content": resto})
    if splitter.en_llamada:
        antes, llamadas = parse_tool_calls(splitter.bloque, tools, cortado=stats.get("finish_reason") == "length")
        if antes:
            yield linea({"content": antes})
        if llamadas:
            yield linea({"content": "", "tool_calls": _ollama_tool_calls(llamadas)})
    yield json.dumps({
        "model": model,
        "created_at": _ahora(),
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "done_reason": "length" if stats.get("finish_reason") == "length" else "stop",
        "total_duration": int(stats.get("total_time_s", 0) * 1_000_000_000),
        "prompt_eval_count": stats.get("prompt_tokens", 0),
        "eval_count": stats.get("generated_tokens", 0),
        "eval_duration": int(stats.get("total_time_s", 0) * 1_000_000_000),
    }) + "\n"


async def _complete_chat(model, messages, max_tokens, temperature, top_p, top_k,
                         stop=None, tools=None, enable_thinking=None):
    """No-streaming para /api/chat."""
    full_text = ""
    stats = {}
    try:
        async for chunk in _queue.submit(model, messages, max_tokens, temperature, top_p, top_k, stop,
                                         enable_thinking=enable_thinking, tools=tools):
            if chunk["is_last"]:
                stats = chunk
            else:
                full_text += chunk["text"]
    except ColaLlena as e:
        raise HTTPException(status_code=429, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    mensaje = {"role": "assistant", "content": full_text}
    if tools:
        contenido, llamadas = parse_tool_calls(full_text, tools, cortado=stats.get("finish_reason") == "length")
        if llamadas:
            mensaje = {"role": "assistant", "content": contenido, "tool_calls": _ollama_tool_calls(llamadas)}
    return {
        "model": model,
        "created_at": _ahora(),
        "message": mensaje,
        "done": True,
        "done_reason": "length" if stats.get("finish_reason") == "length" else "stop",
        "total_duration": int(stats.get("total_time_s", 0) * 1_000_000_000),
        "prompt_eval_count": stats.get("prompt_tokens", 0),
        "eval_count": stats.get("generated_tokens", 0),
        "eval_duration": int(stats.get("total_time_s", 0) * 1_000_000_000),
    }


# ═══════════════════════════════════════════════════════════════════════
# UTILIDADES
# ═══════════════════════════════════════════════════════════════════════

def _format_params(num_params: int) -> str:
    """Formatea número de parámetros como string legible (ej. '4.0B', '27B')."""
    if num_params >= 1_000_000_000:
        return f"{num_params / 1_000_000_000:.1f}B"
    elif num_params >= 1_000_000:
        return f"{num_params / 1_000_000:.1f}M"
    return str(num_params)
