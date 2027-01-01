# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# nucleo/transformer/server/api_openai.py
# -*- coding: utf-8 -*-
"""
Router compatible con la API de OpenAI.

Endpoints:
  - POST /v1/chat/completions  (con y sin streaming SSE, con `tools` / `tool_calls`)
  - POST /v1/completions       (prompt directo)
  - GET  /v1/models            (lista de modelos disponibles)

Los nombres de modelo en la API mapean directamente a un .xeiron concreto
(ej. "qwen3-4b-vbr-4b"), permitiendo al usuario elegir variante de bits
desde el propio cliente (Open WebUI, Cline, curl, Claude Code, etc.).

Function calling: `tools` se pasa a la plantilla de chat del modelo (que ya sabe describirlas) y la respuesta
`<tool_call>...` se convierte en `tool_calls` de OpenAI (ver tool_calls.py). Es lo que necesitan los agentes
(Cline, Continue...) para leer/editar archivos y ejecutar comandos.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from nucleo.common import autenticidad
from nucleo.transformer.server.model_manager import ajustes_de_respuesta, defecto_de, muestreo, muestreo_por_defecto
from nucleo.transformer.server.tool_calls import ToolStreamSplitter, parse_tool_calls
from nucleo.transformer.server.inference_queue import ColaLlena
from nucleo.transformer.vision_runtime import MAX_IMAGENES, ErrorImagen, decodificar_base64

router = APIRouter(prefix="/v1", tags=["openai"])

# Referencias globales — se inyectan desde main.py
_manager = None
_queue = None

# Segundos entre latidos SSE durante el prefill (prompts de agente de 10-20K tokens tardan decenas de segundos)
_LATIDO_S = 10.0


def init(manager, queue):
    """Inyección de dependencias desde main.py."""
    global _manager, _queue
    _manager = manager
    _queue = queue


# ═══════════════════════════════════════════════════════════════════════
# MODELOS DE DATOS (formato OpenAI)
# ═══════════════════════════════════════════════════════════════════════

class ChatMessage(BaseModel):
    role: str
    content: Optional[Union[str, List[Any]]] = None
    tool_calls: Optional[List[Any]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 1.0
    top_k: Optional[int] = 0
    stream: Optional[bool] = False
    stream_options: Optional[Dict[str, Any]] = None
    stop: Optional[Union[str, List[str]]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None


class CompletionRequest(BaseModel):
    model: str
    prompt: str
    max_tokens: Optional[int] = None
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 1.0
    stream: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None


def _lista_stop(stop) -> Optional[List[str]]:
    if stop is None:
        return None
    return [stop] if isinstance(stop, str) else list(stop)


def _texto_contenido(content) -> str:
    """content de OpenAI: str, None o lista de partes. Del texto se conservan las partes 'text'; las imágenes se omiten con un
    aviso (modelo cargado sin visión: los tokens de visión de la plantilla romperían el prompt)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    trozos = []
    for parte in content:
        if isinstance(parte, str):
            trozos.append(parte)
        elif isinstance(parte, dict):
            if parte.get("type") in (None, "text", "input_text") and "text" in parte:
                trozos.append(str(parte["text"]))
            elif parte.get("type") in ("image_url", "image", "input_image"):
                trozos.append("[imagen omitida: el modelo está cargado sin visión]")
    return "\n".join(trozos)


def _imagen_de_parte(parte) -> Optional[bytes]:
    """Bytes de una parte de imagen de OpenAI (image_url / input_image, en base64), o None si la parte no es una imagen."""
    if not isinstance(parte, dict) or parte.get("type") not in ("image_url", "image", "input_image"):
        return None
    u = parte.get("image_url") or parte.get("image")
    return decodificar_base64(u.get("url") if isinstance(u, dict) else u)


def _contenido_con_imagenes(content) -> Union[str, List[Dict[str, Any]]]:
    """Partes para la plantilla de Qwen: texto e imágenes (bytes) en su orden. Sin imágenes, el texto de siempre."""
    if not isinstance(content, list) or not any(isinstance(p, dict) and p.get("type") in ("image_url", "image", "input_image")
                                                for p in content):
        return _texto_contenido(content)
    partes: List[Dict[str, Any]] = []
    for p in content:
        im = _imagen_de_parte(p)
        if im is not None:
            partes.append({"type": "image", "image": im})
        elif _texto_contenido([p]):
            partes.append({"type": "text", "text": _texto_contenido([p])})
    return partes


def _escapar_hueco(content):
    """Un texto que contenga el token de imagen tal cual (código fuente, p. ej.) no debe contar como hueco de imagen."""
    if isinstance(content, str):
        return content.replace("<|image_pad|>", "<| image_pad |>").replace("<|patch|>", "<| patch |>")
    return [{**p, "text": _escapar_hueco(p["text"])} if "text" in p else p for p in content]


def vision_activa(model: str) -> bool:
    cargado = _manager.get_loaded(model) if _manager is not None else None
    return getattr(cargado, "vision", None) is not None


def _argumentos_dict(args) -> Dict[str, Any]:
    """La plantilla de Qwen itera `arguments|items`: tiene que ser un dict, no el JSON en texto de OpenAI."""
    if isinstance(args, dict):
        return args
    if isinstance(args, str) and args.strip():
        try:
            v = json.loads(args)
            return v if isinstance(v, dict) else {"input": v}
        except ValueError:
            return {"input": args}
    return {}


def _normalizar_mensajes(msgs: List[ChatMessage], vision: bool = False) -> List[Dict[str, Any]]:
    """Mensajes OpenAI -> los que espera apply_chat_template. Reglas de la plantilla de Qwen: el system, si existe, va
    solo y primero (varios se fusionan; uno que aparezca después pasa a ser un mensaje de usuario).
    vision: conserva las imágenes de los mensajes de usuario y de herramienta (ErrorImagen si alguna no es válida)."""
    salida: List[Dict[str, Any]] = []
    sistema: List[str] = []
    for m in msgs:
        rol = "system" if m.role == "developer" else m.role
        texto = _texto_contenido(m.content)
        if rol == "system":
            if not salida:
                sistema.append(texto)
                continue
            rol = "user"
        con_imagen = vision and rol in ("user", "tool")
        msg: Dict[str, Any] = {"role": rol, "content": _contenido_con_imagenes(m.content) if con_imagen else texto}
        if rol == "assistant" and m.tool_calls:
            llamadas = []
            for c in m.tool_calls:
                f = c.get("function", c) if isinstance(c, dict) else {}
                llamadas.append({"id": c.get("id") if isinstance(c, dict) else None, "type": "function",
                                 "function": {"name": f.get("name", ""), "arguments": _argumentos_dict(f.get("arguments"))}})
            msg["tool_calls"] = llamadas
        if rol == "tool":                    # la plantilla de Muse exige saber a que llamada responde (la de Qwen lo ignora)
            for campo in ("tool_call_id", "name"):
                if getattr(m, campo, None):
                    msg[campo] = getattr(m, campo)
        salida.append(msg)
    if any(sistema):
        salida.insert(0, {"role": "system", "content": "\n\n".join(s for s in sistema if s)})
    n = sum(1 for m in salida if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image")
    if n > MAX_IMAGENES:
        raise ErrorImagen(f"{n} imágenes en la petición: el máximo es {MAX_IMAGENES}")
    if n:
        for m in salida:
            m["content"] = _escapar_hueco(m["content"])
    return salida


# ═══════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════

@router.get("/models")
async def list_models():
    """Lista modelos disponibles en formato OpenAI."""
    models_data = []
    for info in _manager.list_llm_models():
        cargado = _manager.get_loaded(info.model_id)
        propios = ajustes_de_respuesta(_manager, info.model_id)
        models_data.append({
            "id": info.model_id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "xeiron",
            "permission": [],
            "root": info.model_id,
            "parent": None,
            # Metadatos XEIRON extendidos (no estándar OpenAI, pero útiles)
            "meta": {
                "bits_per_weight": info.bits_per_weight,
                "sqnr_db": info.sqnr_db_avg,
                "firma": autenticidad.estado(info.xeiron_path)["estado"],
                "loaded": cargado is not None,
                "file_size_gb": round(info.file_size_bytes / (1024**3), 2),
                # Solo con el modelo cargado: lo que hay que poner como "context window" en Cline / Open WebUI
                "variant": cargado.variante if cargado else None,
                "context_window": cargado.ctx if cargado else None,
                "has_mtp": info.has_mtp,
                "has_vision": info.has_vision,
                "vision": getattr(cargado, "vision_modo", "off") if cargado else None,
                # Solo si el modelo pide una propia (Cascade-3) o el usuario la fijó en su ficha: las herramientas MCP la usan en lugar de la suya
                "temperature": propios.get("temperatura", muestreo_por_defecto(info)[0] or None),
                "max_tokens": propios.get("max_tokens"),
                "thinking": propios.get("razonamiento", defecto_de(info, _manager.config)["razonamiento"]) == "si",      # si el cliente no dice nada
            },
        })
    return {"object": "list", "data": models_data}


async def _asegurar_cargado(model: str):
    if not _manager.is_loaded(model):
        if _manager.get_model_info(model) is None:
            raise HTTPException(status_code=404, detail=f"Modelo no encontrado: {model}")
        try:
            await _manager.load_model(model)
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Error cargando modelo: {e}")


@router.post("/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    """
    POST /v1/chat/completions — endpoint principal.
    Compatible con OpenAI SDK, Open WebUI, Cline y cualquier cliente OpenAI-compat.
    """
    await _asegurar_cargado(req.model)

    try:
        messages = _normalizar_mensajes(req.messages, vision_activa(req.model))
    except ErrorImagen as e:
        return _error_json(400, str(e))
    if not any(m["role"] == "user" for m in messages):
        raise HTTPException(status_code=400, detail="La conversación necesita al menos un mensaje de usuario.")
    tools = req.tools if (req.tools and req.tool_choice != "none") else None
    kw = req.chat_template_kwargs or {}
    pensar = kw.get("enable_thinking")
    dado = req.model_fields_set
    temperatura, top_p, maximo = muestreo(_manager, req.model, (req.temperature or 0.0) if "temperature" in dado else None,
                                          (req.top_p or 1.0) if "top_p" in dado else None, req.max_completion_tokens or req.max_tokens)

    p = dict(
        request_id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=req.model,
        messages=messages,
        max_tokens=maximo,
        temperature=temperatura,
        top_p=top_p,
        top_k=req.top_k or 0,
        stop=_lista_stop(req.stop),
        tools=tools,
        pensar=pensar,
    )
    if req.stream:
        usage = bool((req.stream_options or {}).get("include_usage"))
        return StreamingResponse(_stream_sse(usage=usage, **p), media_type="text/event-stream")
    return await _generate_complete(**p)


@router.post("/completions")
async def completions(req: CompletionRequest):
    """POST /v1/completions — prompt directo (sin chat template)."""
    await _asegurar_cargado(req.model)

    request_id = f"cmpl-{uuid.uuid4().hex[:12]}"
    created_time = int(time.time())
    messages = [{"role": "user", "content": req.prompt}]
    max_tokens = req.max_tokens or _queue.manager.config.default_max_tokens

    if req.stream:
        return StreamingResponse(
            _stream_sse_completion(request_id, created_time, req.model, messages,
                                    max_tokens, req.temperature or 0.0,
                                    req.top_p or 1.0, 0, _lista_stop(req.stop)),
            media_type="text/event-stream",
        )
    else:
        return await _generate_complete_plain(request_id, created_time, req.model, messages,
                                               max_tokens, req.temperature or 0.0,
                                               req.top_p or 1.0, 0, _lista_stop(req.stop))


# ═══════════════════════════════════════════════════════════════════════
# STREAMING SSE (Server-Sent Events)
# ═══════════════════════════════════════════════════════════════════════

def _error_json(status: int, mensaje: str) -> JSONResponse:
    """Error en el formato de OpenAI ({"error": {...}}): los SDK y Cline lo leen; con el codigo context_length_exceeded
    saben que tienen que recortar el historial."""
    return JSONResponse(status_code=status, content={"error": {
        "message": mensaje, "type": "invalid_request_error" if status < 500 else "server_error",
        "code": "context_length_exceeded" if "context_length_exceeded" in mensaje else None}})


def _sse(obj) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _chunk(request_id, created, model, delta, finish=None) -> dict:
    return {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


async def _stream_sse(request_id, created, model, messages, max_tokens, temperature, top_p, top_k, stop,
                      tools=None, pensar=None, usage=False):
    """Generador SSE para /v1/chat/completions con stream=true."""
    yield _sse(_chunk(request_id, created, model, {"role": "assistant"}))

    splitter = ToolStreamSplitter(activo=bool(tools))
    stats: Dict[str, Any] = {}
    try:
        async for chunk in _queue.submit(model, messages, max_tokens, temperature, top_p, top_k, stop,
                                         enable_thinking=pensar, tools=tools, heartbeat_s=_LATIDO_S,
                                         request_id=request_id):
            if chunk.get("heartbeat"):
                yield ": keep-alive\n\n"          # comentario SSE: lo ignoran los clientes pero mantiene viva la conexión
                continue
            if chunk["is_last"]:
                stats = chunk
                break
            if chunk.get("reasoning"):
                yield _sse(_chunk(request_id, created, model, {"reasoning_content": chunk["reasoning"]}))
                continue
            visible = splitter.feed(chunk["text"])
            if visible:
                yield _sse(_chunk(request_id, created, model, {"content": visible}))
    except Exception as e:                       # prompt demasiado largo, fallo del kernel...
        yield _sse({"error": {"message": str(e), "type": "server_error",
                            "code": "context_length_exceeded" if "context_length_exceeded" in str(e) else None}})
        yield "data: [DONE]\n\n"
        return

    resto = splitter.finish()
    if resto:
        yield _sse(_chunk(request_id, created, model, {"content": resto}))
    razon = stats.get("finish_reason", "stop")
    if splitter.en_llamada:
        antes, llamadas = parse_tool_calls(splitter.bloque, tools, cortado=razon == "length")
        if antes:
            yield _sse(_chunk(request_id, created, model, {"content": antes}))
        for i, c in enumerate(llamadas):
            yield _sse(_chunk(request_id, created, model, {"tool_calls": [{"index": i, **c}]}))
        if llamadas and razon != "length":   # un corte por max_tokens se sigue anunciando como "length"
            razon = "tool_calls"
    yield _sse(_chunk(request_id, created, model, {}, razon))
    if usage:
        p, c = stats.get("prompt_tokens", 0), stats.get("generated_tokens", 0)
        yield _sse({"id": request_id, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [], "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c},
                    # medido aquí: el cliente no ve los tokens del razonamiento oculto y, con su reloj, le saldría una velocidad falsa
                    "xeiron": {"tok_per_sec": round(stats.get("tok_per_sec", 0.0), 1), "ttft_ms": round(stats.get("ttft_ms", 0.0), 1)}})
    yield "data: [DONE]\n\n"


async def _generate_complete(request_id, created, model, messages, max_tokens, temperature, top_p, top_k, stop,
                             tools=None, pensar=None):
    """Modo no-streaming: acumula toda la respuesta y devuelve JSON."""
    full_text = razonado = ""
    stats: Dict[str, Any] = {}
    try:
        async for chunk in _queue.submit(model, messages, max_tokens, temperature, top_p, top_k, stop,
                                         enable_thinking=pensar, tools=tools, request_id=request_id):
            if chunk["is_last"]:
                stats = chunk
            else:
                full_text += chunk["text"]
                razonado += chunk.get("reasoning", "")
    except ColaLlena as e:
        return _error_json(429, str(e))
    except ValueError as e:
        return _error_json(400, str(e))
    except RuntimeError as e:
        return _error_json(500, str(e))

    razon = stats.get("finish_reason", "stop")
    mensaje: Dict[str, Any] = {"role": "assistant", "content": full_text}
    if tools:
        contenido, llamadas = parse_tool_calls(full_text, tools, cortado=razon == "length")
        if llamadas:
            mensaje = {"role": "assistant", "content": contenido or None, "tool_calls": llamadas}
            if razon != "length":            # un corte por max_tokens se sigue anunciando como "length"
                razon = "tool_calls"
    if razonado:
        mensaje["reasoning_content"] = razonado
    p, c = stats.get("prompt_tokens", 0), stats.get("generated_tokens", 0)
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "message": mensaje, "finish_reason": razon}],
        "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c},
    }


async def _stream_sse_completion(request_id, created, model, messages, max_tokens,
                                  temperature, top_p, top_k, stop):
    """SSE para /v1/completions."""
    async for chunk in _queue.submit(model, messages, max_tokens, temperature, top_p, top_k, stop):
        if chunk["is_last"]:
            stop_chunk = {
                "id": request_id, "object": "text_completion", "created": created,
                "model": model,
                "choices": [{"text": "", "index": 0, "finish_reason": chunk.get("finish_reason", "stop")}],
            }
            yield _sse(stop_chunk)
            break
        yield _sse({'id': request_id, 'object': 'text_completion', 'created': created, 'model': model,
                    'choices': [{'text': chunk['text'], 'index': 0, 'finish_reason': None}]})
    yield "data: [DONE]\n\n"


async def _generate_complete_plain(request_id, created, model, messages, max_tokens,
                                    temperature, top_p, top_k, stop):
    """Modo no-streaming para /v1/completions."""
    full_text = ""
    stats: Dict[str, Any] = {}
    try:
        async for chunk in _queue.submit(model, messages, max_tokens, temperature, top_p, top_k, stop):
            if chunk["is_last"]:
                stats = chunk
            else:
                full_text += chunk["text"]
    except ColaLlena as e:
        raise HTTPException(status_code=429, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    p, c = stats.get("prompt_tokens", 0), stats.get("generated_tokens", 0)
    return {
        "id": request_id, "object": "text_completion", "created": created, "model": model,
        "choices": [{"text": full_text, "index": 0, "finish_reason": stats.get("finish_reason", "stop")}],
        "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c},
    }
