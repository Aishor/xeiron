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
import sys
import time
from typing import Any, Dict, Optional, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from nucleo.common import autenticidad
from nucleo.transformer.server import perfiles
from nucleo.transformer.server.model_manager import ajustes_de_respuesta, defecto_de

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
    profile: Optional[str] = None      # perfil de la ficha (auto, rapido, contexto, imagenes, calidad o uno propio)
    draft: Optional[str] = None        # borrador: si | no | auto
    settings: Optional[Dict[str, Any]] = None      # más ajustes de carga, solo para esta vez: borrador_k, cache_kv, kv4
    force: bool = False                # cargar aunque la cuenta diga que no cabe

class FichaRequest(BaseModel):
    """ajustes sustituye a los fijados a mano; los que falten (o valgan "auto") los decide el servidor al cargar."""
    perfil: Optional[str] = None
    ajustes: Optional[Dict[str, Any]] = None
    guardar_como: Optional[str] = None
    borrar_perfil: Optional[str] = None

class RolesRequest(BaseModel):
    """Modelo que responde a "xeiron-light" y a "xeiron-heavy". "" = automático."""
    ligero: Optional[str] = None
    pesado: Optional[str] = None

class UnloadRequest(BaseModel):
    model_id: str

class VigilarRequest(BaseModel):
    """El panel lo renueva mientras tiene abierta la vista del motor. capa=None: todas las capas."""
    capa: Optional[int] = None
    segundos: float = 15.0
    cada: int = 0                # tokens entre capturas de atención; 0 = automático (~10 % del tiempo)
    atencion: bool = True        # False: solo tiempos por capa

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
    ajustados = _manager.fichas.ajustados()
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
            "ajustado": info.model_id in ajustados,
            "has_embedded_config": info.has_embedded_config,
            "quality_certified": bool(info.quality_report),
            "firma": autenticidad.estado(info.xeiron_path),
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
        "firma": autenticidad.estado(info.xeiron_path),
        "quality_certified": bool(info.quality_report),
        "loaded": _manager.is_loaded(model_id),
        "arch_metadata": info.arch_metadata,
        "quality_report": info.quality_report,
    }


def _ficha(info) -> dict:
    ajustes = _manager.ajustes_de(info)
    d = perfiles.describir(_manager.fichas, info.model_id, info.capacidades, perfiles.del_servidor(_manager.config), ajustes,
                           _manager.plan_de(info, ajustes), defecto_de(info, _manager.config))
    cargado = _manager.get_loaded(info.model_id)
    if cargado is not None:
        d["cargado"] = {"ctx": cargado.ctx, "vision": cargado.vision_modo, "variant": cargado.variante,
                        "vram_mb": round(cargado.vram_mb), "avisos": cargado.avisos, "al_dia": perfiles.de_carga(cargado.pedido) == perfiles.de_carga(ajustes)}
    return d


def _llm(model_id: str):
    info = _manager.get_model_info(model_id)
    if info is None or info.capacidades is None:
        raise HTTPException(status_code=404, detail=f"Modelo no encontrado: {model_id}")
    if info.model_type != "llm":
        raise HTTPException(status_code=400, detail=f"{model_id} no es un modelo de texto: no tiene ficha de carga.")
    return info


@router.get("/ficha/{model_id}")
def get_ficha(model_id: str):
    """Preferencias de carga del modelo, sus perfiles y qué se cargaría AHORA con la memoria libre (plan)."""
    return _ficha(_llm(model_id))


@router.post("/ficha/{model_id}")
def set_ficha(model_id: str, req: FichaRequest):
    """Guarda la ficha. Se aplica en la próxima carga (o con /xeiron/load si ya está cargado)."""
    info = _llm(model_id)
    try:
        _manager.fichas.guardar(info.model_id, req.perfil, req.ajustes, req.guardar_como, req.borrar_perfil)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _ficha(info)


@router.post("/plan/{model_id}")
def plan(model_id: str, req: FichaRequest):
    """Qué se cargaría con estos ajustes, sin guardar ni cargar nada."""
    info = _llm(model_id)
    try:
        aj = _manager.fichas.efectivos(info.model_id, perfiles.del_servidor(_manager.config),
                                       perfiles.limpiar(req.ajustes, con_auto=True), req.perfil)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _manager.plan_de(info, aj).a_dict()


@router.get("/roles")
def get_roles():
    """Modelos ligero y pesado: el elegido por el usuario y el que se usaría ahora."""
    return {"elegidos": _manager.fichas.roles(), "en_uso": {r: _manager.modelo_de_rol(r) for r in perfiles.ROLES},
            "alias": perfiles.ROLES}


@router.post("/roles")
def set_roles(req: RolesRequest):
    cambios = {}
    for rol, valor in (("ligero", req.ligero), ("pesado", req.pesado)):
        if valor is not None:
            cambios[rol] = _llm(valor).model_id if valor else ""
    _manager.fichas.guardar_roles(cambios)
    return get_roles()


@router.post("/load")
async def load_model(req: LoadRequest):
    """Carga un modelo LLM en VRAM. Solo para modelos de tipo 'llm'."""
    info = _manager.get_model_info(req.model_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"Modelo no encontrado: {req.model_id}")

    op = dict(variante=req.variant, vision=req.vision, ctx=req.ctx, perfil=req.profile, borrador=req.draft, extra=req.settings)
    fuera = [k for k in req.settings or {} if k not in perfiles.DE_CARGA]
    if fuera:
        raise HTTPException(status_code=400, detail=f"settings solo admite ajustes de carga ({', '.join(perfiles.DE_CARGA)}): sobra {', '.join(fuera)}")
    try:
        recarga = _manager.necesita_recarga(req.model_id, **op)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if recarga and _queue is not None and _queue.ocupado(req.model_id):
        raise HTTPException(status_code=409, detail="El modelo está generando: espera a que termine para cambiar sus opciones.")
    try:
        loaded = await _manager.load_model(req.model_id, **op, forzar=req.force, aplicar_ficha=True)
        return {
            "status": "loaded",
            "model_id": loaded.info.model_id,
            "vram_mb": round(loaded.vram_mb, 1),
            "variant": loaded.variante,
            "vision": loaded.vision_modo,
            "ctx": loaded.ctx,
            "cache_kv": getattr(loaded.plan, "cache_kv", ""),
            "avisos": loaded.avisos,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Error cargando modelo: {e}")


@router.post("/unload")
async def unload_model(req: UnloadRequest):
    """Descarga un modelo de VRAM para liberar recursos."""
    if _manager.is_loaded(req.model_id) and _queue is not None and _queue.ocupado(req.model_id):
        raise HTTPException(status_code=409, detail="El modelo está generando: espera a que termine para descargarlo.")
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


def _activo(model_id, cargado) -> dict:
    """Lo que está en uso de verdad en el modelo cargado, mirado en el propio decodificador y no en los ajustes pedidos.
    Lo que ese modelo no tiene no aparece; False es que lo tiene y está apagado."""
    dec, variante = getattr(cargado, "decoder", None), getattr(cargado, "variante", None) or ""
    r = {"draft": "dflash" if variante.startswith("dflash") else "mtp" if "mtp" in variante else False, "vision": getattr(cargado, "vision_modo", "off")}
    vig = getattr(cargado, "vigilante", None)
    if vig is not None:
        formatos = [c["formato"] for c in vig.kv()["capas"] if c["tipo"] == "global" and c["formato"]]
        if formatos:
            r["kv"] = {"bfloat16": "bf16"}.get(formatos[0], formatos[0])
    if r["draft"] and hasattr(dec, "arbol"):
        r["tree"] = bool(dec.arbol)
    if r["draft"] and hasattr(dec, "copiar"):
        r["copy"] = bool(dec.copiar)
    if dec is not None:
        prefijo = getattr(dec, "_prefijo", None)
        r["prefix"], r["chats"] = prefijo is not None, getattr(prefijo, "archivo", None) is not None
    dq = sys.modules.get("nucleo.transformer.Code_Triton.dequantizer")          # solo si ya está importado: la telemetría no carga nada
    gd = sys.modules.get("nucleo.transformer.Code_Cpp.gemv_int8_dispatch")
    if dq is not None:
        r["int8"] = bool(getattr(dq, "_GEMM_INT8", False))
    if gd is not None:
        r["tensor"] = any(k[-1] == "tensor" for k in list(getattr(gd, "_GRIDS", ())))
    info = getattr(cargado, "info", None)
    if info is not None and _manager is not None:
        r["thinking"] = (ajustes_de_respuesta(_manager, model_id).get("razonamiento") or defecto_de(info, _manager.config)["razonamiento"]) == "si"
    return r


def _detalle_cargado(model_id, cargado) -> dict:
    """Variante, contexto y contadores propios del decodificador (MTP y cache de prefijo), si los tiene."""
    d = {"model_id": model_id, "variant": getattr(cargado, "variante", None), "ctx": getattr(cargado, "ctx", None),
         "vision": getattr(cargado, "vision_modo", "off"),
         "vram_mb": getattr(cargado, "vram_mb", None), "loaded_at": getattr(cargado, "loaded_at", None)}
    try:
        d["active"] = _activo(model_id, cargado)
    except Exception as e:                                       # es informativo: no puede dejar al panel sin telemetría
        d["active_error"] = f"{type(e).__name__}: {e}"
    decoder = getattr(cargado, "decoder", None)
    mtp = getattr(decoder, "stats", None)
    if isinstance(mtp, dict) and mtp.get("ciclos"):
        d["mtp"] = {"cycles": mtp["ciclos"], "accepted": mtp["aceptados"],
                    "tokens_per_cycle": round((mtp["ciclos"] + mtp["aceptados"]) / mtp["ciclos"], 2)}
    if getattr(decoder, "copiar", False):
        d["copy"] = {"rounds": decoder.copias, "tokens": decoder.copiados}
    prefijo = getattr(getattr(decoder, "_prefijo", None), "stats", None)
    if isinstance(prefijo, dict):
        archivo = getattr(decoder._prefijo, "archivo", None)
        if archivo is not None:                                  # chats que esperan en RAM: volver a ellos no obliga a releerlos
            d["chats"] = {"count": len(archivo.lista), "ram_mb": round(archivo.bytes() / 2**20, 1), "limit_mb": round(archivo.limite / 2**20),
                          "restored": archivo.recuperadas}
        d["prefix"] = {"requests": prefijo.get("peticiones", 0), "reused_requests": prefijo.get("reusadas", 0),
                       "reused_tokens": prefijo.get("tokens_reusados", 0), "total_tokens": prefijo.get("tokens_totales", 0)}
    return d


def _vigilantes() -> list:
    return [(i, m.vigilante) for i, m in list(getattr(_manager, "loaded", {}).items()) if getattr(m, "vigilante", None) is not None]


@router.get("/monitor")
def get_monitor(mapas: bool = False, desde: float = 0.0):
    """Interior de los modelos cargados: memoria por sección, KV-cache por capa, trozos del prefill y atención."""
    datos = {"modelos": [dict(v.estado(mapas, desde), model_id=i) for i, v in _vigilantes()]}
    return Response(json.dumps(datos), media_type="application/json")     # sin el conversor de FastAPI, lento con tantos números


@router.post("/monitor/vigilar")
def post_vigilar(req: VigilarRequest):
    """Activa durante unos segundos las medidas que cuestan algo (tiempos por capa y mapas de atención)."""
    return {"modelos": [dict(v.vigilar(req.capa, req.segundos, req.cada, req.atencion), model_id=i) for i, v in _vigilantes()]}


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
                "vision_ms": round(s.vision_ms, 1),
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
