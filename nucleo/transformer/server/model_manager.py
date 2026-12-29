# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# nucleo/transformer/server/model_manager.py
# -*- coding: utf-8 -*-
"""
Gestor de modelos XEIRON para el servidor de inferencia.

Responsabilidades:
  1. Escanear models-export/ y construir un registro de todos los .xeiron disponibles
  2. Abrir brevemente cada .xeiron con XeironReader para extraer metadatos del TOC
     (arch, bits/peso, SQNR, tamaño, tipo de modelo)
  3. Cargar/descargar modelos LLM en VRAM bajo demanda
  4. Mantener el modelo cargado residente entre peticiones (no recargar cada llamada)

LIMITACIÓN CONOCIDA: Con una GPU de 16GB, solo puede haber UN modelo LLM grande
cargado a la vez. El diseño lo declara explícitamente como restricción, no lo oculta.
"""
from __future__ import annotations

import asyncio
import dataclasses
import contextlib
import functools
import gc
import importlib.util
import json
import os
import re
import sys
import time
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List, Any, Callable

import torch

# Importaciones del ecosistema XEIRON — se resuelven desde la raíz del proyecto
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from nucleo.common.reader import XeironReader
from nucleo.transformer.server import perfiles
from nucleo.transformer.server.config import ServerConfig
from nucleo.transformer.server.telemetry import TelemetryMonitor


# ═══════════════════════════════════════════════════════════════════════
# ESTRUCTURAS DE DATOS
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class ModelInfo:
    """Metadatos de un modelo .xeiron en disco (no cargado necesariamente)."""
    model_id: str                    # ID normalizado (ej. "qwen3-4b-vbr-4b")
    xeiron_path: Path                 # Ruta absoluta al archivo .xeiron
    file_size_bytes: int = 0         # Tamaño en disco
    model_type: str = "unknown"      # "llm" | "diffusion" | "text_encoder"
    arch_model_type: str = ""        # Valor de toc.arch.model_type
    pipeline_class: str = ""         # Clase de pipeline (ej. "FluxZImagePipeline")
    bits_per_weight: float = 0.0     # Bits/peso promedio
    sqnr_db_avg: float = 0.0        # SQNR promedio del certificado de calidad
    num_params: int = 0              # Número de parámetros (inferido de shapes)
    sha256_short: str = ""           # SHA-256 abreviado del .xeiron
    arch_metadata: Dict = field(default_factory=dict)  # TOC arch completo
    quality_report: Dict = field(default_factory=dict)  # Certificado de calidad
    available: bool = True           # Si el archivo existe y es legible
    # Configuración embebida en el .xeiron (tokenizer, config.json, etc.)
    has_embedded_config: bool = False

    # Partes opcionales dentro del mismo .xeiron (se activan o no al cargar)
    has_mtp: bool = False
    has_dflash: bool = False
    has_vision: bool = False
    capacidades: Any = None          # perfiles.Capacidades: tamaños por parte, para estimar la memoria


@dataclass
class LoadedModel:
    """Un modelo LLM actualmente cargado en VRAM y listo para inferencia."""
    info: ModelInfo
    model: Any                       # nn.Module (HuggingFace model)
    tokenizer: Any                   # PreTrainedTokenizer
    decoder: Any                     # DecodificadorGrafo (o None si no se usa CUDA Graph)
    loaded_at: float = 0.0           # timestamp de carga
    vram_mb: float = 0.0             # VRAM estimada ocupada
    variante: str = "normal"         # variante de decodificación realmente en uso (puede degradar la pedida)
    ctx: int = 0                     # contexto total (prompt + generación) reservado en la cache
    vision: Any = None               # VisionQwen35 (nucleo/transformer/vision_runtime.py) o None si está apagada
    vigilante: Any = None            # Vigilante (vigilante.py): lo que el panel enseña del interior del modelo
    pedido: dict = field(default_factory=dict)      # ajustes con que se pidió: para saber si hay que recargar
    perfil: Optional[str] = None     # perfil pedido en la llamada que lo cargó (None = el de la ficha)
    ocupa_mb: float = 0.0            # VRAM que dejó de estar libre al cargarlo (pesos, cache, grafos y contexto CUDA)
    reservado_mb: float = 0.0        # torch.cuda.memory_reserved() justo después de cargar
    plan: Any = None                 # perfiles.Plan elegido al cargar
    avisos: List[str] = field(default_factory=list)

    @property
    def vision_modo(self) -> str:
        return self.vision.modo if self.vision is not None else "off"


# ═══════════════════════════════════════════════════════════════════════
# UTILIDADES
# ═══════════════════════════════════════════════════════════════════════

OTRA_VERSION = "otra versión de transformers"      # el panel y el MCP buscan este texto para reiniciar con el entorno que toca


@functools.lru_cache(maxsize=1)
def _gdn_compatible() -> bool:
    """¿Tiene esta versión de transformers la atención lineal de Qwen3.5 que sabe acelerar decode_mtp.py? (5.14, y 5.25 o posterior)"""
    try:
        spec = importlib.util.find_spec("transformers.models.qwen3_5.modeling_qwen3_5")
        return "def torch_chunk_gated_delta_rule" in Path(spec.origin).read_text(encoding="utf-8")
    except (ImportError, AttributeError, OSError):
        return True                                              # no se sabe: que lo diga la carga


def motor_propio(info) -> str:
    """Modelos con motor propio, fuera de transformers (arch.motor del .xeiron): "cascade3" o ""."""
    return (getattr(info, "arch_metadata", None) or {}).get("motor", "")


def muestreo_por_defecto(info) -> tuple:
    """(temperatura, top_p) si el cliente no los indica. Cascade-3 usa lo que recomienda NVIDIA: como agente, 24 de 24 encargos bien con 1,0 y 16 de 18
    con 0,6, donde repetía la misma llamada (2026-12-28). Los demás modelos siguen en 0."""
    return (1.0, 0.95) if motor_propio(info) == "cascade3" else (0.0, 1.0)


@contextlib.contextmanager
def _cache_kv(formato: Optional[str]):
    """El decodificador lee el formato de la caché de XEIRON_KV_DTYPE al crearse. None = que elija él."""
    antes = os.environ.pop("XEIRON_KV_DTYPE", None)
    if formato:
        os.environ["XEIRON_KV_DTYPE"] = formato
    try:
        yield
    finally:
        os.environ.pop("XEIRON_KV_DTYPE", None)
        if antes is not None:
            os.environ["XEIRON_KV_DTYPE"] = antes


def defecto_de(info, config) -> Dict[str, Any]:
    """Lo que vale cada ajuste de respuesta si nadie lo fija; el panel lo enseña junto a «Automático»."""
    t, p = muestreo_por_defecto(info)
    return {"temperatura": t, "top_p": p, "max_tokens": config.default_max_tokens, "borrador_k": config.mtp_k,
            "razonamiento": "si" if motor_propio(info) == "cascade3" or config.thinking else "no",
            "esfuerzo": os.environ.get("XEIRON_REASONING_EFFORT", "high")}


def ajustes_de_respuesta(manager, model_id: str) -> Dict[str, Any]:
    """Lo que el usuario fijó en la ficha para las respuestas de este modelo; {} si nada."""
    f = getattr(manager, "de_respuesta", None)
    return f(model_id) if f else {}


def muestreo(manager, model_id: str, temperatura=None, top_p=None, max_tokens=None) -> tuple:
    """(temperatura, top_p, max_tokens) de una petición de chat: lo que pide el cliente > la ficha del modelo > su valor por defecto."""
    aj, defecto = ajustes_de_respuesta(manager, model_id), muestreo_por_defecto(manager.get_model_info(model_id))
    if top_p is None:
        top_p = aj.get("top_p", defecto[1] if temperatura is None else 1.0)
    if temperatura is None:
        temperatura = aj.get("temperatura", defecto[0])
    return temperatura, top_p, max_tokens or aj.get("max_tokens") or manager.config.default_max_tokens


def _normalizar_id_modelo(nombre_archivo: str) -> str:
    """
    Convierte el nombre de un archivo .xeiron a un ID de modelo legible.
    Esquema: {familia}-{params}-{tipo}-{bits}

    Ejemplos:
      qwen3_4b_vbr_4b.xeiron  →  qwen3-4b-vbr-4b
      z_image_turbo_4b.xeiron →  z-image-turbo-4b
      qwen3.8_27b_vbr_4b.xeiron → qwen3.8-27b-vbr-4b
    """
    nombre = nombre_archivo.replace(".xeiron", "")
    # Preservar puntos en versiones como "3.8" pero convertir _ a -
    nombre = nombre.replace("_", "-")
    return nombre


def _clasificar_modelo(arch: Dict) -> str:
    """
    Clasifica un modelo como 'llm', 'diffusion' o 'text_encoder'
    basándose en los metadatos de arquitectura del TOC.
    """
    model_type = arch.get("model_type", "").lower()
    pipeline = arch.get("pipeline_class", "").lower()
    transformer_cls = arch.get("transformer_class", "").lower()

    # Detección de LLM: tiene vocab_size > 0 o "causal" en la clase
    if arch.get("vocab_size", 0) > 0:
        return "llm"
    if "causal" in transformer_cls or "causal" in model_type:
        return "llm"
    if "qwen" in model_type and "te" not in model_type:
        return "llm"
    if "muse_glimmer" in model_type:       # multimodal; su TOC no trae vocab_size en la raíz
        return "llm"

    # Detección de text encoder
    if "te" in model_type or "text_encoder" in model_type or "clip" in transformer_cls.lower():
        return "text_encoder"

    # Detección de difusión: pipeline contiene "pipeline", "flux", "image", "video"
    if any(kw in pipeline for kw in ("pipeline", "flux", "image", "video")):
        return "diffusion"
    if any(kw in model_type for kw in ("image", "turbo", "minimax", "krea", "diffusion")):
        return "diffusion"

    return "unknown"


def _extraer_bits_promedio(toc_entries: Dict) -> float:
    """Calcula el bit-rate promedio ponderado por tamaño de tensor."""
    total_elements = 0
    total_bits = 0.0
    for key, entry in toc_entries.items():
        if isinstance(entry, dict) and not entry.get("is_passthrough", False):
            bits = entry.get("bits", 0)
            shape = entry.get("shape", [])
            numel = 1
            for s in shape:
                numel *= s
            total_elements += numel
            total_bits += numel * bits
    if total_elements > 0:
        return total_bits / total_elements
    return 0.0


def _extraer_sqnr_promedio(toc_entries: Dict) -> float:
    """SQNR promedio de los certificados embebidos — solo datos reales del .xeiron."""
    sqnrs = []
    for key, entry in toc_entries.items():
        if isinstance(entry, dict) and "sqnr_db" in entry:
            sqnrs.append(entry["sqnr_db"])
    if sqnrs:
        return sum(sqnrs) / len(sqnrs)
    return 0.0


def is_multimodal_config(config_path: Path) -> bool:
    """
    Verifica si un config.json declara una arquitectura multimodal
    (vision_config, architectures con VLM/ConditionalGeneration, etc.).

    Lanza JSONDecodeError o ValueError si el archivo está corrupto o es inválido.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Formato inválido en {config_path}: el contenido raíz debe ser un objeto JSON.")

    # 1. Declaración explícita de visión
    if cfg.get("vision_config"):
        return True

    # 2. Tokens reservados de multimodalidad en la raíz
    if cfg.get("image_token_id") is not None or cfg.get("video_token_id") is not None:
        return True

    # 3. Architectures declaradas
    archs = cfg.get("architectures", [])
    if isinstance(archs, list):
        for arch in archs:
            if any(kw in arch for kw in ["ConditionalGeneration", "VL", "Vision", "ImageText", "Multimodal"]):
                return True

    # 4. Model type con coincidencia de palabra completa (tokens delimitados por '_' o '-')
    model_type = str(cfg.get("model_type", "")).lower()
    model_type_tokens = set(re.split(r'[_\-\s]+', model_type))
    if "vl" in model_type_tokens or "multimodal" in model_type_tokens:
        return True

    # 5. Flag explícito language_model_only == False
    if cfg.get("language_model_only") is False:
        return True

    return False


def resolve_model_config_dir(
    xeiron_path: Path,
    models_root: Optional[Path] = None,
    is_text_model: bool = True,
    model_type: Optional[str] = None,
) -> str:
    """
    Resuelve el directorio base con config.json y tokenizer para un modelo .xeiron.
    
    Orden de resolución estricto:
      1. config.json en la misma carpeta del archivo .xeiron
      2. models/<carpeta> con comparación normalizada (minúsculas, '_' y '-' equivalentes)
      3. models/<carpeta normalizada>-text (ej. qwen3.8_27b -> Qwen3.8-27B-text)
      4. Si no se encuentra o solo existen configs no compatibles / corruptas,
         falla con FileNotFoundError detallando todas las rutas probadas y las rechazadas.
         
    Protocolo de multimodalidad:
      El descarte de configuraciones multimodales aplica EXCLUSIVAMENTE para model_type == 'llm'.
      Los 'text_encoder' (como el de MiniMax-H3 basado en Qwen3-VL) pueden usar legítimamente
      configuraciones VL y no son descartados.
    """
    if models_root is None:
        models_root = _ROOT / "models"

    parent = xeiron_path.parent
    subfolder_name = parent.name
    normalized_subfolder = subfolder_name.lower().replace("_", "-").strip()

    # Si se especifica model_type, solo 'llm' descarta configs multimodales.
    # 'text_encoder' acepta configs VL legítimamente.
    if model_type is not None:
        discard_multimodal = (model_type.lower() == "llm")
    else:
        discard_multimodal = bool(is_text_model)

    tested_paths: List[str] = []
    rejected_multimodal: List[str] = []
    rejected_corrupt: List[str] = []

    def _evaluar_candidato(candidate_dir: Path) -> Optional[str]:
        cfg_file = candidate_dir / "config.json"
        tested_paths.append(str(cfg_file))
        if not cfg_file.is_file():
            return None

        try:
            is_multi = is_multimodal_config(cfg_file)
        except Exception as exc:
            rejected_corrupt.append(f"{cfg_file} (config corrupta o ilegible: {exc})")
            return None

        if discard_multimodal and is_multi:
            rejected_multimodal.append(
                f"{cfg_file} (arquitectura multimodal descartada para LLM: {candidate_dir.name})"
            )
            return None

        return str(candidate_dir)

    # 1. config.json en la misma carpeta del .xeiron
    local_resolved = _evaluar_candidato(parent)
    if local_resolved:
        return local_resolved

    # Si models_root no existe como directorio, abortar con error explicativo
    if not models_root.is_dir():
        tested_paths.append(str(models_root))
        raise FileNotFoundError(
            f"No se encontró directorio de modelos en: {models_root}. "
            f"Rutas probadas: {', '.join(tested_paths)}."
        )

    available_dirs = [d for d in models_root.iterdir() if d.is_dir()]

    # 2. models/<carpeta> con comparación normalizada
    for d in available_dirs:
        norm_d = d.name.lower().replace("_", "-").strip()
        if norm_d == normalized_subfolder:
            norm_resolved = _evaluar_candidato(d)
            if norm_resolved:
                return norm_resolved

    # 3. models/<carpeta normalizada>-text (ej. Qwen3.8-27B-text)
    target_text_1 = f"{normalized_subfolder}-text"
    target_text_2 = f"{normalized_subfolder}_text"
    for d in available_dirs:
        norm_d = d.name.lower().replace("_", "-").strip()
        if norm_d == target_text_1 or norm_d == target_text_2:
            text_resolved = _evaluar_candidato(d)
            if text_resolved:
                return text_resolved

    # 4. Error detallado
    expected_path = models_root / f"{subfolder_name}-text"
    err_lines = [
        f"No se encontró config.json compatible para {xeiron_path.name}.",
        f"Rutas de configuración examinadas ({len(tested_paths)}):",
    ]
    for p in tested_paths:
        err_lines.append(f"  - {p}")

    if rejected_multimodal:
        err_lines.append("Rutas descartadas por declarar arquitectura multimodal (incompatible con LLM de texto):")
        for r in rejected_multimodal:
            err_lines.append(f"  - {r}")

    if rejected_corrupt:
        err_lines.append("Rutas descartadas por contener archivos config.json corruptos o ilegibles:")
        for c in rejected_corrupt:
            err_lines.append(f"  - {c}")

    err_lines.append(
        f"Ruta esperada recomendada: '{expected_path}' con config.json y tokenizer de solo texto "
        f"(ejemplo: models/Qwen3.8-27B-text) o incluir config.json en '{parent}'."
    )
    raise FileNotFoundError("\n".join(err_lines))


# ═══════════════════════════════════════════════════════════════════════
# MODEL MANAGER
# ═══════════════════════════════════════════════════════════════════════

class ModelManager:
    """
    Gestor central de modelos .xeiron.

    Mantiene:
    - self.registry: Dict[str, ModelInfo]  — TODOS los .xeiron en disco
    - self.loaded: Dict[str, LoadedModel]  — modelo(s) actualmente en VRAM
    """

    def __init__(self, config: ServerConfig, telemetry: TelemetryMonitor):
        self.config = config
        self.telemetry = telemetry
        self.registry: Dict[str, ModelInfo] = {}
        self.loaded: Dict[str, LoadedModel] = {}
        self.fichas = perfiles.Fichas(Path(config.models_dir) / "fichas_modelos.json")

        self._carga = asyncio.Lock()                            # una carga o cambio de modelo a la vez
        self.ocupado: Callable[[str], bool] = lambda _id: False  # lo pone InferenceQueue: ¿está respondiendo?

        # Escanear modelos al inicio
        self._scan_models()

    def _scan_models(self) -> None:
        """
        Recorre models-export/, abre cada .xeiron con XeironReader brevemente
        para leer el TOC y extraer metadatos (arch, bits, sqnr, tamaño).
        """
        models_dir = self.config.models_dir
        if not models_dir.exists():
            print(f"[!] Directorio de modelos no encontrado: {models_dir}")
            return

        print(f"[*] Escaneando modelos en: {models_dir}")
        count = 0

        for subdir in sorted(models_dir.iterdir()):
            if not subdir.is_dir():
                continue
            for xeiron_file in sorted(subdir.glob("*.xeiron")):
                try:
                    info = self._inspect_xeiron(xeiron_file)
                    self.registry[info.model_id] = info
                    count += 1
                    if self.config.verbose:
                        tipo_tag = {"llm": "🧠", "diffusion": "🎨", "text_encoder": "📝"}.get(info.model_type, "❓")
                        size_gb = info.file_size_bytes / (1024**3)
                        print(f"    {tipo_tag} {info.model_id:40s} │ {info.bits_per_weight:.1f}b │ "
                              f"SQNR {info.sqnr_db_avg:.1f} dB │ {size_gb:.2f} GB")
                except Exception as e:
                    print(f"    [!] Error leyendo {xeiron_file.name}: {e}")

        print(f"[OK] {count} modelos .xeiron registrados.")

    def _inspect_xeiron(self, xeiron_path: Path) -> ModelInfo:
        """Abre un .xeiron brevemente para extraer metadatos del TOC."""
        reader = XeironReader(str(xeiron_path), verify_sha256=False)
        try:
            toc = reader._toc
            arch = toc.get("arch", {})
            # El TOC puede llamar a la tabla de tensores 'entries' o 'tensors'
            tensors = toc.get("entries") or toc.get("tensors", {})
            quality = toc.get("quality_report", {})

            # Clasificación de arquitectura (si arch viene vacío, inferir por nombre de archivo)
            model_type = _clasificar_modelo(arch)
            stem_lower = xeiron_path.stem.lower()
            if model_type == "unknown":
                if ("qwen" in stem_lower or "muse-glimmer" in stem_lower) and "-te" not in stem_lower:
                    model_type = "llm"
                elif any(kw in stem_lower for kw in ("turbo", "z-image", "krea", "minimax")):
                    if "-te" in stem_lower:
                        model_type = "text_encoder"
                    else:
                        model_type = "diffusion"

            # 1.0.0: bpw real medido por el escritor; si no, se estima como antes
            bits_avg = float((toc.get("cuantizacion") or {}).get("bpw_medio") or 0.0) or _extraer_bits_promedio(tensors)
            if bits_avg == 0.0:
                # Inferir bits desde el nombre de archivo (ej. qwen3-4b-vbr-4b -> 4.0, vbr2p5 -> 2.5)
                m_vbr = re.search(r'vbr(\d+)p(\d+)', stem_lower)
                if m_vbr:
                    bits_avg = float(f"{m_vbr.group(1)}.{m_vbr.group(2)}")
                else:
                    m_b = re.search(r'[-_](\d+)b(?:\.xeiron)?$', xeiron_path.name.lower())
                    if m_b:
                        bits_avg = float(m_b.group(1))

            sqnr_avg = _extraer_sqnr_promedio(tensors)

            # Si sqnr_avg es 0 pero quality_report tiene métricas globales
            if sqnr_avg == 0.0 and isinstance(quality, dict):
                sqnr_avg = float(quality.get("sqnr_db", quality.get("avg_sqnr_db", quality.get("sqnr", 0.0))))

            # SHA-256 abreviado del contenedor
            sha_short = ""
            try:
                sha_short = reader.fingerprint()[:16]
            except Exception:
                pass

            # Comprobar configuración embebida
            config_files = arch.get("custom", {}).get("config_files", {})
            has_embedded = bool(config_files)

            # Contar parámetros (suma de productos de shapes)
            num_params = 0
            for key, entry in tensors.items():
                if isinstance(entry, dict) and "shape" in entry:
                    numel = 1
                    for s in entry["shape"]:
                        numel *= s
                    num_params += numel

            info = ModelInfo(
                model_id=_normalizar_id_modelo(xeiron_path.name),
                xeiron_path=xeiron_path,
                file_size_bytes=xeiron_path.stat().st_size,
                model_type=model_type,
                arch_model_type=arch.get("model_type", ""),
                pipeline_class=arch.get("pipeline_class", ""),
                bits_per_weight=bits_avg,
                sqnr_db_avg=sqnr_avg,
                num_params=num_params,
                sha256_short=sha_short,
                arch_metadata=arch,
                quality_report=quality,
                has_embedded_config=has_embedded,
                has_mtp=any(k.startswith("mtp.") for k in tensors),
                has_dflash=any(k.startswith("dflash.") for k in tensors),
                has_vision=any(k.startswith("visual.") for k in tensors) and bool((toc.get("cuantizacion") or {}).get("vision_integrada")),
            )
            cfg_json = config_files.get("config.json")
            try:
                cfg_json = json.loads(cfg_json) if isinstance(cfg_json, (str, bytes)) else cfg_json
            except ValueError:
                cfg_json = None
            info.capacidades = perfiles.capacidades(info, tensors, cfg_json if isinstance(cfg_json, dict) else None)
            return info
        finally:
            reader.close()

    def list_models(self) -> List[ModelInfo]:
        """Lista todos los modelos registrados."""
        return list(self.registry.values())

    def list_llm_models(self) -> List[ModelInfo]:
        """Lista solo los modelos LLM (los que puede servir directamente)."""
        return [m for m in self.registry.values() if m.model_type == "llm"]

    def get_model_info(self, model_id: str) -> Optional[ModelInfo]:
        """
        Busca un modelo por ID soportando variantes y alias:
        - Coincidencia exacta (ej. 'qwen3-4b-vbr-4b')
        - Nombre normalizado (_ a -)
        - Sin extensión .xeiron
        - Sin tags tipo ':latest' o sufijos comunes en Ollama
        - Búsqueda por subcadena / prefijo si es unívoco
        """
        if not model_id:
            return None

        rol = next((r for r, alias in perfiles.ROLES.items() if alias == model_id.lower().split(":")[0]), None)
        if rol:
            return self.registry.get(self.modelo_de_rol(rol) or "")

        # 1. Coincidencia directa
        if model_id in self.registry:
            return self.registry[model_id]

        # 2. Normalización básica
        cleaned = model_id.strip().replace(".xeiron", "").replace("_", "-")
        # Quitar tags de tag/version como :latest
        cleaned_no_tag = cleaned.split(":")[0]

        if cleaned in self.registry:
            return self.registry[cleaned]
        if cleaned_no_tag in self.registry:
            return self.registry[cleaned_no_tag]

        # 3. Búsqueda insensible a mayúsculas
        lower_target = cleaned_no_tag.lower()
        for k, v in self.registry.items():
            if k.lower() == lower_target:
                return v

        # 4. Coincidencia parcial si es unívoca (ej. 'qwen3-4b' -> 'qwen3-4b-vbr-4b')
        candidatos = [v for k, v in self.registry.items() if lower_target in k.lower()]
        if len(candidatos) == 1:
            return candidatos[0]

        return None

    def is_loaded(self, model_id: str) -> bool:
        """¿Está este modelo cargado en VRAM?"""
        if model_id in self.loaded:
            return True
        info = self.get_model_info(model_id)
        return (info.model_id in self.loaded) if info else False

    def get_loaded(self, model_id: str) -> Optional[LoadedModel]:
        """Devuelve el modelo cargado, si existe."""
        if model_id in self.loaded:
            return self.loaded[model_id]
        info = self.get_model_info(model_id)
        if info and info.model_id in self.loaded:
            return self.loaded[info.model_id]
        return None

    def loaded_model_ids(self) -> List[str]:
        """IDs de modelos actualmente cargados."""
        return list(self.loaded.keys())

    @staticmethod
    def no_soportado(info: ModelInfo) -> str:
        """Motivo por el que ESTE entorno de Python no sabe abrir el modelo ("" si sabe). launch_server.bat usa .venv, cuya
        versión de transformers no trae Muse-Glimmer: sin esto se descargaba el modelo actual antes de fallar."""
        tipo = getattr(info.capacidades, "arquitectura", "")
        if not tipo:
            return ""
        try:
            from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
        except ImportError:
            return ""
        if tipo.startswith("qwen3_5") and not _gdn_compatible():
            return (f"{info.model_id} necesita {OTRA_VERSION}: con la de este servidor iría sin su motor rápido y con 4K de contexto. "
                    "Reinicia el servidor con este modelo.")
        if tipo in CONFIG_MAPPING_NAMES:
            return ""
        return (f"{info.model_id} necesita {OTRA_VERSION}: la de este servidor no incluye '{tipo}'. "
                "Reinicia el servidor con este modelo.")

    def modelo_de_rol(self, rol: str) -> Optional[str]:
        """Modelo elegido por el usuario para 'ligero' o 'pesado'. Sin elegir: el de menos y el de más peso entre los que
        caben enteros en esta tarjeta con 16K de contexto y tienen una calidad mínima certificada."""
        elegido = self.fichas.roles().get(rol)
        if elegido in self.registry:
            return elegido                                       # si este entorno no sabe abrirlo, load_model lo explica
        total = self.telemetry.gpu_info().vram_total_mb * 0.975 or None      # el controlador se queda ~2,5 %
        caben = [i for i in self.registry.values() if i.model_type == "llm" and i.capacidades is not None and not self.no_soportado(i) and
                 perfiles.planificar(i.capacidades, {"ctx": min(16384, i.capacidades.ctx_max)}, total, self._reserva(i.capacidades)).cabe]
        if not caben:
            return None
        caben = [i for i in caben if not i.sqnr_db_avg or i.sqnr_db_avg >= perfiles.SQNR_MINIMO_ROL] or caben
        return (min if rol == "ligero" else max)(caben, key=lambda i: i.capacidades.pesos_mb).model_id

    def ajustes_de(self, info: ModelInfo, variante=None, vision=None, ctx=None, perfil=None, borrador=None, extra=None) -> Dict[str, Any]:
        """Ajustes de ESTA carga: servidor < perfil de la ficha < ficha a mano < lo que pide la llamada. Lo ausente es automático."""
        pide = perfiles.de_peticion(variante, vision, ctx)
        pide.update(perfiles.limpiar({"borrador": borrador, **(extra or {})}, con_auto=True))
        return self.fichas.efectivos(info.model_id, perfiles.del_servidor(self.config), pide, perfil)

    def de_respuesta(self, model_id: str) -> Dict[str, Any]:
        """Ajustes de respuesta de la ficha. Se leen en cada petición: cambiarlos no obliga a recargar."""
        info, cargado = self.get_model_info(model_id), self.get_loaded(model_id)
        if info is None:
            return {}
        try:
            aj = self.fichas.efectivos(info.model_id, {}, {}, getattr(cargado, "perfil", None))
        except ValueError:                                       # el perfil con que se cargó se ha borrado, o la ficha se editó mal a mano
            return {}
        return {k: v for k, v in aj.items() if k in perfiles.DE_RESPUESTA}

    def _libre_mb(self, descargando: bool) -> Optional[float]:
        """VRAM libre real; descargando=True suma lo que este proceso soltaría al descargar sus modelos."""
        gpu = self.telemetry.gpu_info()
        if not gpu.vram_total_mb:
            return None
        propia = 0.0
        if not (descargando and self.loaded) and torch.cuda.is_initialized():
            # Tras la primera carga el contexto CUDA (~300 MiB, medido) y lo que guarda el asignador siguen ahí y se reutilizan
            propia = 300.0 + (0.0 if self.loaded else torch.cuda.memory_reserved() / 2**20)
        if descargando and self.loaded:                          # lo medido al cargar + lo que haya crecido desde entonces
            propia = sum(m.ocupa_mb for m in self.loaded.values())
            if torch.cuda.is_available():
                propia += max(0.0, torch.cuda.memory_reserved() / 2**20 - max(m.reservado_mb for m in self.loaded.values()))
        return min(gpu.vram_total_mb, gpu.vram_free_mb + propia)

    def _reserva(self, cap) -> float:
        # sin medidas de esa familia la estimación es más gruesa: se deja más margen
        base = self.config.vram_reserva_mb
        if base is None:
            base = 768.0 if self.telemetry.lleva_pantalla() else 256.0
        return base + (0.0 if cap.calibrado else 512.0)

    def plan_de(self, info: ModelInfo, ajustes: Dict[str, Any], descargando: bool = True) -> perfiles.Plan:
        cap = info.capacidades
        plan = perfiles.planificar(cap, ajustes, self._libre_mb(descargando), self._reserva(cap))
        motivo = self.no_soportado(info)
        if motivo:
            plan.cabe = False
            plan.avisos.insert(0, motivo)
        return plan

    def necesita_recarga(self, model_id: str, **op) -> bool:
        """¿Está cargado con ajustes distintos de los que saldrían ahora (ficha + lo pedido)?"""
        cargado = self.get_loaded(model_id)
        if cargado is None:
            return False
        nuevos = self.ajustes_de(cargado.info, **op)
        # mismos valores, pero al cargar se redujeron por venir del servidor y ahora los pide el usuario
        exige = getattr(cargado.plan, "reducido", False) and bool(cargado.pedido.blandos - nuevos.blandos)
        return perfiles.de_carga(nuevos) != perfiles.de_carga(cargado.pedido) or exige

    async def load_model(self, model_id: str, variante: Optional[str] = None, vision: Optional[str] = None,
                         ctx: Optional[int] = None, perfil: Optional[str] = None, borrador: Optional[str] = None,
                         forzar: bool = False, aplicar_ficha: bool = False, extra: Optional[dict] = None) -> LoadedModel:
        """Carga (o devuelve) un modelo; ver _load_model. Las cargas van de una en una."""
        async with self._carga:
            return await self._load_model(model_id, variante, vision, ctx, perfil, borrador, forzar, aplicar_ficha, extra)

    async def _esperar_libre(self, model_id: str, limite_s: float = 1800.0) -> None:
        """No se descarga un modelo a mitad de una respuesta: se espera a que acabe y se vacíe su cola."""
        t0 = time.monotonic()
        while self.ocupado(model_id):
            if time.monotonic() - t0 > limite_s:
                raise RuntimeError(f"{model_id} sigue ocupado tras {limite_s / 60:.0f} min: no se cambia de modelo.")
            await asyncio.sleep(0.1)

    async def _load_model(self, model_id, variante, vision, ctx, perfil, borrador, forzar, aplicar_ficha, extra=None) -> LoadedModel:
        """
        Carga un modelo LLM .xeiron en VRAM.

        Los ajustes salen de la ficha del modelo y de lo que pida la llamada; lo que quede en automático lo decide
        perfiles.planificar() con la memoria libre en ese momento. Si lo fijado a mano no cabe, ValueError con una
        alternativa ANTES de descargar nada (forzar=True lo carga igual).

        LIMITACIÓN: Solo un modelo LLM grande a la vez en GPU de 16GB.

        Si el modelo ya está cargado con otros valores, se recarga cuando la llamada trae opciones o aplicar_ficha=True.
        """
        info = self.get_model_info(model_id)
        if info is None:
            raise ValueError(f"Modelo no encontrado en el registro: {model_id}")
        op = dict(variante=variante, vision=vision, ctx=ctx, perfil=perfil, borrador=borrador, extra=extra)
        ajustes = self.ajustes_de(info, **op)                    # valida antes de tocar nada

        canonical_id = info.model_id

        recargar = (aplicar_ficha or any(v is not None for v in op.values())) and self.necesita_recarga(canonical_id, **op)

        # Ya cargado → devolver directamente
        if canonical_id in self.loaded and not recargar:
            print(f"[*] Modelo {canonical_id} ya está cargado en VRAM.")
            if aplicar_ficha or perfil:                          # los ajustes de respuesta cambian sin recargar
                self.loaded[canonical_id].perfil = perfil
            return self.loaded[canonical_id]
        if info.model_type != "llm":
            raise ValueError(f"Solo se pueden cargar modelos LLM directamente. "
                             f"{model_id} es de tipo '{info.model_type}'.")

        motivo = self.no_soportado(info)
        if motivo:
            raise ValueError(motivo)

        # Decidir con la memoria libre. Los otros modelos solo se descargan si al hacerlo cabe algo mejor.
        plan = self.plan_de(info, ajustes, descargando=True)
        if not plan.cabe:
            mensaje = (" ".join(plan.avisos) + " " + perfiles.alternativa(
                info.capacidades, self._libre_mb(True), self._reserva(info.capacidades)))
            if info.capacidades.calibrado and not forzar:
                raise ValueError(mensaje)
            print(f"[!] {mensaje} Se carga igualmente.")
        sin_descargar = self.plan_de(info, ajustes, descargando=False)
        if recargar or (self.loaded and not (sin_descargar.cabe and sin_descargar.a_dict() == plan.a_dict() | {
                "presupuesto_mb": round(sin_descargar.presupuesto_mb)})):
            while any(self.ocupado(i) for i in self.loaded):     # todos libres antes de descargar ninguno
                for cargado_id in list(self.loaded.keys()):
                    await self._esperar_libre(cargado_id)
            for cargado_id in list(self.loaded.keys()):
                print(f"[*] Descargando modelo {cargado_id} para liberar VRAM...")
                await self.unload_model(cargado_id)
            if not ("ctx" in ajustes and plan.cabe):             # la cuenta buena es con la memoria ya liberada
                plan = self.plan_de(info, ajustes, descargando=False)
        for a in plan.avisos:
            print(f"[!] {a}")
        cfg = dataclasses.replace(self.config, cache_kv=ajustes.get("cache_kv") if plan.cache_kv == ajustes.get("cache_kv") else None, ctx=plan.ctx, vision=plan.vision, mtp_k=str(ajustes.get("borrador_k", self.config.mtp_k)), variante=perfiles.variante_de(
            plan.borrador, plan.kv4, "muse" in info.model_id.lower()))
        print(f"[*] Memoria: ~{plan.estimado_mb / 1024:.1f} GB estimados de {plan.presupuesto_mb / 1024:.1f} GB utilizables → "
              f"contexto {plan.ctx}, visión {plan.vision}, variante {cfg.variante}" + (f", caché {plan.cache_kv}" if plan.cache_kv else ""))

        print(f"\n{'='*80}")
        print(f"[*] CARGANDO MODELO: {model_id}")
        print(f"    Archivo: {info.xeiron_path}")
        print(f"    Tamaño: {info.file_size_bytes / (1024**3):.2f} GB")
        print(f"    Bits/peso: {info.bits_per_weight:.1f}")
        print(f"    SQNR certificado: {info.sqnr_db_avg:.1f} dB")
        print(f"{'='*80}")

        t0 = time.perf_counter()
        libre_antes = self._libre_mb(descargando=False) or 0.0
        tokenizer, model, base_model_path = self._load_llm(info)
        elapsed = time.perf_counter() - t0

        # Decodificador de producción: CUDA Graph (+ MTP especulativo y/o KV a 4 bits según la variante)
        decoder = None
        variante, ctx = "normal", cfg.max_seq_len
        vigilante = None
        # La visión se conecta ANTES de crear el decodificador: los CUDA Graphs capturan su tabla de posiciones
        torre = self._crear_vision(info, model, cfg, tokenizer)
        if torch.cuda.is_available():
            try:
                try:
                    decoder, variante, ctx = self._crear_decodificador(info, model, base_model_path, cfg)
                except torch.cuda.OutOfMemoryError:
                    if ("ctx" in ajustes and "ctx" not in ajustes.blandos) or cfg.ctx <= 4096:
                        raise
                if decoder is None:                              # fuera del except: la excepción retiene los tensores
                    gc.collect()
                    torch.cuda.empty_cache()
                    cfg = dataclasses.replace(cfg, ctx=max(4096, cfg.ctx // 4))
                    plan.avisos.append(f"Falta de memoria con {plan.ctx} tokens de contexto: se ha reintentado con {cfg.ctx}.")
                    print(f"[!] {plan.avisos[-1]}")
                    decoder, variante, ctx = self._crear_decodificador(info, model, base_model_path, cfg)
                print(f"[OK] Decodificador '{variante}' listo (contexto {ctx} tokens).")
                if torre is not None and torre.modo == "demanda" and variante == "dflash":
                    from nucleo.transformer.prestamo_vram import PrestamoVRAM
                    torre.prestamo = PrestamoVRAM(decoder.borr.pesos())
                    print("[OK] Visión y borrador por turnos: al llegar una imagen, la visión usa la memoria del borrador y luego se la devuelve.")
                vigilante = self._crear_vigilante(model, decoder, tokenizer, cfg)     # antes de capturar los grafos
                self._calentar(decoder, tokenizer)
            except Exception as e:
                if motor_propio(info):                          # sin él no hay generate() de respaldo
                    raise RuntimeError(f"No se pudo preparar {info.model_id}: {e}") from e
                print(f"[!] No se pudo crear el decodificador: {e}")
                print(f"    Se usará generate() de HuggingFace (más lento).")

        # Registrar VRAM usada
        gpu_info = self.telemetry.gpu_info()
        vram_usado = gpu_info.vram_used_mb
        if gpu_info.vram_total_mb and gpu_info.vram_free_mb < 200:
            # Windows no da error: pasa a memoria compartida y va 10-40 veces más lento
            plan.avisos.append("La tarjeta ha quedado llena: puede desbordar a la memoria del sistema y ir muy lento. "
                               "Baja el contexto o quita visión/borrador.")
            print(f"[!] {plan.avisos[-1]}")

        loaded = LoadedModel(
            info=info,
            model=model,
            tokenizer=tokenizer,
            decoder=decoder,
            loaded_at=time.time(),
            vram_mb=vram_usado,
            variante=variante,
            ctx=ctx,
            vision=torre,
            vigilante=vigilante,
            pedido=ajustes,
            perfil=perfil,
            plan=plan,
            ocupa_mb=max(0.0, libre_antes - gpu_info.vram_free_mb),
            reservado_mb=torch.cuda.memory_reserved() / 2**20 if torch.cuda.is_available() else 0.0,
            avisos=plan.avisos,
        )
        self.loaded[canonical_id] = loaded

        print(f"[OK] Modelo {canonical_id} cargado en {elapsed:.1f}s. VRAM: {vram_usado:.0f} MB")
        return loaded

    @staticmethod
    def _crear_vigilante(model, decoder, tokenizer, cfg):
        """Monitor del interior del modelo para el panel. Si falla, el modelo funciona igual pero sin esa vista."""
        try:
            from nucleo.transformer.server.vigilante import Vigilante
            return Vigilante(model, decoder, tokenizer, con_atencion=cfg.monitor_atencion)
        except Exception as e:
            print(f"[!] Sin monitor del motor: {type(e).__name__}: {e}")
            return None

    def _base_model_path(self, info: ModelInfo) -> str:
        """Directorio con config.json + tokenizer del modelo. Si el .xeiron los lleva embebidos, cargar_modelo_xeiron los
        extrae él mismo (aquí solo se devuelve una ruta válida); si no, protocolo de resolución de resolve_model_config_dir."""
        reader = XeironReader(str(info.xeiron_path), verify_sha256=False)
        try:
            embebida = reader._toc.get("arch", {}).get("custom", {}).get("config_files")
        finally:
            reader.close()
        if embebida:
            return str(_ROOT / "models-work" / f"xeiron_runtime_{info.xeiron_path.stem}")
        return str(resolve_model_config_dir(info.xeiron_path, models_root=_ROOT / "models", model_type=info.model_type))

    def _load_llm(self, info: ModelInfo):
        """
        Carga un modelo LLM .xeiron con el MISMO cargador que el chat de producción
        (generate_qwen_xeiron.cargar_modelo_xeiron): esqueleto en 'meta', inyección CEQ v11, buffers a GPU,
        fusión de kernels de Gemma, etc. Antes el servidor llevaba una copia que se quedó atrás.
        Devuelve (tokenizer, modelo, ruta_base).
        """
        if motor_propio(info) == "cascade3":
            from nucleo.transformer.cascade3.decodificador import cargar
            base = _ROOT / "models-work" / f"xeiron_runtime_{info.xeiron_path.stem}"
            tokenizer, modelo = cargar(info.xeiron_path, base)
            return tokenizer, modelo, str(base)
        from nucleo.transformer.tools.generate_qwen_xeiron import cargar_modelo_xeiron
        from nucleo.transformer.Code_Triton import dequantizer as _dq
        efectivo = bool(getattr(_dq, "_GEMM_INT8", False))
        if efectivo != self.config.gemm_int8:
            print(f"[!] GEMM int8: la config pide {'activo' if self.config.gemm_int8 else 'apagado'} pero el dequantizer ya se "
                  f"importo {'activo' if efectivo else 'apagado'} (hay que fijar XEIRON_GEMM_INT8 antes de arrancar).")
        print(f"[*] GEMM int8 del prefill: {'ACTIVO' if efectivo else 'apagado'}")

        base = self._base_model_path(info)
        print(f"[*] Config base: {base}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer, modelo = cargar_modelo_xeiron(str(info.xeiron_path), base, device=device)
        return tokenizer, modelo, base

    @staticmethod
    def _calentar(decoder, tokenizer) -> None:
        """Primera generación de calentamiento: captura los CUDA Graphs (~20 s en el 27B con MTP+KV4) y compila los
        kernels, para que esa espera no la pague la primera petición real del cliente."""
        t0 = time.perf_counter()
        try:
            ids = tokenizer("Hola, ¿qué tal?", return_tensors="pt").input_ids.to(decoder.dev)
            decoder.generar(ids, 8, temperature=0.0)
            torch.cuda.synchronize()
            print(f"[OK] Calentamiento (captura de grafos) en {time.perf_counter() - t0:.1f}s.")
        except Exception as e:                                  # no es crítico: la primera petición lo hará
            print(f"[!] Calentamiento fallido ({e}); la primera petición capturará los grafos.")

    def _ctx_de(self, info: ModelInfo, cfg: ServerConfig) -> int:
        kv4 = cfg.usa_kv4 and "qwen3.8-27b" in info.model_id.lower()
        return cfg.ctx or (65536 if kv4 else cfg.max_seq_len)

    def _crear_vision(self, info: ModelInfo, modelo, cfg: ServerConfig, tokenizer=None):
        """Torre de visión del propio .xeiron si se ha pedido; None si está apagada o el fichero no la lleva."""
        if cfg.vision == "off":
            if info.has_vision:
                print("[*] El modelo lleva visión, pero está apagada (--vision demanda | residente para activarla).")
            return None
        if not info.has_vision:
            print(f"[!] {info.model_id} no lleva torre de visión: sigue solo con texto.")
            return None
        from nucleo.transformer.vision_runtime import VisionMuse, VisionQwen35
        t0 = time.perf_counter()
        resto = (str(info.xeiron_path), self._ctx_de(info, cfg), cfg.vision, cfg.vision_max_px)
        v = VisionMuse(modelo, tokenizer, *resto) if "muse" in info.model_id.lower() else VisionQwen35(modelo, *resto)
        print(f"[OK] Visión activada en modo '{cfg.vision}' ({time.perf_counter() - t0:.1f}s).")
        return v

    def _crear_decodificador(self, info: ModelInfo, modelo, base_model_path: str, cfg: Optional[ServerConfig] = None):
        """DecodificadorGrafo / DecodificadorMTP según config.variante, reutilizando crear_decodificador() de producción.
        MTP y KV4 solo existen para Qwen3.8-27B: en otro modelo la variante degrada a 'normal' con aviso.
        Devuelve (decodificador, variante_efectiva, contexto)."""
        cfg = cfg or self.config
        if motor_propio(info) == "cascade3":
            from nucleo.transformer.cascade3.decodificador import DecodificadorCascade3
            ctx = self._ctx_de(info, cfg)
            gpu = self.telemetry.gpu_info()
            dec = DecodificadorCascade3(modelo, ctx, gpu.vram_free_mb if gpu.vram_total_mb else None)
            print(f"[cascade3] lectura en trozos de {dec.m.trozo} tokens ({gpu.vram_free_mb:.0f} MiB libres antes de reservar el contexto)")
            return dec, "normal", ctx
        from nucleo.transformer.tools import generate_qwen_xeiron as gq

        es_27b = "qwen3.8-27b" in info.model_id.lower()
        kv4, mtp = cfg.usa_kv4, cfg.usa_mtp
        if (kv4 or mtp) and not es_27b:
            print(f"[!] Variante '{cfg.variante}' solo está validada para Qwen3.8-27B; {info.model_id} usa 'normal'.")
            kv4 = mtp = False
        ctx = self._ctx_de(info, cfg)
        if cfg.variante == "dflash":
            if "muse" in info.model_id.lower():
                borrador = os.environ.get("XEIRON_DFLASH_DRAFT") or (str(info.xeiron_path) if info.has_dflash else None) or next(
                    (str(p) for p in sorted((Path(info.xeiron_path).parent / "dflash2").glob("*_3b.xeiron"))), None)
                if borrador and Path(borrador).is_file():
                    from nucleo.transformer.tools.decode_dflash_muse import DecodificadorDFlashMuse
                    print(f"[*] Borrador DFlash-2: {borrador}")
                    with _cache_kv(cfg.cache_kv):
                        return DecodificadorDFlashMuse(modelo, borrador, max_len=ctx), "dflash", ctx
                print("[!] Sin borrador DFlash-2 (XEIRON_DFLASH_DRAFT o <modelo>/dflash2/*_3b.xeiron); se sigue sin especulacion.")
            else:
                print(f"[!] Variante 'dflash' solo existe para Muse-Glimmer; {info.model_id} usa 'normal'.")
        ruta_mtp = None
        if mtp:
            try:
                ruta_mtp = gq.resolver_ruta_mtp(base_model_path, cfg.mtp_bits, str(info.xeiron_path))
                if not Path(ruta_mtp).exists():
                    raise FileNotFoundError(ruta_mtp)
            except FileNotFoundError as e:
                print(f"[!] Sin capa MTP ({e}); se sigue sin especulación.")
                ruta_mtp = None
        gq.CONFIG_DEC.update(kv4=kv4, ctx=ctx, mtp_k=cfg.mtp_k, mtp_ks=None, mtp_bits=cfg.mtp_bits)
        with _cache_kv(cfg.cache_kv):
            decoder = gq.crear_decodificador(modelo, ctx, ruta_mtp)
        variante = ("mtp-" if ruta_mtp else "") + ("kv4" if kv4 else "") if (ruta_mtp or kv4) else "normal"
        return decoder, variante.rstrip("-"), int(getattr(decoder, "max_len", ctx))

    async def unload_model(self, model_id: str) -> bool:
        """Descarga un modelo de VRAM y libera recursos."""
        target_id = model_id
        if target_id not in self.loaded:
            info = self.get_model_info(model_id)
            if info and info.model_id in self.loaded:
                target_id = info.model_id
            else:
                return False

        loaded = self.loaded.pop(target_id)
        print(f"[*] Descargando modelo {target_id} de VRAM...")

        if loaded.vigilante is not None:
            loaded.vigilante.quitar()
            loaded.vigilante = None
        if loaded.vision is not None:
            loaded.vision.desinstalar()
            loaded.vision = None

        # Destruir decoder (libera CUDA Graph)
        if loaded.decoder is not None:
            del loaded.decoder

        # Destruir modelo
        del loaded.model
        del loaded.tokenizer
        del loaded

        # Los cierres que se instalan en las capas (MTP, kv4, embeddings, visión) forman ciclos: sin gc.collect() el modelo entero
        # seguía ocupando 5-8 GB tras descargarlo (medido 2026-12-15) y la recarga no cabía.
        if not self.loaded:
            self._vaciar_caches_globales()
        gc.collect()

        # Limpiar caché CUDA
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        gpu_info = self.telemetry.gpu_info()
        print(f"[OK] Modelo {model_id} descargado. VRAM libre: {gpu_info.vram_free_mb:.0f} MB")
        return True

    @staticmethod
    def _vaciar_caches_globales() -> None:
        """Tampones de los kernels que viven en los módulos y apuntan a tensores del modelo descargado. Solo con todo descargado:
        los CUDA Graphs de un modelo vivo tienen capturadas esas direcciones."""
        for modulo, nombres in (("nucleo.transformer.Code_Cpp.gemv_int8_dispatch", ("_XBUF", "_ULTIMA_X")),
                                ("nucleo.transformer.Code_Triton.gemm_xeiron", ("_XBUF", "_ULTIMA_X", "_WQ_SCRATCH", "_CAT_CACHE")),
                                ("nucleo.transformer.Code_Triton.dequantizer", ("_ROTACION_PREVIA",))):
            m = sys.modules.get(modulo)
            for n in nombres:
                if m is not None and isinstance(getattr(m, n, None), dict):
                    getattr(m, n).clear()
        c = sys.modules.get("nucleo.transformer.cascade3.kernels")
        if c is not None:
            c.vaciar()
        f = sys.modules.get("nucleo.transformer.fusion_qwen3_5")
        if f is not None:
            f.fijar_posicion(None)

    def rescan(self) -> int:
        """Re-escanea el directorio de modelos (útil si se añaden .xeiron nuevos)."""
        self.registry.clear()
        self._scan_models()
        return len(self.registry)
