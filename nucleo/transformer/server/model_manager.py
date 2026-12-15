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

import dataclasses
import gc
import json
import re
import sys
import time
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List, Any

import torch

# Importaciones del ecosistema XEIRON — se resuelven desde la raíz del proyecto
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from nucleo.common.reader import XeironReader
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
    has_vision: bool = False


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
    pedido: tuple = ()               # (variante, vision, ctx) con que se pidió: para saber si hay que recargar

    @property
    def vision_modo(self) -> str:
        return self.vision.modo if self.vision is not None else "off"


# ═══════════════════════════════════════════════════════════════════════
# UTILIDADES
# ═══════════════════════════════════════════════════════════════════════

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
                if "qwen" in stem_lower and "-te" not in stem_lower:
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

            return ModelInfo(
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
                has_vision=any(k.startswith("visual.") for k in tensors) and bool((toc.get("cuantizacion") or {}).get("vision_integrada")),
            )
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

    def _config_carga(self, variante=None, vision=None, ctx=None) -> ServerConfig:
        """Configuración de ESTA carga: la del servidor con lo que haya pedido el cliente por encima."""
        cambios = {k: v for k, v in (("variante", variante), ("vision", vision), ("ctx", ctx)) if v is not None}
        return dataclasses.replace(self.config, **cambios) if cambios else self.config

    def necesita_recarga(self, model_id: str, variante=None, vision=None, ctx=None) -> bool:
        cargado = self.get_loaded(model_id)
        if cargado is None or (variante is None and vision is None and ctx is None):
            return False
        v, i, c = cargado.pedido
        return (variante or v, vision or i, ctx or c) != cargado.pedido

    async def load_model(self, model_id: str, variante: Optional[str] = None, vision: Optional[str] = None,
                         ctx: Optional[int] = None) -> LoadedModel:
        """
        Carga un modelo LLM .xeiron en VRAM.

        Flujo:
        1. Verifica que el modelo existe en el registro
        2. Si ya está cargado, lo devuelve directamente
        3. Verifica VRAM disponible
        4. Si hay otro modelo grande cargado → lo descarga primero
        5. Carga el modelo usando cargar_modelo_xeiron()
        6. Crea DecodificadorGrafo
        7. Registra en self.loaded

        LIMITACIÓN: Solo un modelo LLM grande a la vez en GPU de 16GB.

        variante / vision / ctx: solo para esta carga (None = lo configurado en el servidor). Si el modelo ya está cargado con
        otros valores, se recarga.
        """
        cfg = self._config_carga(variante, vision, ctx)         # valida antes de tocar nada
        info = self.get_model_info(model_id)
        if info is None:
            raise ValueError(f"Modelo no encontrado en el registro: {model_id}")

        canonical_id = info.model_id

        if self.necesita_recarga(canonical_id, variante, vision, ctx):
            print(f"[*] {canonical_id} está cargado con otras opciones: se recarga.")
            await self.unload_model(canonical_id)

        # Ya cargado → devolver directamente
        if canonical_id in self.loaded:
            print(f"[*] Modelo {canonical_id} ya está cargado en VRAM.")
            return self.loaded[canonical_id]
        if info.model_type != "llm":
            raise ValueError(f"Solo se pueden cargar modelos LLM directamente. "
                             f"{model_id} es de tipo '{info.model_type}'.")

        # Estimar VRAM requerida (bytes del .xeiron + overhead de KV-cache ~1-2GB)
        vram_requerida_gb = (info.file_size_bytes / (1024**3)) + 1.5
        vram_libre = self.telemetry.vram_libre_gb()

        # Si no cabe Y hay otro modelo cargado → descargar el otro
        if vram_libre < vram_requerida_gb and self.loaded:
            for cargado_id in list(self.loaded.keys()):
                print(f"[*] Descargando modelo {cargado_id} para liberar VRAM...")
                await self.unload_model(cargado_id)

        # Verificar de nuevo tras descargar
        vram_libre = self.telemetry.vram_libre_gb()
        if vram_libre < vram_requerida_gb * 0.7:  # Margen del 30%
            print(f"[!] VRAM insuficiente: {vram_libre:.1f} GB libre, "
                  f"modelo necesita ~{vram_requerida_gb:.1f} GB")
            # Continuamos igualmente — el sistema operativo puede usar swap,
            # o el modelo puede caber con streaming de capas

        print(f"\n{'='*80}")
        print(f"[*] CARGANDO MODELO: {model_id}")
        print(f"    Archivo: {info.xeiron_path}")
        print(f"    Tamaño: {info.file_size_bytes / (1024**3):.2f} GB")
        print(f"    Bits/peso: {info.bits_per_weight:.1f}")
        print(f"    SQNR certificado: {info.sqnr_db_avg:.1f} dB")
        print(f"{'='*80}")

        t0 = time.perf_counter()
        tokenizer, model, base_model_path = self._load_llm(info)
        elapsed = time.perf_counter() - t0

        # Decodificador de producción: CUDA Graph (+ MTP especulativo y/o KV a 4 bits según la variante)
        decoder = None
        variante, ctx = "normal", cfg.max_seq_len
        # La visión se conecta ANTES de crear el decodificador: los CUDA Graphs capturan su tabla de posiciones
        torre = self._crear_vision(info, model, cfg)
        if torch.cuda.is_available():
            try:
                decoder, variante, ctx = self._crear_decodificador(info, model, base_model_path, cfg)
                print(f"[OK] Decodificador '{variante}' listo (contexto {ctx} tokens).")
                self._calentar(decoder, tokenizer)
            except Exception as e:
                print(f"[!] No se pudo crear el decodificador: {e}")
                print(f"    Se usará generate() de HuggingFace (más lento).")

        # Registrar VRAM usada
        gpu_info = self.telemetry.gpu_info()
        vram_usado = gpu_info.vram_used_mb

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
            pedido=(cfg.variante, cfg.vision, cfg.ctx),
        )
        self.loaded[canonical_id] = loaded

        print(f"[OK] Modelo {canonical_id} cargado en {elapsed:.1f}s. VRAM: {vram_usado:.0f} MB")
        return loaded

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

    def _crear_vision(self, info: ModelInfo, modelo, cfg: ServerConfig):
        """Torre de visión del propio .xeiron si se ha pedido; None si está apagada o el fichero no la lleva."""
        if cfg.vision == "off":
            if info.has_vision:
                print("[*] El modelo lleva visión, pero está apagada (--vision demanda | residente para activarla).")
            return None
        if not info.has_vision:
            print(f"[!] {info.model_id} no lleva torre de visión: sigue solo con texto.")
            return None
        from nucleo.transformer.vision_runtime import VisionQwen35
        t0 = time.perf_counter()
        v = VisionQwen35(modelo, str(info.xeiron_path), self._ctx_de(info, cfg), cfg.vision, cfg.vision_max_px)
        print(f"[OK] Visión activada en modo '{cfg.vision}' ({time.perf_counter() - t0:.1f}s).")
        return v

    def _crear_decodificador(self, info: ModelInfo, modelo, base_model_path: str, cfg: Optional[ServerConfig] = None):
        """DecodificadorGrafo / DecodificadorMTP según config.variante, reutilizando crear_decodificador() de producción.
        MTP y KV4 solo existen para Qwen3.8-27B: en otro modelo la variante degrada a 'normal' con aviso.
        Devuelve (decodificador, variante_efectiva, contexto)."""
        from nucleo.transformer.tools import generate_qwen_xeiron as gq

        cfg = cfg or self.config
        es_27b = "qwen3.8-27b" in info.model_id.lower()
        kv4, mtp = cfg.usa_kv4, cfg.usa_mtp
        if (kv4 or mtp) and not es_27b:
            print(f"[!] Variante '{cfg.variante}' solo está validada para Qwen3.8-27B; {info.model_id} usa 'normal'.")
            kv4 = mtp = False
        ctx = self._ctx_de(info, cfg)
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
                                ("nucleo.transformer.Code_Triton.gemm_xeiron", ("_XBUF", "_ULTIMA_X", "_WQ_SCRATCH")),
                                ("nucleo.transformer.Code_Triton.dequantizer", ("_ROTACION_PREVIA",))):
            m = sys.modules.get(modulo)
            for n in nombres:
                if m is not None and isinstance(getattr(m, n, None), dict):
                    getattr(m, n).clear()
        f = sys.modules.get("nucleo.transformer.fusion_qwen3_5")
        if f is not None:
            f.fijar_posicion(None)

    def rescan(self) -> int:
        """Re-escanea el directorio de modelos (útil si se añaden .xeiron nuevos)."""
        self.registry.clear()
        self._scan_models()
        return len(self.registry)
