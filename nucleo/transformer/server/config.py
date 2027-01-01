# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# nucleo/transformer/server/config.py
# -*- coding: utf-8 -*-
"""
Configuración centralizada del servidor XEIRON.

Todos los valores son sobreescribibles por variable de entorno o argumento CLI.
Se respeta el principio de Soberanía y Edición Directa (ROL §2.3): cada
parámetro operativo es visible y modificable sin tocar código.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def _proyecto_raiz() -> Path:
    """Navega desde este archivo hasta la raíz de xeiron."""
    return Path(__file__).resolve().parent.parent.parent.parent


def _sin_auto(variable: str, defecto):
    """Valor de la variable; vacía o "auto" = defecto (lo decide perfiles.py al cargar cada modelo)."""
    v = os.environ.get(variable, "")
    return defecto if v.lower() in ("", "auto") else v


@dataclass
class ServerConfig:
    """Configuración completa del servidor de inferencia."""

    # ── Rutas ──
    # Directorio donde viven los .xeiron exportados (uno por subcarpeta/modelo)
    models_dir: Path = field(default_factory=lambda: _proyecto_raiz() / "models-export")

    # Directorio centralizado de logs (ROL §2.1: /logs/ en la raíz)
    log_dir: Path = field(default_factory=lambda: _proyecto_raiz() / "logs")

    # ── Red ──
    host: str = "127.0.0.1"
    port: int = 8080

    # ── Autenticación ──
    # Si XEIRON_API_KEY está definida, todas las rutas la exigen.
    # Si no → acceso libre (uso local/personal, comportamiento idéntico a Ollama).
    api_key: Optional[str] = field(default_factory=lambda: os.environ.get("XEIRON_API_KEY"))

    # ── VRAM ──
    # Presupuesto máximo de VRAM que el servidor puede usar (en GB).
    # Se usa para decidir si cabe un modelo antes de intentar cargarlo.
    max_vram_gb: float = field(default_factory=lambda: float(os.environ.get("XEIRON_MAX_VRAM_GB", "15.0")))

    # Margen (MiB) que el cálculo automático deja sin usar. None = 256, o 768 si la tarjeta también lleva la pantalla.
    vram_reserva_mb: Optional[float] = field(default_factory=lambda: float(os.environ["XEIRON_VRAM_RESERVA_MB"])
                                             if os.environ.get("XEIRON_VRAM_RESERVA_MB") else None)

    # ── Inferencia ──
    # Longitud máxima de secuencia para el DecodificadorGrafo (KV-cache estático)
    max_seq_len: int = 4096

    # Tokens máximos por defecto si el cliente no especifica
    default_max_tokens: int = 512

    # ── Variante de decodificación (las mismas que el chat de producción, generate_qwen_xeiron.py) ──
    #   normal  : DecodificadorGrafo (CUDA Graph, 1 token por paso)
    #   mtp     : decodificación especulativa con la capa MTP del modelo (Qwen3.8-27B: ~44 -> ~74 tok/s)
    #   kv4     : cache KV de atención completa a 4 bits (~4x más contexto en la misma VRAM)
    #   mtp-kv4 : las dos a la vez
    #   dflash  : especulativa con el borrador DFlash-2 (solo Muse-Glimmer; XEIRON_DFLASH_DRAFT = .xeiron del borrador)
    # Si el modelo no tiene capa MTP (o no es Qwen3.8-27B) se cae solo a la variante sin MTP.
    variante: str = field(default_factory=lambda: _sin_auto("XEIRON_VARIANT", "normal"))
    # Contexto total (prompt + generación) para el que se reserva la cache; None = max_seq_len (65536 con kv4)
    ctx: Optional[int] = field(default_factory=lambda: int(_sin_auto("XEIRON_CTX", 0)) or None)
    # Borradores MTP por ciclo (0..3 o auto) y formato de la capa MTP (bf16|8|6|5|4)
    mtp_k: str = field(default_factory=lambda: os.environ.get("XEIRON_MTP_K", "2"))
    mtp_bits: Optional[str] = field(default_factory=lambda: os.environ.get("XEIRON_MTP_BITS") or None)
    # Formato de la caché de contexto de Muse para esta carga (lo pone ModelManager); None = el que elija el motor
    cache_kv: Optional[str] = None
    # Vision: solo si el .xeiron lleva la torre integrada (visual.*). off = no se carga | demanda = pesos en RAM, suben a la GPU solo
    # para codificar cada imagen | residente = siempre en la GPU. max_px = area maxima de la imagen (1024*1024 = 1024 tokens).
    vision: str = field(default_factory=lambda: _sin_auto("XEIRON_VISION", "off"))
    vision_max_px: int = field(default_factory=lambda: int(os.environ.get("XEIRON_VISION_MAX_PX", str(1024 * 1024))))
    # Reutilizar el prefijo del prompt entre peticiones (agentes que reenvían el historial: 14-45 s -> ~1 s por turno).
    # Solo actúa con la cache KV a 4 bits (variantes kv4 / mtp-kv4); XEIRON_PREFIX_CACHE=0 lo apaga.
    prefix_cache: bool = field(default_factory=lambda: os.environ.get("XEIRON_PREFIX_CACHE", "1") != "0")
    # GEMM XEIRON en los tensor cores int8 para el PREFILL (pasadas de mas de 16 tokens; el decode con MTP/CUDA Graph, T<=4,
    # no cambia): prefill de 2048 tokens 3392 -> 919 ms en el 27B, PPL +0.13 % (dentro del error). Se activa con la variable
    # XEIRON_GEMM_INT8 que lee dequantizer.py AL IMPORTARLO, por eso se fija aqui (config se crea antes de cargar el modelo).
    # XEIRON_GEMM_INT8=0 o --no-gemm-int8 lo apagan. Capas de 7-8 bits siguen por bf16 (XEIRON_GEMM_INT8_MAX_BITS=6).
    gemm_int8: bool = field(default_factory=lambda: os.environ.get("XEIRON_GEMM_INT8", "1") != "0")
    # Razonamiento <think> de Qwen3: apagado por defecto (como en producción, --no-thinking): un agente no quiere gastar tokens ahí
    thinking: bool = field(default_factory=lambda: os.environ.get("XEIRON_THINKING", "0") == "1")

    # Mapa de atención en vivo del panel: copia ~10 KB por capa y token dentro del grafo, y calcula solo mientras alguien mira.
    monitor_atencion: bool = field(default_factory=lambda: os.environ.get("XEIRON_MONITOR_ATENCION", "0").lower() in ("1", "true"))

    # Minutos sin uso tras los que se descarga un modelo cargado (0 = nunca).
    descarga_min: float = field(default_factory=lambda: float(os.environ.get("XEIRON_DESCARGA_MIN") or 0))

    # ── Modelo auto-cargado al arranque (opcional) ──
    # Si se especifica, el servidor carga este modelo antes de aceptar peticiones.
    auto_load_model: Optional[str] = field(default_factory=lambda: os.environ.get("XEIRON_AUTO_LOAD"))

    # ── ComfyUI backend (para difusión de imagen/vídeo) ──
    comfyui_url: str = field(default_factory=lambda: os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188"))

    # ── Verbose ──
    # Modo verbose obligatorio (ROL §4): siempre True, no se puede desactivar.
    verbose: bool = True

    def __post_init__(self):
        os.environ["XEIRON_GEMM_INT8"] = "1" if self.gemm_int8 else "0"      # antes de importar el dequantizer
        if self.variante not in ("normal", "mtp", "kv4", "mtp-kv4", "dflash"):
            raise ValueError(f"variante '{self.variante}' no valida (normal | mtp | kv4 | mtp-kv4 | dflash)")
        if self.vision not in ("off", "demanda", "residente"):
            raise ValueError(f"vision '{self.vision}' no valida (off | demanda | residente)")
        self.models_dir = Path(self.models_dir)
        self.log_dir = Path(self.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "ServerConfig":
        """Construye la configuración leyendo variables de entorno."""
        return cls(
            host=os.environ.get("XEIRON_HOST", "127.0.0.1"),
            port=int(os.environ.get("XEIRON_PORT", "8080")),
            max_vram_gb=float(os.environ.get("XEIRON_MAX_VRAM_GB", "15.0")),
            max_seq_len=int(os.environ.get("XEIRON_MAX_SEQ_LEN", "4096")),
            default_max_tokens=int(os.environ.get("XEIRON_DEFAULT_MAX_TOKENS", "512")),
        )

    @property
    def usa_mtp(self) -> bool:
        return self.variante in ("mtp", "mtp-kv4")

    @property
    def usa_kv4(self) -> bool:
        return self.variante in ("kv4", "mtp-kv4")
