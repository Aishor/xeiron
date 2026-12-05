# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
XEIRON — Mesh Hyper-Quantization 5
Constantes, enumeraciones y definiciones del formato.
"""
from __future__ import annotations

# =============================================================================
# IDENTIFICACIÓN DEL FORMATO
# =============================================================================

MAGIC: bytes = b"xeironFR"           # 8 bytes exactos, inicio de todo archivo .xeiron
                                      # (bug preexistente corregido en v1.1: la constante
                                      # tenia 9 bytes "xeironFRAG" pero el struct de cabecera
                                      # solo reserva 8 -- se truncaba en silencio al escribir
                                      # y nunca coincidia al leer. Nunca se habia probado
                                      # de extremo a extremo antes de esta sesion.)
FMT_MAJOR: int = 1                   # versión mayor (rompe retrocompatibilidad)
FMT_MINOR: int = 1                   # versión menor (retro-compatible) — v1.1: perfil RVQ + LLM
FILE_EXTENSION: str = ".xeiron"
FORMAT_NAME: str = "XEIRON"
FORMAT_FULLNAME: str = "Mesh Hyper-Quantization 5"
CREATED_BY: str = "XEIRON"

# =============================================================================
# PARÁMETROS DE ALINEACIÓN
# =============================================================================

HEADER_SIZE: int = 64               # cabecera global fija en bytes
BLOCK_ALIGN_DEFAULT: int = 4096     # alineación de bloques físicos (tamaño de página OS)
DATA_ALIGN: int = 256               # alineación de offsets de datos (múltiplo de warp CUDA)
                                    # 256 bytes = 32 hilos × 8 bytes (float16)
                                    # permite cudaMemcpy sin copias intermedias

# =============================================================================
# TILE DESCRIPTOR
# =============================================================================

TILE_DESCRIPTOR_SIZE: int = 48      # tamaño exacto del struct TileDescriptor en bytes

# Formato struct (little-endian):
# "<" = little-endian
# H  = uint16 (row_start)
# H  = uint16 (row_end)
# H  = uint16 (col_start)
# H  = uint16 (col_end)       → 8 bytes
# B  = uint8  (bits)
# B  = uint8  (fmt)
# 2x = padding 2 bytes         → +4 bytes (total 12)
# I  = uint32 (data_offset)
# I  = uint32 (data_length)
# I  = uint32 (scales_offset)
# I  = uint32 (n_scales)
# H  = uint16 (zero_bf16)
# H  = uint16 (coax_scale_bf)
# H  = uint16 (coax_mid_bf)    → +22 bytes (total 34)
# 14x = reserved               → +14 bytes (total 48)
TILE_DESCRIPTOR_STRUCT_FMT: str = "<HHHHBBxxIIIIHHH14x"

# =============================================================================
# CABECERA GLOBAL (GLOBAL HEADER)
# =============================================================================

# Formato struct para la cabecera global completa (64 bytes):
# "<" = little-endian
# 8s = 8 bytes magic
# H  = uint16 fmt_major
# H  = uint16 fmt_minor
# Q  = uint64 created_at
# Q  = uint64 toc_offset
# I  = uint32 toc_length
# I  = uint32 toc_entries
# Q  = uint64 bridge_offset
# I  = uint32 bridge_length
# I  = uint32 flags
# I  = uint32 block_align
# 8s = 8 bytes sha256_fingerprint (primeros 8 bytes del digest)
GLOBAL_HEADER_STRUCT_FMT: str = "<8sHHQQIIQIII8s"

# =============================================================================
# FLAGS (bitfield uint32 en la cabecera)
# =============================================================================

class Flags:
    """Bits del campo FLAGS de la cabecera global."""
    STREAMING_OK     = 1 << 0   # el archivo soporta carga parcial por bloques
    BRIDGE_OK        = 1 << 1   # existe sección BRIDGE válida
    LORA_EMBEDDED    = 1 << 2   # el BRIDGE contiene adaptadores LoRA
    ARCH_METADATA    = 1 << 3   # el TOC incluye metadatos de arquitectura (obligatorio desde v1.1)
    SHA256_VALID     = 1 << 4   # la firma SHA-256 fue calculada y es válida
    RESERVED_ENCRYPT = 1 << 5   # reservado para futura encriptación
    RVQ_PROFILE      = 1 << 6   # el TOC contiene tensores quant_fmt="rvq_cluster"
    QUALITY_CERTIFIED = 1 << 7  # el TOC incluye mse_quant/sqnr_db/saturacion_lut por capa
    MOE_AWARE        = 1 << 8   # arch.custom incluye mapa de expertos para streaming (§16)
    CEQ_PROFILE      = 1 << 9   # el TOC contiene tensores de campo continuo CEQ v9.5 (Chebyshev + FSQ)
    ATHQ_PROFILE     = 1 << 10  # el TOC contiene tensores A-THQ v2.0 (Malla Toroidal 4+1 bits)


# =============================================================================
# FORMATO DE CUANTIZACIÓN POR TILE (QuantFmt)
# =============================================================================

class QuantFmt:
    """
    Valores del campo `fmt` en el TileDescriptor.
    Determina cómo interpretar los bytes del packed data.
    """
    BYPASS_BF16 = 0     # tensor passthrough sin forjado de tensores en espacio XEIRON (BF16 directo)
    INT2        = 2     # 4 valores por byte, companding CDF
    INT4        = 4     # 2 valores por byte, companding CDF con escalas por bloque
    INT8        = 8     # 1 valor por byte, afín (scale + zero)
    PASSTHROUGH = 255   # alias semántico de BYPASS_BF16

    @staticmethod
    def from_bits(bits: int) -> int:
        """Devuelve el QuantFmt correspondiente a un número de bits."""
        return {-1: QuantFmt.BYPASS_BF16, 2: QuantFmt.INT2,
                4: QuantFmt.INT4, 8: QuantFmt.INT8}.get(bits, QuantFmt.BYPASS_BF16)

    @staticmethod
    def name(fmt: int) -> str:
        names = {0: "BF16_BYPASS", 2: "INT2", 4: "INT4", 8: "INT8", 255: "PASSTHROUGH"}
        return names.get(fmt, f"UNKNOWN({fmt})")


# =============================================================================
# QUANT_FMT DE TENSOR (TensorEntry.quant_fmt, string — distinto del QuantFmt de
# TileDescriptor de arriba, que es solo para el esquema legacy de tiles)
# =============================================================================

class TensorQuantFmt:
    """
    Valores válidos del campo string `quant_fmt` en TensorEntry (TOC). Un lector debe
    rechazar con error explícito cualquier valor no listado aquí (ver §15 del spec:
    validación estricta, "fallar alto" en vez de degradar en silencio).

    Formato unico soportado: ceq_v11 (mas passthrough para tensores sin cuantizar).
    Formatos anteriores (mixed_tile, rvq_cluster, xeiron_ceq_v9/field, athq_v2/_t2,
    ceq_v10) fueron retirados junto con su codigo de carga/escritura -- ningun .xeiron
    en disco los usa ya.
    """
    PASSTHROUGH       = "passthrough"        # sin cuantizar, BF16 directo
    CEQ_V11           = "ceq_v11"            # CEQ v11: etapas con re-ajuste afín por etapa
                                             # (LUT1+LUT2 hecha derecha) + planos de bits
                                             # alineados (1/2/4-bit) + camino INT8 Tensor Core

    ALL = [PASSTHROUGH, CEQ_V11]


# =============================================================================
# STREAMING: MODOS DE CARGA
# =============================================================================

class LoadMode:
    """Modos del motor de streaming del XeironPolicyLoader."""
    ALWAYS_VRAM = "always_vram"   # carga directa a GPU al arranque, nunca se libera
    STREAM_RAM  = "stream_ram"    # RAM pinned, DMA bajo demanda
    STREAM_HDD  = "stream_hdd"    # mmap desde HDD, prefetch del OS

    ALL = [ALWAYS_VRAM, STREAM_RAM, STREAM_HDD]


# =============================================================================
# BRIDGE: TIPOS DE CONECTOR
# =============================================================================

class BridgeRole:
    """Roles semánticos de un conector BRIDGE."""
    ENCODER_OUT   = "encoder_out"    # salida del encoder
    DECODER_IN    = "decoder_in"     # entrada del decoder
    CROSS_ATTN    = "cross_attn_kv"  # pares K/V de cross-attention
    LM_HEAD_IN    = "lm_head_in"     # entrada del head de lenguaje
    LORA_ADAPTER  = "lora_adapter"   # adaptador LoRA de baja dimensión
    CONTEXT_CACHE = "context_cache"  # caché de contexto: embeddings/tokens/KV-cache (§8)


class ContextCacheType:
    """Valores válidos de `cache_type` en un BridgeConnector con role=CONTEXT_CACHE."""
    PROMPT_EMBEDS = "prompt_embeds"  # embeddings de texto precomputados (imagen o LLM)
    KV_CACHE      = "kv_cache"       # KV-cache de atención de un prefijo (§8.2, prefix caching)
    TOKEN_IDS     = "token_ids"      # ids de token ya tokenizados
    CUSTOM        = "custom"


class BridgeProjType:
    """Tipos de proyección en un BridgeConnector."""
    IDENTITY  = "identity"   # sin proyección, D_src == D_dst
    LINEAR    = "linear"     # proyección lineal W [D_src, D_dst]
    LORA      = "lora"       # LoRA: A [D, rank] + B [rank, D]
    RMS_NORM  = "rms_norm_proj"  # proyección + RMS normalización


class BridgeNorm:
    """Tipos de normalización en el puente."""
    NONE      = "none"
    RMS       = "rms"
    LAYER     = "layer"


# =============================================================================
# VERSIÓN DEL TOC MESSAGEPACK
# =============================================================================

TOC_SCHEMA_VERSION: int = 1     # si cambia la estructura del TOC, incrementar aquí
BRIDGE_SCHEMA_VERSION: int = 1  # idem para el BRIDGE

# =============================================================================
# LÍMITES DEL FORMATO
# =============================================================================

MAX_KEY_LENGTH: int = 512        # longitud máxima de una llave de tensor
MAX_TENSORS: int = 65535         # número máximo de tensores en un archivo
MAX_TILES_PER_TENSOR: int = 65535  # tiles máximos por tensor
MAX_BRIDGE_CONNECTORS: int = 256   # conectores BRIDGE máximos

# =============================================================================
# INFORMACIÓN DE COMPILACIÓN
# =============================================================================

XEIRON_VERSION_STRING: str = f"XEIRON-{FMT_MAJOR}.{FMT_MINOR}"
