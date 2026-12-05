# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
XEIRON — Mesh Hyper-Quantization 5
Structs binarios: GlobalHeader, TileDescriptor, BridgeConnector.
"""
from __future__ import annotations

import struct
import hashlib
import time
import math
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

import torch

from .constants import (
    MAGIC, FMT_MAJOR, FMT_MINOR, HEADER_SIZE,
    BLOCK_ALIGN_DEFAULT, DATA_ALIGN, TILE_DESCRIPTOR_SIZE,
    TILE_DESCRIPTOR_STRUCT_FMT, GLOBAL_HEADER_STRUCT_FMT,
    Flags, QuantFmt, TensorQuantFmt, BridgeRole, BridgeProjType, BridgeNorm,
    ContextCacheType, TOC_SCHEMA_VERSION, BRIDGE_SCHEMA_VERSION,
)


# =============================================================================
# UTILIDADES DE ALINEACIÓN
# =============================================================================

def align_up(value: int, alignment: int) -> int:
    """Redondea `value` al múltiplo de `alignment` más cercano hacia arriba."""
    return math.ceil(value / alignment) * alignment


def pad_to_align(data: bytes, alignment: int, pad_byte: bytes = b"\x00") -> bytes:
    """Rellena `data` con ceros hasta alcanzar el siguiente múltiplo de `alignment`."""
    remainder = len(data) % alignment
    if remainder == 0:
        return data
    return data + pad_byte * (alignment - remainder)


# =============================================================================
# CONVERSIÓN BF16 ↔ UINT16
# =============================================================================

def float_to_bf16_bits(value: float) -> int:
    """Convierte un float Python a los bits uint16 de su representación BF16."""
    try:
        val = struct.pack("<f", float(value))
        return struct.unpack("<H", val[2:4])[0]
    except Exception:
        # Fallback si ocurre algún error de rango
        return 0


def bf16_bits_to_float(bits: int) -> float:
    """Convierte bits uint16 de BF16 a un float Python."""
    try:
        # Los bits del BF16 representan los 16 bits más significativos de un float32
        val = struct.pack("<HH", 0, bits & 0xFFFF)
        return struct.unpack("<f", val)[0]
    except Exception:
        return 0.0


def float_to_f16_bits(value: float) -> int:
    """Convierte un float Python a los bits uint16 de su representación F16."""
    try:
        return struct.unpack("<H", struct.pack("<e", float(value)))[0]
    except Exception:
        return 0


def f16_bits_to_float(bits: int) -> float:
    """Convierte bits uint16 de F16 a un float Python."""
    try:
        return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]
    except Exception:
        return 0.0


# =============================================================================
# TILE DESCRIPTOR (48 bytes)
# =============================================================================

@dataclass
class TileDescriptor:
    """
    Descriptor binario compacto de un tile de forjado de tensores en espacio XEIRON.
    Ocupa exactamente 48 bytes en disco.

    Campos:
        row_start, row_end    : rango de filas del tile (inclusive)
        col_start, col_end    : rango de columnas del tile (inclusive)
        bits                  : bits de forjado de tensores en espacio XEIRON (2, 4, 8, o 0 para bypass)
        fmt                   : QuantFmt — cómo interpretar packed_data
        data_offset           : offset en bytes del packed data DENTRO del bloque físico
        data_length           : bytes de datos empaquetados
        scales_offset         : offset en bytes de las escalas DENTRO del bloque físico
        n_scales              : número de escalas = M_tile × ceil(K_tile / block_size)
        zero_bf16             : punto cero del tile en bfloat16 (guardado como uint16)
        coax_scale_bf         : escala coaxial 2D del tile (bfloat16 bits)
        coax_mid_bf           : media coaxial 2D del tile (bfloat16 bits)
    """
    row_start:    int = 0
    row_end:      int = 0
    col_start:    int = 0
    col_end:      int = 0
    bits:         int = 4
    fmt:          int = QuantFmt.INT4
    data_offset:  int = 0
    data_length:  int = 0
    scales_offset: int = 0
    n_scales:     int = 0
    zero_bf16:    int = 0       # uint16 bits de bfloat16
    coax_scale_bf: int = 0     # uint16 bits de bfloat16
    coax_mid_bf:   int = 0     # uint16 bits de bfloat16

    # Propiedades calculadas
    @property
    def M_tile(self) -> int:
        return self.row_end - self.row_start + 1

    @property
    def K_tile(self) -> int:
        return self.col_end - self.col_start + 1

    @property
    def zero(self) -> float:
        return bf16_bits_to_float(self.zero_bf16)

    @property
    def coax_scale(self) -> float:
        return bf16_bits_to_float(self.coax_scale_bf)

    @property
    def coax_mid(self) -> float:
        return bf16_bits_to_float(self.coax_mid_bf)

    def pack(self) -> bytes:
        """Serializa el TileDescriptor a 48 bytes binarios (little-endian)."""
        raw = struct.pack(
            TILE_DESCRIPTOR_STRUCT_FMT,
            self.row_start & 0xFFFF,
            self.row_end   & 0xFFFF,
            self.col_start & 0xFFFF,
            self.col_end   & 0xFFFF,
            self.bits      & 0xFF,
            self.fmt       & 0xFF,
            # pad 2x incluido en fmt string como "xx"
            self.data_offset   & 0xFFFFFFFF,
            self.data_length   & 0xFFFFFFFF,
            self.scales_offset & 0xFFFFFFFF,
            self.n_scales      & 0xFFFFFFFF,
            self.zero_bf16     & 0xFFFF,
            self.coax_scale_bf & 0xFFFF,
            self.coax_mid_bf   & 0xFFFF,
            # 14x reservado incluido en fmt string como "14x"
        )
        assert len(raw) == TILE_DESCRIPTOR_SIZE, \
            f"TileDescriptor packed size {len(raw)} != {TILE_DESCRIPTOR_SIZE}"
        return raw

    @classmethod
    def unpack(cls, data: bytes, offset: int = 0) -> "TileDescriptor":
        """Deserializa un TileDescriptor desde bytes en el offset dado."""
        raw = data[offset : offset + TILE_DESCRIPTOR_SIZE]
        if len(raw) < TILE_DESCRIPTOR_SIZE:
            raise ValueError(f"Datos insuficientes: {len(raw)} < {TILE_DESCRIPTOR_SIZE}")
        (row_start, row_end, col_start, col_end,
         bits, fmt,
         data_offset, data_length, scales_offset,
         n_scales, zero_bf16, coax_scale_bf, coax_mid_bf) = struct.unpack_from(
            TILE_DESCRIPTOR_STRUCT_FMT, raw
        )
        return cls(
            row_start=row_start, row_end=row_end,
            col_start=col_start, col_end=col_end,
            bits=bits, fmt=fmt,
            data_offset=data_offset, data_length=data_length,
            scales_offset=scales_offset, n_scales=n_scales,
            zero_bf16=zero_bf16, coax_scale_bf=coax_scale_bf,
            coax_mid_bf=coax_mid_bf,
        )

    @classmethod
    def from_dict(cls, t: dict, data_offset: int, scales_offset: int,
                  data_length: int, n_scales: int,
                  zero: float = 0.0, coax_scale: float = 1.0, coax_mid: float = 0.0) -> "TileDescriptor":
        """
        Construye un TileDescriptor desde un diccionario de tile map
        (formato del vector_field_analyzer_v2).
        """
        bits = t.get("bits", 4)
        fmt = QuantFmt.from_bits(bits if bits != -1 else -1)
        return cls(
            row_start    = t["row_start"],
            row_end      = t["row_end"],
            col_start    = t["col_start"],
            col_end      = t["col_end"],
            bits         = bits if bits != -1 else 0,
            fmt          = fmt,
            data_offset  = data_offset,
            data_length  = data_length,
            scales_offset= scales_offset,
            n_scales     = n_scales,
            zero_bf16    = float_to_bf16_bits(zero),
            coax_scale_bf= float_to_bf16_bits(coax_scale),
            coax_mid_bf  = float_to_bf16_bits(coax_mid),
        )

    def to_dict(self) -> dict:
        """Devuelve el tile como dict compatible con tile_map del analizador."""
        return {
            "row_start": self.row_start, "row_end": self.row_end,
            "col_start": self.col_start, "col_end": self.col_end,
            "bits": self.bits, "fmt": QuantFmt.name(self.fmt),
            "data_offset": self.data_offset, "data_length": self.data_length,
            "scales_offset": self.scales_offset, "n_scales": self.n_scales,
            "zero": self.zero, "coax_scale": self.coax_scale,
            "coax_mid": self.coax_mid,
        }

    def __repr__(self) -> str:
        return (f"TileDescriptor([{self.row_start}:{self.row_end}, {self.col_start}:{self.col_end}] "
                f"{QuantFmt.name(self.fmt)} off={self.data_offset} len={self.data_length})")


# =============================================================================
# GLOBAL HEADER (64 bytes)
# =============================================================================

@dataclass
class GlobalHeader:
    """
    Cabecera global del archivo .xeiron.
    Ocupa exactamente los primeros 64 bytes del archivo.
    """
    fmt_major:          int   = FMT_MAJOR
    fmt_minor:          int   = FMT_MINOR
    created_at:         int   = 0           # Unix timestamp
    toc_offset:         int   = 0
    toc_length:         int   = 0
    toc_entries:        int   = 0
    bridge_offset:      int   = 0           # 0 = no existe BRIDGE
    bridge_length:      int   = 0
    flags:              int   = Flags.STREAMING_OK
    block_align:        int   = BLOCK_ALIGN_DEFAULT
    sha256_fingerprint: bytes = b"\x00" * 8  # primeros 8 bytes del SHA-256 completo

    def set_flag(self, flag: int) -> None:
        self.flags |= flag

    def has_flag(self, flag: int) -> bool:
        return bool(self.flags & flag)

    def pack(self) -> bytes:
        """Serializa la cabecera a exactamente 64 bytes."""
        raw = struct.pack(
            GLOBAL_HEADER_STRUCT_FMT,
            MAGIC,
            self.fmt_major & 0xFFFF,
            self.fmt_minor & 0xFFFF,
            self.created_at & 0xFFFFFFFFFFFFFFFF,
            self.toc_offset & 0xFFFFFFFFFFFFFFFF,
            self.toc_length & 0xFFFFFFFF,
            self.toc_entries & 0xFFFFFFFF,
            self.bridge_offset & 0xFFFFFFFFFFFFFFFF,
            self.bridge_length & 0xFFFFFFFF,
            self.flags & 0xFFFFFFFF,
            self.block_align & 0xFFFFFFFF,
            self.sha256_fingerprint[:8].ljust(8, b"\x00"),
        )
        assert len(raw) == HEADER_SIZE, f"GlobalHeader packed size {len(raw)} != {HEADER_SIZE}"
        return raw

    @classmethod
    def unpack(cls, data: bytes) -> "GlobalHeader":
        """Deserializa una GlobalHeader desde los primeros 64 bytes del archivo."""
        if len(data) < HEADER_SIZE:
            raise ValueError(f"Datos insuficientes para la cabecera: {len(data)} < {HEADER_SIZE}")
        (magic, fmt_major, fmt_minor, created_at,
         toc_offset, toc_length, toc_entries,
         bridge_offset, bridge_length, flags, block_align,
         sha256_fp) = struct.unpack_from(GLOBAL_HEADER_STRUCT_FMT, data)

        if magic != MAGIC:
            raise ValueError(
                f"Magic inválido: {magic!r} (esperado: {MAGIC!r}). "
                f"¿Es este un archivo .xeiron?"
            )
        if fmt_major != FMT_MAJOR:
            raise ValueError(
                f"Versión mayor incompatible: {fmt_major} "
                f"(este cargador soporta v{FMT_MAJOR})"
            )

        return cls(
            fmt_major=fmt_major, fmt_minor=fmt_minor,
            created_at=created_at,
            toc_offset=toc_offset, toc_length=toc_length, toc_entries=toc_entries,
            bridge_offset=bridge_offset, bridge_length=bridge_length,
            flags=flags, block_align=block_align,
            sha256_fingerprint=sha256_fp,
        )

    @classmethod
    def new(cls, block_align: int = BLOCK_ALIGN_DEFAULT) -> "GlobalHeader":
        """Crea una nueva cabecera con valores por defecto y timestamp actual."""
        h = cls()
        h.created_at = int(time.time())
        h.block_align = block_align
        h.set_flag(Flags.STREAMING_OK)
        return h

    def __repr__(self) -> str:
        bridge_str = f" BRIDGE@{self.bridge_offset}" if self.bridge_offset else ""
        return (f"GlobalHeader(v{self.fmt_major}.{self.fmt_minor}"
                f" TOC@{self.toc_offset}[{self.toc_entries}tensors]{bridge_str})")


# =============================================================================
# BRIDGE CONNECTOR
# =============================================================================

@dataclass
class BridgeConnector:
    """
    Descriptor de un conector de acople modular en la sección BRIDGE.
    Se serializa en MessagePack dentro del archivo .xeiron.

    Soporta tres tipos de proyección:
      - identity : sin proyección (D_src == D_dst)
      - linear   : proyección lineal W [D_src, D_dst]
      - lora     : LoRA nativa: A [D, rank] + B [rank, D]
    """
    id:           str   = "connector_0"
    role:         str   = BridgeRole.ENCODER_OUT
    layer_key:    str   = ""
    vector_dim:   int   = 768
    dtype:        str   = "bfloat16"

    # Proyección
    proj_type:    str   = BridgeProjType.IDENTITY
    proj_offset:  int   = 0          # byte offset en el archivo .xeiron
    proj_shape:   List  = field(default_factory=list)   # [D_src, D_dst]
    proj_dtype:   str   = "bfloat16"

    # LoRA nativa (solo si proj_type == "lora")
    lora_rank:    Optional[int]   = None
    lora_A_offset: Optional[int] = None   # matriz A [vector_dim, rank]
    lora_B_offset: Optional[int] = None   # matriz B [rank, vector_dim]
    lora_scale:   Optional[float] = None  # alpha / rank

    # Normalización
    norm_type:    str   = BridgeNorm.NONE
    norm_offset:  Optional[int]   = None
    norm_dim:     Optional[int]   = None

    # --- v1.1: role=CONTEXT_CACHE — caché de contexto (embeddings/tokens/KV), ver §8 ---
    cache_type:    Optional[str] = None   # ContextCacheType: prompt_embeds | kv_cache | token_ids | custom
    source_hash:   Optional[str] = None   # SHA-256 del texto/tokens de origen (invalida cache si cambia)
    data_offset:   Optional[int] = None
    data_length:   Optional[int] = None
    cache_shape:   Optional[List] = None
    cache_dtype:   Optional[str] = None
    created_at:    Optional[int] = None
    # Solo si cache_type == "kv_cache" (§8.2, prefix caching)
    kv_layer_range: Optional[List] = None   # [primera_capa, ultima_capa]
    kv_num_tokens:  Optional[int] = None
    kv_prefix_of:   Optional[str] = None    # id de otro connector, si es continuación de un prefijo

    def to_dict(self) -> dict:
        """Convierte el conector a dict serializable en MessagePack."""
        d = {
            "id":          self.id,
            "role":        self.role,
            "layer_key":   self.layer_key,
            "vector_dim":  self.vector_dim,
            "dtype":       self.dtype,
            "proj_type":   self.proj_type,
            "proj_offset": self.proj_offset,
            "proj_shape":  self.proj_shape,
            "proj_dtype":  self.proj_dtype,
            "norm_type":   self.norm_type,
            "norm_offset": self.norm_offset,
            "norm_dim":    self.norm_dim,
        }
        # LoRA opcional
        if self.lora_rank is not None:
            d["lora_rank"]    = self.lora_rank
            d["lora_A_offset"]= self.lora_A_offset
            d["lora_B_offset"]= self.lora_B_offset
            d["lora_scale"]   = self.lora_scale
        # context_cache opcional (solo si role == CONTEXT_CACHE)
        if self.cache_type is not None:
            d["cache_type"]  = self.cache_type
            d["source_hash"] = self.source_hash
            d["data_offset"] = self.data_offset
            d["data_length"] = self.data_length
            d["cache_shape"] = self.cache_shape
            d["cache_dtype"] = self.cache_dtype
            d["created_at"]  = self.created_at
            if self.cache_type == ContextCacheType.KV_CACHE:
                d["kv_layer_range"] = self.kv_layer_range
                d["kv_num_tokens"]  = self.kv_num_tokens
                d["kv_prefix_of"]   = self.kv_prefix_of
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "BridgeConnector":
        """Reconstruye un BridgeConnector desde dict desserializado de MessagePack."""
        return cls(
            id           = d.get("id", "connector_0"),
            role         = d.get("role", BridgeRole.ENCODER_OUT),
            layer_key    = d.get("layer_key", ""),
            vector_dim   = d.get("vector_dim", 768),
            dtype        = d.get("dtype", "bfloat16"),
            proj_type    = d.get("proj_type", BridgeProjType.IDENTITY),
            proj_offset  = d.get("proj_offset", 0),
            proj_shape   = d.get("proj_shape", []),
            proj_dtype   = d.get("proj_dtype", "bfloat16"),
            lora_rank    = d.get("lora_rank", None),
            lora_A_offset= d.get("lora_A_offset", None),
            lora_B_offset= d.get("lora_B_offset", None),
            lora_scale   = d.get("lora_scale", None),
            norm_type    = d.get("norm_type", BridgeNorm.NONE),
            norm_offset  = d.get("norm_offset", None),
            norm_dim     = d.get("norm_dim", None),
            cache_type   = d.get("cache_type"),
            source_hash  = d.get("source_hash"),
            data_offset  = d.get("data_offset"),
            data_length  = d.get("data_length"),
            cache_shape  = d.get("cache_shape"),
            cache_dtype  = d.get("cache_dtype"),
            created_at   = d.get("created_at"),
            kv_layer_range= d.get("kv_layer_range"),
            kv_num_tokens = d.get("kv_num_tokens"),
            kv_prefix_of  = d.get("kv_prefix_of"),
        )

    def __repr__(self) -> str:
        lora_str = f" LoRA(rank={self.lora_rank})" if self.lora_rank else ""
        cache_str = f" cache={self.cache_type}" if self.cache_type else ""
        return (f"BridgeConnector(id={self.id!r} role={self.role} "
                f"dim={self.vector_dim} proj={self.proj_type}{lora_str}{cache_str})")


# =============================================================================
# TENSOR ENTRY (descriptor de un tensor en el TOC)
# =============================================================================

@dataclass
class TensorEntry:
    """
    Entrada del TOC que describe un tensor dentro del archivo .xeiron.
    Se serializa en MessagePack como parte del TOC principal.
    """
    key:               str
    shape:             List[int]
    dtype_src:         str                  # "bfloat16" | "float16"
    quant_fmt:         str                  # "mixed_tile" | "passthrough"
    block_id:          int = 0
    packed_offset:     int = 0             # offset DENTRO del bloque físico
    packed_length:     int = 0
    scales_offset:     int = 0
    scales_length:     int = 0
    residual_offset:   int = 0
    residual_length:   int = 0
    residual_nnz:      int = 0
    tile_index_offset: int = 0             # byte offset en el TILE INDEX global
    tile_index_count:  int = 0             # número de TileDescriptors
    n_tiles:           int = 0
    tiles_m:           int = 0
    tiles_k:           int = 0
    tile_size_coax:    int = 256
    block_size:        int = 128
    coax_scales_offset: int = 0
    coax_scales_length: int = 0
    coax_mids_offset:  int = 0
    coax_mids_length:  int = 0
    mse_quant:         float = 0.0
    is_passthrough:    bool = False

    # --- v1.1: perfil RVQ (quant_fmt="rvq_cluster"), ver §11 del spec ---
    bits:              Optional[int] = None    # 2/3/4/5/6/8
    n_stages:          Optional[int] = None
    g_size:            Optional[int] = None
    cluster_size:      Optional[int] = None
    pad_len:           Optional[int] = None
    spins_offset:      Optional[int] = None
    spins_length:      Optional[int] = None
    gravity_offset:    Optional[int] = None
    gravity_length:    Optional[int] = None
    center_offset:     Optional[int] = None
    center_length:     Optional[int] = None
    lut_offset:        Optional[int] = None
    lut_length:        Optional[int] = None
    # Precision de los auxiliares (center/gravities/luts). None o "float32" =
    # formato historico. "float16" ahorra la mitad de metadatos (0.5 bit/peso a
    # block_size=64) y es indistinguible hasta 8b: medido -0.01 dB en el peor
    # caso, frente a -0.43 dB de bfloat16 a 8b (mantisa de 10 bits vs 7).
    aux_dtype:         Optional[str] = None
    # Tamaño de grupo de la rotacion Walsh-Hadamard aplicada al peso a lo largo de
    # la dimension de entrada (0/None = sin rotar). NO tiene por que coincidir con
    # block_size -- ver rotar_hadamard() en compiler.py. La inferencia DEBE rotar
    # la activacion con el MISMO tamaño de grupo o el resultado sera incorrecto.
    hadamard_group:    Optional[int] = None
    gamma:             Optional[float] = None  # escalar, no necesita bloque propio
    has_bias:          bool = False
    bias_offset:       Optional[int] = None
    bias_length:       Optional[int] = None

    # --- v9.5: perfil CEQ Campos Continuos (quant_fmt="xeiron_ceq_v9") ---
    charge_offset:     Optional[int] = None
    charge_length:     Optional[int] = None
    phase_offset:      Optional[int] = None
    phase_length:      Optional[int] = None
    fsq_levels:        Optional[int] = None

    # --- A-THQ v2.0: Malla Toroidal (quant_fmt="athq_v2") ---
    # Plano Material: índices de ancla uint4 [M, K//2]
    athq_packed_offset:  Optional[int] = None
    athq_packed_length:  Optional[int] = None
    # Plano Cuántico: bitmask uint1 [M, K//8]
    athq_qmask_offset:   Optional[int] = None
    athq_qmask_length:   Optional[int] = None
    # LUT global: 16 anclas bfloat16
    athq_lut_offset:     Optional[int] = None
    athq_lut_length:     Optional[int] = None
    # Normalización por macro-bloque: w_min bfloat16 [num_blocks]
    athq_wmin_offset:    Optional[int] = None
    athq_wmin_length:    Optional[int] = None
    # Normalización por macro-bloque: scale bfloat16 [num_blocks]
    athq_scale_offset:   Optional[int] = None
    athq_scale_length:   Optional[int] = None
    # Tamaño del macro-bloque
    athq_block_size:     Optional[int] = None
    athq_pad_len:        Optional[int] = None
    # Similitud coseno (certificado de calidad A-THQ)
    athq_cos_sim:        Optional[float] = None
    # Entropía del codebook (H en nats)
    athq_entropy_h:      Optional[float] = None
    # Número de anclas del codebook (8, 16, 32)
    athq_num_anchors:    Optional[int] = None
    # CEQ v11: lista de K niveles por etapa (etapas mixtas, ej 12b = [256, 16])
    lut_ks:              Optional[list] = None
    # CEQ v11 + calibracion AWQ: escala por canal de entrada [in_features], fp32.
    # La inferencia divide la activacion por este vector antes del GEMM para
    # deshacer el escalado aplicado al peso en la forja (operacion exacta).
    act_scale_offset:    Optional[int] = None
    act_scale_length:    Optional[int] = None
    # Usar plano cuántico q_mask (False para T² puro 4b)
    athq_use_qmask:      Optional[bool] = None

    # --- v1.1: certificado de calidad embebido al forjar, ver §11.3 ---
    sqnr_db:           Optional[float] = None
    saturacion_lut:    Optional[float] = None

    # --- v1.1: deduplicación content-addressed de bloques passthrough, ver §12 ---
    content_hash:      Optional[str] = None

    def to_dict(self) -> dict:
        d = {
            "shape":             self.shape,
            "dtype_src":         self.dtype_src,
            "quant_fmt":         self.quant_fmt,
            "block_id":          self.block_id,
            "packed_offset":     self.packed_offset,
            "packed_length":     self.packed_length,
            "scales_offset":     self.scales_offset,
            "scales_length":     self.scales_length,
            "residual_offset":   self.residual_offset,
            "residual_length":   self.residual_length,
            "residual_nnz":      self.residual_nnz,
            "tile_index_offset": self.tile_index_offset,
            "tile_index_count":  self.tile_index_count,
            "n_tiles":           self.n_tiles,
            "tiles_m":           self.tiles_m,
            "tiles_k":           self.tiles_k,
            "tile_size_coax":    self.tile_size_coax,
            "block_size":        self.block_size,
            "coax_scales_offset": self.coax_scales_offset,
            "coax_scales_length": self.coax_scales_length,
            "coax_mids_offset":  self.coax_mids_offset,
            "coax_mids_length":  self.coax_mids_length,
            "mse_quant":         self.mse_quant,
            "is_passthrough":    self.is_passthrough,
        }
        # Campos opcionales v1.1 / v9.5
        opcionales = [
            "bits", "n_stages", "g_size", "cluster_size", "pad_len",
            "spins_offset", "spins_length", "gravity_offset", "gravity_length",
            "center_offset", "center_length",
            "lut_offset", "lut_length", "gamma",
            "bias_offset", "bias_length", "sqnr_db", "saturacion_lut",
            "charge_offset", "charge_length", "phase_offset", "phase_length", "fsq_levels",
            "content_hash",
            # A-THQ v2.0
            "athq_packed_offset", "athq_packed_length",
            "athq_qmask_offset",  "athq_qmask_length",
            "athq_lut_offset",    "athq_lut_length",
            "athq_wmin_offset",   "athq_wmin_length",
            "athq_scale_offset",  "athq_scale_length",
            "athq_block_size", "athq_pad_len",
            "athq_cos_sim", "athq_entropy_h",
            "athq_num_anchors", "athq_use_qmask", "lut_ks",
            "act_scale_offset", "act_scale_length",
            "aux_dtype", "hadamard_group",
        ]
        for campo in opcionales:
            valor = getattr(self, campo)
            if valor is not None:
                d[campo] = valor
        if self.has_bias:
            d["has_bias"] = True
        return d

    @classmethod
    def from_dict(cls, key: str, d: dict) -> "TensorEntry":
        return cls(
            key              = key,
            shape            = d["shape"],
            dtype_src        = d["dtype_src"],
            quant_fmt        = d["quant_fmt"],
            block_id         = d.get("block_id", 0),
            packed_offset    = d.get("packed_offset", 0),
            packed_length    = d.get("packed_length", 0),
            scales_offset    = d.get("scales_offset", 0),
            scales_length    = d.get("scales_length", 0),
            residual_offset  = d.get("residual_offset", 0),
            residual_length  = d.get("residual_length", 0),
            residual_nnz     = d.get("residual_nnz", 0),
            tile_index_offset= d.get("tile_index_offset", 0),
            tile_index_count = d.get("tile_index_count", 0),
            n_tiles          = d.get("n_tiles", 0),
            tiles_m          = d.get("tiles_m", 0),
            tiles_k          = d.get("tiles_k", 0),
            tile_size_coax   = d.get("tile_size_coax", 256),
            block_size       = d.get("block_size", 128),
            coax_scales_offset= d.get("coax_scales_offset", 0),
            coax_scales_length= d.get("coax_scales_length", 0),
            coax_mids_offset = d.get("coax_mids_offset", 0),
            coax_mids_length = d.get("coax_mids_length", 0),
            mse_quant        = d.get("mse_quant", 0.0),
            is_passthrough   = d.get("is_passthrough", False),
            bits             = d.get("bits"),
            n_stages         = d.get("n_stages"),
            g_size           = d.get("g_size"),
            cluster_size     = d.get("cluster_size"),
            pad_len          = d.get("pad_len"),
            spins_offset     = d.get("spins_offset"),
            spins_length     = d.get("spins_length"),
            gravity_offset   = d.get("gravity_offset"),
            gravity_length   = d.get("gravity_length"),
            aux_dtype        = d.get("aux_dtype"),
            hadamard_group   = d.get("hadamard_group"),
            center_offset    = d.get("center_offset"),
            center_length    = d.get("center_length"),
            lut_offset       = d.get("lut_offset"),
            lut_length       = d.get("lut_length"),
            gamma            = d.get("gamma"),
            has_bias         = d.get("has_bias", False),
            bias_offset      = d.get("bias_offset"),
            bias_length      = d.get("bias_length"),
            charge_offset    = d.get("charge_offset"),
            charge_length    = d.get("charge_length"),
            phase_offset     = d.get("phase_offset"),
            phase_length     = d.get("phase_length"),
            fsq_levels       = d.get("fsq_levels"),
            sqnr_db          = d.get("sqnr_db"),
            saturacion_lut   = d.get("saturacion_lut"),
            content_hash     = d.get("content_hash"),
            # A-THQ v2.0
            athq_packed_offset = d.get("athq_packed_offset"),
            athq_packed_length = d.get("athq_packed_length"),
            athq_qmask_offset  = d.get("athq_qmask_offset"),
            athq_qmask_length  = d.get("athq_qmask_length"),
            athq_lut_offset    = d.get("athq_lut_offset"),
            athq_lut_length    = d.get("athq_lut_length"),
            athq_wmin_offset   = d.get("athq_wmin_offset"),
            athq_wmin_length   = d.get("athq_wmin_length"),
            athq_scale_offset  = d.get("athq_scale_offset"),
            athq_scale_length  = d.get("athq_scale_length"),
            athq_block_size    = d.get("athq_block_size"),
            athq_pad_len       = d.get("athq_pad_len"),
            athq_cos_sim       = d.get("athq_cos_sim"),
            athq_entropy_h     = d.get("athq_entropy_h"),
            athq_num_anchors   = d.get("athq_num_anchors"),
            lut_ks             = d.get("lut_ks"),
            athq_use_qmask     = d.get("athq_use_qmask"),
            act_scale_offset   = d.get("act_scale_offset"),
            act_scale_length   = d.get("act_scale_length"),
        )

    def validar_quant_fmt(self) -> None:
        """Rechaza quant_fmt no reconocidos con error explícito (spec §15, validación
        estricta: un lector nunca debe degradar en silencio ante un formato desconocido)."""
        if self.quant_fmt not in TensorQuantFmt.ALL:
            raise ValueError(
                f"Tensor '{self.key}': quant_fmt desconocido '{self.quant_fmt}'. "
                f"Valores soportados: {TensorQuantFmt.ALL}. "
                f"Este lector no puede reconstruir este tensor con seguridad."
            )
