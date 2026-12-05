# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
XEIRON — Mesh Hyper-Quantization 5
BRIDGE: gestión de conectores de acople modular y LoRA nativa.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from .constants import BridgeRole, BridgeProjType, BridgeNorm
from .structs import BridgeConnector
from .reader import XeironReader


class XeironBridge:
    """
    Gestiona la sección BRIDGE de uno o dos archivos .xeiron.

    Casos de uso:
      1. Enchufar la salida de un Modelo A a la entrada de un Modelo B.
      2. Aplicar un adaptador LoRA embebido sin desempaquetar los pesos base.
      3. Proyección de dimensionalidad entre modelos de diferente tamaño.
    """

    def __init__(self, reader: XeironReader):
        self.reader     = reader
        self.connectors = reader.get_bridge_connectors()
        self._proj_cache: Dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------
    # CONSULTA
    # ------------------------------------------------------------------

    def list_connectors(self) -> List[BridgeConnector]:
        return self.connectors

    def get_connector(self, connector_id: str) -> Optional[BridgeConnector]:
        for c in self.connectors:
            if c.id == connector_id:
                return c
        return None

    def get_output_connectors(self) -> List[BridgeConnector]:
        """Devuelve los conectores de salida (encoder_out, lm_head_in)."""
        return [c for c in self.connectors
                if c.role in (BridgeRole.ENCODER_OUT, BridgeRole.LM_HEAD_IN)]

    def get_input_connectors(self) -> List[BridgeConnector]:
        """Devuelve los conectores de entrada (decoder_in, cross_attn_kv)."""
        return [c for c in self.connectors
                if c.role in (BridgeRole.DECODER_IN, BridgeRole.CROSS_ATTN)]

    # ------------------------------------------------------------------
    # CARGA DE PROYECCIONES
    # ------------------------------------------------------------------

    def load_projection(
        self,
        connector_id: str,
        device: str = "cpu",
    ) -> Optional[torch.Tensor]:
        """
        Carga la matriz de proyección del conector indicado.
        Para LoRA: devuelve (A, B) como tupla.
        Para linear/identity: devuelve el tensor W.
        """
        if connector_id in self._proj_cache:
            return self._proj_cache[connector_id]

        c = self.get_connector(connector_id)
        if c is None:
            raise KeyError(f"Conector no encontrado: {connector_id!r}")

        if c.proj_type == BridgeProjType.IDENTITY:
            return None  # Sin proyección

        if c.proj_type == BridgeProjType.LINEAR:
            W = self._read_tensor_from_file(c.proj_offset, c.proj_shape, c.proj_dtype, device)
            self._proj_cache[connector_id] = W
            return W

        if c.proj_type == BridgeProjType.LORA:
            A = self._read_tensor_from_file(
                c.lora_A_offset,
                [c.vector_dim, c.lora_rank],
                c.proj_dtype, device,
            )
            B = self._read_tensor_from_file(
                c.lora_B_offset,
                [c.lora_rank, c.vector_dim],
                c.proj_dtype, device,
            )
            self._proj_cache[connector_id] = (A, B)
            return (A, B)

        return None

    # ------------------------------------------------------------------
    # APLICACIÓN DE PROYECCIONES
    # ------------------------------------------------------------------

    def apply(
        self,
        connector_id: str,
        x: torch.Tensor,
        device: str = "cpu",
    ) -> torch.Tensor:
        """
        Aplica la proyección del conector sobre el tensor de activación x.

        Para linear  : y = x @ W
        Para lora    : y = x + (x @ A) @ B * scale
        Para identity: y = x (sin operación)
        """
        c = self.get_connector(connector_id)
        if c is None:
            raise KeyError(f"Conector no encontrado: {connector_id!r}")

        if c.proj_type == BridgeProjType.IDENTITY:
            return x

        proj = self.load_projection(connector_id, device=device)

        if c.proj_type == BridgeProjType.LINEAR:
            W = proj
            out = x.float() @ W.float().T
            return out.to(x.dtype)

        if c.proj_type == BridgeProjType.LORA:
            A, B = proj
            scale = float(c.lora_scale) if c.lora_scale else 1.0
            delta = (x.float() @ A.float()) @ B.float() * scale
            return (x.float() + delta).to(x.dtype)

        return x

    # ------------------------------------------------------------------
    # ENLACE DE DOS MODELOS
    # ------------------------------------------------------------------

    @staticmethod
    def connect(
        model_a:        XeironReader,
        model_b:        XeironReader,
        out_connector:  str = "main_out",
        in_connector:   str = "main_in",
    ) -> "BridgeLink":
        """
        Crea un BridgeLink que conecta la salida de model_a con la entrada de model_b.

        Args:
            model_a:       lector del modelo fuente
            model_b:       lector del modelo destino
            out_connector: id del conector de salida en model_a
            in_connector:  id del conector de entrada en model_b
        """
        bridge_a = XeironBridge(model_a)
        bridge_b = XeironBridge(model_b)
        c_out = bridge_a.get_connector(out_connector)
        c_in  = bridge_b.get_connector(in_connector)

        if c_out is None:
            raise ValueError(f"Conector de salida {out_connector!r} no encontrado en model_a")
        if c_in is None:
            raise ValueError(f"Conector de entrada {in_connector!r} no encontrado en model_b")

        return BridgeLink(bridge_a, bridge_b, c_out, c_in)

    # ------------------------------------------------------------------
    # LECTURA INTERNA
    # ------------------------------------------------------------------

    def _read_tensor_from_file(
        self,
        abs_offset: int,
        shape: List[int],
        dtype_str: str,
        device: str,
    ) -> torch.Tensor:
        """Lee un tensor desde una posición absoluta del archivo .xeiron."""
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16":  torch.float16,
            "float32":  torch.float32,
        }
        dtype = dtype_map.get(dtype_str, torch.bfloat16)
        n_elements = 1
        for s in shape:
            n_elements *= s
        n_bytes = n_elements * torch.empty(0, dtype=dtype).element_size()

        with open(str(self.reader.path), "rb") as f:
            f.seek(abs_offset)
            raw = f.read(n_bytes)
        t = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)
        return t.to(device)


# =============================================================================
# BRIDGE LINK (enlace entre dos modelos)
# =============================================================================

class BridgeLink:
    """
    Representa el enlace activo entre la salida de model_a y la entrada de model_b.
    Aplica la proyección vectorial en la frontera entre modelos durante el forward pass.
    """

    def __init__(
        self,
        bridge_a:    XeironBridge,
        bridge_b:    XeironBridge,
        connector_out: BridgeConnector,
        connector_in:  BridgeConnector,
    ):
        self.bridge_a      = bridge_a
        self.bridge_b      = bridge_b
        self.connector_out = connector_out
        self.connector_in  = connector_in

    def forward(self, x: torch.Tensor, device: str = "cpu") -> torch.Tensor:
        """
        Aplica la proyección de frontera:
          1. Aplica la proyección de salida de model_a (si existe)
          2. Aplica la normalización de frontera (si está configurada)
          3. Aplica la proyección de entrada de model_b (si existe)
        """
        y = self.bridge_a.apply(self.connector_out.id, x, device=device)

        # Normalización de frontera
        if self.connector_in.norm_type == "rms" and self.connector_in.norm_dim:
            eps = 1e-6
            rms = y.float().pow(2).mean(-1, keepdim=True).add(eps).sqrt()
            y = (y.float() / rms).to(y.dtype)
        elif self.connector_in.norm_type == "layer" and self.connector_in.norm_dim:
            y = torch.nn.functional.layer_norm(
                y.float(), [self.connector_in.norm_dim]
            ).to(y.dtype)

        y = self.bridge_b.apply(self.connector_in.id, y, device=device)
        return y

    def __repr__(self) -> str:
        return (f"BridgeLink({self.connector_out.id!r} → {self.connector_in.id!r} "
                f"[{self.connector_out.vector_dim}→{self.connector_in.vector_dim}])")
