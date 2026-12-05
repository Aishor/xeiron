# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Code_Triton -- Punto de Entrada del Paquete
============================================
Motor de inferencia XEIRON: Sintesis Bajo Demanda CEQ v11 (etapas residuales +
planos de bits alineados + camino INT8 Tensor Core) sobre el formato .xeiron
(quant_fmt="ceq_v11").

API publica:
  - LinearCEQ11:                 Capa de inferencia CEQ v11 (al vuelo)
  - cargar_modelo:               Inyecta un .xeiron en un modelo (un solo archivo)
  - cargar_modelo_multi_archivo: Combina varios .xeiron por capa (--bits-policy)
  - patch_model_ema:             Fusion de atencion EMA (Energy-Modulated Attention)

Autor:     Axel L. Rocholl Gullón
Proyecto:  XEIRON
"""

from .dequantizer import (
    LinearCEQ11,
    LinearCliffordPolar,
    LinearHexagonalA2,
    cargar_modelo,
    cargar_modelo_multi_archivo,
)

from .EMA import (
    patch_model_ema,
    BETA_DEFAULT,
    GAMMA_DEFAULT,
    ETH_DEFAULT,
)

__version__ = "11.0.0"
__author__  = "Axel L. Rocholl Gullón"

__all__ = [
    "LinearCEQ11",
    "LinearCliffordPolar",
    "LinearHexagonalA2",
    "cargar_modelo",
    "cargar_modelo_multi_archivo",
    "patch_model_ema",
    "BETA_DEFAULT",
    "GAMMA_DEFAULT",
    "ETH_DEFAULT",
]
