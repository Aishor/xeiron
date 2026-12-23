# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
cache_anillo.py
===============================================================================
Capa de cache KV en ANILLO para las capas de ventana deslizante (Gemma 4: 40 de 48 capas, ventana 1024), compatible con CUDA Graph.
La StaticSlidingWindowLayer de HF lleva la longitud en un entero de Python (el grafo lo congela) y la StaticLayer completa obliga a la atencion a leer toda
la cache (max_len posiciones) en cada paso aunque la ventana sea de 1024. Aqui la cache tiene exactamente `ventana` posiciones y el token en la posicion p
se escribe en el hueco p % ventana con un indice TENSOR (index_copy_). Como las claves se guardan ya con RoPE, el orden dentro del anillo no importa:
la atencion de decode ve las ultimas `ventana` posiciones (todas las validas) y la mascara es simplemente `hueco < tokens_escritos` (en tensor).
Solo T=1 (decode) usa el anillo; el prefill (siempre desde cache vacia) devuelve los K/V completos y guarda las ultimas `ventana`.
La atencion de decode de estas capas la hace gemma_fusion.attn_fwd (llama a SDPA con la mascara de hueco); sin esa fusion no hay que usar esta capa.
===============================================================================
"""
from __future__ import annotations

import torch
from transformers.cache_utils import StaticLayer

# Prefill desde cache vacia dentro de un CUDA Graph (Muse-Glimmer, decode_grafo_cuda._prefill_muse_grafo): el llamador garantiza que la
# cache esta vacia, asi que update() no lee el contador con int() (sincroniza y el grafo lo congelaria) y la atencion global usa T.
DESDE_CERO = False


class CapaAnillo(StaticLayer):
    is_sliding = True
    anillo = True
    # Decodificacion especulativa: el motor fija `pos_ext` (tensor [1] con la posicion de la primera consulta del bloque) y `verificando=True`;
    # entonces update() escribe T tokens en los huecos (pos_ext + arange(T)) % R sin tocar contadores (deshacer = avanzar pos_ext menos).
    pos_ext = None
    verificando = False

    def __init__(self, ventana: int, largo_mascara: int = 0, tam: int = 0, **kwargs):
        # `tam` = huecos del anillo (>= ventana; por defecto la ventana). `ventana` = ventana LOGICA de atencion.
        super().__init__(max_cache_len=max(tam, ventana))
        self.ventana = ventana
        # HF crea igualmente la mascara de las capas deslizantes (en decode no se usa: la fusion aplica la suya) y, en modelos multimodales,
        # indexa block_sequence_ids[posicion]: la longitud declarada debe cubrir TODAS las posiciones, no solo la ventana.
        self.largo_mascara = max(largo_mascara, self.max_cache_len)

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        T, W = key_states.shape[-2], self.max_cache_len
        if self.verificando:
            idx = (self.pos_ext + torch.arange(T, device=self.device)) % W
            self.keys.index_copy_(2, idx, key_states)
            self.values.index_copy_(2, idx, value_states)
            return self.keys, self.values
        if T == 1:
            idx = (self.cumulative_length % W).reshape(1)
            self.keys.index_copy_(2, idx, key_states)
            self.values.index_copy_(2, idx, value_states)
            self.cumulative_length.add_(1)
            return self.keys, self.values
        c = 0 if DESDE_CERO else int(self.cumulative_length)
        if c != 0:
            prev_n = min(c, W)
            prev_idx = (torch.arange(c - prev_n, c, device=self.device)) % W
            k_out = torch.cat((self.keys[:, :, prev_idx], key_states), dim=2)
            v_out = torch.cat((self.values[:, :, prev_idx], value_states), dim=2)
            n = min(T, W)
            pos = torch.arange(c + T - n, c + T, device=self.device)
            self.keys.index_copy_(2, pos % W, key_states[:, :, T - n:])
            self.values.index_copy_(2, pos % W, value_states[:, :, T - n:])
            self.cumulative_length.fill_(c + T)
            return k_out, v_out
        n = min(T, W)
        pos = torch.arange(T - n, T, device=self.device)
        self.keys.index_copy_(2, pos % W, key_states[:, :, T - n:])
        self.values.index_copy_(2, pos % W, value_states[:, :, T - n:])
        self.cumulative_length.fill_(T)
        return key_states, value_states

    def mascara_decode(self) -> torch.Tensor:
        """Mascara booleana [1,1,1,huecos] del token recien escrito (q = escritos-1): el hueco s guarda la posicion p_s = s + R*floor((q-s)/R)
        (la mas reciente congruente con s); es valido si p_s >= 0 y q - p_s < ventana. Todo en tensor (apto para el grafo)."""
        R = self.max_cache_len
        q = self.cumulative_length - 1
        s = torch.arange(R, device=self.device)
        p = s + R * torch.div(q - s, R, rounding_mode="floor")
        return ((p >= 0) & ((q - p) < self.ventana)).view(1, 1, 1, R)

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return (query_length, 0) if (query_length > 1 and not self.verificando) else (self.largo_mascara, 0)

    def get_seq_length(self) -> int:
        return self.cumulative_length if self.is_initialized else 0     # tensor (sin sincronizar): se llama dentro de la captura del grafo


class CapaGlobalPos(StaticLayer):
    """Capa global (atencion completa) para la decodificacion especulativa: en modo `verificando` escribe en las posiciones pos_ext + arange(T)
    (el contador interno de la StaticLayer de HF no sabe deshacer los tokens rechazados)."""
    pos_ext = None
    verificando = False

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.verificando:
            return super().update(key_states, value_states, *args, **kwargs)
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        idx = self.pos_ext + torch.arange(key_states.shape[-2], device=self.device)
        self.keys.index_copy_(2, idx, key_states)
        self.values.index_copy_(2, idx, value_states)
        return self.keys, self.values
