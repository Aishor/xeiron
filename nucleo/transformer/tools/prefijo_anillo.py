# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
prefijo_anillo.py
===============================================================================
Reutilizacion del prefijo del prompt en modelos con capas globales (cache estatica) y capas de ventana (CapaAnillo), como Muse-Glimmer.
Un agente reenvia en cada paso toda la conversacion: sin esto se releia entera (57K tokens = ~50 s por paso).
  - Capas globales: la posicion p vive siempre en el hueco p, asi que los K/V de [0, p) siguen intactos; basta con fijar el contador.
  - Capas de ventana: el anillo se sobrescribe al avanzar. Se guarda una copia en RAM (78 MiB en Muse) al final de cada prompt y al
    empezar su ultimo trozo; volver a la posicion p es restaurar la copia de p.
Interfaz como PrefijoGDN (prefijo_cache.py) en lo que usa el servidor: ultimo, stats, resumen().
===============================================================================
"""
from __future__ import annotations

from typing import List, Optional

import torch


class PrefijoAnillo:
    MAX_COPIAS = 6

    def __init__(self, cache):
        self.cache = cache
        self.anillos = [c for c in cache.layers if getattr(c, "anillo", False)]
        self.ids: Optional[List[int]] = None          # prompt al que corresponde la cache; None = no reutilizable
        self.copias: dict[int, list] = {}             # posicion -> [K, V de cada anillo] en RAM fijada
        self.ultimo = (0, 0)
        self.stats = {"peticiones": 0, "reusadas": 0, "tokens_totales": 0, "tokens_reusados": 0}

    def invalidar(self) -> None:
        self.ids = None

    def abrir(self, ids: List[int]) -> int:
        """Deja la cache en la mayor posicion p guardada que sea prefijo comun con `ids` y devuelve p (0 = leer desde el principio).
        Hasta cerrar() la cache queda marcada como no reutilizable: si la lectura se interrumpe, no se confia en ella."""
        n, comun = len(ids), 0
        if self.ids is not None:
            for a, b in zip(self.ids, ids):
                if a != b:
                    break
                comun += 1
        self.ids = None
        for p in [p for p in self.copias if p > comun]:
            del self.copias[p]
        p = max((p for p in self.copias if p <= n - 2), default=0)      # >= 2 tokens nuevos: con 1 solo se iria por la ruta de decode
        if p:
            for capa, (k, v) in zip(self.anillos, self.copias[p]):
                capa.keys.copy_(k, non_blocking=True)
                capa.values.copy_(v, non_blocking=True)
            for capa in self.cache.layers:
                capa.cumulative_length.fill_(p)
        self.ultimo = (p, n)
        return p

    def guardar(self, pos: int) -> None:
        if pos in self.copias:
            return
        libre = None
        if len(self.copias) >= self.MAX_COPIAS:                      # la mas antigua que no sea la primera (el mensaje de sistema)
            libre = self.copias.pop(sorted(self.copias)[1])
        if libre is None:
            libre = [tuple(torch.empty_like(t, device="cpu", pin_memory=True) for t in (c.keys, c.values)) for c in self.anillos]
        for capa, (k, v) in zip(self.anillos, libre):
            k.copy_(capa.keys, non_blocking=True)
            v.copy_(capa.values, non_blocking=True)
        torch.cuda.synchronize()
        self.copias[pos] = libre

    def cerrar(self, ids: List[int]) -> None:
        self.ids = list(ids)
        s = self.stats
        s["peticiones"] += 1
        s["tokens_totales"] += self.ultimo[1]
        s["tokens_reusados"] += self.ultimo[0]
        s["reusadas"] += int(self.ultimo[0] > 0)

    def resumen(self) -> str:
        s = self.stats
        mb = sum(t.numel() * t.element_size() for c in self.copias.values() for par in c for t in par) / 2**20
        return (f"prefijo: {s['reusadas']}/{s['peticiones']} peticiones con reutilizacion, "
                f"{100 * s['tokens_reusados'] / max(1, s['tokens_totales']):.0f}% de los tokens de prompt sin recalcular, {mb:.0f} MB de RAM fija")
