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
Varias conversaciones: la GPU solo guarda la ultima; las demas se archivan en RAM (archivo_chats.py) y al volver a ellas se restauran.
Chats nuevos con las mismas instrucciones: al ver que dos prompts comparten el principio y luego se separan, la lectura hace un corte justo ahi
(`corte`) y guarda una copia; los siguientes parten de ella.
Interfaz como PrefijoGDN (prefijo_cache.py) en lo que usa el servidor: ultimo, stats, resumen().
===============================================================================
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set

import torch

from nucleo.transformer.tools.archivo_chats import MARGEN, MIN_CORTE, ArchivoChats, comunes, con_fija


def _globales(capa) -> list:
    """(tensor, dimension de las posiciones) de lo que guarda una capa global, en cualquiera de sus formatos."""
    if getattr(capa, "es_enr", False):
        return [(capa.kc, 1), (capa.vc, 1), (capa.cab, 1)]
    if getattr(capa, "es_cuant", False):
        return [(capa.k_q, 2), (capa.v_q, 2), (capa.k_s, 2), (capa.v_s, 2)]
    return [(capa.keys, 2), (capa.values, 2)]


class PrefijoAnillo:
    MAX_COPIAS = 6

    def __init__(self, cache):
        self.cache = cache
        self.anillos = [c for c in cache.layers if getattr(c, "anillo", False)]
        self.ids: Optional[List[int]] = None          # prompt que describe la cache; None = no se puede reutilizar
        self.copias: Dict[int, list] = {}             # posicion -> [(k, v) en RAM por capa]
        self.fijas: Set[int] = set()                  # posiciones donde acaba lo que esta conversacion comparte con otras
        self.corte = 0                                # donde debe cortar la proxima lectura para guardar una copia compartida (0: en ningun sitio)
        self.ultimo = (0, 0)
        self.archivo = ArchivoChats()
        self.stats = {"peticiones": 0, "reusadas": 0, "tokens_totales": 0, "tokens_reusados": 0}

    def invalidar(self) -> None:
        self._archivar(0)
        self.ids = None

    def _kv(self) -> list:
        return [x for c in self.cache.layers if not getattr(c, "anillo", False) and getattr(c, "is_initialized", False) for x in _globales(c)]

    def _archivar(self, conservar: int) -> None:
        """Guarda en RAM la conversacion que hay en la GPU si lo que viene va a pisar mas alla de `conservar`."""
        fin = max(self.copias, default=0)
        if self.ids is None or not self.archivo.merece(fin - conservar):      # un turno mas de la misma: no se pierde casi nada
            return
        quedan = {*sorted(self.copias)[-2:], *(p for p in self.fijas if p in self.copias)}
        # la RAM fijada es escasa y se recicla: esas copias se clonan; las que vinieron del archivo no cambian nunca y se comparten
        copias = {p: [tuple(t.clone() if t.is_pinned() else t for t in par) for par in self.copias[p]] for p in quedan}
        self.archivo.guardar(self.ids, fin, self._kv(), copias, self.fijas)

    def abrir(self, ids: List[int]) -> int:
        """Deja la cache en la mayor posicion p guardada que sea prefijo comun con `ids` y devuelve p (0 = leer desde el principio).
        Hasta cerrar() la cache queda marcada como no reutilizable: si la lectura se interrumpe, no se confia en ella."""
        n = len(ids)
        comun = comunes(self.ids, ids) if self.ids is not None else 0
        p = max((x for x in self.copias if x <= min(comun, n - 2)), default=0)      # >= 2 tokens nuevos: con 1 solo se iria por la ruta de decode
        otra, q, tope = self.archivo.buscar(ids, n - 2)
        tope = max(tope, comun)
        if q - p < MARGEN:
            otra, q = None, p
        else:
            self.archivo.apartar(otra, q)
        self._archivar(p if otra is None else 0)
        self.ids = None
        if otra is not None:
            self.archivo.restaurar(otra, self._kv(), q)
            self.copias, self.fijas = dict(otra.copias), set(otra.fijas)
        lim = comun if otra is None else q
        self.copias = {x: c for x, c in self.copias.items() if x <= lim}
        self.fijas = {x for x in self.fijas if x <= lim}
        self.corte = tope if MIN_CORTE <= tope <= n - 2 and tope - q >= MIN_CORTE else 0
        if q:
            for capa, (k, v) in zip(self.anillos, self.copias[q]):
                capa.keys.copy_(k, non_blocking=True)
                capa.values.copy_(v, non_blocking=True)
            for capa in self.cache.layers:
                capa.cumulative_length.fill_(q)
        self.ultimo = (q, n)
        return q

    def cortes(self, p: int, n: int, paso: int) -> List[int]:
        """Limites de los trozos de lectura entre p y n, con uno en `corte` si toca (sin dejar trozos de menos de 128 tokens, que van por la ruta bf16)."""
        if self.corte and (self.corte - p) % paso < 128:
            self.corte -= (self.corte - p) % paso
        if not p < self.corte < n:
            self.corte = 0
            return list(range(p, n, paso)) + [n]
        return list(range(p, self.corte, paso)) + list(range(self.corte, n, paso)) + [n]

    def guardar(self, pos: int) -> None:
        if pos == self.corte:
            self.fijas = con_fija(self.fijas, pos)
        if pos in self.copias:
            return
        libre = None
        if len(self.copias) >= self.MAX_COPIAS:                      # la mas antigua que no sea la primera (el mensaje de sistema) ni compartida
            sueltas = [p for p in sorted(self.copias)[1:] if p not in self.fijas] or sorted(self.copias)[1:]
            libre = self.copias.pop(sueltas[0])
            self.fijas.discard(sueltas[0])
        if libre is None or not libre[0][0].is_pinned():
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
                f"{100 * s['tokens_reusados'] / max(1, s['tokens_totales']):.0f}% de los tokens de prompt sin recalcular, {mb:.0f} MB de RAM fija"
                f" | {self.archivo.resumen()}")
