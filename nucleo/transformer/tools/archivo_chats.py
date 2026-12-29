# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
archivo_chats.py - conversaciones guardadas en RAM para no releerlas (lo usan prefijo_anillo.py, Muse, y prefijo_cache.py, Qwen 3.x con la cache a 4 bits).

La GPU solo guarda la ultima conversacion. Cuando otra la va a pisar se archiva aqui, y al volver a ella se restaura. De cada una se guarda:
  - lo escrito en las caches por posicion (K/V) hasta `fin`;
  - `copias`: posicion -> estado de lo que no se puede rebobinar (anillos de Muse, estados GDN de Qwen). Solo se puede seguir desde una de ellas;
  - `fijas`: posiciones donde acaba lo que comparte con otras (las instrucciones del sistema): los chats nuevos parten de ahi.
Limite: XEIRON_PREFIJO_RAM_GB (3 por defecto; 0 = no archivar); se borran las menos usadas. Vive mientras el modelo este cargado.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Set, Tuple

import torch

MIN_ARCHIVO = 1024                              # menos tokens que estos se releen en un segundo: no merece la pena archivarlos
MIN_CORTE = 512                                 # principio compartido mas corto que esto: no se le guarda copia
MARGEN = 256                                    # recuperar del archivo tiene que ahorrar al menos esto frente a lo que ya hay en la GPU


def ram_libre() -> int:
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        return 1 << 40


def comunes(a: List[int], b: List[int]) -> int:
    """Tokens iguales al principio de las dos listas (biseccion: comparar tramos de lista es mucho mas rapido que token a token)."""
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n
    while hi - lo > 1:
        m = (lo + hi) // 2
        lo, hi = (m, hi) if a[lo:m] == b[lo:m] else (lo, m)
    return lo


def con_fija(fijas: Set[int], pos: int) -> Set[int]:
    """Anade una posicion compartida; como mucho dos (la primera suele ser la de las instrucciones): cada una cuesta una copia en RAM."""
    f = sorted({*fijas, pos})
    return {f[0], f[-1]}


class Conversacion:
    def __init__(self, ids: List[int], fin: int, kv: List[torch.Tensor], copias: Dict[int, object], fijas: Set[int], celdas: bool = True):
        self.ids, self.fin, self.kv, self.copias, self.fijas, self.celdas = ids, fin, kv, copias, fijas, celdas


def _tensores(x) -> list:
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for y in x for t in _tensores(y)]
    return _tensores([x.rec, x.conv])           # _Instantanea de prefijo_cache.py


class ArchivoChats:
    def __init__(self):
        self.lista: List[Conversacion] = []     # de la menos a la mas reciente
        self.limite = int(float(os.environ.get("XEIRON_PREFIJO_RAM_GB", "3")) * 2**30)
        self.archivadas = self.recuperadas = 0

    def bytes(self) -> int:
        vistos = {id(t): t.numel() * t.element_size() for c in self.lista for t in c.kv + _tensores(list(c.copias.values()))}      # una copia compartida cuenta una vez
        return sum(vistos.values())

    def merece(self, tokens: int) -> bool:
        return self.limite > 0 and tokens >= MIN_ARCHIVO and ram_libre() >= 2 * 2**30

    def guardar(self, ids: List[int], fin: int, kv: List[Tuple[torch.Tensor, int]], copias: Dict[int, object], fijas: Set[int], celdas: bool = True) -> None:
        """kv: (tensor de la GPU, dimension de las posiciones). `copias` pasa a ser del archivo: nadie debe volver a escribir en ellas."""
        nueva = Conversacion(ids[:fin], fin, [t.narrow(d, 0, fin).cpu() for t, d in kv], copias, set(fijas) & set(copias), celdas)
        self.lista = [c for c in self.lista if not (c.fin <= fin and nueva.ids[:c.fin] == c.ids and (celdas or not c.celdas))] + [nueva]   # sin versiones anteriores de la misma
        while self.lista and self.bytes() > self.limite:
            self.lista.pop(0)
        self.archivadas += 1

    def buscar(self, ids: List[int], tope: int, celdas: bool = False) -> Tuple[Optional[Conversacion], int, int]:
        """(conversacion, posicion desde la que se puede seguir, tokens comunes con la que mas se parece). tope: mayor posicion que sirve."""
        mejor, q, comun = None, 0, 0
        for c in self.lista:
            if celdas and not c.celdas:
                continue
            m = comunes(c.ids, ids)
            x = max((p for p in c.copias if p <= min(m, tope)), default=0)
            comun = max(comun, m)
            if x and x >= q:
                mejor, q = c, x
        return mejor, q, comun

    def apartar(self, conv: Conversacion, q: int) -> None:
        """Antes de archivar la de la GPU: `conv` se va a usar hasta q. Si solo se aprovecha su principio sigue archivada, como la mas reciente."""
        self.lista.remove(conv)
        if conv.fin - q >= MIN_ARCHIVO:
            self.lista.append(conv)

    def restaurar(self, conv: Conversacion, kv: List[Tuple[torch.Tensor, int]], q: int) -> None:
        for (t, d), r in zip(kv, conv.kv):
            t.narrow(d, 0, q).copy_(r.narrow(d, 0, q), non_blocking=True)
        self.recuperadas += 1

    def resumen(self) -> str:
        return f"{len(self.lista)} conversaciones archivadas ({self.bytes() / 2**20:.0f} MB), {self.recuperadas} recuperadas"
