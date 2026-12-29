# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
repeticion.py
===============================================================================
Borrador sin modelo (prompt lookup): si los ultimos tokens ya salieron antes en la conversacion, se propone lo que les siguio. Acierta cuando la
respuesta copia de su entrada (editar codigo, citar, JSON) y no cuesta ni GPU ni VRAM. El modelo comprueba cada token igual que con cualquier otro
borrador, asi que nunca cambia que es una respuesta valida: solo la velocidad.

La politica compara tokens esperados por ms: la media de las ultimas rondas del borrador neuronal contra la de las ultimas copias con una
coincidencia de longitud parecida. (Un porcentaje de acierto por token, con 1 + q + q^2 + ..., resulta demasiado optimista en textos como un JSON
con una clave cambiada: se aciertan 15 seguidos y siempre se falla en el mismo sitio.) Idea vista en Strata (MIT) y capy-flash (Apache-2.0); codigo propio.
===============================================================================
"""
from __future__ import annotations

from collections import deque
from typing import List, Sequence, Tuple

import numpy as np


class BuscadorRepeticion:
    MINIMO = 3                                  # tokens que deben coincidir para proponer algo
    MAXIMO = 64                                 # a partir de aqui dos coincidencias se consideran igual de buenas (gana la mas reciente)
    CANDIDATOS = 8                              # apariciones recientes que se miran de cada trio
    TRAMOS = (5, 9, 17)                         # longitudes de coincidencia con estadistica propia: 3-4, 5-8, 9-16 y 17 o mas
    INICIAL = (1, 2, 3, 8)                      # tokens por ronda que se suponen al empezar cada tramo: cuentan como una ronda mas
    RONDAS = 8                                  # rondas recientes que se promedian
    MARGEN = 1.15                               # ventaja esperada que se exige para copiar: con pocas rondas de muestra, un empate suele salir a perder
    TOPE = 16                                   # mayor numero de tokens por ronda que se apunta

    def __init__(self, ids: Sequence[int] = ()):
        self.h: List[int] = []
        self._trio = np.empty(max(1024, 2 * len(ids)), dtype=np.int64)     # _trio[i]: los tres tokens que preceden a h[i], en un entero de 63 bits
        self.hist = [deque([e], maxlen=self.RONDAS) for e in self.INICIAL]
        self._abiertas: List[Tuple[int, List[int], int]] = []
        self.anadir(ids)

    def anadir(self, ids: Sequence[int]) -> None:
        """Tokens ya decididos."""
        h, m = self.h, self.MINIMO
        ini = len(h)
        h.extend(ids)
        n = len(h)
        if n > len(self._trio):
            self._trio = np.concatenate([self._trio, np.empty(max(n, len(self._trio)), dtype=np.int64)])
        if n > max(ini, m):
            a = max(ini, m)
            x = np.asarray(h[a - m:n - 1], dtype=np.int64)                 # el trio i ocupa x[i:i+3]
            self._trio[a:n] = (x[:-2] << 42) | (x[1:-1] << 21) | x[2:]
        if self._abiertas:
            self._resolver()

    def proponer(self, n: int) -> Tuple[List[int], int]:
        """(n tokens que siguieron a la coincidencia mas larga, su longitud), o ([], 0)."""
        h, m = self.h, self.MINIMO
        if len(h) < m or n <= 0:
            return [], 0
        mejor, largo = -1, 0
        # se comparan todos los trios de golpe (100 000 en ~0,05 ms): no hay indice que preparar al empezar. El del final no esta: aun no le sigue nada
        sitios = np.flatnonzero(self._trio[m:len(h)] == ((h[-3] << 42) | (h[-2] << 21) | h[-1])) + m
        for fin in reversed(sitios[-self.CANDIDATOS:].tolist()):
            k = m
            while k < self.MAXIMO and k < fin and h[fin - 1 - k] == h[-1 - k]:
                k += 1
            if k > largo:
                mejor, largo = fin, k
                if k == self.MAXIMO:
                    break
        if mejor < 0:
            return [], 0
        d = h[mejor:mejor + n]
        while len(d) < n:                       # la copia alcanza el final del texto: es un ciclo, se sigue copiando de lo propuesto
            d.append(d[len(d) - (len(h) - mejor)])
        return d, largo

    def _tramo(self, largo: int) -> int:
        return sum(largo >= t for t in self.TRAMOS)

    def esperados(self, largo: int, n: int) -> float:
        """Tokens que se espera confirmar comprobando n propuestos (siempre sale al menos uno)."""
        h = self.hist[self._tramo(largo)]
        return sum(min(e, n + 1) for e in h) / len(h)

    def anotar(self, largo: int, aceptados: int, n: int) -> None:
        """Ronda de copia: aceptados de n. Si se aceptan todos no se sabe hasta donde habria llegado: se supone el doble."""
        self.hist[self._tramo(largo)].append(min(self.TOPE, 2 * (n + 1) if aceptados >= n else aceptados + 1))

    def observar(self, d: Sequence[int], largo: int) -> None:
        """La ronda la hace otro borrador: se guarda la copia `d` que se habria propuesto y anadir() apunta su acierto cuando se sepa entero, aunque
        tarde varias rondas (juzgarla solo por los pocos tokens de una ronda la hace parecer mejor de lo que es). No gasta nada."""
        if d:
            self._abiertas.append((len(self.h), list(d), largo))

    def _resolver(self) -> None:
        h, quedan = self.h, []
        for ini, d, largo in self._abiertas:
            n = min(len(d), len(h) - ini)
            k = next((i for i in range(n) if d[i] != h[ini + i]), n)
            if k < n or n == len(d):
                self.anotar(largo, k, len(d))
            else:
                quedan.append((ini, d, largo))
        self._abiertas = quedan
