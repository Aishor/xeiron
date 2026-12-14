# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
prefijo_cache.py - reutilizacion del prefijo del prompt entre peticiones (solo con la cache KV a 4 bits, --kv4).

Un agente (Cline, Continue...) reenvia en cada turno TODO el historial: el prompt N+1 empieza exactamente por el prompt N.
Rehacer el prefill de 12-40K tokens a ~900 tok/s cuesta 14-45 s por turno; con el prefijo reutilizado solo se procesan
los tokens nuevos.

Que se reutiliza y por que es valido:
  - K/V de las capas de atencion completa (cache a 4 bits, posiciones explicitas): la posicion i solo depende de los
    tokens <= i, asi que las posiciones < p siguen siendo correctas si el prompt nuevo coincide en sus p primeros tokens.
    El decode de la peticion anterior solo escribio en posiciones >= n.
  - Estados de la atencion lineal (GDN: recurrente + convolucion): NO se pueden "rebobinar", por eso se guardan
    instantaneas en RAM fija (pinned) al terminar el prefill (posicion n) y al empezar su ultimo trozo (red de seguridad
    si el final del prompt cambia). Restaurar = copiar de vuelta IN PLACE (los CUDA Graphs capturaron esas direcciones).
  - Para el MTP: la celda de la posicion p-1 usa el token siguiente (que en el prompt nuevo puede ser otro) y la salida
    del tronco en p-1; se guarda esa salida (`h`, 10 KB) y se recalcula esa unica celda.

Solo se reutiliza si el prefill anterior termino entero; cualquier prefill sin reutilizacion invalida el registro.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch

class PrefillInterrumpido(Exception):
    """Un prefill largo (decenas de miles de tokens = minutos) se aborta entre trozos si el cliente cancela."""


MIN_REUSO = 256                     # por debajo de esto restaurar no compensa


class _Instantanea:
    """Estados GDN de todas las capas lineales en RAM fija + salida del tronco en la posicion pos-1."""

    def __init__(self, rec: List[torch.Tensor], conv: List[torch.Tensor]):
        self.rec = [torch.empty(t.shape, dtype=t.dtype, pin_memory=True) for t in rec]
        self.conv = [torch.empty(t.shape, dtype=t.dtype, pin_memory=True) for t in conv]
        self.pos = 0
        self.h: Optional[torch.Tensor] = None
        self.valida = False

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.rec + self.conv)


class PrefijoGDN:
    def __init__(self, cache, layer_types, alinear: int = 0):
        """alinear = tamano del trozo del prefill: solo se reutilizan instantaneas en posiciones multiplo de el. El prefill kv4
        depende de por donde caen los cortes de trozo (dentro del trozo K/V exactos, del pasado K/V a 4 bits; GDN por trozos):
        reanudar en una posicion arbitraria (p. ej. el final del prompt anterior) da un resultado DISTINTO al recalculo en frio
        (medido 2026-10-25: el texto se aparta en el token 15 del turno 2; en frio con trozo 1024 vs 2048 igual). Reanudando en
        un multiplo del trozo los cortes coinciden con los del frio y el resultado es identico, a costa de recalcular < 1 trozo.
        0 = reutilizar donde sea (lo anterior, mas rapido, no exacto). XEIRON_PREFIJO_EXACTO=0 lo fuerza desde los decodificadores."""
        self.alinear = int(alinear)
        self._cache = cache
        self._capas = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
        self._slots: List[_Instantanea] = []        # se crean perezosamente (el estado GDN se reserva en el primer forward)
        self.registro: Optional[np.ndarray] = None  # ids del ultimo prefill completo
        self.con_celdas = False                     # ese prefill calculo las celdas MTP del prompt
        self.h_restaurada: Optional[torch.Tensor] = None
        self.stats = {"peticiones": 0, "reusadas": 0, "tokens_reusados": 0, "tokens_totales": 0}
        self.ultimo = (0, 0)                        # (tokens reutilizados, tokens del prompt) de la ultima peticion

    # ---- estado vivo ------------------------------------------------------------------------------
    def _vivo(self):
        capas = [self._cache.layers[i] for i in self._capas]
        return [c.recurrent_states[0] for c in capas], [c.conv_states[0] for c in capas]

    def _slot_libre(self) -> _Instantanea:
        for s in self._slots:
            if not s.valida:
                return s
        rec, conv = self._vivo()
        s = _Instantanea(rec, conv)
        self._slots.append(s)
        return s

    # ---- API para los decodificadores ---------------------------------------------------------------
    def invalidar(self) -> None:
        self.registro = None
        for s in self._slots:
            s.valida = False

    def abrir(self, ids: list, con_celdas: bool) -> int:
        """Antes de un prefill: busca la mejor instantanea reutilizable para `ids`, la restaura en el estado vivo y
        devuelve cuantos tokens del prompt ya estan procesados (0 = prefill completo; hay que hacer cache.reset())."""
        self.stats["peticiones"] += 1
        self.stats["tokens_totales"] += len(ids)
        self.ultimo = (0, len(ids))
        previo, self.registro = self.registro, None            # hasta que este prefill termine bien, no hay registro valido
        validas = [s for s in self._slots if s.valida]
        mejor = None
        if previo is not None and validas and (self.con_celdas or not con_celdas):
            nuevo = np.asarray(ids, dtype=np.int64)
            m = min(len(previo), len(nuevo))
            distintos = np.nonzero(previo[:m] != nuevo[:m])[0]
            lcp = int(distintos[0]) if len(distintos) else m
            limite = min(lcp, len(nuevo) - 1)                  # hay que procesar al menos 1 token para tener sus logits
            cand = [s for s in validas if MIN_REUSO <= s.pos <= limite and (not self.alinear or s.pos % self.alinear == 0)]
            mejor = max(cand, key=lambda s: s.pos) if cand else None
        if mejor is None:
            for s in self._slots:
                s.valida = False
            self.h_restaurada = None
            return 0
        rec, conv = self._vivo()
        for g, c in zip(rec, mejor.rec):
            g.copy_(c, non_blocking=True)
        for g, c in zip(conv, mejor.conv):
            g.copy_(c, non_blocking=True)
        self.h_restaurada = mejor.h
        p = mejor.pos
        for s in self._slots:                                  # las instantaneas viejas se sobrescribiran con las nuevas
            s.valida = False
        self.stats["reusadas"] += 1
        self.stats["tokens_reusados"] += p
        self.ultimo = (p, len(ids))
        return p

    def guardar(self, pos: int, h_ultimo: Optional[torch.Tensor]) -> None:
        """Instantanea del estado vivo (tras procesar `pos` tokens). h_ultimo = salida del tronco en la posicion pos-1."""
        s = self._slot_libre()
        rec, conv = self._vivo()
        for d, g in zip(s.rec, rec):
            d.copy_(g, non_blocking=True)
        for d, g in zip(s.conv, conv):
            d.copy_(g, non_blocking=True)
        s.h = None if h_ultimo is None else h_ultimo.detach().clone()
        s.pos, s.valida = pos, True

    def cerrar(self, ids: list, con_celdas: bool) -> None:
        """El prefill termino entero: `ids` pasa a ser el prompt reutilizable."""
        self.registro = np.asarray(ids, dtype=np.int64)
        self.con_celdas = con_celdas
        torch.cuda.current_stream().synchronize()              # las copias a RAM fija terminaron

    def resumen(self) -> str:
        s = self.stats
        mb = sum(x.bytes() for x in self._slots) / 2**20
        pct = 100 * s["tokens_reusados"] / max(s["tokens_totales"], 1)
        return (f"prefijo: {s['reusadas']}/{s['peticiones']} peticiones con reutilizacion, "
                f"{pct:.0f}% de los tokens de prompt sin recalcular, {mb:.0f} MB de RAM fija")
