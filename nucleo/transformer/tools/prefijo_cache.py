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

Varias conversaciones (2026-12-28): la GPU solo guarda la ultima; las demas se archivan en RAM (archivo_chats.py) con sus K/V a 4 bits y sus
instantaneas, y al volver a ellas se restauran. Si varios chats comparten las instrucciones del principio, se guarda una instantanea donde se
separan (`corte`) y los siguientes parten de ella.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set

import torch

from nucleo.transformer.tools.archivo_chats import MARGEN, MIN_CORTE, ArchivoChats, comunes, con_fija


class PrefillInterrumpido(Exception):
    """Un prefill largo (decenas de miles de tokens = minutos) se aborta entre trozos si el cliente cancela."""


MIN_REUSO = 256                     # por debajo de esto restaurar no compensa


class _Instantanea:
    """Estados GDN de todas las capas lineales en RAM fija + salida del tronco en la posicion pos-1."""

    def __init__(self, rec: List[torch.Tensor], conv: List[torch.Tensor], fijar: bool = True):
        self.rec = [torch.empty(t.shape, dtype=t.dtype, pin_memory=fijar) for t in rec]
        self.conv = [torch.empty(t.shape, dtype=t.dtype, pin_memory=fijar) for t in conv]
        self.pos = 0
        self.h: Optional[torch.Tensor] = None
        self.valida = False

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.rec + self.conv)

    def copia(self) -> "_Instantanea":
        """Para el archivo: en RAM normal, porque la fija es escasa y se recicla."""
        c = _Instantanea(self.rec, self.conv, fijar=False)
        for d, o in zip(c.rec + c.conv, self.rec + self.conv):
            d.copy_(o)
        c.pos, c.h, c.valida = self.pos, self.h, True
        return c


class PrefijoGDN:
    def __init__(self, cache, layer_types, alinear: int = 0, kv=None):
        """alinear = tamano del trozo del prefill: solo se reutilizan instantaneas en posiciones multiplo de el. El prefill kv4
        depende de por donde caen los cortes de trozo (dentro del trozo K/V exactos, del pasado K/V a 4 bits; GDN por trozos):
        reanudar en una posicion arbitraria (p. ej. el final del prompt anterior) da un resultado DISTINTO al recalculo en frio
        (medido 2026-10-25: el texto se aparta en el token 15 del turno 2; en frio con trozo 1024 vs 2048 igual). Reanudando en
        un multiplo del trozo los cortes coinciden con los del frio y el resultado es identico, a costa de recalcular < 1 trozo.
        0 = reutilizar donde sea (lo anterior, mas rapido, no exacto). XEIRON_PREFIJO_EXACTO=0 lo fuerza desde los decodificadores.
        kv = cache K/V a 4 bits (CacheKVq4), para archivar conversaciones; None = solo se recuerda la ultima."""
        self.alinear = int(alinear)
        self._cache = cache
        self._capas = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
        self._slots: List[_Instantanea] = []        # se crean perezosamente (el estado GDN se reserva en el primer forward)
        self._kv4 = kv
        self._ajenas: Dict[int, _Instantanea] = {}  # instantaneas que vinieron del archivo: se comparten, no se escriben
        self.fijas: Set[int] = set()                # posiciones donde acaba lo que esta conversacion comparte con otras
        self.corte = 0                              # posicion en la que la proxima lectura debe guardar una instantanea compartida
        self.archivo = ArchivoChats()
        self.registro: Optional[List[int]] = None   # ids del ultimo prefill completo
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

    # ---- varias conversaciones ------------------------------------------------------------------------
    def _kv(self) -> list:
        """Por capa: de una vez, el trozo contiguo intermedio en la GPU serian cientos de MB."""
        k = self._kv4
        return [(t[c], 1) for t in (k.kc, k.vc, k.ks, k.vs) for c in range(t.shape[0])]

    def _copias(self) -> Dict[int, _Instantanea]:
        """Posicion -> instantanea desde la que se puede seguir."""
        todas = {**self._ajenas, **{s.pos: s for s in self._slots if s.valida}}
        return {p: s for p, s in todas.items() if p >= MIN_REUSO and (not self.alinear or p % self.alinear == 0)}

    def _archivar(self, ids: Optional[List[int]], conservar: int) -> None:
        """Guarda en RAM la conversacion `ids`, que sigue en la GPU, si lo que viene va a pisar mas alla de `conservar`."""
        copias = self._copias()
        fin = max(copias, default=0)
        if ids is None or self._kv4 is None or not self.archivo.merece(fin - conservar):
            return
        quedan = {*sorted(copias)[-2:], *(self.fijas & set(copias))}
        self.archivo.guardar(ids, fin, self._kv(), {p: copias[p] if p in self._ajenas else copias[p].copia() for p in quedan}, self.fijas, self.con_celdas)

    # ---- API para los decodificadores ---------------------------------------------------------------
    def invalidar(self) -> None:
        self._archivar(self.registro, 0)
        self.registro, self._ajenas, self.fijas = None, {}, set()
        for s in self._slots:
            s.valida = False

    def abrir(self, ids: list, con_celdas: bool) -> int:
        """Antes de un prefill: busca la mejor instantanea reutilizable para `ids`, la restaura en el estado vivo y
        devuelve cuantos tokens del prompt ya estan procesados (0 = prefill completo; hay que hacer cache.reset())."""
        self.stats["peticiones"] += 1
        self.stats["tokens_totales"] += len(ids)
        self.ultimo = (0, len(ids))
        previo, self.registro = self.registro, None            # hasta que este prefill termine bien, no hay registro valido
        n, copias = len(ids), self._copias()
        comun = comunes(previo, ids) if previo is not None else 0
        p = max((x for x in copias if x <= min(comun, n - 1)), default=0) if self.con_celdas or not con_celdas else 0      # al menos 1 token para tener sus logits
        otra, q, tope = self.archivo.buscar(ids, n - 1, con_celdas)
        tope = max(tope, comun)
        if q - p < MARGEN:
            otra, q = None, p
        else:
            self.archivo.apartar(otra, q)
        self._archivar(previo, p if otra is None else 0)
        if otra is not None:
            self.archivo.restaurar(otra, self._kv(), q)
            copias, self.fijas, self._ajenas = otra.copias, set(otra.fijas), dict(otra.copias)
        self.corte = tope // self.alinear * self.alinear if self.alinear else 0
        if self.corte < max(MIN_CORTE, MIN_REUSO) or self.corte - q < MIN_CORTE or self.corte >= n:
            self.corte = 0
        if q:
            rec, conv = self._vivo()
            for g, c in zip(rec, copias[q].rec):
                g.copy_(c, non_blocking=True)
            for g, c in zip(conv, copias[q].conv):
                g.copy_(c, non_blocking=True)
            self.stats["reusadas"] += 1
            self.stats["tokens_reusados"] += q
        self.h_restaurada = copias[q].h if q else None
        self.fijas = {x for x in self.fijas if x <= q}
        self._ajenas = {x: c for x, c in self._ajenas.items() if x in self.fijas}
        for s in self._slots:                                  # las demas instantaneas se sobrescribiran con las nuevas
            s.valida = s.valida and otra is None and s.pos in self.fijas
        self.ultimo = (q, n)
        return q

    def guardar(self, pos: int, h_ultimo: Optional[torch.Tensor]) -> None:
        """Instantanea del estado vivo (tras procesar `pos` tokens). h_ultimo = salida del tronco en la posicion pos-1."""
        if pos == self.corte:
            self.fijas = con_fija(self.fijas, pos)
        if pos in self._ajenas or any(s.valida and s.pos == pos for s in self._slots):      # se ha partido de ella: es el mismo estado
            return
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
        self.registro = list(ids)
        self.con_celdas = con_celdas
        torch.cuda.current_stream().synchronize()              # las copias a RAM fija terminaron

    def resumen(self) -> str:
        s = self.stats
        mb = sum(x.bytes() for x in self._slots) / 2**20
        pct = 100 * s["tokens_reusados"] / max(s["tokens_totales"], 1)
        return (f"prefijo: {s['reusadas']}/{s['peticiones']} peticiones con reutilizacion, "
                f"{pct:.0f}% de los tokens de prompt sin recalcular, {mb:.0f} MB de RAM fija | {self.archivo.resumen()}")
