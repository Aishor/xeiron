# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
prestamo_vram.py
===============================================================================
Vision y borrador por turnos en la misma VRAM. Al llegar una imagen, la torre de vision (en RAM) se copia ENCIMA de los pesos del
borrador; al terminar de codificar se restauran los del borrador desde una copia en RAM y se sigue generando con el.

No se liberan y vuelven a reservar los pesos del borrador porque sus CUDA Graphs llevan grabadas las direcciones: moverlos obligaria a
capturarlos otra vez. Aqui las direcciones no cambian. La copia en RAM se hace en la primera imagen y se conserva (los pesos no varian).
===============================================================================
"""
from __future__ import annotations

from typing import Iterable, List, Tuple

import torch
from torch import nn

ALINEAR = 256


class PrestamoVRAM:
    def __init__(self, tensores: Iterable[torch.Tensor]):
        """tensores: pesos CONSTANTES cuya memoria se puede prestar (nunca caches ni tampones que cambien)."""
        vistos, self.huecos = set(), []                       # bytes de cada almacenamiento, de mayor a menor
        for t in tensores:
            s = t.untyped_storage()
            if s.nbytes() and s.data_ptr() not in vistos:
                vistos.add(s.data_ptr())
                self.huecos.append(torch.empty(0, dtype=torch.uint8, device=t.device).set_(s, 0, (s.nbytes(),)))
        self.huecos.sort(key=lambda h: -h.numel())
        self.copias: List[torch.Tensor | None] = [None] * len(self.huecos)
        self._usados: set = set()
        self._propios: List[Tuple[dict, str, torch.Tensor]] = []
        self.fuera_mb = 0.0                                   # lo que no cupo en el hueco y ocupo VRAM aparte (ultimo prestamo)

    @property
    def mb(self) -> float:
        return sum(h.numel() for h in self.huecos) / 2**20

    @staticmethod
    def _sincronizar() -> None:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()

    def _guardar(self, i: int) -> None:
        if self.copias[i] is None:
            self.copias[i] = self.huecos[i].cpu().clone()

    @torch.no_grad()
    def ocupar(self, modulo: nn.Module) -> None:
        """Coloca los pesos y buffers de `modulo` sobre los huecos. Quien llama debe usar devolver() en un finally."""
        assert not self._propios, "prestamo ya en uso"
        self._sincronizar()                                   # nada debe seguir leyendo los pesos que se van a pisar
        entradas = [(d, n, t) for m in modulo.modules() for d in (m._parameters, m._buffers) for n, t in d.items() if t is not None]
        libre, puestos, self.fuera_mb = [0] * len(self.huecos), {}, 0.0
        for d, n, t in sorted(entradas, key=lambda e: -e[2].numel() * e[2].element_size()):
            nuevo = puestos.get(id(t))
            if nuevo is None:
                nb = t.numel() * t.element_size()
                # el hueco mas justo en el que quepa; si no hay, VRAM normal
                i = min((i for i, h in enumerate(self.huecos) if nb and libre[i] + nb <= h.numel()),
                        key=lambda i: self.huecos[i].numel() - libre[i], default=None)
                if i is None:
                    nuevo = t.detach().to(self.huecos[0].device, copy=True)
                    self.fuera_mb += nb / 2**20
                else:
                    self._guardar(i)
                    self._usados.add(i)
                    nuevo = self.huecos[i][libre[i]:libre[i] + nb].view(t.dtype).view(t.shape)
                    nuevo.copy_(t)
                    libre[i] += -(-nb // ALINEAR) * ALINEAR
                if isinstance(t, nn.Parameter):
                    nuevo = nn.Parameter(nuevo, requires_grad=False)
                puestos[id(t)] = nuevo
            self._propios.append((d, n, t))
            d[n] = nuevo

    @torch.no_grad()
    def devolver(self) -> None:
        """Deja el modulo como estaba (en RAM) y restaura los pesos prestados. No reserva memoria: no puede fallar por falta de ella."""
        self._sincronizar()
        for d, n, t in self._propios:
            d[n] = t
        self._propios = []
        for i in self._usados:
            self.huecos[i].copy_(self.copias[i])
        self._usados = set()
        self._sincronizar()
