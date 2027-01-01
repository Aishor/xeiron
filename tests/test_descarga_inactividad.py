# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# tests/test_descarga_inactividad.py
# -*- coding: utf-8 -*-
"""Descarga por inactividad: a_descargar y una vuelta de vigilar con objetos falsos.

Se carga inactividad.py por ruta con importlib para no importar torch.
"""
import asyncio
import importlib.util
from pathlib import Path

_RUTA = Path(__file__).resolve().parent.parent / "nucleo" / "transformer" / "server" / "inactividad.py"
_spec = importlib.util.spec_from_file_location("inactividad_bajo_prueba", _RUTA)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

a_descargar = mod.a_descargar
vigilar = mod.vigilar


def _nunca(_model_id):
    return False


def test_limite_no_positivo_no_descarga_nada():
    assert a_descargar({"m": object()}, _nunca, {}, {}, 100.0, 0) == []
    assert a_descargar({"m": object()}, _nunca, {}, {}, 100.0, -5) == []


def test_primera_vista_apunta_visto_y_no_caduca():
    obj = object()
    visto = {}
    assert a_descargar({"m": obj}, _nunca, {}, visto, 100.0, 60) == []
    assert visto == {"m": (id(obj), 100.0)}


def test_caduca_por_inactividad():
    obj = object()
    visto = {"m": (id(obj), 0.0)}
    assert a_descargar({"m": obj}, _nunca, {}, visto, 61.0, 60) == ["m"]


def test_limite_exacto_caduca():
    obj = object()
    visto = {"m": (id(obj), 0.0)}
    assert a_descargar({"m": obj}, _nunca, {}, visto, 60.0, 60) == ["m"]


def test_ultimo_uso_reciente_evita_caducidad():
    obj = object()
    visto = {"m": (id(obj), 0.0)}
    assert a_descargar({"m": obj}, _nunca, {"m": 50.0}, visto, 61.0, 60) == []


def test_ocupado_no_caduca_y_refresca_visto():
    obj = object()
    visto = {"m": (id(obj), 0.0)}
    assert a_descargar({"m": obj}, lambda _m: True, {}, visto, 61.0, 60) == []
    assert visto["m"] == (id(obj), 61.0)


def test_cambio_de_objeto_refresca_visto():
    viejo, nuevo = object(), object()
    visto = {"m": (id(viejo), 0.0)}
    assert a_descargar({"m": nuevo}, _nunca, {}, visto, 61.0, 60) == []
    assert visto["m"] == (id(nuevo), 61.0)


def test_quita_ids_que_ya_no_estan_cargados():
    obj = object()
    visto = {"m": (id(obj), 0.0), "viejo": (123, 0.0)}
    a_descargar({"m": obj}, _nunca, {}, visto, 10.0, 60)
    assert "viejo" not in visto


class _Reloj:
    def __init__(self, t):
        self.t = t

    def monotonic(self):
        return self.t


class _ManagerFalso:
    def __init__(self, loaded):
        self.loaded = loaded
        self._carga = asyncio.Lock()
        self.descargados = []

    async def unload_model(self, model_id):
        self.descargados.append(model_id)
        self.loaded.pop(model_id, None)


class _QueueFalsa:
    def __init__(self, ocupado=False, ultimo_uso=None):
        self._ocupado = ocupado
        self.ultimo_uso = ultimo_uso or {}

    def ocupado(self, model_id):
        return self._ocupado


async def _esperar_descarga(manager, queue, reloj, minutos=1):
    tarea = asyncio.create_task(vigilar(manager, queue, minutos, cada_s=0.01))
    try:
        await asyncio.sleep(0.03)          # primera vuelta: apunta visto
        reloj.t += minutos * 60 + 1        # pasa el limite de inactividad
        await asyncio.sleep(0.03)          # segunda vuelta: debe descargar
    finally:
        tarea.cancel()
        await asyncio.gather(tarea, return_exceptions=True)


def test_vigilar_descarga_modelo_inactivo(monkeypatch):
    reloj = _Reloj(1000.0)
    monkeypatch.setattr(mod, "time", reloj)
    manager = _ManagerFalso({"m": object()})
    queue = _QueueFalsa(ultimo_uso={"m": 0.0})
    asyncio.run(_esperar_descarga(manager, queue, reloj))
    assert manager.descargados == ["m"]
    assert "m" not in manager.loaded


def test_vigilar_no_descarga_si_esta_ocupado(monkeypatch):
    reloj = _Reloj(1000.0)
    monkeypatch.setattr(mod, "time", reloj)
    manager = _ManagerFalso({"m": object()})
    queue = _QueueFalsa(ocupado=True, ultimo_uso={"m": 0.0})
    asyncio.run(_esperar_descarga(manager, queue, reloj))
    assert manager.descargados == []
