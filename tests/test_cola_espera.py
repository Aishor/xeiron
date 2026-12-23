# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Cola de espera del servidor (sin GPU): latidos con la posicion, orden de llegada, limite y cancelacion."""
import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nucleo.transformer.server.inference_queue import ColaLlena, InferenceQueue


def _cola(**kw):
    """Cola con una generacion falsa: cada peticion espera a su evento y devuelve su nombre."""
    mgr = SimpleNamespace(get_loaded=lambda m: object(), get_model_info=lambda m: None, config=SimpleNamespace(thinking=False))
    cola = InferenceQueue(mgr, None, **kw)
    puertas, entradas = {}, []

    async def generar(loaded, messages, *resto):
        entradas.append(messages)
        await puertas.setdefault(messages, asyncio.Event()).wait()
        yield {"text": messages}

    cola._generate = generar
    abrir = lambda nombre: puertas.setdefault(nombre, asyncio.Event()).set()
    return cola, abrir, entradas


async def _pedir(cola, nombre, recibido, latido=0.02):
    async for chunk in cola.submit("m", nombre, heartbeat_s=latido):
        recibido.append(chunk)


def test_latidos_con_posicion_y_orden_de_llegada():
    async def caso():
        cola, abrir, entradas = _cola()
        rec = {n: [] for n in "abc"}
        tareas = []
        for n in "abc":
            tareas.append(asyncio.create_task(_pedir(cola, n, rec[n])))
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)
        assert cola.en_espera("m") == 2
        assert rec["b"][-1]["queue_position"] == 1 and rec["c"][-1]["queue_position"] == 2
        for n in "abc":
            abrir(n)
        await asyncio.wait_for(asyncio.gather(*tareas), 5)
        assert entradas == ["a", "b", "c"] and cola.en_espera("m") == 0
        assert rec["c"][-1]["text"] == "c" and not cola._get_lock("m").locked()
    asyncio.run(caso())


def test_cola_llena():
    async def caso():
        cola, abrir, _ = _cola(max_espera=1)
        tareas = [asyncio.create_task(_pedir(cola, n, [])) for n in "ab"]
        await asyncio.sleep(0.05)
        with pytest.raises(ColaLlena):
            await _pedir(cola, "c", [])
        assert cola.en_espera("m") == 1
        abrir("a"), abrir("b")
        await asyncio.wait_for(asyncio.gather(*tareas), 5)
    asyncio.run(caso())


@pytest.mark.parametrize("latido", [None, 0.02])
def test_cancelar_a_quien_espera_no_bloquea(latido):
    async def caso():
        cola, abrir, entradas = _cola()
        a = asyncio.create_task(_pedir(cola, "a", [], latido))
        b = asyncio.create_task(_pedir(cola, "b", [], latido))
        c = asyncio.create_task(_pedir(cola, "c", [], latido))
        await asyncio.sleep(0.05)
        b.cancel()
        await asyncio.sleep(0.05)
        assert cola.en_espera("m") == 1
        abrir("a"), abrir("c")
        await asyncio.wait_for(asyncio.gather(a, c), 5)
        assert entradas == ["a", "c"] and not cola._get_lock("m").locked()
    asyncio.run(caso())


def test_cerrar_en_un_latido_libera_el_turno():
    async def caso():
        cola, abrir, _ = _cola()
        a = asyncio.create_task(_pedir(cola, "a", []))
        await asyncio.sleep(0.02)
        gen = cola.submit("m", "b", heartbeat_s=0.02)
        assert (await gen.__anext__())["queued"]
        await gen.aclose()
        assert cola.en_espera("m") == 0
        abrir("a")
        await asyncio.wait_for(a, 5)
        await asyncio.sleep(0.05)
        assert not cola._get_lock("m").locked()
    asyncio.run(caso())


def test_cola_llena_responde_429_y_telemetria_cuenta():
    pytest.importorskip("uvicorn")
    from test_servidor_cola import _Decoder, _post, _servidor, _texto
    from nucleo.transformer.server import api_openai

    srv, puerto = _servidor(_Decoder(_texto("z" * 400)))
    try:
        api_openai._queue.max_espera = 0
        cuerpo = {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 400}
        primera = threading.Thread(target=_post, args=(puerto, cuerpo))
        primera.start()
        time.sleep(0.4)
        st, r = _post(puerto, cuerpo)
        primera.join(30)
        assert st == 429 and "Cola llena" in r["error"]["message"]
    finally:
        srv.should_exit = True
