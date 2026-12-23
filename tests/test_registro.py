# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Registro en disco de las peticiones (sin GPU): formato, motivo de fin, tiempo en cola y fallo de escritura."""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from nucleo.transformer.server.inference_queue import InferenceQueue
from nucleo.transformer.server.registro import RegistroPeticiones
from nucleo.transformer.server.telemetry import TelemetryMonitor
from test_servidor_cola import _Decoder, _Tok, _texto


def _cola(tmp_path, decoder):
    loaded = SimpleNamespace(
        tokenizer=_Tok(), decoder=decoder, model=SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device="cpu")])),
        info=SimpleNamespace(model_id="m"))
    mgr = SimpleNamespace(get_model_info=lambda m: None, get_loaded=lambda mid: loaded, config=SimpleNamespace(thinking=False))
    return InferenceQueue(mgr, TelemetryMonitor(registro=RegistroPeticiones(tmp_path)))


def _filas(tmp_path):
    return [json.loads(l) for f in tmp_path.glob("peticiones-*.jsonl") for l in f.read_text(encoding="utf-8").splitlines()]


async def _pedir(cola, cortar_tras=None, texto="PROMPT-SECRETO"):
    gen = cola.submit("m", [{"role": "user", "content": texto}], max_tokens=50)
    n = 0
    async for _ in gen:
        n += 1
        if cortar_tras and n >= cortar_tras:
            break
    await gen.aclose()


async def _esperar_filas(tmp_path, n):
    for _ in range(300):
        if len(_filas(tmp_path)) >= n:
            return _filas(tmp_path)
        await asyncio.sleep(0.01)
    return _filas(tmp_path)


def test_una_linea_por_peticion_sin_textos(tmp_path):
    cola = _cola(tmp_path, _Decoder(_texto("RESPUESTA-SECRETA") + [3]))

    async def correr():
        await _pedir(cola)
        await _pedir(cola)
    asyncio.run(correr())
    filas = _filas(tmp_path)
    assert len(filas) == 2
    assert filas[0]["finish_reason"] == "stop" and filas[0]["model_id"] == "m"
    assert filas[0]["generated_tokens"] >= len("RESPUESTA-SECRETA") and filas[0]["prompt_tokens"] > 0
    crudo = next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8")
    assert "SECRET" not in crudo


def test_cancelada_y_error(tmp_path):
    async def correr():
        await _pedir(_cola(tmp_path, _Decoder(_texto("a" * 40))), cortar_tras=3)
        await _esperar_filas(tmp_path, 1)
        with pytest.raises(RuntimeError):
            await _pedir(_cola(tmp_path, _Decoder([], fallo="boom")))
        return await _esperar_filas(tmp_path, 2)
    assert [f["finish_reason"] for f in asyncio.run(correr())] == ["cancelado", "error"]


def test_tiempo_en_cola(tmp_path):
    cola = _cola(tmp_path, _Decoder(_texto("a" * 40) + [3]))   # ~0,2 s por peticion

    async def correr():
        await asyncio.gather(_pedir(cola), _pedir(cola))
    asyncio.run(correr())
    esperas = [f["cola_s"] for f in _filas(tmp_path)]
    assert esperas[0] < 0.05 and esperas[1] > 0.1


def test_fallo_de_escritura_no_rompe(tmp_path, capsys):
    fichero = tmp_path / "ocupado"
    fichero.write_text("x")                      # una carpeta que no se puede crear
    tele = TelemetryMonitor(registro=RegistroPeticiones(fichero))
    for _ in range(2):
        tele.finalizar_sesion(tele.iniciar_sesion("r", "m", 1))
    assert capsys.readouterr().out.count("[registro]") == 1
    assert len(tele.historial()) == 2
