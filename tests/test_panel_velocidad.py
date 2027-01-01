# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Tarjetas de velocidad del Monitor: la de ahora mismo y las medias de las últimas 10 y 100 peticiones."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp_server import analisis, panel


def _p(t, modelo="m", prompt=2000, reut=0, gen=1000, tok_s=100.0, ttft=1000.0):
    return {"t": t, "modelo": modelo, "prompt": prompt, "reutilizados": reut, "generados": gen, "tok_s": tok_s, "ttft_ms": ttft}


def test_medias_por_tokens_y_solo_del_modelo(monkeypatch):
    ps = [_p(i, tok_s=50.0) for i in range(90)] + [_p(100 + i) for i in range(10)] + [_p(200, modelo="otro", tok_s=900.0)]
    monkeypatch.setattr(analisis, "peticiones", lambda desde: ps)
    g = analisis.velocidades("m")["generacion"]
    assert g["ultima"] == 100 and g["corta"] == {"n": 10, "valor": 100.0}
    assert g["larga"]["n"] == 100 and g["larga"]["valor"] == pytest.approx(100000 / (90 * 20 + 10 * 10), abs=.01)


def test_una_respuesta_corta_no_falsea_la_media(monkeypatch):
    monkeypatch.setattr(analisis, "peticiones", lambda desde: [_p(1), _p(2, gen=3, tok_s=5000.0)])
    assert analisis.velocidades("m")["generacion"]["corta"]["valor"] < 101


def test_lectura_ignora_prompts_casi_reutilizados(monkeypatch):
    monkeypatch.setattr(analisis, "peticiones", lambda desde: [_p(1), _p(2, prompt=30000, reut=29990, ttft=200.0)])
    v = analisis.velocidades("m")
    assert v["lectura"]["ultima"] == 2000 and v["primero"]["ultima"] == .2


def test_sin_peticiones(monkeypatch):
    monkeypatch.setattr(analisis, "peticiones", lambda desde: [])
    assert analisis.velocidades("m")["generacion"] == {"ultima": None, "corta": {"n": 0, "valor": None}, "larga": {"n": 0, "valor": None}}


def test_ritmo_entre_lecturas():
    e = panel.Estado("http://127.0.0.1:1", 2, 10)
    f = lambda n, s, v: {"active": True, "active_tokens": n, "active_elapsed_s": s, "active_tok_s": v}
    assert e._ritmo(f(100, 1, 90), 10.0) == 90                 # primera lectura: la media de la petición
    assert e._ritmo(f(400, 3, 110), 12.0) == 150               # después, lo generado entre las dos
    assert e._ritmo(f(400, 5, 80), 14.0) == 0                  # parado de verdad
    assert e._ritmo(f(500, 1, 70), 16.0) == 70                 # otra petición: no se compara con la anterior
    assert e._ritmo({"active": False}, 18.0) == 0 and e._marca is None


def test_medias_se_rehacen_al_acabar_una_peticion(monkeypatch):
    veces = []
    monkeypatch.setattr(analisis, "velocidades", lambda m: veces.append(m) or {"modelo": m})
    e = panel.Estado("http://127.0.0.1:1", 2, 10)
    for n in (1, 1, 2):
        e._medias({"loaded_models": ["m"], "inference": {"total_sessions": n}})
    assert veces == ["m", "m"]
    e._medias({"loaded_models": [], "inference": {"total_sessions": 2}})
    assert e.velocidades == {}
