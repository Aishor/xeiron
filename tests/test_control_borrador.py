# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Pruebas del controlador de borrador especulativo."""

from nucleo.transformer.tools.control_borrador import ControlBorrador


def _pausar(c):
    """Cuatro rondas malas (1 token emitido) deben disparar la pausa."""
    assert c.usar_borrador() is True
    for _ in range(4):
        c.anotar_ronda(16, 1)
    assert c.usar_borrador() is False


def _drenar(c):
    """Cuenta los anotar_token() necesarios para salir de la pausa."""
    n = 0
    while not c.usar_borrador():
        c.anotar_token()
        n += 1
    return n


def test_aciertos_altos_no_pausan_nunca():
    c = ControlBorrador()
    for _ in range(50):
        assert c.usar_borrador() is True
        c.anotar_ronda(16, 16)
    assert c.usar_borrador() is True
    assert c.media > 1.2


def test_un_token_por_ronda_pausa_tras_cuatro_rondas():
    c = ControlBorrador()
    for _ in range(3):
        c.anotar_ronda(16, 1)
        assert c.usar_borrador() is True
    c.anotar_ronda(16, 1)
    assert c.usar_borrador() is False


def test_pausa_dura_exactamente_pausa_tokens():
    c = ControlBorrador(pausa=48)
    _pausar(c)
    for _ in range(47):
        c.anotar_token()
        assert c.usar_borrador() is False
    c.anotar_token()
    assert c.usar_borrador() is True
    assert c.media == 1.0
    assert c.rondas == 0


def test_segunda_pausa_consecutiva_dura_el_doble():
    c = ControlBorrador(pausa=48)
    _pausar(c)
    assert _drenar(c) == 48
    _pausar(c)
    assert _drenar(c) == 96


def test_pausa_no_pasa_de_pausa_max():
    c = ControlBorrador(pausa=4, pausa_max=10)
    _pausar(c)
    assert _drenar(c) == 4
    _pausar(c)
    assert _drenar(c) == 8
    _pausar(c)
    assert _drenar(c) == 10
    _pausar(c)
    assert _drenar(c) == 10


def test_buena_racha_restaura_la_duracion():
    c = ControlBorrador(pausa=48)
    _pausar(c)
    assert _drenar(c) == 48
    # Buena racha tras reanudar: la media supera 1.2 y la duración
    # vuelve a 'pausa'.
    for _ in range(3):
        c.anotar_ronda(16, 16)
    assert c.pausa_actual == 48
    _pausar(c)
    assert _drenar(c) == 48


def test_reiniciar_restablece_el_estado():
    c = ControlBorrador(pausa=48)
    _pausar(c)
    assert _drenar(c) == 48
    assert c.pausa_actual == 96
    c.reiniciar()
    assert c.usar_borrador() is True
    assert c.media == 1.5
    assert c.rondas == 0
    assert c.pausa_actual == 48
    # Tras reiniciar, una racha mala vuelve a pausar con la duración base.
    _pausar(c)
    assert _drenar(c) == 48


def test_anotar_token_fuera_de_pausa_es_inofensivo():
    c = ControlBorrador()
    c.anotar_token()
    assert c.usar_borrador() is True
    assert c.media == 1.5
    assert c.rondas == 0
