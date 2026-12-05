# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Logo de XEIRON incrustado en el informe (data URIs, el HTML sigue siendo un solo fichero).

Recursos en logo/, junto a este modulo: el favicon (la X) y el rotulo completo «Xeiron» en dos tintas.
Se usa la tinta clara porque el informe tiene fondo oscuro. Si falta algun fichero se omite, sin romper el informe.
"""
import base64
from pathlib import Path

LOGO = Path(__file__).resolve().parent / "logo"


def _uri(ruta, mime):
    try:
        return f"data:{mime};base64," + base64.b64encode((LOGO / ruta).read_bytes()).decode("ascii")
    except Exception as e:
        print(f"[AVISO] logo no disponible ({ruta}): {e}")
        return ""


def favicon_link():
    u = _uri("favicon.ico", "image/x-icon")
    return f'<link rel="icon" type="image/x-icon" href="{u}">' if u else ""


def _par(estilo):
    """Dos <img> del rotulo: tinta clara (tema oscuro) y tinta oscura (tema claro); el CSS del informe muestra una."""
    uc = _uri("xeiron_transparente_tinta_clara.svg", "image/svg+xml")
    uo = _uri("xeiron_transparente_tinta_oscura.svg", "image/svg+xml") or uc
    if not uc:
        return ""
    return (f'<img class="logo-clara" src="{uc}" alt="Xeiron" style="{estilo}" />'
            f'<img class="logo-oscura" src="{uo}" alt="Xeiron" style="{estilo}" />')


def icono_barra():
    """Rotulo completo «Xeiron» para la barra superior."""
    return _par("height: 30px; width: auto; flex: none;")


def rotulo():
    """Rotulo completo «Xeiron» para la cabecera de la pestaña «Qué es XEIRON»."""
    return _par("height: 84px; width: auto; max-width: 100%; display: block; margin: 0 0 .6rem;")
