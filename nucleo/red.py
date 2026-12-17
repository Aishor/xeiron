# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com
"""Comprobaciones de las cabeceras Host y Origin de los servidores locales (sin dependencias).

Con *DNS rebinding*, una web ajena apunta su propio dominio a 127.0.0.1 y habla con el servidor como si fuera
del mismo origen. Siempre necesita un nombre de dominio público, así que basta con no admitirlos en Host.
"""
from __future__ import annotations

import ipaddress
import os
from urllib.parse import urlsplit

_SUFIJOS_PRIVADOS = (".localhost", ".local", ".internal")


def host_admitido(host: str | None) -> bool:
    """IP, nombre sin puntos, nombre de red privada o uno declarado en XEIRON_HOSTS (separados por comas)."""
    try:
        nombre = urlsplit("//" + (host or "")).hostname
    except ValueError:
        return False
    if not nombre:
        return False
    nombre = nombre.rstrip(".")
    try:
        ipaddress.ip_address(nombre)
        return True
    except ValueError:
        pass
    if "." not in nombre or nombre.endswith(_SUFIJOS_PRIVADOS):
        return True
    return nombre in {h.strip().lower() for h in os.environ.get("XEIRON_HOSTS", "").split(",") if h.strip()}


def origen_admitido(origen: str | None, host: str | None) -> bool:
    """Sin Origin (no es un navegador), una web de este equipo o la misma dirección que se está pidiendo."""
    if origen is None:
        return True
    try:
        o = urlsplit(origen)
        if o.scheme not in ("http", "https"):
            return False
        if o.hostname in ("127.0.0.1", "localhost", "::1"):
            return True
    except ValueError:
        return False
    return o.netloc == host and host_admitido(host)
