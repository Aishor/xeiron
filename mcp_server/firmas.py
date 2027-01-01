# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Marcas de firma para el panel, el MCP y los informes. La comprobación es la de nucleo/common/autenticidad.py, cargada por su
ruta porque importarla como parte de `nucleo` arrastraría torch.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "models-export"


def _cargar():
    spec = importlib.util.spec_from_file_location("xeiron_autenticidad", RAIZ / "nucleo" / "common" / "autenticidad.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


autenticidad = _cargar()


def completar(modelos: list) -> list:
    """Pone "firma" a cada modelo de una lista {model_id, ...}. Vale la del servidor; si no la trae (servidor anterior) o no ha
    podido comprobarla (su Python no tiene `cryptography`), se comprueba aquí, solo si el fichero de aquí es ese mismo (mismo
    SHA-256 del índice)."""
    aqui = None
    res = []
    for m in modelos:
        f = m.get("firma")
        if not f or f.get("estado") == "no_comprobado":
            aqui = autenticidad.ficheros(MODELOS) if aqui is None else aqui
            ruta = aqui.get(m.get("model_id"))
            propia = autenticidad.estado(ruta) if ruta else None
            if propia and m.get("sha256") and propia["sha256"] == m["sha256"]:
                f = propia
            f = f or autenticidad.marca("no_comprobado", motivo="Reinicia el servidor para que compruebe la firma de este modelo.")
        res.append(dict(m, firma=f))
    return res


def linea(f: dict) -> str:
    """La marca en texto, para el MCP."""
    return f["etiqueta"] + (" (datos sin releer)" if f["estado"] == "oficial" and not f["datos"] else "")


def de(model_id: str) -> str:
    """La marca en texto de un modelo del que solo se sabe el nombre (se busca en models-export)."""
    ruta = autenticidad.ficheros(MODELOS).get(model_id)
    return linea(autenticidad.estado(ruta) if ruta else autenticidad.marca("no_comprobado", motivo="El fichero no está en models-export."))
