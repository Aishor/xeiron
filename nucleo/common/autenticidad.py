# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
autenticidad.py
===============================================================================
La marca de firma de un .xeiron: la UNICA funcion que la calcula, para el panel, el servidor, el MCP y los informes.

Que comprueba cada cosa (el texto de la marca no promete nada mas):
  * Indice (instantaneo, se hace siempre): SHA-256 del TOC == el de la cabecera, firma Ed25519 de ese SHA-256 con la clave que
    trae el fichero, esa clave == CLAVE_PUBLICA_OFICIAL (la del programa; la del fichero sola no prueba nada) y tamano del
    fichero == el que declara el indice.
  * Datos (pesos): NO se releen aqui (son 10-20 GB). Se dan por comprobados solo si existe el sello `<fichero>.sha_ok`, que el
    lector escribe tras hashear el payload entero, y el fichero no ha cambiado de tamano ni de fecha desde entonces. Es una
    anotacion local de este equipo, no va firmada.

Solo lee cabecera e indice y recuerda el resultado mientras el fichero y su sello no cambien. No importa torch: el panel lo
carga por su ruta (ver mcp_server/firmas.py).
===============================================================================
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import threading
from pathlib import Path
from typing import Any, Dict, Optional

if __package__:
    from .xeiron_formato import CLAVE_PUBLICA_OFICIAL, leer_cabecera
else:                                   # cargado por su ruta, sin el paquete `nucleo` (que arrastraria torch)
    import importlib.util
    import sys

    _spec = importlib.util.spec_from_file_location("xeiron_formato_suelto", Path(__file__).with_name("xeiron_formato.py"))
    _formato = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _formato  # lo necesita dataclasses
    _spec.loader.exec_module(_formato)
    CLAVE_PUBLICA_OFICIAL, leer_cabecera = _formato.CLAVE_PUBLICA_OFICIAL, _formato.leer_cabecera

MAX_INDICE = 256 << 20                  # un indice real ronda los 35 MB; mas que esto es un fichero roto
_cache: Dict[str, tuple] = {}
_cerrojo = threading.Lock()


def contenido_sello(st: os.stat_result, sha256: str, version: str) -> Dict[str, Any]:
    """Lo que guarda `<fichero>.sha_ok`; el lector (reader.py) lo escribe y aqui solo se compara."""
    sello = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256}
    if version != "3.0":
        sello["version"] = version
    return sello


def _verificar_firma(clave: bytes, firma: bytes, digest: bytes) -> Optional[bool]:
    """True/False, o None si no esta el paquete `cryptography`."""
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        return None
    try:
        Ed25519PublicKey.from_public_bytes(clave).verify(firma, digest)
        return True
    except (InvalidSignature, ValueError):
        return False


def _leer(ruta: Path, st: os.stat_result) -> Dict[str, Any]:
    """Hechos sobre el fichero: {"fallo": motivo de alteracion | None, "firma": True/False/None, "clave", "sha256", "version"}."""
    with open(ruta, "rb") as f:
        magia = f.read(24)
        if len(magia) == 24:            # antes de leer el indice: un toc_len disparatado meteria el fichero entero en RAM
            toc_len = struct.unpack("<Q", magia[16:24])[0]
            if toc_len > min(st.st_size, MAX_INDICE):
                raise ValueError("cabecera con una longitud de indice imposible")
        cab = leer_cabecera(f)
    h = {"fallo": None, "firmado": cab.firma is not None, "firma": None, "clave": (cab.clave_publica or b"").hex(),
         "sha256": cab.sha256, "version": cab.version}
    if cab.indice_cubierto:
        if hashlib.sha256(cab.toc_bytes).hexdigest() != cab.sha256:
            h["fallo"] = "El índice del fichero no coincide con su SHA-256: se ha modificado."
            return h
        m = re.search(rb'"payload_bytes"\s*:\s*(\d+)', cab.toc_bytes)
        if m and st.st_size != cab.data_offset + int(m.group(1)):
            h["fallo"] = "El tamaño del fichero no es el que declara su índice: está incompleto o se ha modificado."
            return h
    if h["firmado"]:
        h["firma"] = _verificar_firma(cab.clave_publica, cab.firma, bytes.fromhex(cab.sha256))
    return h


def _sello_vale(ruta: Path, st: os.stat_result, h: Dict[str, Any]) -> bool:
    try:
        return json.loads(ruta.with_name(ruta.name + ".sha_ok").read_text(encoding="utf-8")) == contenido_sello(st, h["sha256"], h["version"])
    except (OSError, ValueError):
        return False


def marca(estado: str, datos: bool = False, motivo: str = "", clave: str = "", sha256: str = "") -> Dict[str, Any]:
    """El texto y el color de cada estado. `datos`: los pesos se han comprobado en este equipo (sello vigente)."""
    sobre_datos = ("Datos del modelo comprobados por SHA-256 en este equipo; desde entonces el fichero no ha cambiado de tamaño ni de fecha."
                   if datos else "Los datos del modelo (los pesos) todavía no se han releído en este equipo: no se puede asegurar que estén intactos.")
    if estado == "oficial":
        etiqueta, clase = ("✔ Verificado: oficial", "on") if datos else ("Firma oficial", "on")
        explicacion = f"Firma oficial de XEIRON válida sobre el índice del fichero. {sobre_datos}"
    elif estado == "otra_clave":
        etiqueta, clase = "Firmado por otra clave", "av"
        explicacion = ("La firma es válida, pero no es de la clave oficial de XEIRON. No es un modelo oficial: "
                       f"úsalo solo si te fías de quien te lo ha dado. {sobre_datos}")
    elif estado == "sin_firmar":
        etiqueta, clase = "Sin firmar", "av"
        explicacion = f"El fichero no lleva firma: no se puede saber quién lo ha hecho ni si es el que publicó XEIRON. {sobre_datos}"
    elif estado == "invalida":
        etiqueta, clase = "Firma no válida o fichero alterado", "err"
        explicacion = f"{motivo} No lo uses: bájalo otra vez de la fuente oficial."
    else:
        estado, etiqueta, clase = "no_comprobado", "Sin comprobar", ""
        explicacion = motivo or "No se ha podido comprobar la firma de este fichero."
    return {"estado": estado, "datos": datos, "etiqueta": etiqueta, "clase": clase, "explicacion": explicacion, "clave": clave, "sha256": sha256[:16]}


def estado(ruta) -> Dict[str, Any]:
    """La marca de un .xeiron. Nunca lanza: lo que no se puede leer queda como "Sin comprobar"."""
    ruta = Path(ruta)
    try:
        st = ruta.stat()
        huella = (st.st_size, st.st_mtime_ns)
        with _cerrojo:
            guardado = _cache.get(str(ruta))
        if guardado and guardado[0] == huella:
            h = guardado[1]
        else:
            h = _leer(ruta, st)
            if not (h["firmado"] and h["firma"] is None and not h["fallo"]):     # sin `cryptography` se vuelve a intentar
                with _cerrojo:
                    _cache[str(ruta)] = (huella, h)
    except FileNotFoundError:
        return marca("no_comprobado", motivo="El fichero no está en este equipo.")
    except Exception as e:
        return marca("no_comprobado", motivo=f"No se ha podido leer la cabecera del fichero ({type(e).__name__}).")
    comun = {"sha256": h["sha256"], "clave": h["clave"][:16]}
    if h["fallo"]:
        return marca("invalida", motivo=h["fallo"], **comun)
    datos = _sello_vale(ruta, st, h)
    if not h["firmado"]:
        return marca("sin_firmar", datos, **comun)
    if h["firma"] is None:
        return marca("no_comprobado", motivo="El fichero va firmado, pero a este Python le falta el paquete «cryptography» para comprobar la firma.", **comun)
    if not h["firma"]:
        return marca("invalida", motivo="La firma no corresponde a este fichero.", **comun)
    return marca("oficial" if h["clave"] == CLAVE_PUBLICA_OFICIAL else "otra_clave", datos, **comun)


def id_modelo(nombre_fichero: str) -> str:
    """El mismo identificador que pone el servidor (model_manager._normalizar_id_modelo)."""
    return nombre_fichero.replace(".xeiron", "").replace("_", "-")


def ficheros(carpeta) -> Dict[str, Path]:
    """{model_id: ruta} de los .xeiron de models-export, con el mismo recorrido que el servidor."""
    carpeta = Path(carpeta)
    if not carpeta.is_dir():
        return {}
    return {id_modelo(f.name): f for sub in sorted(carpeta.iterdir()) if sub.is_dir() for f in sorted(sub.glob("*.xeiron"))}
