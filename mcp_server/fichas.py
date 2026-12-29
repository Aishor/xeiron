# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# -*- coding: utf-8 -*-
"""
Modelos y sus ajustes cuando el servidor está apagado. Lee y escribe la misma ficha (models-export/fichas_modelos.json) y hace
las mismas cuentas que el servidor (nucleo/transformer/server/perfiles.py), sin importar torch en el panel.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

from mcp_server import ajustes, equipo

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "models-export"
CACHE = RAIZ / "logs" / "panel" / "inventario.json"
_cerrojo = threading.Lock()
_fallo: tuple = ()                               # huella que no se pudo leer: no se reintenta hasta que cambien los ficheros


class ErrorFichas(Exception):
    pass


def _cargar_perfiles():
    """perfiles.py por su ruta: importarlo como parte del paquete `nucleo` arrastraría torch."""
    spec = importlib.util.spec_from_file_location("xeiron_perfiles", RAIZ / "nucleo" / "transformer" / "server" / "perfiles.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m                   # lo necesita dataclasses
    spec.loader.exec_module(m)
    return m


perfiles = _cargar_perfiles()


def _entorno() -> dict:
    """Las variables con que arrancaría ahora el servidor: el config.json de este momento, no el de cuando se abrió el panel."""
    return {**ajustes.leer(), **ajustes.entorno_limpio()}


def _huella(entorno: dict) -> list:
    ficheros = [p for patron in ("*/*.xeiron", "*/dflash2/*.xeiron") for p in MODELOS.glob(patron)]
    return [[str(p.relative_to(MODELOS)), p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(ficheros)] + [
        [k, entorno.get(k, "")] for k in ("XEIRON_DFLASH_DRAFT", "XEIRON_PREFILL_GRAFO")] + [["motor", perfiles.motor_con_enrejado()]] + [
        [f.name, f.stat().st_mtime_ns] for f in (RAIZ / "nucleo/transformer/server" / n for n in ("inventario.py", "model_manager.py", "perfiles.py"))]


def modelos() -> list:
    """Los .xeiron del disco. Solo se vuelven a leer si ha cambiado algo; entonces tarda unos segundos."""
    global _fallo
    with _cerrojo:
        entorno = _entorno()
        huella = _huella(entorno)
        try:
            d = json.loads(CACHE.read_text(encoding="utf-8"))
            if d["huella"] == huella:
                return d["modelos"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if _fallo and _fallo[0] == huella:
            raise ErrorFichas(_fallo[1])
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        r = None
        try:
            r = subprocess.run([sys.executable, "-m", "nucleo.transformer.server.inventario", str(tmp)], cwd=RAIZ, capture_output=True, timeout=180,
                               stdin=subprocess.DEVNULL, env={**entorno, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            lista = json.loads(tmp.read_text(encoding="utf-8"))
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            detalle = r.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] if r else [str(e)]
            _fallo = (huella, "no se han podido leer los modelos: " + "".join(detalle)[:300])
            raise ErrorFichas(_fallo[1]) from None
        finally:
            tmp.unlink(missing_ok=True)
        CACHE.write_text(json.dumps({"huella": huella, "modelos": lista}, ensure_ascii=False), encoding="utf-8")
        return lista


def _modelo(model_id: str) -> tuple:
    m = next((m for m in modelos() if m["model_id"] == model_id), None)
    if m is None or not m["capacidades"]:
        raise ErrorFichas(f"Modelo no encontrado: {model_id}")
    if m["type"] != "llm":
        raise ErrorFichas(f"{model_id} no es un modelo de texto: no tiene ficha de carga.")
    return m, perfiles.Capacidades(**m["capacidades"])


def _fichas():
    return perfiles.Fichas(MODELOS / "fichas_modelos.json")


def ajustados() -> set:
    return _fichas().ajustados()


def _servidor(e: dict) -> dict:
    """Los valores generales de config.json, leídos como los lee el servidor (config.py)."""
    def v(clave, fabrica):
        x = e.get(clave, "")
        return fabrica if x.lower() in ("", "auto") else x
    return perfiles.del_servidor(SimpleNamespace(variante=v("XEIRON_VARIANT", "normal"), vision=v("XEIRON_VISION", "off"),
                                                 ctx=int(v("XEIRON_CTX", 0)) or None, max_seq_len=int(e.get("XEIRON_MAX_SEQ_LEN") or 4096)), e)


def _plan(cap, aj, e: dict):
    gpu = (equipo.gpus() or [{}])[0]
    libre = gpu["total_mb"] - gpu["usada_mb"] if gpu.get("total_mb") else None
    reserva = float(e.get("XEIRON_VRAM_RESERVA_MB") or (768 if gpu.get("pantalla") else 256)) + (0 if cap.calibrado else 512)
    return perfiles.planificar(cap, aj, libre, reserva)


def ficha(model_id: str) -> dict:
    m, cap = _modelo(model_id)
    e, f = _entorno(), _fichas()
    servidor = _servidor(e)
    aj = f.efectivos(model_id, servidor, {})
    piensa = m["razona"] or e.get("XEIRON_THINKING") == "1"
    defecto = {"temperatura": m["muestreo"][0], "top_p": m["muestreo"][1], "max_tokens": int(e.get("XEIRON_DEFAULT_MAX_TOKENS") or 8192),
               "borrador_k": e.get("XEIRON_MTP_K") or "2", "razonamiento": "si" if piensa else "no", "esfuerzo": e.get("XEIRON_REASONING_EFFORT") or "high"}
    return dict(perfiles.describir(f, model_id, cap, servidor, aj, _plan(cap, aj, e), defecto), apagado=True)


def guardar(model_id: str, perfil=None, ajustes=None, guardar_como=None, borrar_perfil=None) -> dict:
    _modelo(model_id)
    _fichas().guardar(model_id, perfil, ajustes, guardar_como, borrar_perfil)
    return ficha(model_id)


def plan(model_id: str, perfil=None, ajustes=None) -> dict:
    cap = _modelo(model_id)[1]
    e = _entorno()
    return _plan(cap, _fichas().efectivos(model_id, _servidor(e), perfiles.limpiar(ajustes, con_auto=True), perfil), e).a_dict()


def roles() -> dict:
    return {"elegidos": _fichas().roles(), "en_uso": {}, "alias": perfiles.ROLES}


def guardar_roles(cambios: dict) -> dict:
    for v in cambios.values():
        if v:
            _modelo(v)
    _fichas().guardar_roles(cambios)
    return roles()
