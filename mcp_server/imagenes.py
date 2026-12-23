# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# -*- coding: utf-8 -*-
"""
Imágenes desde el panel a través de ComfyUI con el Plugin_ComfyUI de XEIRON.

Usa los flujos de Plugin_ComfyUI/workflows (formato del editor) y los traduce al de la API. ComfyUI lo arranca el usuario;
aquí solo se habla con él en PANEL_COMFYUI_URL (por defecto http://127.0.0.1:8188), que debe estar en esta máquina.
"""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from urllib import request as urlrequest
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit

FLUJOS = Path(__file__).resolve().parent.parent / "Plugin_ComfyUI" / "workflows"


class ErrorImagen(ValueError):
    pass


def _pide(ruta: str, cuerpo: dict | None = None, segundos: float = 10.0) -> bytes:
    url = os.environ.get("PANEL_COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
    if urlsplit(url).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ErrorImagen("PANEL_COMFYUI_URL debe apuntar a esta máquina")
    req = urlrequest.Request(url + ruta, data=json.dumps(cuerpo).encode() if cuerpo is not None else None,
                             headers={"Content-Type": "application/json"})
    try:
        with urlrequest.urlopen(req, timeout=segundos) as r:
            return r.read()
    except HTTPError as e:
        raise ErrorImagen(f"ComfyUI: {e.read().decode('utf-8', 'replace')[:600]}") from None
    except (URLError, OSError):
        raise ErrorImagen(f"ComfyUI no responde en {url}: ábrelo antes") from None


def flujos() -> list:
    return sorted(f.stem for f in FLUJOS.glob("*t2i.json")) if FLUJOS.is_dir() else []


def a_api(flujo: dict) -> dict:
    """Formato del editor -> formato de la API: cada nodo con sus enlaces y sus controles por nombre."""
    origen = {e[0]: [str(e[1]), e[2]] for e in flujo["links"]}
    res = {}
    for n in flujo["nodes"]:
        if n["type"] in ("Note", "MarkdownNote"):
            continue
        valores, entradas = list(n.get("widgets_values") or []), {}
        for e in n.get("inputs", []):
            if "widget" in e:
                entradas[e["name"]] = valores.pop(0) if valores else None
                if e["name"] in ("seed", "noise_seed") and valores and valores[0] in ("fixed", "increment", "decrement", "randomize"):
                    valores.pop(0)       # el editor guarda aquí qué hacer con la semilla después
            if e.get("link") is not None:
                entradas[e["name"]] = origen[e["link"]]
        res[str(n["id"])] = {"class_type": n["type"], "inputs": entradas}
    return res


def preparar(datos: dict) -> dict:
    nombre, prompt = str(datos.get("flujo") or ""), str(datos.get("prompt") or "").strip()
    if nombre not in flujos():
        raise ErrorImagen("flujo desconocido")
    if not prompt:
        raise ErrorImagen("describe la imagen")
    api = a_api(json.loads((FLUJOS / f"{nombre}.json").read_text(encoding="utf-8")))
    m = next(n for n in api.values() if "steps" in n["inputs"])["inputs"]
    api[m["positive"][0]]["inputs"]["text"] = prompt
    api[m["negative"][0]]["inputs"]["text"] = str(datos.get("negativo") or "")
    semilla = str(datos.get("semilla") or "").strip()
    m["seed"] = int(semilla) if semilla else random.randrange(2 ** 48)
    if datos.get("pasos"):
        m["steps"] = min(max(int(datos["pasos"]), 1), 100)
    lienzo = next(n for n in api.values() if n["class_type"].startswith("Empty"))["inputs"]
    for clave, campo in (("ancho", "width"), ("alto", "height")):
        if datos.get(clave):
            lienzo[campo] = min(max(int(datos[clave]), 256), 2048) // 16 * 16
    return api


def generar(datos: dict) -> dict:
    api = preparar(datos)
    r = json.loads(_pide("/prompt", {"prompt": api}, 30))
    if not r.get("prompt_id"):
        raise ErrorImagen(f"ComfyUI rechazó el flujo: {json.dumps(r, ensure_ascii=False)[:500]}")
    return {"ok": True, "id": r["prompt_id"], "semilla": next(n["inputs"]["seed"] for n in api.values() if "seed" in n["inputs"])}


def estado(ident: str = "") -> dict:
    """Si ComfyUI está abierto, su cola y, para un encargo, sus imágenes."""
    try:
        cola = json.loads(_pide("/queue", None, 3))
    except ErrorImagen as e:
        return {"abierto": False, "detalle": str(e), "flujos": flujos()}
    r = {"abierto": True, "flujos": flujos(), "en_curso": len(cola.get("queue_running", [])), "en_espera": len(cola.get("queue_pending", []))}
    if ident:
        if not re.fullmatch(r"[A-Za-z0-9-]{8,64}", ident):
            raise ErrorImagen("identificador no válido")
        h = json.loads(_pide(f"/history/{ident}", None, 5)).get(ident)
        r["lista"] = bool(h)
        if h:
            fallo = [m[1] for m in h.get("status", {}).get("messages", []) if m[0] == "execution_error"]
            r["error"] = str(fallo[0].get("exception_message", "falló"))[:500] if fallo else ""
            r["imagenes"] = [i for s in h.get("outputs", {}).values() for i in s.get("images", [])]
    return r


def imagen(q: dict) -> tuple:
    """(bytes, tipo) de una imagen generada, pedida a ComfyUI."""
    nombre = str(q.get("filename") or "")
    if not re.search(r"\.(png|jpe?g|webp)$", nombre, re.I) or q.get("type") not in ("output", "temp"):
        raise ErrorImagen("imagen no válida")
    ext = nombre.rsplit(".", 1)[1].lower()
    datos = _pide("/view?" + urlencode({k: q.get(k, "") for k in ("filename", "subfolder", "type")}), None, 30)
    return datos, f"image/{'jpeg' if ext == 'jpg' else ext}"
