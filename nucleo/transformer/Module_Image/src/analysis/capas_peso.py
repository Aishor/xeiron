# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Datos REALES de peso por capa de cada modelo del lote, leidos de los <modelo>_mse.json de compare_mse.py.

Cada capa trae: nombre, formato (BF16 = sin cuantizar, W4..W8-Clifford = bits del polar), forma, MSE y SQNR
frente al peso original. Las capas sin cuantizar salen con SQNR 99,99 dB (identicas): NO entran en la media,
porque inflan el resultado (en Z-Image-Turbo 4b la media con ellas da 62,9 dB y la real de las cuantizadas 25,6 dB).
"""
import json
import re
from pathlib import Path

SQNR_IDENTICO = 99.0
SIN_CUANTIZAR = ("BF16", "F16", "F32")    # tensores que un .gguf guarda sin cuantizar: no cuentan como capa cuantizada


def es_carpeta_antigua(ruta):
    """True si el fichero esta en una carpeta de versiones anteriores (p.ej. z-image-turbo-xeiron-OLD), que tiene
    los MISMOS nombres que la produccion actual y no debe leerse."""
    return any(x.lower().endswith("-old") or x.lower().startswith("old") for x in Path(ruta).parts[:-1])


def buscar_xeiron(project_root, modelo):
    """Ruta del .xeiron de un modelo del lote (el nombre puede llevar el sufijo -fusion), o None."""
    nombre = re.sub(r"-fusion$", "", str(modelo))
    root = Path(project_root)
    for carpeta in ("models-export", "models"):
        if not (root / carpeta).exists():
            continue
        for f in sorted((root / carpeta).glob(f"**/{nombre}.xeiron")):
            if not es_carpeta_antigua(f):
                return f
    return None


def leer_xeiron(project_root, modelo):
    """Mismo resultado que leer(), pero sacado del indice del propio .xeiron (por tensor: bits, forma y sqnr_db que
    escribio la forja). No trae MSE por capa. None si el modelo no es un .xeiron."""
    f = buscar_xeiron(project_root, modelo)
    if not f:
        return None
    try:
        from nucleo.common.reader import XeironReader
        toc = XeironReader(str(f), verify_sha256=False)._toc
    except Exception as e:
        print(f"[WARN] {f}: {e}")
        return None
    ent = toc.get("entries") or toc.get("tensors") or {}
    capas, reparto, tot = [], {}, 0
    for i, (nombre, e) in enumerate(ent.items()):
        if not isinstance(e, dict):
            continue
        n = 1
        for x in e.get("shape") or []:
            n *= int(x)
        pasa = bool(e.get("is_passthrough")) or e.get("quant_fmt") == "passthrough"
        sq = e.get("sqnr_db")
        cuant = (not pasa) and sq is not None and sq < SQNR_IDENTICO
        b = None if pasa else e.get("bits")
        etq = f"{b} bits" if b else "sin cuantizar"
        reparto[etq] = reparto.get(etq, 0) + n
        tot += n
        capas.append({"i": i, "n": nombre, "f": str(e.get("quant_fmt")), "b": b, "p": n,
                      "mse": None, "sqnr": sq if cuant else None})
    q = [c for c in capas if c["sqnr"] is not None]
    if not capas:
        return None
    return {
        "capas": capas, "n_total": len(capas), "n_cuant": len(q),
        "sqnr_cuant_db": (sum(c["sqnr"] for c in q) / len(q)) if q else None,
        "mse_cuant": None,
        "reparto": {k: v / tot for k, v in sorted(reparto.items())} if tot else {},
        "origen": "indice del .xeiron",
    }


def buscar_json(project_root, modelo):
    """Ruta del _mse.json de un modelo del lote, o None. Coincidencia exacta o por sufijo (los GGUF del lote
    se llaman gguf_q4_k_m y el fichero z-image-turbo-Q4_K_M_mse.json)."""
    nombre = str(modelo).lower()
    sin = nombre[5:] if nombre.startswith("gguf_") else nombre
    clave = sin.replace("-", "_")
    root = Path(project_root)
    cand = list((root / "logs").glob("*_mse.json"))
    for carpeta in ("models-export", "models"):
        cand += list((root / carpeta).glob("**/*_mse.json"))
    for j in cand:
        base = j.stem[:-4].lower().replace("-", "_")
        if base == clave or base == nombre.replace("-", "_"):
            return j
    if nombre.startswith("gguf_"):
        for j in cand:
            base = j.stem[:-4].lower().replace("-", "_")
            if "gguf" in str(j.parent).lower() and base.endswith("_" + clave):
                return j
    return None


def _bits(fmt):
    m = re.search(r"W(\d+)", str(fmt))
    return int(m.group(1)) if m else None


def leer(project_root, modelo):
    """{'capas': [...], 'sqnr_cuant_db', 'mse_cuant', 'n_cuant', 'n_total', 'reparto': {etiqueta: fraccion de parametros}}
    o None si no hay fichero."""
    j = buscar_json(project_root, modelo)
    f_xeiron = buscar_xeiron(project_root, modelo)
    # Un _mse.json de compare_mse (con MSE por capa) manda si no es anterior al .xeiron; si no existe o es anterior
    # (forja nueva con el mismo nombre), se usa el SQNR por tensor que el .xeiron lleva dentro.
    if not j or (f_xeiron and j.stat().st_mtime < f_xeiron.stat().st_mtime):
        return leer_xeiron(project_root, modelo)
    try:
        d = json.load(open(j, encoding="utf-8"))
    except Exception as e:
        print(f"[WARN] {j}: {e}")
        return None
    capas, reparto, tot = [], {}, 0
    for i, c in enumerate(d.get("layers", [])):
        n = 1
        for x in c.get("shape") or []:
            n *= int(x)
        sq = c.get("sqnr_db")
        cuant = sq is not None and sq < SQNR_IDENTICO and str(c.get("format")).upper() not in SIN_CUANTIZAR
        b = _bits(c.get("format"))
        etq = f"{b} bits" if b else ("sin cuantizar" if not cuant else str(c.get("format")))
        reparto[etq] = reparto.get(etq, 0) + n
        tot += n
        capas.append({"i": i, "n": c.get("name", ""), "f": str(c.get("format")), "b": b, "p": n,
                      "mse": c.get("mse"), "sqnr": sq if cuant else None})
    q = [c for c in capas if c["sqnr"] is not None]
    if not capas:
        return None
    return {
        "capas": capas, "n_total": len(capas), "n_cuant": len(q),
        "sqnr_cuant_db": (sum(c["sqnr"] for c in q) / len(q)) if q else None,
        "mse_cuant": (sum(c["mse"] or 0 for c in q) / len(q)) if q else None,
        "reparto": {k: v / tot for k, v in sorted(reparto.items())} if tot else {},
    }


def sqnr_medio_cuantizado(project_root, modelo):
    r = leer(project_root, modelo)
    return (r or {}).get("sqnr_cuant_db") or 0.0
