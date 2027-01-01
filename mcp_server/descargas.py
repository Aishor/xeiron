# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# -*- coding: utf-8 -*-
"""
Descarga de modelos de XEIRON desde el panel: lista de Hugging Face, aviso de si caben y comprobación SHA-256.

Solo repositorios públicos de la cuenta Xeiron y solo ficheros .xeiron. No se envía ninguna clave ni dato del equipo.
Se baja a `.<nombre>.<sha>.part` y solo pasa a su nombre final si coinciden tamaño y SHA-256; si se corta, la próxima
vez sigue por donde iba. Nunca sustituye un fichero que ya exista. Una descarga a la vez, en un hilo del panel.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from urllib import request as urlrequest
from urllib.error import HTTPError
from urllib.parse import quote

from mcp_server import firmas

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "models-export"
MEMORIA = Path(__file__).resolve().parent / "modelos_publicados.json"
WEB, CUENTA = "https://huggingface.co", "Xeiron"
# Carpeta que esperan los scripts de generación cuando no coincide con el nombre del repositorio
CARPETAS = {"krea2-turbo-xeiron": "krea-2-turbo-xeiron"}
TIPOS = {"image-text-to-text": "llm", "text-generation": "llm", "text-to-image": "imagen", "feature-extraction": "codificador"}
MARGEN_DISCO = 2 * 2 ** 30
_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_FICHERO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.xeiron")
_SHA = re.compile(r"[0-9a-f]{64}")
_TROZO, _INTENTOS, _ESPERA_S, _CADUCA_S = 2 ** 20, 6, 3.0, 600.0
_CABECERA = 65536
_CAPACIDADES = re.compile(rb'"required_features"\s*:\s*\[([^\]]*)\]')
_CERROJO = threading.RLock()
_lista: dict = {"t": 0.0, "repos": []}
_actual: dict = {}
_parar = threading.Event()


class ErrorDescarga(ValueError):
    pass


class _MotorAntiguo(ErrorDescarga):
    pass


class _Cancelada(Exception):
    pass


# ── Lista de modelos publicados ────────────────────────────────────────────

def _abrir(url: str, cabeceras: dict | None = None, segundos: float = 30.0):
    return urlrequest.urlopen(urlrequest.Request(url, headers={"User-Agent": "xeiron-panel", **(cabeceras or {})}), timeout=segundos)


def _json(ruta: str):
    with _abrir(WEB + ruta) as r:
        return json.loads(r.read().decode("utf-8"))


def _pedir_lista() -> list:
    repos = []
    for m in _json(f"/api/models?author={CUENTA}&full=true&limit=100"):
        cuenta, _, repo = str(m.get("id") or "").partition("/")
        if cuenta != CUENTA or not _REPO.fullmatch(repo) or m.get("private"):
            continue
        revision = str(m.get("sha") or "main")
        ficheros = []
        for f in _json(f"/api/models/{CUENTA}/{repo}/tree/{quote(revision, safe='')}"):
            nombre, sha = str(f.get("path") or ""), str((f.get("lfs") or {}).get("oid") or "")
            if f.get("type") == "file" and _FICHERO.fullmatch(nombre) and _SHA.fullmatch(sha) and int(f.get("size") or 0) > 0:
                ficheros.append({"nombre": nombre, "bytes": int(f["size"]), "sha256": sha})
        if ficheros:
            licencia = next((t[8:] for t in m.get("tags") or [] if str(t).startswith("license:")), "")
            repos.append({"repo": repo, "revision": revision, "tipo": TIPOS.get(m.get("pipeline_tag"), "otro"),
                          "licencia": licencia, "url": f"{WEB}/{CUENTA}/{repo}", "ficheros": sorted(ficheros, key=lambda f: f["bytes"])})
    orden = {"llm": 0, "imagen": 1, "codificador": 2}
    return sorted(repos, key=lambda r: (orden.get(r["tipo"], 3), r["repo"]))


def publicados(refrescar: bool = False) -> list:
    with _CERROJO:
        if refrescar or not _lista["repos"] or time.time() - _lista["t"] > _CADUCA_S:
            try:
                _lista.update(repos=_pedir_lista(), t=time.time())
            except (OSError, ValueError, TypeError) as e:
                if not _lista["repos"]:
                    raise ErrorDescarga(f"no se pudo leer la lista de Hugging Face: {e}") from None
        return _lista["repos"]


# ── ¿Cabe en la tarjeta? ───────────────────────────────────────────────────

_CANDADO_SUELTO = threading.RLock()


def _suelto(nombre: str, *ruta: str):
    """Un módulo del motor sin su paquete, que trae torch y el panel no lo necesita."""
    with _CANDADO_SUELTO:      # las peticiones del panel van en hilos: ninguna debe ver el módulo a medio cargar
        if nombre not in sys.modules:
            spec = importlib.util.spec_from_file_location(nombre, RAIZ.joinpath("nucleo", *ruta))
            modulo = importlib.util.module_from_spec(spec)
            sys.modules[nombre] = modulo
            try:
                spec.loader.exec_module(modulo)
            except BaseException:
                del sys.modules[nombre]
                raise
        return sys.modules[nombre]


def _perfiles():
    """El mismo cálculo que usa el servidor."""
    return _suelto("_xeiron_perfiles_panel", "transformer", "server", "perfiles.py")


def _le_falta(cabecera: bytes) -> list:
    """Capacidades que pide el .xeiron y este motor no tiene. Van al principio del fichero: basta con el primer trozo."""
    m = _CAPACIDADES.search(cabecera[:_CABECERA])
    pide = {c.decode() for c in re.findall(rb'"([a-z0-9_]{1,40})"', m[1])} if m else set()
    return sorted(pide - _suelto("_xeiron_formato_panel", "common", "xeiron_formato.py").CARACTERISTICAS_SOPORTADAS) if pide else []


def cabida(tipo: str, nombre: str, nbytes: int, vram_mb: float | None) -> dict:
    """{estado: si|justo|no|nose, ...} contando con la tarjeta vacía, no con lo que haya abierto ahora."""
    if not vram_mb:
        return {"estado": "nose"}
    tam = nbytes / 2 ** 20
    if tipo == "llm":
        try:
            datos = json.loads(MEMORIA.read_text(encoding="utf-8")).get(nombre)
        except (OSError, ValueError):
            datos = None
        if isinstance(datos, dict):
            pf = _perfiles()
            # ~300 MiB los ocupa siempre el sistema en una tarjeta sin pantalla
            p = pf.planificar(pf.Capacidades(model_id=nombre, **datos), {}, vram_mb - 300.0)
            estado = "no" if not p.cabe else "justo" if p.ctx < 32768 or (datos.get("borrador") and not p.borrador) else "si"
            return {"estado": estado, "ctx": p.ctx, "vision": p.vision != "off", "borrador": p.borrador, "medido": True}
        necesita = tam + 2500.0                  # contexto y grafos, a ojo: modelo que esta versión no conoce
    else:
        necesita = tam + 2000.0                  # activaciones; el resto del flujo (VAE, codificador) puede ir por turnos
    return {"estado": "si" if necesita <= 0.9 * vram_mb else "justo" if necesita <= vram_mb else "no", "medido": False}


# ── Estado en disco ────────────────────────────────────────────────────────

def _en_disco() -> dict:
    """nombre -> (bytes, ruta) de cada .xeiron que ve el servidor (una subcarpeta de models-export)."""
    res = {}
    for f in MODELOS.glob("*/*.xeiron"):
        try:
            res.setdefault(f.name, []).append((f.stat().st_size, f))
        except OSError:
            pass
    return res


def _destino(repo: str, nombre: str) -> Path:
    return MODELOS / CARPETAS.get(repo, repo) / nombre


def _parcial(destino: Path, sha: str) -> Path:
    return destino.with_name(f".{destino.name}.{sha[:12]}.part")


def _tam(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


def _libre() -> int:
    p = MODELOS
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def estado() -> dict:
    with _CERROJO:
        return dict(_actual)


def lista(vram_mb: float | None, refrescar: bool = False) -> dict:
    disco, repos = _en_disco(), []
    for r in publicados(refrescar):
        filas = []
        for f in r["ficheros"]:
            locales = disco.get(f["nombre"])
            filas.append({"nombre": f["nombre"], "bytes": f["bytes"], "sha256": f["sha256"],
                          "local": None if not locales else "igual" if any(b == f["bytes"] for b, _ in locales) else "otra",
                          "firma": firmas.autenticidad.estado(next((p for b, p in locales if b == f["bytes"]), locales[0][1])) if locales else None,
                          "a_medias": _tam(_parcial(_destino(r["repo"], f["nombre"]), f["sha256"])),
                          "cabida": cabida(r["tipo"], f["nombre"], f["bytes"], vram_mb)})
        repos.append({**{k: r[k] for k in ("repo", "tipo", "licencia", "url")}, "ficheros": filas})
    return {"repos": repos, "vram_mb": vram_mb, "carpeta": str(MODELOS), "disco_libre": _libre(), "descarga": estado()}


# ── Descargar ──────────────────────────────────────────────────────────────

def _buscar(repo, nombre) -> tuple[dict, dict]:
    for r in publicados():
        if r["repo"] == repo:
            for f in r["ficheros"]:
                if f["nombre"] == nombre:
                    return r, f
    raise ErrorDescarga("ese fichero no está entre los modelos publicados de XEIRON")


def _copiar(url: str, parcial: Path, total: int, h, avisa) -> None:
    """Añade a `parcial` lo que falte y lo suma a `h`. Si se corta la red, reintenta por donde iba."""
    tengo, fallos = _tam(parcial), 0
    with open(parcial, "ab", buffering=0) as salida:
        while tengo < total:
            try:
                r = _abrir(url, {"Range": f"bytes={tengo}-"} if tengo else None, 60.0)
                with r:
                    if tengo and r.status != 206:
                        raise ErrorDescarga("el servidor no permite continuar la descarga: descártala y empieza de nuevo")
                    while trozo := r.read(_TROZO):
                        if _parar.is_set():
                            raise _Cancelada
                        if tengo + len(trozo) > total:
                            raise ErrorDescarga("han llegado más datos de los anunciados")
                        try:
                            vista = memoryview(trozo)
                            while vista:                       # sin búfer: write puede escribir solo una parte
                                vista = vista[salida.write(vista):]
                        except OSError as e:
                            raise ErrorDescarga(f"no se pudo escribir en el disco: {e}") from None
                        h.update(trozo)
                        tengo, fallos = tengo + len(trozo), 0
                        avisa(tengo)
                motivo = "conexión cortada"
            except (ErrorDescarga, _Cancelada):
                raise
            except HTTPError as e:
                if e.code in (401, 403, 404, 410, 416):
                    raise ErrorDescarga(f"Hugging Face respondió {e.code}") from None
                motivo = f"HTTP {e.code}"
            except Exception as e:                             # red: URLError, corte a medias, tiempo agotado...
                motivo = str(e) or type(e).__name__
            if tengo < total:
                fallos += 1
                if fallos >= _INTENTOS:
                    raise ErrorDescarga(f"la conexión falla una y otra vez ({motivo}); lo bajado se conserva")
                if _parar.wait(_ESPERA_S * fallos):
                    raise _Cancelada


def _sumar(p: Path):
    """SHA-256 de lo que ya hay en disco (para continuar una descarga a medias)."""
    h = hashlib.sha256()
    if p.exists():
        with open(p, "rb") as f:
            while trozo := f.read(8 * _TROZO):
                if _parar.is_set():
                    raise _Cancelada
                h.update(trozo)
    return h


def _poner(**campos) -> None:
    with _CERROJO:
        _actual.update(campos)


def _trabajo(url: str, destino: Path, f: dict, al_terminar) -> None:
    parcial = _parcial(destino, f["sha256"])
    marcas = [(time.time(), _tam(parcial))]
    revisado = False

    def avisa(n):
        nonlocal revisado
        if not revisado and n >= min(_CABECERA, f["bytes"]):
            revisado = True
            with open(parcial, "rb") as p:
                falta = _le_falta(p.read(_CABECERA))
            if falta:                            # mejor ahora que después de bajar 14 GB
                raise _MotorAntiguo(f"este modelo necesita una versión más nueva de XEIRON (le falta: {', '.join(falta)}): "
                                    "actualiza XEIRON y vuelve a descargarlo")
        ahora = time.time()
        if ahora - marcas[-1][0] >= 1.0:
            marcas.append((ahora, n))
            del marcas[:-15]                     # velocidad de los últimos segundos, no la media desde el principio
            t0, n0 = marcas[0]
            _poner(hecho=n, bytes_s=max(0.0, (n - n0) / (ahora - t0)))

    try:
        destino.parent.mkdir(parents=True, exist_ok=True)
        if _tam(parcial) > f["bytes"]:
            parcial.unlink()
        if _tam(parcial):
            _poner(fase="revisando")
        h = _sumar(parcial)
        _poner(fase="bajando")
        _copiar(url, parcial, f["bytes"], h, avisa)
        _poner(fase="comprobando", hecho=f["bytes"], bytes_s=0.0)
        if h.hexdigest() != f["sha256"]:
            parcial.unlink(missing_ok=True)
            raise ErrorDescarga("el SHA-256 no coincide: el fichero llegó dañado y se ha borrado; vuelve a descargarlo")
        if destino.exists():
            raise ErrorDescarga(f"ya existe {destino.name} y no se sustituye")
        os.rename(parcial, destino)              # en Windows falla si el destino existe: nunca pisa nada
        _poner(fase="lista", en_curso=False)
        if al_terminar:
            try:
                al_terminar()
            except Exception:                    # servidor apagado: verá el modelo cuando arranque
                pass
    except _Cancelada:
        _poner(fase="pausada", en_curso=False, hecho=_tam(parcial), bytes_s=0.0)
    except Exception as e:
        if isinstance(e, _MotorAntiguo):
            parcial.unlink(missing_ok=True)
        _poner(fase="error", en_curso=False, error=str(e), hecho=_tam(parcial), bytes_s=0.0)


def descargar(datos: dict, al_terminar=None) -> dict:
    r, f = _buscar(datos.get("repo"), datos.get("nombre"))
    with _CERROJO:
        if _actual.get("en_curso"):
            raise ErrorDescarga(f"ya se está descargando {_actual['nombre']}: espera a que termine")
        if f["nombre"] in _en_disco():
            raise ErrorDescarga(f"ya tienes un fichero llamado {f['nombre']}: no se sustituye")
        destino = _destino(r["repo"], f["nombre"])
        falta = f["bytes"] - _tam(_parcial(destino, f["sha256"]))
        libre = _libre()
        if falta + MARGEN_DISCO > libre:
            raise ErrorDescarga(f"no hay sitio en el disco: hacen falta {(falta + MARGEN_DISCO) / 1e9:.1f} GB y quedan {libre / 1e9:.1f} GB")
        _parar.clear()
        _actual.clear()
        _actual.update(repo=r["repo"], nombre=f["nombre"], total=f["bytes"], hecho=f["bytes"] - falta, bytes_s=0.0,
                       fase="bajando", en_curso=True, error="", carpeta=str(destino.parent))
        url = f"{WEB}/{CUENTA}/{r['repo']}/resolve/{quote(r['revision'], safe='')}/{quote(f['nombre'])}"
        threading.Thread(target=_trabajo, args=(url, destino, f, al_terminar), daemon=True, name="descarga-modelo").start()
    return estado()


def pausar(_datos: dict | None = None) -> dict:
    _parar.set()
    return {"ok": True}


def descartar(datos: dict) -> dict:
    """Borra lo descargado a medias de un modelo (nunca un modelo completo)."""
    r, f = _buscar(datos.get("repo"), datos.get("nombre"))
    with _CERROJO:
        if _actual.get("en_curso") and _actual.get("nombre") == f["nombre"]:
            raise ErrorDescarga("páusala antes de descartarla")
        _parcial(_destino(r["repo"], f["nombre"]), f["sha256"]).unlink(missing_ok=True)
        if _actual.get("nombre") == f["nombre"]:
            _actual.clear()
    return {"ok": True}


def _validar_model_id(datos: dict) -> str:
    model_id = datos.get("model_id")
    if not isinstance(model_id, str) or ".." in model_id or not re.fullmatch(r"[A-Za-z0-9._-]+", model_id):
        raise ErrorDescarga(f"model_id no válido: {model_id!r}")
    return model_id


def _ficheros_del_modelo(model_id: str) -> list[Path]:
    base = MODELOS.resolve()
    for p in MODELOS.glob("*/*.xeiron"):
        if p.name != model_id + ".xeiron" or not p.is_file():
            continue
        ficheros = [p]
        for q in p.parent.iterdir():
            if q.is_file() and q.name.startswith(model_id + ".xeiron."):
                ficheros.append(q)
        for q in ficheros:
            if not q.resolve().is_relative_to(base):
                raise ErrorDescarga(f"el fichero {q.name} está fuera de la carpeta de modelos")
        return sorted(ficheros, key=lambda q: q.name)
    raise ErrorDescarga(f"no se encontró el modelo {model_id}")


def borrar_previa(datos: dict) -> dict:
    ficheros = _ficheros_del_modelo(_validar_model_id(datos))
    lista = [{"nombre": p.name, "bytes": p.stat().st_size} for p in ficheros]
    return {"ficheros": lista, "total": sum(f["bytes"] for f in lista), "carpeta": str(ficheros[0].parent)}


def borrar(datos: dict, cargados: set, al_acabar) -> dict:
    model_id = _validar_model_id(datos)
    if model_id in cargados:
        raise ErrorDescarga(f"el modelo {model_id} está cargado: no se puede borrar")
    ficheros = _ficheros_del_modelo(model_id)
    nombres = [p.name for p in ficheros]
    if sorted(datos.get("ficheros") or []) != sorted(nombres):
        raise ErrorDescarga("la lista de ficheros no coincide con los que hay en disco")
    borrados = []
    for p in ficheros:
        try:
            p.unlink()
        except OSError as e:
            raise ErrorDescarga(f"no se pudo borrar {p.name}: {e}") from e
        borrados.append(p.name)
    if al_acabar is not None:
        try:
            al_acabar()
        except Exception:
            pass
    return {"ok": True, "borrados": borrados}
