# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# -*- coding: utf-8 -*-
"""
Benchmark del panel: mide un modelo de lenguaje siempre en las mismas condiciones, para poder comparar tarjetas.

Rápida: sin borrador y con borrador, con 32K de contexto llenos. Completa: además 64K y visión. Cada prueba carga el modelo
con su contexto exacto, calienta y repite con textos distintos pero fijos (iguales para todo el mundo). Los tiempos los pone
el servidor. Lo que no cabe en la tarjeta se anota y se sigue. Al acabar se deja cargado lo que hubiera antes.

Cada resultado es un JSON en logs/benchmark/. Solo sale del equipo si el usuario pulsa «Enviar reporte», y entonces se
manda exactamente la parte «reporte» del fichero, que el panel enseña antes, y el nombre que quiera poner.
Si cambian los textos o la forma de medir, hay que subir ESQUEMA: los resultados dejarían de ser comparables.
"""
from __future__ import annotations

import base64
import json
import os
import platform
import re
import statistics
import struct
import threading
import time
import uuid
import zlib
from datetime import datetime, timezone
from pathlib import Path
from urllib import request as urlrequest
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit

from mcp_server import descargas, equipo

ESQUEMA = "xeiron-benchmark/1"
RAIZ = Path(__file__).resolve().parent.parent
CARPETA = RAIZ / "logs" / "benchmark"
TOKENS, MIN_TOKENS = 256, 64
VARIACION_MAX = 10.0            # % entre la repetición más lenta y la más rápida; por encima no es de fiar
VARIACION_MAX_ANCHA = 25.0      # al escribir con borrador (cambia con los aciertos de cada texto) y al leer la imagen (dura un segundo)
K32, K64 = 32768, 65536

# clave: (contexto, borrador, visión, repeticiones)
PRUEBAS = {
    "base_32k": (K32, False, False, 3), "borrador_32k": (K32, True, False, 3),
    "base_64k": (K64, False, False, 2), "borrador_64k": (K64, True, False, 2),
    "vision_32k": (K32, False, True, 2), "borrador_vision_32k": (K32, True, True, 2),
}
TIPOS = {"rapida": ("base_32k", "borrador_32k"), "completa": tuple(PRUEBAS)}

PIDE_TEXTO = "\n\nDeja a un lado el cuaderno. Explica con detalle, en varios párrafos y sin listas, cómo se forma un río desde la montaña hasta el mar."
PIDE_CODIGO = ("\n\nDeja a un lado el cuaderno. Escribe en Python una clase Inventario con métodos para añadir, quitar, buscar y listar "
               "productos, con comentarios y un ejemplo de uso completo. Solo el código.")
PIDE_IMAGEN = "\n\nDeja a un lado el cuaderno. Describe la imagen con detalle, en varios párrafos: formas, colores y posiciones."

_CERROJO = threading.Lock()
_FICHEROS = threading.Lock()
_actual: dict = {}
_parar = threading.Event()


class ErrorBenchmark(ValueError):
    pass


class _SinServidor(ErrorBenchmark):
    """El servidor no contesta: no tiene sentido seguir con las demás pruebas."""


class _Cancelado(Exception):
    pass


# ── Textos e imágenes fijos ────────────────────────────────────────────────

_QUIEN = ("La molinera", "El cartero", "Una vecina", "El herrero", "La maestra", "Un pastor", "El farero", "La boticaria", "Un aprendiz", "La alcaldesa")
_HACE = ("apuntó", "recogió", "midió", "vendió", "reparó", "encontró", "pesó", "cambió", "guardó", "contó")
_QUE = ("sacos de harina", "cartas sin abrir", "tablones de roble", "faroles de cobre", "cestas de manzanas", "rollos de cuerda",
        "tarros de miel", "libros prestados", "ruedas de carro", "mantas de lana", "campanas pequeñas")
_DONDE = ("junto al puente", "en la plaza", "detrás del molino", "a la entrada del bosque", "en el almacén del puerto", "bajo los soportales",
          "camino de la ermita", "en el patio de la escuela")
_CUANDO = ("antes de que saliera el sol", "cuando empezó a llover", "después de comer", "mientras sonaban las campanas", "al caer la tarde",
           "con la primera helada", "en pleno mercado")
_FIN = ("Nadie preguntó por el resto.", "Quedó anotado en rojo.", "Al día siguiente faltaba una parte.", "El precio fue justo.",
        "Hubo que repetir la cuenta.", "Se lo contó a todo el pueblo.")


def _azar(semilla: int):
    """Números repetibles en cualquier versión de Python: los textos tienen que ser iguales para todo el mundo."""
    x = semilla * 7919 + 17
    while True:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        yield x >> 8


def documento(caracteres: int, semilla: int) -> str:
    """Cuaderno de anotaciones variadas (no repetidas) de esa longitud. Cada semilla empieza distinto."""
    r = _azar(semilla)
    partes, largo, n = [f"Cuaderno número {semilla} del archivo del valle.\n"], 0, 0
    while largo < caracteres:
        n += 1
        t = (f"Nota {n}. {_QUIEN[next(r) % len(_QUIEN)]} {_HACE[next(r) % len(_HACE)]} {next(r) % 890 + 10} {_QUE[next(r) % len(_QUE)]} "
             f"{_DONDE[next(r) % len(_DONDE)]} {_CUANDO[next(r) % len(_CUANDO)]}. {_FIN[next(r) % len(_FIN)]}\n")
        partes.append(t)
        largo += len(t)
    return "".join(partes)


def imagen(semilla: int, ancho: int = 1024, alto: int = 768) -> bytes:
    """PNG con un paisaje sencillo. Una por repetición: el servidor recuerda las ya vistas y la segunda saldría gratis."""
    r = _azar(semilla)
    sx, sy, base = 150 + next(r) % 700, 110 + next(r) % 120, 430 + next(r) % 80
    casa, techo = 120 + next(r) % 640, bytes((150 + next(r) % 100, 40 + next(r) % 60, 40))
    filas = []
    for y in range(alto):
        fila = bytearray(bytes((110 + y // 8, 160 + y // 10, 235)) * ancho if y < base else bytes((60, 150 - (y - base) // 5, 70)) * ancho)
        if abs(y - sy) < 60:                                             # sol
            m = int((3600 - (y - sy) ** 2) ** 0.5)
            fila[3 * (sx - m):3 * (sx + m)] = bytes((250, 215, 70)) * (2 * m)
        if base - 90 <= y < base + 60:                                   # casa y puerta
            fila[3 * casa:3 * (casa + 200)] = bytes((235, 225, 200)) * 200
            if y > base - 20:
                fila[3 * (casa + 80):3 * (casa + 120)] = bytes((110, 70, 40)) * 40
        elif base - 170 <= y < base - 90:                                # tejado
            m = (y - base + 170) * 120 // 80
            fila[3 * (casa + 100 - m):3 * (casa + 100 + m)] = techo * (2 * m)
        filas.append(b"\0" + bytes(fila))

    def trozo(tipo: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + tipo + d + struct.pack(">I", zlib.crc32(tipo + d))
    return (b"\x89PNG\r\n\x1a\n" + trozo(b"IHDR", struct.pack(">IIBBBBB", ancho, alto, 8, 2, 0, 0, 0))
            + trozo(b"IDAT", zlib.compress(b"".join(filas), 6)) + trozo(b"IEND", b""))


# ── Servidor ───────────────────────────────────────────────────────────────

def _pide(ruta: str, cuerpo: dict | None = None, segundos: float = 15.0) -> dict:
    """Llama al servidor. Una consulta sin cuerpo se repite una vez: que se pierda una no debe tirar minutos de medida."""
    try:
        return _pide_una(ruta, cuerpo, segundos)
    except _SinServidor:
        if cuerpo is not None:                    # una orden puede haberse cumplido: no se repite
            raise
    return _pide_una(ruta, None, segundos)


def _pide_una(ruta: str, cuerpo: dict | None, segundos: float) -> dict:
    cab = {"Content-Type": "application/json"}
    if os.environ.get("XEIRON_API_KEY"):
        cab["Authorization"] = f"Bearer {os.environ['XEIRON_API_KEY']}"
    url = os.environ.get("XEIRON_SERVER_URL", "http://127.0.0.1:8080").rstrip("/") + ruta
    try:
        with urlrequest.urlopen(urlrequest.Request(url, headers=cab, data=json.dumps(cuerpo).encode() if cuerpo is not None else None),
                                timeout=segundos) as r:
            return json.loads(r.read().decode("utf-8"))
    except HTTPError as e:
        texto = e.read().decode("utf-8", "replace")
        try:
            texto = str(json.loads(texto).get("detail") or texto)
        except (ValueError, AttributeError):
            pass
        raise ErrorBenchmark(texto[:400]) from None
    except (URLError, OSError, ValueError) as e:
        raise _SinServidor(f"el servidor no responde: {e}") from None


def _seguir() -> None:
    if _parar.is_set():
        raise _Cancelado


def resumir(valores: list) -> dict | None:
    v = [x for x in valores if x and x > 0]
    if not v:
        return None
    m = statistics.median(v)
    return {"mediana": round(m, 1), "min": round(min(v), 1), "max": round(max(v), 1), "n": len(v),
            "variacion": round(100 * (max(v) - min(v)) / m, 1)}


def _inestable(p: dict) -> bool:
    """Alguna medida de la prueba varía entre repeticiones más de lo normal. La lectura no depende del borrador."""
    return any(isinstance(v, dict) and v.get("variacion", 0) > (VARIACION_MAX_ANCHA if k == "imagen_ms" or p.get("borrador") and k != "lectura" else VARIACION_MAX)
               for k, v in p.items())


def _hay_ajenas(m: "_Medidor", inicio: float) -> bool:
    """¿Ha atendido el servidor a alguien más desde `inicio`? Las peticiones propias que fallaron no cuentan."""
    otras = [s for s in _pide("/xeiron/telemetry/history").get("sessions") or []
             if s.get("request_id") not in m.propias and (s.get("t") or 0) >= inicio]
    con_error = sum(s.get("finish_reason") == "error" for s in otras)
    return len(otras) - con_error > 0 or con_error > m.fallidas


class _Medidor:
    def __init__(self, modelo: str):
        self.modelo, self.propias, self.fallidas, self.hechas = modelo, set(), 0, 0
        self.car_token = 3.0                      # caracteres por token; se corrige con la primera respuesta

    def paso(self) -> None:
        self.hechas += 1
        with _CERROJO:
            _actual.update(hechas=self.hechas)

    def pedir(self, texto: str, png: bytes | None = None) -> dict:
        """Una petición; devuelve lo que el servidor ha medido de ella."""
        _seguir()
        contenido = texto if png is None else [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}, {"type": "text", "text": texto}]
        try:
            r = _pide("/v1/chat/completions", {"model": self.modelo, "messages": [{"role": "user", "content": contenido}], "max_tokens": TOKENS,
                                               "temperature": 0, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}, 900.0)
        except ErrorBenchmark as e:
            if "context_length_exceeded" not in str(e):
                self.fallidas += 1                # el servidor también la archiva, pero no dice con qué identificador
            raise
        for _ in range(30):                       # el servidor la archiva justo después de contestar
            s = next((s for s in _pide("/xeiron/telemetry/history").get("sessions") or [] if s.get("request_id") == r.get("id")), None)
            if s:
                self.propias.add(s["request_id"])
                return s
            time.sleep(0.1)
        raise ErrorBenchmark("el servidor no ha dado la medida de la petición")

    def lleno(self, objetivo: int, semilla: int, pregunta: str, png: bytes | None = None) -> dict:
        """Como pedir(), con el contexto lleno hasta `objetivo` tokens. Si se pasa, recorta y repite."""
        for _ in range(4):
            texto = documento(int(objetivo * self.car_token), semilla) + pregunta
            try:
                s = self.pedir(texto, png)
            except ErrorBenchmark as e:
                if "context_length_exceeded" not in str(e):
                    raise
                self.car_token *= 0.97
                continue
            self.paso()
            return s
        raise ErrorBenchmark("no se ha podido llenar el contexto")


def _velocidad(sesiones: list) -> dict | None:
    return resumir([s["tok_per_sec"] for s in sesiones if s["generated_tokens"] >= MIN_TOKENS])


def _peticiones(borrador: bool, vision: bool) -> int:
    return 1 + borrador                           # texto + código, o imagen + texto de después


def _probar(m: _Medidor, clave: str) -> dict:
    """Una prueba con el modelo ya cargado."""
    ctx, borrador, vision, reps = PRUEBAS[clave]
    s = m.pedir(documento(6000, 900) + PIDE_TEXTO)                      # calentamiento: compila grafos y sube los relojes
    m.car_token = (6000 + len(PIDE_TEXTO)) / max(1, s["prompt_tokens"])
    m.pedir(PIDE_CODIGO.strip(), imagen(900) if vision else None)
    m.paso()
    objetivo = int((ctx - TOKENS - 256 - (1400 if vision else 0)) * 0.985)
    lectura, texto, codigo, imagenes, todas, reutilizado = [], [], [], [], [], False

    def vuelta(i: int) -> None:
        nonlocal reutilizado
        primera = m.lleno(objetivo, i, PIDE_IMAGEN if vision else PIDE_TEXTO, imagen(i) if vision else None)
        texto.append(primera)
        todas.append(primera)
        if (primera.get("reused_tokens") or 0) > primera["prompt_tokens"] * 0.05:
            reutilizado = True                    # la caché se ha ahorrado parte de la lectura: esa medida no vale
        elif not vision:
            lectura.append(primera["prefill_tok_s"])
        if vision:
            imagenes.append(primera.get("vision_ms"))
        if borrador:
            otra = m.lleno(objetivo, i, PIDE_TEXTO if vision else PIDE_CODIGO)
            codigo.append(otra)
            todas.append(otra)

    for i in range(1, reps + 1):
        vuelta(i)
    v = _velocidad(texto)
    if reps < 3 and v and v["variacion"] > VARIACION_MAX:                # con dos no se sabe cuál es la mala
        with _CERROJO:
            _actual["total"] += _peticiones(borrador, vision)
        vuelta(reps + 1)
    v = _velocidad(texto)
    if v is None:
        raise ErrorBenchmark("el modelo ha contestado demasiado corto para medirlo")
    res = {"tokens_prompt": round(statistics.median(s["prompt_tokens"] for s in todas)),
           "vram_mb": round(max(s.get("vram_peak_mb") or 0 for s in todas)) or None}
    if vision:
        res.update(con_imagen=v, imagen_ms=resumir(imagenes))
        if borrador:
            res["tras_imagen"] = _velocidad(codigo)                      # ¿vuelve el borrador a su sitio después de la imagen?
    else:
        res.update(lectura=resumir(lectura), texto=v)
        if borrador:
            res["codigo"] = _velocidad(codigo)
    return res


def _cabe(modelo: str, clave: str) -> tuple[str, str]:
    """("ok" | "no_admite" | "no_cabe", explicación), según la cuenta que hace el propio servidor."""
    ctx, borrador, vision, _ = PRUEBAS[clave]
    p = _pide(f"/xeiron/plan/{quote(modelo, safe='')}", {"perfil": "auto", "ajustes": {
        "ctx": ctx, "vision": "demanda" if vision else "off", "borrador": "si" if borrador else "no"}})
    detalle = " ".join(p.get("avisos") or [])
    if bool(p.get("borrador")) != borrador or (p.get("vision") != "off") != vision or p.get("ctx") != ctx:
        return "no_admite", detalle
    return ("ok" if p.get("cabe") else "no_cabe"), detalle


def _cargar(modelo: str, clave: str) -> dict:
    ctx, borrador, vision, _ = PRUEBAS[clave]
    return _pide("/xeiron/load", {"model_id": modelo, "profile": "auto", "ctx": ctx, "vision": "demanda" if vision else "off",
                                  "draft": "si" if borrador else "no"}, 900.0)


def _dejar_como_estaba(antes: list, modelo: str) -> None:
    with _CERROJO:
        _actual.update(fase="restaurando")
    try:
        for m in _pide("/xeiron/telemetry").get("models") or []:
            if m["model_id"] not in [a["model_id"] for a in antes]:
                _pide("/xeiron/unload", {"model_id": m["model_id"]}, 120.0)
        for a in antes:
            _pide("/xeiron/load", {"model_id": a["model_id"], **{k: a[c] for k, c in (("variant", "variant"), ("vision", "vision"), ("ctx", "ctx"))
                                                                 if a.get(c)}}, 900.0)
    except ErrorBenchmark:
        pass                                      # el resultado ya está medido; el panel enseña qué hay cargado


# ── La prueba ──────────────────────────────────────────────────────────────

def _version() -> str:
    """Versión del proyecto y commit, leídos de los ficheros (quien lo baja en un zip no tiene git)."""
    def lee(p: Path) -> str:
        try:
            return p.read_text(encoding="utf-8").strip()
        except OSError:
            return ""
    v = re.search(r'^version\s*=\s*"([^"]+)"', lee(RAIZ / "pyproject.toml"), re.M)
    cabeza = lee(RAIZ / ".git" / "HEAD")
    commit = cabeza
    if cabeza.startswith("ref: "):                # la rama, en su fichero o, si git la ha empaquetado, en packed-refs
        rama = cabeza[5:]
        commit = lee(RAIZ / ".git" / rama) or next((l.split()[0] for l in lee(RAIZ / ".git" / "packed-refs").splitlines() if l.endswith(" " + rama)), "")
    return " ".join(x for x in (v.group(1) if v else "", commit[:7]) if x)


def _equipo(tel: dict) -> dict:
    """Lo que explica diferencias de velocidad. Nada que identifique al usuario ni a su equipo (nombre, usuario, números de serie)."""
    gpu = tel.get("gpu") or {}
    # recién medido: en reposo la tarjeta baja la velocidad del PCIe y la temperatura no diría nada
    ahora = next((g for g in equipo.gpus() if g["nombre"] == gpu.get("name")), {})
    ajena = (gpu.get("vram_used_mb") or 0) - sum(m.get("vram_mb") or 0 for m in tel.get("models") or [])
    pcie = ahora.get("pcie") or [None, None]
    return {"gpu": str(gpu.get("name") or ""), "vram_gb": round((gpu.get("vram_total_mb") or 0) / 1024, 1),
            "vram_otros_gb": round(max(0.0, ajena) / 1024, 1), "limite_w": gpu.get("power_limit_w"), "gpu_temp": ahora.get("temp"),
            "pcie": f"{pcie[0]}.0 x{pcie[1]}" if all(pcie) else "", **equipo.procesador(), "driver": equipo.driver(), "so": f"{platform.system()} {platform.release()}"}


def _trabajo(info: dict, tipo: str, tel: dict) -> None:
    modelo, gpu = info["model_id"], tel.get("gpu") or {}
    antes, inicio = list(tel.get("models") or []), time.time()
    m, pruebas, detalles, error = _Medidor(modelo), [], {}, None
    try:
        for a in antes:                           # la cuenta de memoria del servidor es para un solo modelo
            if a["model_id"] != modelo:
                _pide("/xeiron/unload", {"model_id": a["model_id"]}, 120.0)
        for clave in TIPOS[tipo]:
            _seguir()
            ctx, borrador, vision, reps = PRUEBAS[clave]
            pasos = 2 + reps * _peticiones(borrador, vision)
            p = {"prueba": clave, "ctx": ctx, "borrador": borrador, "vision": vision}
            with _CERROJO:
                _actual.update(prueba=clave, fase="cargando")
            previo, fin = m.hechas, None
            try:
                p["estado"], detalle = _cabe(modelo, clave)
                if p["estado"] == "ok":
                    p["variante"] = _cargar(modelo, clave).get("variant") or ""
                    m.paso()
                    with _CERROJO:
                        _actual.update(fase="midiendo")
                    p.update(_probar(m, clave))
            except _SinServidor:
                raise
            except ErrorBenchmark as e:
                p["estado"], detalle = "error", str(e)
            if detalle:
                detalles[clave] = detalle         # solo en el fichero local: puede llevar rutas del equipo
            pruebas.append(p)
            if p["estado"] != "ok":
                m.hechas = previo + pasos
            with _CERROJO:
                _actual.update(hechas=m.hechas, pruebas=[{k: x[k] for k in ("prueba", "estado")} for x in pruebas])
        if not any(p["estado"] == "ok" for p in pruebas):
            raise ErrorBenchmark("no se ha podido medir nada: " + (" ".join(dict.fromkeys(detalles.values())) or "ninguna prueba cabe en la tarjeta"))
        avisos = []
        if _hay_ajenas(m, inicio):
            avisos.append("Otro programa ha usado el servidor durante la prueba: repítela.")
        if (gpu.get("gpu_utilization") or 0) >= 15:
            avisos.append("La tarjeta ya estaba trabajando antes de empezar: cierra lo que la use y repite.")
        if any(_inestable(p) for p in pruebas):
            avisos.append("Las repeticiones salen muy distintas entre sí: toma el resultado como orientativo.")
        reporte = {"esquema": ESQUEMA, "id": uuid.uuid4().hex, "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "tipo": tipo, "xeiron": _version(),
                   "modelo": {"id": modelo, "sha256": str(info.get("sha256") or ""), "gb": info.get("file_size_gb")},
                   "equipo": _equipo(tel), "pruebas": pruebas, "fiable": not avisos, "avisos": avisos}
        _escribir({"reporte": reporte, "detalles": detalles, "enviado": None})
        with _CERROJO:
            _actual.update(resultado=reporte["id"])
        fin = "lista"
    except _Cancelado:
        fin = "cancelada"
    except Exception as e:
        fin, error = "error", str(e)
    _dejar_como_estaba(antes, modelo)
    with _CERROJO:
        _actual.update(en_curso=False, fase=fin, error=error or "")


def modelos() -> list:
    """Los de lenguaje que conoce el servidor."""
    return [m for m in _pide("/xeiron/models").get("models") or [] if m.get("type") == "llm"]


def probar(datos: dict) -> dict:
    tipo = str(datos.get("tipo") or "rapida")
    if tipo not in TIPOS:
        raise ErrorBenchmark("tipo de prueba desconocido")
    if descargas.estado().get("en_curso"):
        raise ErrorBenchmark("hay una descarga en marcha: espera a que termine para que no falsee la medida")
    info = next((m for m in modelos() if m["model_id"] == datos.get("modelo")), None)
    if info is None:
        raise ErrorBenchmark("elige un modelo de lenguaje de la lista")
    tel = _pide("/xeiron/telemetry")
    if (tel.get("inference") or {}).get("active") or sum((tel.get("queued") or {}).values()):
        raise ErrorBenchmark("el modelo está contestando a alguien: espera a que termine")
    with _CERROJO:
        if _actual.get("en_curso"):
            raise ErrorBenchmark("ya hay una prueba en marcha")
        _parar.clear()
        _actual.clear()
        _actual.update(en_curso=True, fase="cargando", tipo=tipo, modelo=info["model_id"], prueba=TIPOS[tipo][0], pruebas=[], hechas=0,
                       total=sum(2 + PRUEBAS[c][3] * _peticiones(*PRUEBAS[c][1:3]) for c in TIPOS[tipo]), error="", resultado=None, desde=time.time())
    threading.Thread(target=_trabajo, args=(info, tipo, tel), daemon=True, name="benchmark").start()
    return estado()


def cancelar(_datos: dict | None = None) -> dict:
    _parar.set()
    with _CERROJO:
        if _actual.get("en_curso"):
            _actual.update(cancelando=True)
    return {"ok": True}


def estado() -> dict:
    with _CERROJO:
        return dict(_actual)


# ── Resultados guardados y envío ───────────────────────────────────────────

def _fichero(id_: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", str(id_ or "")):
        raise ErrorBenchmark("reporte desconocido")
    p = next(iter(CARPETA.glob(f"*_{id_}.json")), None)
    if p is None:
        raise ErrorBenchmark("reporte desconocido")
    return p


def _escribir(d: dict) -> Path:
    r = d["reporte"]
    CARPETA.mkdir(parents=True, exist_ok=True)
    p = CARPETA / f"{r['fecha'][:10]}_{re.sub(r'[^A-Za-z0-9._-]', '_', r['modelo']['id'])[:80]}_{r['id']}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


def leer(id_: str) -> dict:
    p = _fichero(id_)
    return dict(json.loads(p.read_text(encoding="utf-8")), fichero=str(p))


def resultados(maximo: int = 50) -> list:
    res = []
    for p in CARPETA.glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            res.append({"reporte": d["reporte"], "detalles": d.get("detalles") or {}, "enviado": d.get("enviado"), "fichero": str(p)})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(res, key=lambda d: d["reporte"].get("fecha", ""), reverse=True)[:maximo]


def borrar(datos: dict) -> dict:
    with _FICHEROS:
        _fichero(datos.get("id")).unlink()
    return {"ok": True}


def destino() -> str:
    return os.environ.get("PANEL_BENCHMARK_URL", "").strip()


def enviar(datos: dict) -> dict:
    """Manda UN reporte, solo cuando el usuario lo confirma en el panel. Se envía `reporte` tal cual y el nombre elegido."""
    url = destino()
    if not url:
        raise ErrorBenchmark("el envío de reportes no está configurado")
    if urlsplit(url).scheme != "https" and urlsplit(url).hostname not in ("127.0.0.1", "localhost"):
        raise ErrorBenchmark("la dirección de envío tiene que empezar por https")
    nombre = " ".join(str(datos.get("nombre") or "").split())[:40]
    with _FICHEROS:                               # dos clics seguidos no lo mandan dos veces
        d = leer(datos.get("id"))
        d.pop("fichero")
        if d.get("enviado"):
            raise ErrorBenchmark("ese reporte ya está enviado")
        cuerpo = json.dumps({"reporte": d["reporte"], "nombre": nombre}, ensure_ascii=False).encode("utf-8")
        try:                                      # Google contesta con una redirección: urllib la sigue sola
            with urlrequest.urlopen(urlrequest.Request(url, data=cuerpo, headers={"Content-Type": "application/json", "User-Agent": "xeiron-panel"}),
                                    timeout=40) as r:
                res = json.loads(r.read(65536).decode("utf-8"))
        except (URLError, OSError, ValueError) as e:
            raise ErrorBenchmark(f"no se ha podido enviar: {e}") from None
        if not isinstance(res, dict) or res.get("ok") is not True:
            raise ErrorBenchmark(f"no se ha aceptado el reporte: {str((res or {}).get('error') if isinstance(res, dict) else res)[:200]}")
        d["enviado"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _escribir(d)
    return {"ok": True}
