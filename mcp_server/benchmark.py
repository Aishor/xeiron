# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# -*- coding: utf-8 -*-
"""
Benchmark del panel: mide un modelo de lenguaje siempre en las mismas condiciones, para poder comparar tarjetas, y comprueba
que contesta bien, para saber si el fichero está entero.

Rápida: con 32K de contexto llenos (la salida cuenta dentro), sin borrador y con borrador, sin imagen y con imagen. Completa:
además 64K. Cada prueba carga el modelo con su contexto exacto, calienta y repite con textos distintos pero fijos (iguales para
todo el mundo): 2.048 tokens de texto y 8.192 de JSON. Los tiempos los pone el servidor. Las preguntas con respuesta conocida
están en benchmark_textos.py y las corrige este programa. Lo que no cabe en la tarjeta se anota y se sigue. Al acabar se deja
cargado lo que hubiera antes. Mientras tanto, vivo() da lo que el modelo va escribiendo.
Pensado para añadir más adelante, sin hacer: con y sin audio, y con y sin generar imagen.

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
import threading
import time
import uuid
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib import request as urlrequest
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit

from mcp_server import benchmark_textos as textos, descargas, equipo
from mcp_server.benchmark_textos import PIDE_IMAGEN, PIDE_JSON, PIDE_LADO, PIDE_TEXTO, documento, imagen

ESQUEMA = "xeiron-benchmark/2"
RAIZ = Path(__file__).resolve().parent.parent
CARPETA = RAIZ / "logs" / "benchmark"
SALIDA_TEXTO, SALIDA_JSON, MIN_TOKENS = 2048, 8192, 256
HOLGURA = 256                   # tokens libres al final del contexto: los que se reserva el borrador y lo que varía cada texto
VARIACION_MAX = 10.0            # % entre la repetición más lenta y la más rápida; por encima no es de fiar
VARIACION_MAX_ANCHA = 25.0      # al escribir con borrador (cambia con los aciertos de cada texto) y al leer la imagen (dura un segundo)
K32, K64 = 32768, 65536

# clave: (contexto, borrador, visión, repeticiones en la completa). La rápida hace una sola vuelta y con el JSON corto
PRUEBAS = {
    "base_32k": (K32, False, False, 3), "borrador_32k": (K32, True, False, 3),
    "base_64k": (K64, False, False, 2), "borrador_64k": (K64, True, False, 2),
    "vision_32k": (K32, False, True, 2), "borrador_vision_32k": (K32, True, True, 2),
}
TIPOS = {"rapida": ("base_32k", "borrador_32k", "vision_32k", "borrador_vision_32k"), "completa": tuple(PRUEBAS)}

_CERROJO = threading.Lock()
_FICHEROS = threading.Lock()
_actual: dict = {}
_vivo: list = []                 # una entrada por petición, con lo que el modelo ha escrito
VIVO_MAX = 40
_parar = threading.Event()


class ErrorBenchmark(ValueError):
    pass


class _SinServidor(ErrorBenchmark):
    """El servidor no contesta: no tiene sentido seguir con las demás pruebas."""


class _Cancelado(Exception):
    pass


# ── Servidor ───────────────────────────────────────────────────────────────

def _pide(ruta: str, cuerpo: dict | None = None, segundos: float = 15.0) -> dict:
    """Llama al servidor. Una consulta sin cuerpo se repite una vez: que se pierda una no debe tirar minutos de medida."""
    try:
        return _pide_una(ruta, cuerpo, segundos)
    except _SinServidor:
        if cuerpo is not None:                    # una orden puede haberse cumplido: no se repite
            raise
    return _pide_una(ruta, None, segundos)


def _abre(ruta: str, cuerpo: dict | None, segundos: float):
    cab = {"Content-Type": "application/json"}
    if os.environ.get("XEIRON_API_KEY"):
        cab["Authorization"] = f"Bearer {os.environ['XEIRON_API_KEY']}"
    url = os.environ.get("XEIRON_SERVER_URL", "http://127.0.0.1:8080").rstrip("/") + ruta
    try:
        return urlrequest.urlopen(urlrequest.Request(url, headers=cab, data=json.dumps(cuerpo).encode() if cuerpo is not None else None), timeout=segundos)
    except HTTPError as e:
        texto = e.read().decode("utf-8", "replace")
        try:
            texto = str(json.loads(texto).get("detail") or texto)
        except (ValueError, AttributeError):
            pass
        raise ErrorBenchmark(texto[:400]) from None
    except (HTTPException, OSError, ValueError) as e:
        raise _SinServidor(f"el servidor no responde: {e}") from None


def _pide_una(ruta: str, cuerpo: dict | None, segundos: float) -> dict:
    with _abre(ruta, cuerpo, segundos) as r:
        try:
            return json.loads(r.read().decode("utf-8"))
        except (HTTPException, OSError, ValueError) as e:
            raise _SinServidor(f"el servidor no responde: {e}") from None


def _pide_en_directo(cuerpo: dict, al_llegar) -> dict:
    """Petición con la respuesta a trozos. al_llegar(texto) recibe cada uno. Al cancelar corta la conexión y el servidor para."""
    res = {"id": None, "texto": "", "fin": None, "llamadas": []}
    partes = []
    with _abre("/v1/chat/completions", dict(cuerpo, stream=True), 900.0) as r:
        try:
            for linea in r:
                _seguir()
                if not linea.startswith(b"data:"):
                    continue
                dato = linea[5:].strip()
                if dato == b"[DONE]":
                    break
                d = json.loads(dato)
                if d.get("error"):
                    raise ErrorBenchmark(str(d["error"].get("message"))[:400])
                res["id"] = d.get("id") or res["id"]
                for c in d.get("choices") or []:
                    delta = c.get("delta") or {}
                    res["fin"] = c.get("finish_reason") or res["fin"]
                    res["llamadas"] += delta.get("tool_calls") or []
                    if delta.get("content"):
                        partes.append(delta["content"])
                    trozo = (delta.get("reasoning_content") or "") + (delta.get("content") or "") + "".join(
                        f"{x['function']['name']}({x['function']['arguments']})" for x in delta.get("tool_calls") or [])
                    if trozo:
                        al_llegar(trozo)
        except (HTTPException, OSError) as e:
            raise _SinServidor(f"el servidor no responde: {e}") from None
        except ErrorBenchmark:
            raise
        except ValueError as e:
            raise _SinServidor(f"el servidor no responde: {e}") from None
    if res["fin"] is None:
        raise _SinServidor("el servidor no responde: la respuesta se ha cortado")
    return dict(res, texto="".join(partes))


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


def _anota(**datos) -> None:
    """Completa la entrada en directo de la última petición."""
    with _CERROJO:
        if _vivo:
            _vivo[-1].update(datos)


class _Medidor:
    def __init__(self, modelo: str, tipo: str = "completa"):
        self.rapida = tipo == "rapida"
        self.modelo, self.propias, self.fallidas, self.hechas = modelo, set(), 0, 0
        self.fijos, self.por_car, self.ajustado, self.por_imagen = 0.0, 0.28, False, 0       # tokens de la plantilla, por carácter y por imagen
        self.largos, self.notas, self.respuestas = [], {}, {}                                # textos largos, corrección y lo que contestó

    def paso(self) -> None:
        self.hechas += 1
        with _CERROJO:
            _actual.update(hechas=self.hechas)

    def pedir(self, texto: str, png: bytes | None = None, salida: int = SALIDA_TEXTO, que: str = "calentar", vuelta: tuple = (1, 1), tools=None) -> dict:
        """Una petición; devuelve lo que el servidor ha medido de ella, más «texto», «fin» y «llamadas»."""
        _seguir()
        contenido = texto if png is None else [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}, {"type": "text", "text": texto}]
        cuerpo = {"model": self.modelo, "messages": [{"role": "user", "content": contenido}], "max_tokens": salida, "temperature": 0,
                  "chat_template_kwargs": {"enable_thinking": False}, **({"tools": tools} if tools else {})}
        with _CERROJO:
            entrada = {"n": _vivo[-1]["n"] + 1 if _vivo else 1, "prueba": _actual.get("prueba"), "que": que, "vuelta": vuelta[0], "vueltas": vuelta[1],
                       "estado": "leyendo", "texto": ""}
            _vivo.append(entrada)
            del _vivo[:-VIVO_MAX]

        def llega(trozo: str) -> None:
            with _CERROJO:
                entrada["texto"] += trozo
                entrada["estado"] = "escribiendo"
        try:
            r = _pide_en_directo(cuerpo, llega)
        except ErrorBenchmark as e:
            _anota(estado="error")
            if "context_length_exceeded" not in str(e):
                self.fallidas += 1                # el servidor también la archiva, pero no siempre dice con qué identificador
            raise
        for _ in range(30):                       # el servidor la archiva justo después de contestar
            s = next((s for s in _pide("/xeiron/telemetry/history").get("sessions") or [] if s.get("request_id") == r["id"]), None)
            if s:
                self.propias.add(s["request_id"])
                _anota(estado="hecho", tokens=s["generated_tokens"], tok_s=s["tok_per_sec"], leidos=s["prompt_tokens"] - (s.get("reused_tokens") or 0),
                       leer=s["prefill_tok_s"])
                return dict(s, texto=r["texto"], fin=r["fin"], llamadas=r["llamadas"])
            time.sleep(0.1)
        raise ErrorBenchmark("el servidor no ha dado la medida de la petición")

    def ajustar(self, ctx: int, vision: bool) -> None:
        """Calienta (compila grafos y sube los relojes) y averigua cuántos tokens salen por carácter, para llenar el contexto de verdad."""
        texto = documento(6000, 900) + PIDE_TEXTO
        corto, largo = self.pedir(texto, salida=256)["prompt_tokens"], len(texto)
        if not self.ajustado:                     # una vez por modelo: con dos longitudes se separa lo que añade la plantilla
            otro = documento(24000, 901) + PIDE_TEXTO                                        # corto: leer 32K sin borrador cuesta 20 s
            lleno = self.pedir(otro, salida=256)["prompt_tokens"]
            self.por_car = (lleno - corto) / (len(otro) - largo)
            self.fijos, self.ajustado = corto - self.por_car * largo, True
        if vision:
            con = self.pedir(texto, imagen(900), salida=256)["prompt_tokens"]
            self.por_imagen = max(0, con - corto)

    def lleno(self, ctx: int, semilla: int, pregunta: str, png: bytes | None = None, salida: int = SALIDA_TEXTO, **k) -> dict:
        """Como pedir(), con el texto justo para que entrada y salida llenen el contexto. Si se pasa, recorta y repite."""
        hueco = ctx - salida - HOLGURA - (self.por_imagen if png else 0) - self.fijos
        for i in range(4):
            texto = documento(int(hueco * 0.97 ** i / self.por_car) - len(pregunta), semilla) + pregunta
            try:
                s = self.pedir(texto, png, salida, **k)
            except ErrorBenchmark as e:
                if "context_length_exceeded" not in str(e):
                    raise
                continue
            self.paso()
            return s
        raise ErrorBenchmark("no se ha podido llenar el contexto")

    def nota(self, clave: str, bien: bool, contestado: str) -> None:
        """Apunta una comprobación. Si se hace dos veces (la imagen, sin y con borrador), valen las dos."""
        self.notas[clave] = bien and self.notas.get(clave, True)
        self.respuestas.setdefault(clave, []).append(contestado[:4000])
        with _CERROJO:
            _actual.update(comprobaciones=dict(self.notas))


def _velocidad(sesiones: list) -> dict | None:
    return resumir([s["tok_per_sec"] for s in sesiones if s["generated_tokens"] >= MIN_TOKENS])


def _segunda(borrador: bool, vision: bool, rapida: bool) -> bool:
    """¿Lleva cada vuelta una segunda petición (JSON, o texto tras la imagen)? En la rápida, solo el JSON con borrador:
    sin borrador la velocidad no depende de lo que escriba."""
    return borrador and not vision if rapida else borrador or not vision


def _pregunta_imagen(borrador: bool, vision: bool, rapida: bool) -> bool:
    return vision and not (rapida and borrador)


def _pasos_de(clave: str, tipo: str) -> int:
    _, borrador, vision, reps = PRUEBAS[clave]
    rapida = tipo == "rapida"                     # cargar, calentar, la pregunta sobre la imagen y las repeticiones
    return 2 + _pregunta_imagen(borrador, vision, rapida) + (1 if rapida else reps) * (1 + _segunda(borrador, vision, rapida))


def _probar(m: _Medidor, clave: str) -> dict:
    """Una prueba de velocidad con el modelo ya cargado."""
    ctx, borrador, vision, reps = PRUEBAS[clave]
    segunda, salida_json = _segunda(borrador, vision, m.rapida), SALIDA_TEXTO if m.rapida else SALIDA_JSON
    reps = 1 if m.rapida else reps
    m.ajustar(ctx, vision)
    m.paso()
    lectura, texto, otras, imagenes, reutilizado = [], [], [], [], False

    def vuelta(i: int, de: int) -> None:
        nonlocal reutilizado
        s = m.lleno(ctx, i, PIDE_IMAGEN if vision else PIDE_TEXTO, imagen(i) if vision else None, que="imagen" if vision else "texto", vuelta=(i, de))
        texto.append(s)
        m.largos.append(("texto", s))
        if (s.get("reused_tokens") or 0) > s["prompt_tokens"] * 0.05:
            reutilizado = True                    # la caché se ha ahorrado parte de la lectura: esa medida no vale
        elif not vision:
            lectura.append(s["prefill_tok_s"])
        if vision:
            imagenes.append(s.get("vision_ms"))
        if segunda and not vision:
            otras.append(m.lleno(ctx, i, PIDE_JSON, salida=salida_json, que="json", vuelta=(i, de)))
            m.largos.append(("json", otras[-1]))
        elif segunda:                             # ¿vuelve el borrador a su sitio después de la imagen?
            otras.append(m.lleno(ctx, i, PIDE_TEXTO, que="tras_imagen", vuelta=(i, de)))
            m.largos.append(("texto", otras[-1]))

    for i in range(1, reps + 1):
        vuelta(i, reps)
    v = _velocidad(texto)
    if reps < 3 and v and v["variacion"] > VARIACION_MAX:                # con dos no se sabe cuál es la mala
        with _CERROJO:
            _actual["total"] += 1 + segunda
        vuelta(reps + 1, reps + 1)
        v = _velocidad(texto)
    if v is None:
        raise ErrorBenchmark("el modelo ha contestado demasiado corto para medirlo")
    todas = texto + otras
    res = {"tokens_prompt": round(statistics.median(s["prompt_tokens"] for s in texto)),
           "tokens_texto": round(statistics.median(s["generated_tokens"] for s in texto)),
           "vram_mb": round(max(s.get("vram_peak_mb") or 0 for s in todas)) or None}
    if vision:
        res.update(con_imagen=v, imagen_ms=resumir(imagenes))
        if segunda:
            res["tras_imagen"] = _velocidad(otras)
    if _pregunta_imagen(borrador, vision, m.rapida):
        semilla = next(x for x in range(501 + borrador * 100, 1000) if textos.lado_del_sol(x) == ("right" if borrador else "left"))
        s = m.lleno(ctx, semilla, PIDE_LADO, imagen(semilla), que="pregunta_imagen")
        bien = textos.corregir_imagen(s["texto"], semilla)
        _anota(bien=bien)
        m.nota("imagen", bien, s["texto"])
    if not vision:
        res.update(lectura=resumir(lectura), texto=v)
        if segunda:
            res.update(json=_velocidad(otras), tokens_json=round(statistics.median(s["generated_tokens"] for s in otras)))
    return res


def _comprobar(m: _Medidor, clave: str) -> None:
    """Las preguntas con respuesta conocida, sobre el último cuaderno leído: la caché de prefijo evita releerlo en cada una."""
    ctx, _, _, reps = PRUEBAS[clave]
    reps = 1 if m.rapida else reps
    for i, (que, pregunta) in enumerate(textos.PREGUNTAS.items(), 1):
        try:
            s = m.lleno(ctx, reps, pregunta, que=que, vuelta=(i, len(textos.PREGUNTAS)), tools=textos.HERRAMIENTAS if que == "herramienta" else None)
            contestado = s["texto"] + (json.dumps(s["llamadas"], ensure_ascii=False) if s["llamadas"] else "")
            bien = textos.corregir(que, s["texto"], s["llamadas"])
        except _SinServidor:
            raise
        except ErrorBenchmark as e:
            m.paso()
            bien, contestado = False, f"ERROR: {e}"
        _anota(bien=bien)
        m.nota(que, bien, contestado)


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


def _medir(info: dict, tipo: str, tel: dict) -> tuple[str, str]:
    """Mide un modelo y guarda su reporte. Devuelve ("lista" | "error" | "cancelada" | "sin_servidor", error)."""
    modelo, gpu = info["model_id"], tel.get("gpu") or {}
    inicio = time.time()
    m, pruebas, detalles, error = _Medidor(modelo, tipo), [], {}, ""
    try:
        for a in tel.get("models") or []:         # la cuenta de memoria del servidor es para un solo modelo
            if a["model_id"] != modelo:
                _pide("/xeiron/unload", {"model_id": a["model_id"]}, 120.0)
        for clave in TIPOS[tipo]:
            _seguir()
            ctx, borrador, vision, _ = PRUEBAS[clave]
            p = {"prueba": clave, "ctx": ctx, "borrador": borrador, "vision": vision}
            with _CERROJO:
                _actual.update(prueba=clave, fase="cargando", etapa=_actual.get("etapa", 0) + 1)
            previo = m.hechas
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
                m.hechas = previo + _pasos_de(clave, tipo)
            with _CERROJO:
                _actual.update(hechas=m.hechas, pruebas=[{k: x[k] for k in ("prueba", "estado")} for x in pruebas])
            # una vez y mejor con borrador: así el motor reaprovecha lo leído y no relee los 32K en cada pregunta
            if p["estado"] == "ok" and "dato" not in m.notas and (clave != "base_32k" or _cabe(modelo, "borrador_32k")[0] != "ok"):
                with _CERROJO:
                    _actual.update(fase="comprobando", etapa=_actual["etapa"] + 1)
                _comprobar(m, clave)
        if "dato" not in m.notas:                 # ningún modelo cargado con el que preguntar
            m.hechas += len(textos.PREGUNTAS)
            with _CERROJO:
                _actual.update(hechas=m.hechas)
        if not any(p["estado"] == "ok" for p in pruebas):
            raise ErrorBenchmark("no se ha podido medir nada: " + (" ".join(dict.fromkeys(detalles.values())) or "ninguna prueba cabe en la tarjeta"))
        malos = [s for que, s in m.largos if not (textos.json_sano(s["texto"], s["fin"] == "length") if que == "json" else textos.texto_sano(s["texto"]))]
        m.nota("largo", not malos, "\n\n-----\n\n".join(s["texto"][:1500] for s in malos))
        comprobaciones = [{"clave": k, "ok": m.notas[k]} for k in textos.COMPROBACIONES if k in m.notas]
        avisos = []
        if _hay_ajenas(m, inicio):
            avisos.append("Otro programa ha usado el servidor durante la prueba: repítela.")
        if (gpu.get("gpu_utilization") or 0) >= 15:
            avisos.append("La tarjeta ya estaba trabajando antes de empezar: cierra lo que la use y repite.")
        if any(_inestable(p) for p in pruebas):
            avisos.append("Las repeticiones salen muy distintas entre sí: toma el resultado como orientativo.")
        reporte = {"esquema": ESQUEMA, "id": uuid.uuid4().hex, "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "tipo": tipo, "xeiron": _version(),
                   "modelo": {"id": modelo, "sha256": str(info.get("sha256") or ""), "gb": round((info.get("file_size_gb") or 0) * 2 ** 30 / 1e9, 2) or None},      # el servidor da GiB; en GB, como las fichas
                   "equipo": _equipo(tel), "pruebas": pruebas, "comprobaciones": comprobaciones, "fiable": not avisos, "avisos": avisos}
        _escribir({"reporte": reporte, "detalles": detalles, "respuestas": m.respuestas, "enviado": None})
        with _CERROJO:
            _actual.update(resultado=reporte["id"])
        fin = "lista"
    except _Cancelado:
        fin = "cancelada"
    except _SinServidor as e:
        fin, error = "sin_servidor", str(e)
    except Exception as e:
        fin, error = "error", str(e)
    return fin, error


# ── Lotes ──────────────────────────────────────────────────────────────────
# Un lote de varios modelos se apunta en disco: si se cancela o se cae el servidor, se reanuda por el primer modelo sin medir.
# La unidad es el modelo: el que se quedó a medias se repite entero.

def _f_lote() -> Path:
    return CARPETA / "lote" / "estado.json"           # en subcarpeta: resultados() no lo confunde con un reporte


def lote() -> dict | None:
    """El lote sin terminar, con los modelos que faltan."""
    try:
        d = json.loads(_f_lote().read_text(encoding="utf-8"))
        return dict(d, pendientes=[x for x in d["modelos"] if x not in d["hechos"]])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _guardar_lote(d: dict) -> None:
    f = _f_lote()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({k: d[k] for k in ("tipo", "modelos", "hechos", "fallos")}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, f)


def descartar_lote(_datos: dict | None = None) -> dict:
    with _CERROJO:
        if _actual.get("en_curso"):
            raise ErrorBenchmark("ya hay una prueba en marcha")
    _f_lote().unlink(missing_ok=True)
    return {"ok": True}


def _pasos(tipo: str) -> int:
    return sum(_pasos_de(c, tipo) for c in TIPOS[tipo]) + len(textos.PREGUNTAS)


def _trabajo(cola: list, tipo: str, tel: dict, apunte: dict | None) -> None:
    antes, uso = list(tel.get("models") or []), (tel.get("gpu") or {}).get("gpu_utilization")
    fin, error, modelo = "lista", "", cola[0]["model_id"]
    for n, info in enumerate(cola):
        modelo = info["model_id"]
        if _parar.is_set():
            fin = "cancelada"
            break
        if n:
            with _CERROJO:
                _actual.update(modelo=modelo, prueba=TIPOS[tipo][0], fase="cargando", pruebas=[], comprobaciones={}, etapa=0, hechas=0, total=_pasos(tipo),
                               posicion=_actual["posicion"] + 1)
            try:
                tel = _pide("/xeiron/telemetry")
                if tel.get("gpu"):                # justo después de medir la tarjeta aún parece ocupada: vale lo visto al empezar
                    tel["gpu"]["gpu_utilization"] = uso
            except ErrorBenchmark as e:
                fin, error = "error", str(e)
                break
        fin, error = _medir(info, tipo, tel)
        if apunte is not None:
            if fin == "lista":
                apunte["hechos"][modelo] = _actual.get("resultado")
                apunte["fallos"].pop(modelo, None)
            elif fin != "cancelada":
                apunte["fallos"][modelo] = error
            try:
                _guardar_lote(apunte)
            except OSError:
                pass                              # sin apunte no se puede reanudar, pero lo medido ya está guardado
        if fin in ("cancelada", "sin_servidor"):
            break
    _dejar_como_estaba(antes, modelo)
    if apunte is not None:
        if all(x in apunte["hechos"] for x in apunte["modelos"]):
            _f_lote().unlink(missing_ok=True)
        if fin in ("lista", "error"):
            fallan = [x for x in apunte["modelos"] if x in apunte["fallos"]]
            fin, error = ("error", "; ".join(f"{x}: {apunte['fallos'][x]}" for x in fallan)) if fallan else ("lista", "")
    with _CERROJO:
        _actual.update(en_curso=False, fase="error" if fin == "sin_servidor" else fin, error=error)


def modelos() -> list:
    """Los de lenguaje que conoce el servidor."""
    return [m for m in _pide("/xeiron/models").get("models") or [] if m.get("type") == "llm"]


def probar(datos: dict) -> dict:
    """Un modelo (`modelo`), varios en cola (`modelos`) o el lote que quedó a medias (`reanudar`)."""
    apunte = None
    if datos.get("reanudar"):
        apunte = lote()
        if not apunte or not apunte["pendientes"]:
            raise ErrorBenchmark("no hay ningún lote a medias")
        tipo, pedidos = apunte["tipo"], apunte.pop("pendientes")
    else:
        tipo = str(datos.get("tipo") or "rapida")
        pedidos = datos.get("modelos") or [datos.get("modelo")]
        pedidos = list(dict.fromkeys(pedidos)) if isinstance(pedidos, list) else []
    if tipo not in TIPOS:
        raise ErrorBenchmark("tipo de prueba desconocido")
    if descargas.estado().get("en_curso"):
        raise ErrorBenchmark("hay una descarga en marcha: espera a que termine para que no falsee la medida")
    conocidos = {m["model_id"]: m for m in modelos()}
    if not pedidos or any(x not in conocidos for x in pedidos):
        raise ErrorBenchmark("elige un modelo de lenguaje de la lista")
    tel = _pide("/xeiron/telemetry")
    if (tel.get("inference") or {}).get("active") or sum((tel.get("queued") or {}).values()):
        raise ErrorBenchmark("el modelo está contestando a alguien: espera a que termine")
    with _CERROJO:
        if _actual.get("en_curso"):
            raise ErrorBenchmark("ya hay una prueba en marcha")
        if apunte is None and len(pedidos) > 1:
            apunte = {"tipo": tipo, "modelos": pedidos, "hechos": {}, "fallos": {}}
        if apunte is not None:
            _guardar_lote(apunte)
        total = len(apunte["modelos"]) if apunte else 1
        _parar.clear()
        _actual.clear()
        _vivo.clear()
        _actual.update(en_curso=True, fase="cargando", tipo=tipo, modelo=pedidos[0], prueba=TIPOS[tipo][0], pruebas=[], comprobaciones={}, hechas=0,
                       etapa=0, etapas=len(TIPOS[tipo]) + 1, total=_pasos(tipo), posicion=total - len(pedidos) + 1, modelos=total, error="", resultado=None, desde=time.time())
    threading.Thread(target=_trabajo, args=([conocidos[x] for x in pedidos], tipo, tel, apunte), daemon=True, name="benchmark").start()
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


def vivo(n: int = 0, desde: int = 0) -> dict:
    """Lo escrito a partir del carácter `desde` de la petición `n`, y las que hayan venido después."""
    with _CERROJO:
        return {"estado": dict(_actual), "peticiones": [dict(x, texto=x["texto"][desde if x["n"] == n else 0:]) for x in _vivo if x["n"] >= n]}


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
        if d["reporte"].get("esquema") != ESQUEMA:
            raise ErrorBenchmark("ese resultado es de una versión anterior de la prueba: repítela para enviarla")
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
