# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Funciones de IA del panel XEIRON (`/api/ia/...`): chat con streaming e imágenes, historial, arrancar/parar el
servidor, ajustes (config.json), agente, tareas sobre ficheros, habilidades, búsqueda y tareas programadas.

Todas exigen petición desde esta máquina (ver `peticion_local`). Los trabajos del agente lanzados desde el panel
viven en el proceso del panel: si se cierra, se paran. Datos propios en logs/panel/ y memoria/habilidades/.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import unicodedata
from pathlib import Path
from urllib import request as urlrequest
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit

from mcp_server import ajustes, analisis, app, benchmark, descargas, equipo, estadisticas, fichas, imagenes, informe_bench, orquestadores

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "logs" / "panel"
CHATS = DATOS / "chats"
SUBIDAS = DATOS / "subidas"
PROGRAMADAS = DATOS / "programadas.json"
PLANTILLAS = DATOS / "plantillas.json"
AGENTES = analisis.AGENTES
HABILIDADES = RAIZ / "memoria" / "habilidades"
MAX_CUERPO = 64 * 2 ** 20
_NO_VENTANA = 0x08000000 if os.name == "nt" else 0
_ID = re.compile(r"[A-Za-z0-9_-]{1,60}")
_LOCALES = {"127.0.0.1", "localhost", "::1"}
_CERROJO = threading.RLock()


class ErrorPanel(Exception):
    def __init__(self, msg: str, codigo: int = 400):
        super().__init__(msg)
        self.codigo = codigo


# ── Seguridad ──────────────────────────────────────────────────────────────

def peticion_local(cliente_ip: str, host: str, origen: str | None) -> bool:
    """True solo si viene de esta máquina, con Host local (corta el DNS rebinding) y sin Origin ajeno."""
    if cliente_ip not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        return False
    try:
        nombre = urlsplit("//" + (host or "")).hostname
    except ValueError:
        return False
    if nombre not in _LOCALES:
        return False
    if origen is None:
        return True
    o = urlsplit(origen)
    return o.scheme == "http" and o.netloc == host


def _mcp():
    """El módulo del servidor MCP (perezoso: trae la librería `mcp`)."""
    from mcp_server import server
    return server


def _url_servidor() -> str:
    return os.environ.get("XEIRON_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")


def _escribir(p: Path, texto: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(texto, encoding="utf-8")
    os.replace(tmp, p)


def _leer_json(p: Path, defecto):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return defecto


def _id_valido(valor) -> str:
    if not isinstance(valor, str) or not _ID.fullmatch(valor):
        raise ErrorPanel("identificador no válido")
    return valor


# ── Chat ───────────────────────────────────────────────────────────────────

def cuerpo_chat(datos: dict) -> dict:
    """Valida lo que manda el navegador y construye la petición OpenAI con streaming."""
    mensajes = datos.get("messages")
    if not isinstance(mensajes, list) or not mensajes or not all(
            isinstance(m, dict) and m.get("role") in ("system", "user", "assistant") for m in mensajes):
        raise ErrorPanel("faltan los mensajes")
    cuerpo = {"model": str(datos.get("model") or ""), "messages": mensajes, "stream": True,
              "stream_options": {"include_usage": True},
              "max_tokens": datos.get("max_tokens"), "temperature": datos.get("temperature")}
    if not cuerpo["model"]:
        raise ErrorPanel("no hay ningún modelo cargado")
    razonar = datos.get("razonar")
    propios = {} if None not in (cuerpo["max_tokens"], cuerpo["temperature"], razonar) else _propios(cuerpo["model"])
    for k, fabrica, tipo, minimo, maximo in (("max_tokens", 2048, int, 1, 262144), ("temperature", 0.7, float, 0.0, 2.0)):
        v = next(x for x in (cuerpo[k], propios.get(k), fabrica) if x is not None)
        cuerpo[k] = min(max(tipo(v), minimo), maximo)
    if isinstance(razonar, bool):
        cuerpo["chat_template_kwargs"] = {"enable_thinking": razonar}
    if razonar is True or (razonar is None and propios.get("thinking")):
        if razonar is True or datos.get("max_tokens") is None:       # razonar gasta: con el límite normal no llegaría a responder
            cuerpo["max_tokens"] = max(cuerpo["max_tokens"], 16384)
    return cuerpo


def _propios(modelo: str) -> dict:
    """Temperatura y longitud que tiene ese modelo en su ficha (o que recomienda quien lo hizo)."""
    try:
        return next((m.get("meta") or {} for m in _al_servidor("/v1/models")["data"] if m["id"] == modelo), {})
    except (ErrorPanel, KeyError, TypeError):
        return {}


def chat_stream(datos: dict):
    """Abre la petición al servidor y devuelve el objeto de respuesta (SSE) para retransmitirlo."""
    cuerpo = cuerpo_chat(datos)
    cabeceras = {"Content-Type": "application/json"}
    if os.environ.get("XEIRON_API_KEY"):
        cabeceras["Authorization"] = f"Bearer {os.environ['XEIRON_API_KEY']}"
    req = urlrequest.Request(_url_servidor() + "/v1/chat/completions", data=json.dumps(cuerpo).encode(),
                             headers=cabeceras, method="POST")
    try:
        return urlrequest.urlopen(req, timeout=900)
    except HTTPError as e:
        raise ErrorPanel(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}", 502) from None
    except (URLError, OSError) as e:
        raise ErrorPanel(f"el servidor no responde ({e}); arráncalo desde Modelos", 502) from None


def _texto_de(contenido) -> str:
    """El texto de un mensaje, sea una cadena o una lista de partes (texto + imágenes)."""
    if isinstance(contenido, str):
        return contenido
    return "\n".join(str(p.get("text") or "") for p in contenido or [] if isinstance(p, dict) and p.get("type") == "text")


def chats_lista() -> list:
    if not CHATS.is_dir():
        return []
    res = []
    for f in sorted(CHATS.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:200]:
        d = _leer_json(f, None)
        if d:
            res.append({"id": f.stem, "titulo": d.get("titulo", f.stem), "mtime": f.stat().st_mtime})
    return res


def chat_guardar(datos: dict) -> dict:
    ident = _id_valido(datos.get("id"))
    mensajes = datos.get("messages") or []
    if not isinstance(mensajes, list) or not all(
            isinstance(m, dict) and m.get("role") in ("system", "user", "assistant") for m in mensajes):
        raise ErrorPanel("mensajes no válidos")
    primero = next((_texto_de(m.get("content")) for m in mensajes if m.get("role") == "user"), "")
    registro = {"titulo": str(datos.get("titulo") or primero or ident)[:80], "messages": mensajes}
    sistema = datos.get("sistema")
    if isinstance(sistema, str) and sistema.strip():
        registro["sistema"] = sistema[:20000]
    _escribir(CHATS / f"{ident}.json", json.dumps(registro, ensure_ascii=False))
    return {"ok": True}


def chat_leer(ident: str) -> dict:
    d = _leer_json(CHATS / f"{_id_valido(ident)}.json", None)
    if d is None:
        raise ErrorPanel("no existe ese chat", 404)
    return d


def chat_borrar(datos: dict) -> dict:
    (CHATS / f"{_id_valido(datos.get('id'))}.json").unlink(missing_ok=True)
    return {"ok": True}


# ── Arrancar y parar el servidor ───────────────────────────────────────────

_arranque = {"en_curso": False, "error": ""}


def servidor_arrancar(datos: dict | None = None) -> dict:
    modelo = str((datos or {}).get("modelo") or "")
    if modelo and not re.fullmatch(r"[\w.\-]{1,120}", modelo):      # acaba en el entorno de un .bat
        raise ErrorPanel("nombre de modelo no válido")
    with _CERROJO:
        if _arranque["en_curso"]:
            if modelo:
                raise ErrorPanel("el servidor ya se está encendiendo: espera a que termine y cambia de modelo")
            return {"ok": True, "en_curso": True}
        _arranque.update(en_curso=True, error="")

    def tarea():
        try:
            _arranque["error"] = _mcp()._asegurar_servidor(mostrar_panel=False, **({"modelo": modelo} if modelo else {})) or ""
        except Exception as e:  # se enseña en el panel
            _arranque["error"] = str(e)
        finally:
            _arranque["en_curso"] = False

    threading.Thread(target=tarea, daemon=True, name="arranque-servidor").start()
    return {"ok": True, "en_curso": True}


def _pid_del_servidor() -> int | None:
    """PID que escucha en el puerto del servidor, SOLO si es un servidor XEIRON (se mira su línea de órdenes)."""
    u = urlsplit(_url_servidor())
    if u.hostname not in _LOCALES or os.name != "nt":
        raise ErrorPanel("solo se puede parar un servidor local en Windows")
    s = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, errors="replace", timeout=15,
                       creationflags=_NO_VENTANA)
    pids = {int(p[4]) for p in (l.split() for l in s.stdout.splitlines())
            if len(p) == 5 and p[1].endswith(f":{u.port or 80}") and p[2].endswith(":0")}
    for pid in pids:
        c = subprocess.run(["powershell", "-NoProfile", "-Command",
                            f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"],
                           capture_output=True, text=True, errors="replace", timeout=30, creationflags=_NO_VENTANA)
        if re.search(r"\s-m\s+nucleo\.transformer\.server(\.main)?(\s|$)", c.stdout):
            return pid
    if pids:
        raise ErrorPanel("en ese puerto escucha otro programa: no lo toco")
    return None


def servidor_parar(_datos: dict | None = None) -> dict:
    pid = _pid_del_servidor()
    if pid is None:
        return {"ok": True, "detalle": "el servidor ya estaba apagado"}
    r = subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, text=True, errors="replace", timeout=30,
                       creationflags=_NO_VENTANA)
    if r.returncode != 0:
        raise ErrorPanel(r.stderr.strip() or "taskkill falló", 500)
    return {"ok": True, "detalle": f"servidor parado (PID {pid})"}


def servidor_estado() -> dict:
    """en_curso: se está encendiendo, lo haya pedido el panel o un conector MCP (deja una marca mientras espera)."""
    en_curso = _arranque["en_curso"]
    if not en_curso:
        try:
            en_curso = time.time() - (RAIZ / "logs" / ".autoarranque_mcp").stat().st_mtime < 240
        except OSError:
            pass
    return dict(_arranque, en_curso=en_curso, url=_url_servidor())


# ── Ajustes (config.json) ──────────────────────────────────────────────────

# clave -> (tipo, extra). int/float: (mín, máx); enum: valores
ESPEC = {
    "XEIRON_HOST": ("enum", ["127.0.0.1", "0.0.0.0"]), "XEIRON_PORT": ("int", (1, 65535)),
    "XEIRON_AUTO_LOAD": ("texto", None), "XEIRON_VARIANT": ("enum", ["auto", "normal", "mtp", "kv4", "mtp-kv4", "dflash"]),
    "XEIRON_CTX": ("int", (1024, 262144)), "XEIRON_MTP_K": ("int", (0, 3)),
    "XEIRON_VISION": ("enum", ["auto", "off", "demanda", "residente"]), "XEIRON_VISION_MAX_PX": ("int", (65536, 16777216)),
    "XEIRON_MAX_SEQ_LEN": ("int", (512, 262144)),
    "XEIRON_DEFAULT_MAX_TOKENS": ("int", (16, 65536)), "XEIRON_PREFIX_CACHE": ("bool", None),
    "XEIRON_THINKING": ("bool", None), "XEIRON_GEMM_INT8": ("bool", None), "XEIRON_FUSION_Q35": ("bool", None),
    "XEIRON_MONITOR_ATENCION": ("bool", None),
    "XEIRON_KV_DTYPE": ("enum", ["bf16", "int8", "k8v4", "int4", "enr5", "enr4"]), "XEIRON_PREFIJO_RAM_GB": ("float", (0, 256)),
    "XEIRON_DESCARGA_MIN": ("int", (0, 1440)),
    "XEIRON_REPETICION": ("bool", None), "XEIRON_TENSOR": ("bool", None), "XEIRON_KV_TRANSF": ("bool", None),
    "PANEL_COMFYUI_URL": ("url", None),
    "PANEL_BENCHMARK_URL": ("fijo", None),       # adonde van los reportes: solo editando el fichero a mano
    "XEIRON_SERVER_URL": ("url", None), "XEIRON_AUTOARRANQUE": ("bool", None),
    "XEIRON_VRAM_LIBRE_MIN_MB": ("int", (0, 1000000)), "XEIRON_ESPERA_ARRANQUE_S": ("int", (10, 3600)),
    "XEIRON_TAREA_MAX_CARACTERES": ("int", (1000, 1000000)),
    "XEIRON_AGENTE_LOGS": ("texto", None), "XEIRON_AGENTE_MEMORIA": ("texto", None),
    "XEIRON_AGENTE_PYTHON": ("fijo", None),      # ejecutable arbitrario: solo editando el fichero a mano
    "PANEL_HOST": ("enum", ["127.0.0.1", "0.0.0.0"]), "PANEL_PORT": ("int", (1, 65535)),
    "PANEL_INTERVALO": ("float", (0.5, 60)), "PANEL_HISTORIAL": ("int", (10, 100000)),
}


_SIN_USO = {"XEIRON_MAX_VRAM_GB"}                 # siguen en ficheros antiguos, pero ningún programa los mira
# Del motor 1.1. Se ofrecen aunque el config.json sea de una versión anterior, con lo que hace el motor si no están
_MOTOR_11 = {"XEIRON_KV_DTYPE": "", "XEIRON_PREFIJO_RAM_GB": 3, "XEIRON_REPETICION": True, "XEIRON_TENSOR": True, "XEIRON_KV_TRANSF": True, "XEIRON_DESCARGA_MIN": 0}


def ajustes_leer() -> dict:
    datos = _leer_json(ajustes.FICHERO, None)
    if not isinstance(datos, dict):
        raise ErrorPanel(f"no se pudo leer {ajustes.FICHERO}", 500)
    secciones, nuevo = [], fichas.perfiles.motor_con_enrejado()
    if isinstance(datos.get("servidor"), dict) and nuevo:
        datos["servidor"] = {**_MOTOR_11, **datos["servidor"]}
    for seccion, contenido in datos.items():
        if seccion.startswith("_") or not isinstance(contenido, dict):
            continue
        campos = []
        for k, v in contenido.items():
            if k.startswith("_") or k in _SIN_USO or (k in _MOTOR_11 and not nuevo):
                continue
            tipo, extra = ESPEC.get(k, ("texto", None))
            fijado = k in os.environ and k not in ajustes.APLICADAS
            campos.append({"clave": k, "valor": v, "tipo": tipo, "opciones": extra if tipo == "enum" else None, "rango": extra if tipo in ("int", "float") else None,
                           "entorno": os.environ[k] if fijado else None})
        secciones.append({"nombre": seccion, "nota": contenido.get("_nota", ""), "campos": campos})
    return {"fichero": str(ajustes.FICHERO), "secciones": secciones}


def validar_ajuste(clave: str, valor):
    """Devuelve el valor con su tipo, o lanza ErrorPanel. "" significa «usar el defecto»."""
    if clave not in ESPEC:
        raise ErrorPanel(f"{clave}: ajuste desconocido")
    tipo, extra = ESPEC[clave]
    if tipo == "fijo":
        raise ErrorPanel(f"{clave} solo se cambia editando el fichero")
    if tipo == "bool":
        if not isinstance(valor, bool):
            raise ErrorPanel(f"{clave}: true o false")
        return valor
    if valor is None or valor == "":
        return ""
    if clave == "XEIRON_CTX" and str(valor).strip().lower() == "auto":     # el servidor elige lo que quepa
        return "auto"
    if tipo in ("int", "float"):
        try:
            n = int(str(valor)) if tipo == "int" else float(str(valor))
        except ValueError:
            raise ErrorPanel(f"{clave}: número no válido") from None
        if not extra[0] <= n <= extra[1]:
            raise ErrorPanel(f"{clave}: entre {extra[0]} y {extra[1]}")
        return n
    texto = str(valor)
    if any(c in texto for c in '"%!\r\n&|<>^'):     # el valor acaba en un `set` de launch_server.bat
        raise ErrorPanel(f"{clave}: contiene caracteres no permitidos")
    if tipo == "enum" and texto not in extra:
        raise ErrorPanel(f"{clave}: uno de {', '.join(extra)}")
    if tipo == "url" and urlsplit(texto).hostname not in _LOCALES:
        raise ErrorPanel(f"{clave}: desde el panel solo direcciones locales")
    return texto


def ajustes_guardar(datos: dict) -> dict:
    cambios = datos.get("cambios")
    if not isinstance(cambios, dict) or not cambios:
        raise ErrorPanel("no hay cambios")
    limpios = {k: validar_ajuste(k, v) for k, v in cambios.items()}
    with _CERROJO:
        actual = _leer_json(ajustes.FICHERO, None)
        if not isinstance(actual, dict):
            raise ErrorPanel("config.json ilegible: corrígelo a mano", 500)
        DATOS.mkdir(parents=True, exist_ok=True)
        copia = DATOS / f"config.json.{time.time_ns()}.bak"
        copia.write_bytes(ajustes.FICHERO.read_bytes())
        ausentes = [k for k in limpios if not any(isinstance(c, dict) and k in c for c in actual.values())]
        anadir = [k for k in ausentes if k in _MOTOR_11 and actual.get("servidor")]
        faltan = [k for k in ausentes if k not in anadir]
        if faltan:
            raise ErrorPanel(f"no están en config.json: {', '.join(faltan)}")
        # Se cambia solo el valor en el texto, para conservar el formato y los finales de línea del fichero
        texto = ajustes.FICHERO.read_bytes().decode("utf-8")
        for k in anadir:                             # config.json de una versión anterior: se añade al principio de su sección
            texto, n = re.subn(r'("servidor"\s*:\s*\{)', lambda m, k=k: m.group(1) + f'\n    "{k}": {json.dumps(_MOTOR_11[k])},', texto, count=1)
        for k, v in limpios.items():
            patron = r'("%s"\s*:\s*)("(?:[^"\\]|\\.)*"|[^,}\s]+)' % re.escape(k)
            texto, n = re.subn(patron, lambda m, v=v: m.group(1) + json.dumps(v, ensure_ascii=False), texto)
            if n != 1:
                raise ErrorPanel(f"{k}: no se puede editar con seguridad; cámbialo a mano", 500)
        json.loads(texto)
        tmp = ajustes.FICHERO.with_name(ajustes.FICHERO.name + ".tmp")
        tmp.write_bytes(texto.encode("utf-8"))
        os.replace(tmp, ajustes.FICHERO)
    del_servidor = {k for k in limpios if k in (actual.get("servidor") or {}) or k in _MOTOR_11}
    return {"ok": True, "copia": str(copia), "servidor": bool(del_servidor), "programas": bool(set(limpios) - del_servidor)}


# ── Habilidades (lo que el agente aprende) ─────────────────────────────────

def _nombre_habilidad(nombre: str) -> str:
    plano = unicodedata.normalize("NFKD", str(nombre or "")).encode("ascii", "ignore").decode().lower()
    plano = re.sub(r"[^a-z0-9]+", "-", plano).strip("-")[:50]
    if not plano:
        raise ErrorPanel("la habilidad necesita un nombre")
    return plano


def habilidades_lista() -> list:
    if not HABILIDADES.is_dir():
        return []
    res = []
    for f in sorted(HABILIDADES.glob("*.md")):
        texto = f.read_text(encoding="utf-8", errors="replace")
        borrador = texto.startswith("<!-- borrador -->")
        res.append({"nombre": f.stem, "borrador": borrador, "texto": texto.replace("<!-- borrador -->\n", "", 1)})
    return res


def habilidad_guardar(datos: dict) -> dict:
    nombre = _nombre_habilidad(datos.get("nombre"))
    texto = str(datos.get("texto") or "").strip()
    if not texto:
        raise ErrorPanel("la habilidad está vacía")
    marca = "<!-- borrador -->\n" if datos.get("borrador") else ""
    _escribir(HABILIDADES / f"{nombre}.md", marca + texto[:4000] + "\n")
    return {"ok": True, "nombre": nombre}


def habilidad_borrar(datos: dict) -> dict:
    (HABILIDADES / f"{_nombre_habilidad(datos.get('nombre'))}.md").unlink(missing_ok=True)
    return {"ok": True}


def _palabras(texto: str) -> set:
    return {p for p in re.findall(r"[a-záéíóúñ0-9_]{4,}", texto.lower())}


def habilidades_para(tarea: str, elegidas: list | None, automaticas: bool) -> list:
    """Las elegidas, más hasta 2 aprobadas (nunca borradores) que compartan al menos 3 palabras con la tarea."""
    todas = {h["nombre"]: h for h in habilidades_lista() if not h["borrador"]}
    usar = [todas[n] for n in (elegidas or []) if n in todas]
    if automaticas:
        t = _palabras(tarea)
        parecidas = sorted(((len(t & _palabras(h["texto"])), n) for n, h in todas.items()), reverse=True)
        usar += [todas[n] for puntos, n in parecidas[:2] if puntos >= 3 and todas[n] not in usar]
    return usar


def destilar_habilidad(id_trabajo: str) -> dict:
    """El modelo local resume un encargo terminado en una habilidad; queda en BORRADOR hasta que la apruebes."""
    ident = _id_valido(id_trabajo)
    carpeta = RAIZ / "logs" / "agente" / ident
    informe = carpeta / "informe.md"
    if not informe.is_file():
        raise ErrorPanel("ese encargo aún no tiene informe")
    srv = _mcp()
    if not srv._servidor_vivo():
        raise ErrorPanel("el servidor está apagado")
    r = srv.xeiron_tarea(
        "Este es el informe de un encargo de un agente de programación. Escribe en español una HABILIDAD reutilizable "
        "para encargos parecidos, en menos de 200 palabras: título, cuándo usarla, pasos y errores a evitar. "
        "Solo lo que se desprende del informe; sin rutas absolutas ni datos personales.",
        [str(informe)], max_tokens=800)
    if r.startswith("Error:"):
        raise ErrorPanel(r, 502)
    texto = r.split("\n---\nModelo local:")[0].strip()
    titulo = re.sub(r"(?i)^t[ií]tulo\s*:", "", texto.splitlines()[0].strip("# *").replace("*", "")) if texto else ""
    return habilidad_guardar({"nombre": titulo or ident, "texto": texto, "borrador": True})


# ── Agente y tareas sobre ficheros ─────────────────────────────────────────

_al_terminar: set = set()        # encargos de los que hay que destilar una habilidad


def agente_lanzar(datos: dict) -> dict:
    tarea = str(datos.get("tarea") or "").strip()
    carpeta = str(datos.get("carpeta") or "").strip()
    if not tarea or not carpeta:
        raise ErrorPanel("faltan la tarea y la carpeta")
    if not Path(carpeta).is_absolute() or not Path(carpeta).is_dir():
        raise ErrorPanel("la carpeta debe ser absoluta y existir")
    usadas = habilidades_para(tarea, datos.get("habilidades"), bool(datos.get("automaticas")))
    if usadas:
        tarea += "\n\nHabilidades de encargos anteriores (orientativas):\n" + "\n\n".join(h["texto"] for h in usadas)
    r = _mcp().xeiron_agente_lanzar(
        tarea, carpeta, modo="edicion" if datos.get("modo") == "edicion" else "lectura",
        permitir_comandos=datos.get("comandos") is True,
        max_pasos=min(max(int(datos.get("max_pasos") or 20), 1), 60))
    m = re.search(r"Agente (\S+) en marcha", r)
    if not m:
        raise ErrorPanel(r, 502)
    if datos.get("aprender"):
        _al_terminar.add(m.group(1))
    return {"ok": True, "id": m.group(1), "detalle": r, "habilidades": [h["nombre"] for h in usadas]}


def agente_continuar(datos: dict) -> dict:
    mensaje = str(datos.get("mensaje") or "").strip()
    if not mensaje:
        raise ErrorPanel("falta el mensaje")
    r = _mcp().xeiron_agente_continuar(_id_valido(datos.get("id")), mensaje)
    if r.startswith("Error:"):
        raise ErrorPanel(r, 502)
    return {"ok": True, "detalle": r}


def agente_cancelar(datos: dict) -> dict:
    return {"ok": True, "detalle": _mcp().xeiron_agente_cancelar(_id_valido(datos.get("id")))}


def agente_pasos(ident: str, n: int = 60) -> dict:
    f = RAIZ / "logs" / "agente" / _id_valido(ident) / "pasos.jsonl"
    pasos = []
    try:
        for linea in f.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]:
            p = json.loads(linea)
            pasos.append({"paso": p.get("paso"), "tipo": p.get("tipo"), "nombre": p.get("nombre"), "ok": p.get("ok"),
                          "texto": str(p.get("resultado") or p.get("texto") or "")[:600]})
    except (OSError, ValueError):
        pass
    return {"pasos": pasos}


def tarea_ficheros(datos: dict) -> dict:
    instruccion = str(datos.get("instruccion") or "").strip()
    if not instruccion:
        raise ErrorPanel("falta la instrucción")
    rutas = [str(r).strip() for r in (datos.get("rutas") or []) if str(r).strip()]
    subidos = datos.get("archivos") or []
    if subidos:
        destino = SUBIDAS / str(time.time_ns())
        destino.mkdir(parents=True, exist_ok=True)
        if not all(isinstance(a, dict) for a in subidos):
            raise ErrorPanel("archivos no válidos")
        for a in subidos[:20]:
            nombre = Path(str(a.get("nombre") or "fichero.txt")).name.lstrip(".") or "fichero.txt"
            (destino / nombre).write_text(str(a.get("contenido") or ""), encoding="utf-8")
            rutas.append(str(destino / nombre))
    if not rutas:
        raise ErrorPanel("añade algún fichero o ruta")
    r = _mcp().xeiron_tarea(instruccion, rutas, razonar=datos.get("razonar") is True)
    if r.startswith("Error:"):
        raise ErrorPanel(r, 502)
    return {"ok": True, "respuesta": r}


# ── Cambios del agente: ver y deshacer ─────────────────────────────────────

def _cambios(ident: str) -> tuple:
    """(carpeta del encargo, carpeta del registro, {ruta relativa: es_nuevo}) de un encargo."""
    dir_ = AGENTES / _id_valido(ident)
    est, conv = _leer_json(dir_ / "estado.json", None), _leer_json(dir_ / "conversacion.json", {})
    if est is None:
        raise ErrorPanel("no existe ese encargo", 404)
    return Path(est.get("carpeta") or ""), dir_, dict(conv.get("originales") or {}), est


def _dentro(base: Path, rel: str) -> Path:
    p = (base / rel).resolve()
    if not base.is_absolute() or not p.is_relative_to(base.resolve()):
        raise ErrorPanel(f"ruta fuera de la carpeta: {rel}")
    return p


def agente_diff(ident: str) -> dict:
    """Diferencia de cada fichero que tocó el agente entre el original guardado y lo que hay ahora en disco."""
    carpeta, dir_, originales, est = _cambios(ident)
    res = []
    for rel, nuevo in originales.items():
        actual, antes = _dentro(carpeta, rel), dir_ / "originales" / rel
        leer = lambda p: p.read_text(encoding="utf-8", errors="replace").splitlines() if p.is_file() else []
        a, b = [] if nuevo else leer(antes), leer(actual)
        lineas = list(difflib.unified_diff(a, b, "antes", "ahora", lineterm="", n=3))[2:]
        res.append({"ruta": rel, "nuevo": bool(nuevo), "mas": sum(x[0] == "+" for x in lineas), "menos": sum(x[0] == "-" for x in lineas),
                    "lineas": lineas[:3000]})
    return {"ficheros": res, "carpeta": str(carpeta), "estado": est.get("estado")}


def agente_deshacer(datos: dict) -> dict:
    """Devuelve un fichero a como estaba antes del encargo. Lo que hay ahora se guarda en <registro>/deshecho/."""
    carpeta, dir_, originales, est = _cambios(datos.get("id"))
    rel = str(datos.get("ruta") or "")
    if rel not in originales:
        raise ErrorPanel("el agente no tocó ese fichero")
    if est.get("estado") == "en_curso":
        raise ErrorPanel("el encargo sigue en marcha: cancélalo antes")
    actual, antes = _dentro(carpeta, rel), dir_ / "originales" / rel
    if not originales[rel] and not antes.is_file():
        raise ErrorPanel("falta el original guardado", 500)
    copia = dir_ / "deshecho" / str(time.time_ns()) / rel
    if actual.is_file():
        copia.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(actual), copia) if originales[rel] else shutil.copy2(actual, copia)
    if not originales[rel]:
        actual.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(antes, actual)
    return {"ok": True, "copia": str(copia) if copia.is_file() else ""}


# ── Plantillas de texto (chat y encargos) ──────────────────────────────────

def plantillas_lista() -> list:
    return _leer_json(PLANTILLAS, [])


def plantilla_guardar(datos: dict) -> dict:
    nombre, texto, tipo = str(datos.get("nombre") or "").strip()[:60], str(datos.get("texto") or "").strip(), datos.get("tipo")
    if tipo not in ("chat", "agente") or not nombre:
        raise ErrorPanel("faltan el nombre o el tipo")
    with _CERROJO:
        lista = [p for p in plantillas_lista() if (p["nombre"], p["tipo"]) != (nombre, tipo)]
        if texto:                                # sin texto, se borra
            lista.append({"nombre": nombre, "tipo": tipo, "texto": texto[:20000]})
        _escribir(PLANTILLAS, json.dumps(sorted(lista, key=lambda p: p["nombre"].lower()), ensure_ascii=False, indent=1))
    return {"ok": True}


# ── Interior del motor ─────────────────────────────────────────────────────

class SinServidor(ErrorPanel):
    """No hay nadie escuchando: se puede seguir con lo que hay en el disco."""


def apagado(url: str) -> bool:
    """¿No escucha nadie en este ordenador? Windows tarda 2 s en rechazar una conexión; un servidor local la acepta al instante."""
    u = urlsplit(url)
    if u.hostname not in _LOCALES:
        return False
    try:
        socket.create_connection((u.hostname, u.port or 80), timeout=0.4).close()
        return False
    except OSError:
        return True


def _servidor_o_disco(ruta: str, cuerpo: dict | None, en_disco) -> dict:
    try:
        if apagado(_url_servidor()):
            raise SinServidor("el servidor está apagado", 502)
        return _al_servidor(ruta, cuerpo)
    except SinServidor:
        try:
            return en_disco()
        except (fichas.ErrorFichas, ValueError) as e:
            raise ErrorPanel(str(e)) from None


def _al_servidor(ruta: str, cuerpo: dict | None = None) -> dict:
    cab = {"Content-Type": "application/json"}
    if os.environ.get("XEIRON_API_KEY"):
        cab["Authorization"] = f"Bearer {os.environ['XEIRON_API_KEY']}"
    req = urlrequest.Request(_url_servidor() + ruta, data=json.dumps(cuerpo).encode() if cuerpo is not None else None, headers=cab)
    try:
        with urlrequest.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))
    except HTTPError as e:
        try:
            detalle = json.loads(e.read().decode("utf-8")).get("detail")
        except (ValueError, AttributeError, OSError):
            detalle = None
        if e.code == 404 and detalle in (None, "Not Found"):       # la ruta no existe: servidor anterior a esta función
            raise ErrorPanel("este servidor no trae esta función: reinícialo con la versión nueva", 502) from None
        raise ErrorPanel(str(detalle or f"HTTP {e.code}"), 502) from None
    except (URLError, OSError, ValueError) as e:
        if isinstance(getattr(e, "reason", e), ConnectionRefusedError):
            raise SinServidor("el servidor está apagado", 502) from None
        raise ErrorPanel("el servidor no contesta", 502) from None


def motor(q: dict) -> dict:
    """Lee el interior del modelo y, si la vista está abierta, renueva la vigilancia."""
    if q.get("mirar"):
        capa = str(q.get("capa") or "")
        _al_servidor("/xeiron/monitor/vigilar", {"capa": int(capa) if capa.isdigit() else None, "segundos": 12, "cada": int(q.get("cada") or 0),
                                                  "atencion": bool(q.get("mapas"))})
    return _al_servidor(f"/xeiron/monitor?mapas={'true' if q.get('mapas') else 'false'}&desde={float(q.get('desde') or 0)}")


# ── Búsqueda en lo ya hecho ────────────────────────────────────────────────

def buscar(q: str, maximo: int = 40) -> dict:
    q = (q or "").strip().lower()
    if len(q) < 3:
        raise ErrorPanel("escribe al menos 3 caracteres")
    fuentes = []
    for c in chats_lista():
        d = _leer_json(CHATS / f"{c['id']}.json", {})
        texto = "\n".join(_texto_de(m.get("content")) for m in d.get("messages", []))
        fuentes.append(("chat", c["id"], c["titulo"], texto))
    base = RAIZ / "logs" / "agente"
    if base.is_dir():
        for d in sorted((x for x in base.iterdir() if x.is_dir()), reverse=True)[:300]:
            e = _leer_json(d / "estado.json", {})
            informe = d / "informe.md"
            texto = e.get("tarea", "") + "\n" + (informe.read_text(encoding="utf-8", errors="replace")
                                                 if informe.is_file() else "")
            fuentes.append(("agente", d.name, e.get("tarea", d.name)[:80], texto))
    fuentes += [("habilidad", h["nombre"], h["nombre"], h["texto"]) for h in habilidades_lista()]
    res = []
    for tipo, ident, titulo, texto in fuentes:
        i = texto.lower().find(q)
        if i >= 0:
            res.append({"tipo": tipo, "id": ident, "titulo": titulo,
                        "extracto": texto[max(0, i - 80): i + 160].replace("\n", " ")})
            if len(res) >= maximo:
                break
    return {"resultados": res}


# ── Tareas programadas ─────────────────────────────────────────────────────

def programadas_lista() -> list:
    return _leer_json(PROGRAMADAS, [])


def programada_guardar(datos: dict) -> dict:
    tipo = datos.get("tipo")
    if tipo not in ("agente", "tarea"):
        raise ErrorPanel("tipo: agente o tarea")
    nombre, instruccion = str(datos.get("nombre") or "").strip(), str(datos.get("instruccion") or "").strip()
    donde = str(datos.get("donde") or "").strip()
    if not nombre or not instruccion or not donde:
        raise ErrorPanel("faltan nombre, instrucción o carpeta/ficheros")
    hora, cada = str(datos.get("hora") or "").strip(), int(datos.get("cada_min") or 0)
    if hora and not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", hora):
        raise ErrorPanel("hora en formato HH:MM")
    if not hora and cada < 5:
        raise ErrorPanel("indica una hora o un intervalo de 5 minutos o más")
    with _CERROJO:
        lista = programadas_lista()
        lista.append({"id": f"p{time.time_ns()}", "nombre": nombre[:80], "tipo": tipo,
                      "instruccion": instruccion, "donde": donde, "hora": hora, "cada_min": 0 if hora else cada,
                      "activa": True, "ultima": 0 if not hora else time.time(), "resultado": ""})
        _escribir(PROGRAMADAS, json.dumps(lista, ensure_ascii=False, indent=1))
    return {"ok": True}


def programada_cambiar(datos: dict) -> dict:
    ident = _id_valido(datos.get("id"))
    with _CERROJO:
        lista = programadas_lista()
        if datos.get("borrar"):
            lista = [p for p in lista if p["id"] != ident]
        else:
            for p in lista:
                if p["id"] == ident:
                    p["activa"] = bool(datos.get("activa"))
        _escribir(PROGRAMADAS, json.dumps(lista, ensure_ascii=False, indent=1))
    return {"ok": True}


def toca(p: dict, ahora: float) -> bool:
    if not p.get("activa"):
        return False
    if p.get("hora"):
        h, m = map(int, p["hora"].split(":"))
        t = time.localtime(ahora)
        cita = time.mktime((t.tm_year, t.tm_mon, t.tm_mday, h, m, 0, 0, 0, -1))
        return p.get("ultima", 0) < cita <= ahora
    return ahora - p.get("ultima", 0) >= p["cada_min"] * 60


def _ejecutar_programada(p: dict) -> str:
    """Siempre en solo lectura y sin comandos, y nunca arranca el servidor: no ocupa la GPU por su cuenta."""
    if not _mcp()._servidor_vivo():
        return "omitida: el servidor estaba apagado"
    try:
        if p["tipo"] == "agente":
            return "lanzado " + agente_lanzar({"tarea": p["instruccion"], "carpeta": p["donde"],
                                               "modo": "lectura"})["id"]
        rutas = [r for r in re.split(r"[;\n]", p["donde"]) if r.strip()]
        return tarea_ficheros({"instruccion": p["instruccion"], "rutas": rutas})["respuesta"][:4000]
    except (ErrorPanel, ValueError, OSError) as e:
        return f"error: {e}"


def vuelta_programador(ahora: float | None = None) -> None:
    ahora = ahora or time.time()
    for p in programadas_lista():
        if not toca(p, ahora):
            continue
        resultado = _ejecutar_programada(p)
        with _CERROJO:
            lista = programadas_lista()
            for q in lista:
                if q["id"] == p["id"]:
                    q.update(ultima=ahora, resultado=resultado)
            _escribir(PROGRAMADAS, json.dumps(lista, ensure_ascii=False, indent=1))
    for ident in list(_al_terminar):
        e = _leer_json(RAIZ / "logs" / "agente" / _id_valido(ident) / "estado.json", {})
        if e.get("estado") and e["estado"] != "en_curso":
            _al_terminar.discard(ident)
            if e["estado"] == "terminado":
                try:
                    destilar_habilidad(ident)
                except (ErrorPanel, OSError):
                    pass


def bucle_programador(cada_s: float = 20.0) -> None:
    while True:
        try:
            vuelta_programador()
        except Exception as e:  # el hilo no debe morir
            print(f"[panel] programador: {e}", flush=True)
        time.sleep(cada_s)


# ── Descargas ──────────────────────────────────────────────────────────────

def _vram_total() -> float | None:
    """MiB de la tarjeta que usa XEIRON (la 0)."""
    gpus = equipo.gpus() or [{}]
    return gpus[0].get("total_mb")


def _reescanear() -> None:
    """El servidor ve el modelo nuevo sin reiniciarlo."""
    _al_servidor("/xeiron/rescan", {})


def _modelo_borrar(d: dict) -> dict:
    if apagado(_url_servidor()):
        cargados = set()
    else:
        try:
            cargados = {m["model_id"] for m in _al_servidor("/xeiron/models").get("models", []) if m.get("loaded")}
        except SinServidor:
            cargados = set()
    return descargas.borrar(d, cargados, _reescanear)


# ── Rutas ──────────────────────────────────────────────────────────────────

def _ctx(q: dict) -> int:
    return int(q.get("ctx") or 0)


def _ruta_modelo(tipo: str, d: dict) -> str:
    return f"/xeiron/{tipo}/" + quote(str(d.get("model_id") or d.get("id") or ""), safe="")


def _campos(d: dict, *nombres: str) -> dict:
    return {k: d[k] for k in nombres if k in d}


def _ficha_guardar(d: dict, c: dict) -> dict:
    return _servidor_o_disco(_ruta_modelo("ficha", d), c, lambda: fichas.guardar(str(d.get("model_id") or ""), **c))


def _ficha_plan(d: dict, c: dict) -> dict:
    return _servidor_o_disco(_ruta_modelo("plan", d), c, lambda: fichas.plan(str(d.get("model_id") or ""), **c))


def _roles_guardar(c: dict) -> dict:
    return _servidor_o_disco("/xeiron/roles", c, lambda: fichas.guardar_roles(c))


GET = {
    "ficha": lambda q: _servidor_o_disco(_ruta_modelo("ficha", q), None, lambda: fichas.ficha(str(q.get("model_id") or ""))),
    "roles": lambda q: _servidor_o_disco("/xeiron/roles", None, fichas.roles),
    "estadisticas": lambda q: analisis.detalle(int(q.get("dias") or 30), str(q.get("modelo") or "")),
    "estadisticas/agentes": lambda q: analisis.agentes(int(q.get("dias") or 30)),
    "estadisticas.csv": lambda q: {"csv": analisis.csv_texto(q.get("tabla", "usos"))},
    "equipo/reparto": lambda q: dict(equipo.reparto(), discos=equipo.discos()),
    "motor": motor,
    "descargas": lambda q: descargas.lista(_vram_total(), q.get("refrescar") == "1"),
    "descargas/estado": lambda q: descargas.estado(),
    "benchmark": lambda q: dict(benchmark.estado(), resultados=benchmark.resultados(), envio=bool(benchmark.destino()), lote=benchmark.lote()),
    "benchmark/vivo": lambda q: benchmark.vivo(int(q.get("n") or 0), int(q.get("desde") or 0)),
    "benchmark/modelos": lambda q: {"modelos": [m["model_id"] for m in benchmark.modelos()]},
    "orquestadores": lambda q: orquestadores.estado(str(q.get("modelo") or ""), _ctx(q)),
    "orquestadores/salida": lambda q: orquestadores.salida(str(q.get("id") or "")),
    "imagen": lambda q: imagenes.estado(str(q.get("id") or "")),
    "agente/diff": lambda q: agente_diff(q.get("id", "")),
    "plantillas": lambda q: {"plantillas": plantillas_lista()},
    "chats": lambda q: {"chats": chats_lista()},
    "chat": lambda q: chat_leer(q.get("id", "")),
    "servidor": lambda q: servidor_estado(),
    "ajustes": lambda q: ajustes_leer(),
    "habilidades": lambda q: {"habilidades": habilidades_lista()},
    "pasos": lambda q: agente_pasos(q.get("id", "")),
    "buscar": lambda q: buscar(q.get("q", "")),
    "programadas": lambda q: {"programadas": programadas_lista()},
}
POST = {
    "ficha/guardar": lambda d: _ficha_guardar(d, _campos(d, "perfil", "ajustes", "guardar_como", "borrar_perfil")),
    "ficha/plan": lambda d: _ficha_plan(d, _campos(d, "perfil", "ajustes")),
    "roles/guardar": lambda d: _roles_guardar(_campos(d, "ligero", "pesado")),
    "chat/guardar": chat_guardar, "chat/borrar": chat_borrar,
    "servidor/arrancar": servidor_arrancar, "servidor/parar": servidor_parar,
    "ajustes": ajustes_guardar, "acceso/crear": lambda d: {"ruta": app.crear_acceso()},
    "agente/lanzar": agente_lanzar, "agente/continuar": agente_continuar, "agente/cancelar": agente_cancelar,
    "agente/deshacer": agente_deshacer, "plantillas/guardar": plantilla_guardar,
    "orquestadores/conectar": lambda d: orquestadores.conectar(str(d.get("cual") or ""), d.get("modelo"), _ctx(d), d.get("por_defecto") is True),
    "orquestadores/encargar": lambda d: orquestadores.encargar(str(d.get("cual") or ""), d.get("modelo"), d.get("tarea"), str(d.get("carpeta") or "").strip()),
    "orquestadores/cancelar": lambda d: orquestadores.cancelar(str(d.get("id") or "")),
    "imagen/generar": imagenes.generar,
    "descargas/bajar": lambda d: descargas.descargar(d, _reescanear),
    "descargas/pausar": descargas.pausar, "descargas/descartar": descargas.descartar,
    "modelos/borrar_previa": descargas.borrar_previa, "modelos/borrar": _modelo_borrar,
    "benchmark/probar": benchmark.probar, "benchmark/cancelar": benchmark.cancelar, "benchmark/borrar": benchmark.borrar,
    "benchmark/enviar": benchmark.enviar,
    "benchmark/descartar-lote": benchmark.descartar_lote, "benchmark/informe": informe_bench.crear,
    "tarea": tarea_ficheros,
    "habilidades/guardar": habilidad_guardar, "habilidades/borrar": habilidad_borrar,
    "habilidades/destilar": lambda d: destilar_habilidad(d.get("id")),
    "programadas/guardar": programada_guardar, "programadas/cambiar": programada_cambiar,
}
