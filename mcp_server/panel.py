# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# mcp_server/panel.py
# -*- coding: utf-8 -*-
"""
Panel de monitorización XEIRON (inspirado en el Monitor de Strata).

Servidor HTTP minimalista (solo stdlib) que:
  - Sirve la interfaz web `panel_web/panel.html`.
  - Hace de proxy hacia el servidor XEIRON (telemetría, modelos, carga/descarga),
    así el navegador no tiene problemas de CORS ni necesita conocer la URL real.
  - Mantiene un historial en memoria (últimos N puntos) de GPU/VRAM/tok/s para las gráficas.
  - Registra las llamadas de las herramientas MCP si se las envían a /api/mcp-log (opcional).

Es un proceso independiente del servidor MCP stdio (que NO puede usar stdout/HTTP).
Uso (lo lanza el operador, ver scripts-transformer/server/launch_panel.bat):
  python -m mcp_server.panel --port 8765 --xeiron-url http://127.0.0.1:8080
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import request as urlrequest
from urllib.parse import parse_qs, urlsplit
from urllib.error import URLError, HTTPError

if __package__ in (None, ""):                # ejecutado como script suelto
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp_server import analisis, descargas, equipo, estadisticas, fichas, firmas, imagenes, panel_api, panel_auto
from mcp_server import memoria as _memoria
from nucleo.red import host_admitido

VERSION = panel_auto.version()           # la del código con el que arrancó este proceso


class ServidorPanel(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"    # en Windows dejaría que dos paneles compartieran el puerto
    request_queue_size = 128                 # con las 5 de fábrica, al abrir la página se rechazaban ficheros y salía con medio menú

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):      # la página se cerró o cambió antes de recibir la respuesta: normal
            super().handle_error(request, client_address)


_WEB = Path(__file__).resolve().parent / "panel_web"
_ID_AGENTE = re.compile(r"[A-Za-z0-9_]{1,40}")


def _out(msg: str) -> None:
    """Salida verbose (ROL §4). Degrada a ASCII si XEIRON_ASCII=1 o stdout no es TTY."""
    if os.environ.get("XEIRON_ASCII") == "1" or not sys.stdout.isatty():
        msg = msg.encode("ascii", "replace").decode("ascii")
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:                       # salida redirigida en cp1252: un icono no puede impedir que el panel arranque
        print(msg.encode("ascii", "replace").decode(), flush=True)


_RAIZ = Path(__file__).resolve().parent.parent   # raíz de xeiron
_NO_VENTANA = 0x08000000 if os.name == "nt" else 0   # CREATE_NO_WINDOW


def gpu_local() -> dict:
    """Lectura directa de GPU con nvidia-smi (no depende del servidor XEIRON)."""
    import subprocess
    try:
        q = "name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"
        s = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, errors="replace", timeout=5, creationflags=_NO_VENTANA)
        if s.returncode != 0:
            return {"error": s.stderr.strip() or "nvidia-smi falló"}
        n, u, t, ut, te, pw = [x.strip() for x in s.stdout.splitlines()[0].split(",")]
        f = lambda v: float(v) if v.replace(".", "", 1).isdigit() else None
        return {"name": n, "vram_used_mb": f(u), "vram_total_mb": f(t),
                "vram_used_pct": round(100 * float(u) / float(t), 1) if f(u) and f(t) else None,
                "gpu_utilization": f(ut), "temperature_c": f(te), "power_w": f(pw)}
    except (OSError, ValueError, IndexError) as e:
        return {"error": f"nvidia-smi no disponible: {e}"}


def modelos_locales() -> tuple:
    """Los modelos del disco, sin pedir nada al servidor, y el motivo si no se han podido leer."""
    try:
        propios = fichas.ajustados()
        return [dict({k: v for k, v in m.items() if k != "capacidades"}, ajustado=m["model_id"] in propios) for m in fichas.modelos()], ""
    except fichas.ErrorFichas as e:
        return [], str(e)


def _cabida_modelo(m: dict, vram_mb) -> dict | None:
    """Cabida de un modelo de la lista, o None si no se puede calcular (nunca debe romper la ruta)."""
    try:
        if not vram_mb:
            return None
        gb = m.get("file_size_gb")
        if not isinstance(gb, (int, float)) or gb <= 0:
            return None
        nombre = (m.get("model_id") or "").replace("_", "-") + ".xeiron"
        return descargas.cabida(m.get("type") or "", nombre, round(gb * 1024 ** 3), vram_mb)
    except Exception:
        return None


def _con_cabida(modelos: list, vram_mb) -> list:
    """Añade "cabida" a cada modelo que se pueda calcular; los demás quedan sin el campo."""
    if not vram_mb:
        return modelos
    res = []
    for m in modelos:
        cabida = _cabida_modelo(m, vram_mb)
        res.append(dict(m, cabida=cabida) if cabida is not None else m)
    return res


def logs_recientes(n: int = 12, lineas: int = 25) -> list:
    """Últimos logs de /logs con su cola de texto (trazabilidad del ecosistema, ROL §2.1)."""
    base = _RAIZ / "logs"
    if not base.is_dir():
        return []
    ficheros = sorted((f for f in base.iterdir() if f.is_file()), key=lambda f: f.stat().st_mtime, reverse=True)[:n]
    res = []
    for f in ficheros:
        try:
            with open(f, "rb") as fh:
                # Los logs hechos con Tee-Object de PowerShell son UTF-16 LE (BOM FF FE): cortar en byte par
                utf16 = fh.read(2) == b"\xff\xfe"
                inicio = max(2 if utf16 else 0, f.stat().st_size - 8192)
                fh.seek(inicio - inicio % 2 if utf16 else inicio)
                cola = fh.read().decode("utf-16-le" if utf16 else "utf-8", "replace").splitlines()[-lineas:]
        except OSError:
            cola = []
        res.append({"nombre": f.name, "mtime": f.stat().st_mtime, "kb": round(f.stat().st_size / 1024, 1), "cola": cola})
    return res


def salidas_recientes(n: int = 15) -> list:
    """Últimos ficheros generados en /outputs."""
    base = _RAIZ / "outputs"
    if not base.is_dir():
        return []
    # scandir: en Windows trae fecha y tamaño con el listado; con rglob + stat eran ~9 s para 29.000 ficheros
    fich, pendientes = [], [str(base)]
    while pendientes:
        try:
            with os.scandir(pendientes.pop()) as entradas:
                for e in entradas:
                    if e.is_dir(follow_symlinks=False):
                        pendientes.append(e.path)
                    else:
                        st = e.stat(follow_symlinks=False)
                        fich.append((st.st_mtime, e.path, st.st_size))
        except OSError:
            pass
    return [{"ruta": os.path.relpath(p, _RAIZ), "mtime": m, "kb": round(t / 1024, 1)}
            for m, p, t in heapq.nlargest(n, fich)]


def agentes_recientes(n: int = 20) -> list:
    """Trabajos del agente autónomo, leídos de logs/agente/<id>/estado.json."""
    base = _RAIZ / "logs" / "agente"
    if not base.is_dir():
        return []
    res = []
    for d in sorted((x for x in base.iterdir() if x.is_dir()), key=lambda x: x.name, reverse=True)[:n]:
        try:
            res.append(json.loads((d / "estado.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return res


def informe_agente(id_trabajo: str) -> str | None:
    if not _ID_AGENTE.fullmatch(id_trabajo or ""):
        return None
    base = _RAIZ / "logs" / "agente" / id_trabajo
    for nombre in ("informe.md", "pasos.jsonl"):       # en curso todavía no hay informe: se ven los pasos
        try:
            return (base / nombre).read_text(encoding="utf-8", errors="replace")[-60000:]
        except OSError:
            continue
    return None


def _memoria_agente():
    """La memoria permanente del agente, o None si está desactivada (XEIRON_AGENTE_MEMORIA=off)."""
    if os.environ.get("XEIRON_AGENTE_MEMORIA", "").lower() in ("off", "0", "no"):
        return None
    try:
        return _memoria.MemoriaAgente(_memoria.DIR_MEMORIA)
    except OSError:
        return None


def memoria_estado() -> dict:
    mem = _memoria_agente()
    if mem is None:
        return {"activa": False, "recuerdos": []}
    try:
        usado = len((mem.carpeta / _memoria.NOMBRE_INDICE).read_text(encoding="utf-8"))
    except OSError:
        usado = 0
    return {"activa": True, "carpeta": str(mem.carpeta), "recuerdos": mem.listar(),
            "indice_usado": usado, "indice_max": _memoria.MAX_INDICE_CARACTERES}


def memoria_leer(nombre: str) -> str | None:
    mem = _memoria_agente()
    try:
        return mem.leer(nombre) if mem is not None else None
    except _memoria.ErrorMemoria:
        return None


def memoria_olvidar(nombre: str) -> dict:
    mem = _memoria_agente()
    if mem is None:
        return {"error": "la memoria está desactivada"}
    try:
        return {"ok": True, "archivo": mem.olvidar(nombre)}
    except _memoria.ErrorMemoria as e:
        return {"error": str(e)}


# Órdenes del panel que se cuentan. Las tareas y el agente ya las cuenta el decorador del MCP.
_IMAGENES = {"/favicon.ico": ("xeiron.ico", "image/x-icon"), "/icono.png": ("icono.png", "image/png"), "/logo.svg": ("logo.svg", "image/svg+xml")}
_CONTADAS = {"servidor/arrancar": "arrancar servidor", "servidor/parar": "parar servidor", "ajustes": "guardar ajustes",
             "habilidades/guardar": "guardar habilidad", "habilidades/destilar": "proponer habilidad",
             "programadas/guardar": "programar tarea", "agente/deshacer": "deshacer cambio del agente",
             "orquestadores/conectar": "conectar orquestador", "orquestadores/encargar": "encargo a orquestador",
             "imagen/generar": "generar imagen", "descargas/bajar": "bajar modelo", "modelos/borrar": "borrar modelo", "benchmark/probar": "benchmark",
             "benchmark/enviar": "enviar reporte"}


class Estado:
    """Estado compartido: historial de telemetría y cola de eventos de herramientas MCP."""

    def __init__(self, xeiron_url: str, intervalo: float, max_hist: int):
        self.xeiron_url = xeiron_url.rstrip("/")
        self.intervalo = intervalo
        self.historial = deque(maxlen=max_hist)   # puntos {t, vram_pct, gpu_util, temp, tok_s}
        self.eventos = deque(maxlen=100)          # llamadas MCP recientes
        self.ultimo = {}                          # última telemetría cruda
        self.error = None
        self.xeiron_ok = False
        self.cargando: dict | None = None         # la carga pedida desde aquí: {modelo, desde, fin}
        self.sin_contestar = 0.0                  # desde cuándo acepta conexiones pero no responde (lo bloquea una carga)
        self.t_bien = 0.0                         # cuándo empezó la última lectura que salió bien
        self.lock = threading.Lock()
        self.pc: dict = {}                        # última lectura del equipo (CPU, RAM, temperaturas...)
        self.minuto: list = []                    # lecturas pendientes de resumir en la base de datos
        self.t_minuto = time.time()
        self.velocidades: dict = {}               # última petición y medias del modelo cargado
        self._clave_vel, self._t_vel = None, 0.0
        self._marca: tuple | None = None          # (hora, segundos de la petición, tokens) de la lectura anterior

    def _ritmo(self, inf: dict, t: float) -> float:
        """Velocidad de ahora mismo: tokens entre dos lecturas. La del servidor es la media desde que empezó la petición."""
        antes, n, lleva = self._marca, inf.get("active_tokens") or 0, inf.get("active_elapsed_s") or 0
        self._marca = (t, lleva, n) if inf.get("active") and n else None
        if not self._marca:
            return 0
        if antes and lleva > antes[1] and n >= antes[2] and t > antes[0]:
            return round((n - antes[2]) / (t - antes[0]), 1)
        return inf.get("active_tok_s") or 0

    def _medias(self, tel: dict) -> None:
        """Rehace las medias al acabar una petición o cambiar de modelo, y cada 10 s por si el registro iba con retraso."""
        modelo = (tel.get("loaded_models") or [""])[0]
        clave = (modelo, (tel.get("inference") or {}).get("total_sessions"))
        if clave != self._clave_vel or time.time() - self._t_vel > 10:
            self.velocidades = analisis.velocidades(modelo) if modelo else {}
            self._clave_vel, self._t_vel = clave, time.time()

    def xeiron(self, ruta: str, cuerpo: dict | None = None, timeout: float = 10.0) -> dict:
        """GET (o POST si hay cuerpo) a XEIRON. Devuelve dict o {'error': ...}."""
        url = f"{self.xeiron_url}{ruta}"
        try:
            if cuerpo is None:
                req = urlrequest.Request(url)
            else:
                req = urlrequest.Request(url, data=json.dumps(cuerpo).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urlrequest.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except HTTPError as e:
            try:                                        # el servidor explica el motivo en "detail" (p. ej. no cabe en memoria)
                detalle = json.loads(e.read().decode("utf-8")).get("detail")
            except (ValueError, AttributeError, OSError):
                detalle = None
            return {"error": f"HTTP {e.code}: {detalle or e.reason}"}
        except (URLError, TimeoutError, OSError) as e:
            return {"error": f"XEIRON no accesible en {self.xeiron_url}: {e}"}
        except ValueError as e:
            return {"error": f"Respuesta no JSON: {e}"}

    def carga(self) -> dict | None:
        """La carga de un modelo en curso. Mientras dura, el servidor no contesta y parecería apagado."""
        c, ahora = self.cargando, time.time()
        if c and (not c["fin"] or (self.t_bien < c["fin"] and ahora - c["fin"] < 10)):   # al acabar, hasta leer el estado nuevo
            return {"modelo": c["modelo"], "desde": c["desde"]}
        if self.sin_contestar and ahora - self.sin_contestar < 180:                      # la ha pedido otro programa
            return {"modelo": "", "desde": self.sin_contestar}
        return None

    def sondear(self) -> None:
        """Una lectura de telemetría y del equipo; la añade al historial."""
        t0 = time.time()
        self.pc = equipo.instantanea()
        tel = self.xeiron("/xeiron/telemetry", timeout=5.0)
        t_tel = time.monotonic()
        if "error" not in tel:
            self._medias(tel)
        escucha = "error" in tel and not panel_api.apagado(self.xeiron_url)
        with self.lock:
            self.xeiron_ok = "error" not in tel
            self.t_bien = t0 if self.xeiron_ok else self.t_bien
            self.sin_contestar = (self.sin_contestar or t0) if escucha else 0.0
            if not self.xeiron_ok:
                # Modo independiente: sin XEIRON seguimos monitorizando la GPU localmente
                self.error = tel["error"]
                g = gpu_local()
                if "error" in g:
                    return
                tel = {"gpu": g, "inference": {}, "loaded_models": []}
            else:
                self.error = None
            gpu, inf = tel.get("gpu", {}), tel.get("inference", {})
            inf["ahora_tok_s"] = self._ritmo(inf, t_tel)
            self.ultimo = tel
            pc, segunda = self.pc, (self.pc.get("gpus") or [{}, {}])[1:2] or [{}]
            fila = {"cpu": pc.get("cpu"), "cpu_temp": pc.get("cpu_temp"), "ram_mb": (pc.get("ram") or {}).get("usada_mb"),
                    "gpu_uso": gpu.get("gpu_utilization"), "vram_mb": gpu.get("vram_used_mb"), "gpu_temp": gpu.get("temperature_c"),
                    "vatios": gpu.get("power_w"), "gpu2_uso": segunda[0].get("uso"), "vram2_mb": segunda[0].get("usada_mb"),
                    "gpu2_temp": segunda[0].get("temp"), "vatios2": segunda[0].get("vatios")}
            self.minuto.append(fila)
            self.historial.append({
                "t": time.time(),
                "vram_pct": gpu.get("vram_used_pct"),
                "gpu_util": gpu.get("gpu_utilization"),
                "temp": gpu.get("temperature_c"),
                "power": gpu.get("power_w"),
                "vram_mb": gpu.get("vram_used_mb"),
                "tok_s": inf["ahora_tok_s"],
                "ram_pct": (pc.get("ram") or {}).get("pct"), "pcie_rx": (pc.get("gpus") or [{}])[0].get("pcie_rx_mb"),
                "pcie_tx": (pc.get("gpus") or [{}])[0].get("pcie_tx_mb"),
                **{k: pc.get(k) for k in ("cpu", "cpu_temp", "disco_lee", "disco_escribe", "red_baja", "red_sube")},
                **{k: fila[k] for k in ("gpu2_uso", "gpu2_temp", "vatios2")},
            })

    def guardar_peticiones(self) -> None:
        """Pasa a la base de datos las peticiones que el servidor guarda en memoria (se perderían al apagarlo)."""
        r = self.xeiron("/xeiron/telemetry/history", timeout=5.0)
        if "error" not in r:
            estadisticas.guardar_peticiones(r.get("sessions") or [])

    def bucle_sondeo(self) -> None:
        """Hilo de sondeo con intervalo fijo (proceso hijo rastreable del panel, ROL §5.2)."""
        vuelta = 0
        while True:
            try:
                self.sondear()
                if self.xeiron_ok and vuelta % 5 == 0:
                    self.guardar_peticiones()
                vuelta += 1
                if time.time() - self.t_minuto >= 60:
                    analisis.guardar_equipo(self.minuto, time.time() - self.t_minuto)
                    self.minuto, self.t_minuto = [], time.time()
            except Exception as e:  # nunca matar el hilo
                with self.lock:
                    self.error = f"Fallo interno de sondeo: {e}"
            time.sleep(self.intervalo)


class Manejador(BaseHTTPRequestHandler):
    estado: Estado = None  # se inyecta en main()

    def log_message(self, fmt, *args):  # log verbose propio a stdout
        _out(f"[panel] {self.address_string()} {fmt % args}")

    def end_headers(self):                       # nadie puede meter el panel en un marco (clickjacking)
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        super().end_headers()

    def _json(self, datos, codigo=200):
        cuerpo = json.dumps(datos, ensure_ascii=False).encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def _estatico(self, nombre: str, tipo: str):
        ruta = _WEB / nombre
        if not ruta.is_file():
            return self._json({"error": f"no existe {nombre}"}, 404)
        self._bytes(ruta.read_bytes(), tipo)

    def _bytes(self, cuerpo: bytes, tipo: str):
        self.send_response(200)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def _es_local(self) -> bool:
        return panel_api.peticion_local(self.client_address[0], self.headers.get("Host"), self.headers.get("Origin"))

    def _ia(self, tabla: dict, nombre: str, argumento: dict):
        try:
            if nombre not in tabla:
                return self._json({"error": "ruta desconocida"}, 404)
            return self._json(tabla[nombre](argumento))
        except panel_api.ErrorPanel as e:
            return self._json({"error": str(e)}, e.codigo)
        except (ValueError, TypeError, AttributeError, OSError) as e:
            return self._json({"error": str(e)}, 400)

    def _retransmitir_chat(self, datos: dict):
        try:
            respuesta = panel_api.chat_stream(datos)
        except panel_api.ErrorPanel as e:
            return self._json({"error": str(e)}, e.codigo)
        except (ValueError, TypeError) as e:
            return self._json({"error": str(e)}, 400)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with respuesta:                          # al cerrar se corta también la generación en el servidor
            try:
                for linea in respuesta:
                    self.wfile.write(linea)
                    self.wfile.flush()
            except (ConnectionError, OSError):
                pass                             # el navegador pulsó «Parar»

    def _leer_json(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 <= n <= panel_api.MAX_CUERPO:
                return {}
            datos = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return {}
        return datos if isinstance(datos, dict) else {}

    def do_GET(self):
        e = self.estado
        ruta = self.path.split("?")[0]
        if ruta in ("/idioma.js", "/panel_ia.js", "/panel_monitor.js", "/panel_modelos.js", "/panel_vivo.js", "/panel_inicio.js", "/panel_ayuda.js"):
            return self._estatico(ruta[1:], "text/javascript; charset=utf-8")
        if ruta in _IMAGENES:
            return self._estatico(*_IMAGENES[ruta])
        if not host_admitido(self.headers.get("Host")):   # DNS rebinding: tampoco el estado ni los modelos
            return self._json({"error": "Host no admitido (decláralo en XEIRON_HOSTS)"}, 403)
        # Fuera de esta máquina (PANEL_HOST=0.0.0.0) solo se ve el estado y la lista de modelos
        if ruta.startswith("/api/") and ruta not in ("/api/estado", "/api/modelos") and not self._es_local():
            return self._json({"error": "solo desde esta máquina"}, 403)
        if ruta == "/api/ia/imagen/ver":
            try:
                datos, tipo = imagenes.imagen({k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()})
            except ValueError as err:
                return self._json({"error": str(err)}, 400)
            return self._bytes(datos, tipo)
        if ruta.startswith("/api/ia/"):
            q = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}
            return self._ia(panel_api.GET, ruta[len("/api/ia/"):], q)
        if ruta in ("/", "/index.html"):
            return self._estatico("panel.html", "text/html; charset=utf-8")
        if ruta == "/api/estado":
            with e.lock:
                return self._json({"xeiron_url": e.xeiron_url, "version": VERSION, "error": e.error, "xeiron_ok": e.xeiron_ok,
                                   "cargando": e.carga(), "encendiendo": not e.xeiron_ok and panel_api.servidor_estado()["en_curso"], "telemetria": e.ultimo, "velocidades": e.velocidades, "equipo": e.pc,
                                   "historial": list(e.historial), "eventos": list(e.eventos)[::-1],
                                   "ahora": time.time()})
        if ruta == "/api/modelos":
            r = {"error": "apagado"} if panel_api.apagado(e.xeiron_url) else e.xeiron("/xeiron/models")
            try:
                vram_mb = panel_api._vram_total()
            except Exception:
                vram_mb = None
            if "error" in r:  # sin XEIRON: inventario local (solo lectura, sin cargar/descargar)
                lista, fallo = modelos_locales()
                return self._json({"models": _con_cabida(firmas.completar(lista), vram_mb), "local": True, "error_xeiron": r["error"], "fallo": fallo, "vram_mb": vram_mb})
            return self._json(dict(r, models=_con_cabida(firmas.completar(r.get("models") or []), vram_mb), vram_mb=vram_mb))
        if ruta == "/api/sesiones":
            return self._json(e.xeiron("/xeiron/telemetry/history", timeout=5.0))
        if ruta == "/api/agentes":
            return self._json({"agentes": agentes_recientes()})
        if ruta == "/api/agente":
            texto = informe_agente((parse_qs(urlsplit(self.path).query).get("id") or [""])[0])
            return self._json({"texto": texto}) if texto is not None else self._json({"error": "no existe ese agente"}, 404)
        if ruta == "/api/memoria":
            nombre = (parse_qs(urlsplit(self.path).query).get("nombre") or [""])[0]
            if not nombre:
                return self._json(memoria_estado())
            texto = memoria_leer(nombre)
            return self._json({"texto": texto}) if texto is not None else self._json({"error": "no existe ese recuerdo"}, 404)
        if ruta == "/api/config":
            return self._json(panel_auto.leer_config())
        if ruta == "/api/forge":
            return self._json({"logs": logs_recientes(), "salidas": salidas_recientes(), "raiz": str(_RAIZ)})
        self._json({"error": "ruta desconocida"}, 404)

    def do_POST(self):
        e = self.estado
        ruta = self.path.split("?")[0]
        # Solo JSON: obliga al navegador a preguntar antes (preflight), así otra web no puede mandar órdenes al panel
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._json({"error": "se requiere Content-Type: application/json"}, 415)
        if not self._es_local():                 # las órdenes, solo desde esta máquina y sin Host/Origin ajenos
            return self._json({"error": "solo desde esta máquina"}, 403)
        datos = self._leer_json()
        if ruta == "/api/ia/chat":
            estadisticas.registrar("panel: chat", modelo=str(datos.get("model") or ""))
            return self._retransmitir_chat(datos)
        if ruta.startswith("/api/ia/"):
            nombre = ruta[len("/api/ia/"):]
            if nombre in _CONTADAS:
                estadisticas.registrar("panel: " + _CONTADAS[nombre])
            return self._ia(panel_api.POST, nombre, datos)
        if ruta == "/api/config":
            return self._json(panel_auto.guardar_config(datos))
        if ruta == "/api/cerrar":                # apagar XEIRON: el servidor y después este panel
            try:
                panel_api.servidor_parar()
            except (panel_api.ErrorPanel, OSError, subprocess.SubprocessError) as err:
                if datos.get("forzar") is not True:
                    return self._json({"error": f"no se ha podido parar el servidor: {err}"}, 409)
            self._json({"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True, name="cerrar").start()
            return None
        if ruta in ("/api/cargar", "/api/descargar"):
            modelo = datos.get("model_id")
            if not modelo:
                return self._json({"error": "falta model_id"}, 400)
            destino = "/xeiron/load" if ruta == "/api/cargar" else "/xeiron/unload"
            cuerpo = {"model_id": modelo}
            if ruta == "/api/cargar":  # opciones opcionales; el servidor valida los valores (400 si no valen)
                for campo in ("variant", "vision", "ctx", "profile", "draft", "force"):
                    if datos.get(campo) not in (None, ""):
                        cuerpo[campo] = datos[campo]
            if ruta == "/api/cargar":
                e.cargando = carga = {"modelo": str(modelo), "desde": time.time(), "fin": 0.0}
            try:
                res = e.xeiron(destino, cuerpo, timeout=600.0)
            finally:
                if ruta == "/api/cargar":
                    carga["fin"] = time.time()
            estadisticas.registrar("panel: " + ruta[len("/api/"):] + " modelo", "error" not in res, modelo=str(modelo))
            e.eventos.append({"t": time.time(), "accion": destino, "modelo": modelo,
                              "ok": "error" not in res, "detalle": res.get("error", "")})
            return self._json(res, 502 if "error" in res else 200)
        if ruta == "/api/memoria/olvidar":
            res = memoria_olvidar(str(datos.get("nombre") or ""))
            return self._json(res, 400 if "error" in res else 200)
        if ruta == "/api/mcp-log":  # registro opcional de herramientas MCP invocadas
            e.eventos.append({"t": time.time(), "accion": datos.get("tool", "?"),
                              "modelo": datos.get("model", ""), "ok": datos.get("ok", True),
                              "detalle": datos.get("detail", "")})
            return self._json({"ok": True})
        self._json({"error": "ruta desconocida"}, 404)


def main() -> None:
    ap = argparse.ArgumentParser(description="Panel de monitorización XEIRON")
    ap.add_argument("--host", default=os.environ.get("PANEL_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PANEL_PORT", "8765")))
    ap.add_argument("--xeiron-url", default=os.environ.get("XEIRON_SERVER_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--intervalo", type=float, default=float(os.environ.get("PANEL_INTERVALO", "2")),
                    help="segundos entre lecturas de telemetría")
    ap.add_argument("--historial", type=int, default=int(os.environ.get("PANEL_HISTORIAL", "900")),
                    help="puntos de historial en memoria")
    ap.add_argument("--ascii", action="store_true", help="salida de consola solo ASCII")
    a = ap.parse_args()
    if a.ascii:
        os.environ["XEIRON_ASCII"] = "1"

    estadisticas.ORIGEN = "panel"
    os.environ["XEIRON_SERVER_URL"] = a.xeiron_url   # chat, agente y parar usan la misma que la telemetría
    estado = Estado(a.xeiron_url, a.intervalo, a.historial)
    Manejador.estado = estado
    _out("🛰️  Panel XEIRON")
    _out(f"  ├─ XEIRON : {estado.xeiron_url}")
    _out(f"  ├─ Sondeo: cada {a.intervalo}s, {a.historial} puntos")
    _out(f"  └─ Web   : http://{a.host}:{a.port}/   (Ctrl+C para salir)")
    try:                                     # antes que los hilos: un segundo panel no debe sondear ni programar tareas
        servidor = ServidorPanel((a.host, a.port), Manejador)
    except OSError as err:
        _out(f"[panel] no se pudo abrir el puerto {a.port}: {err}. Si ya hay un panel abierto, cierra antes su ventana.")
        raise SystemExit(1)
    threading.Thread(target=estado.bucle_sondeo, daemon=True, name="sondeo").start()
    threading.Thread(target=panel_api.bucle_programador, daemon=True, name="programador").start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        _out("[panel] detenido por el operador")


if __name__ == "__main__":
    main()
