# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# -*- coding: utf-8 -*-
"""
Monitor del equipo para el panel: CPU, temperaturas, RAM y VRAM por proceso, discos y red.

Todo se lee sin permisos de administrador y sin CUDA. Lo que este PC no pueda dar queda en None y el panel lo dice.
Temperatura de CPU en Windows: no hay API pública sin controlador, así que se lee de un monitor que ya la tenga:
  1. MSI Afterburner abierto (memoria compartida MAHMSharedMemory)
  2. LibreHardwareMonitor con «Remote Web Server» activado (http://127.0.0.1:8085/data.json)
"""
from __future__ import annotations

import json
import mmap
import os
import re
import struct
import subprocess
import sys
import threading
import time
from urllib import request as urlrequest

try:
    import psutil
except ImportError:                      # el panel funciona sin él: solo se queda sin esta vista
    psutil = None
try:
    import pynvml
    pynvml.nvmlInit()
except Exception:
    pynvml = None

_NO_VENTANA = 0x08000000 if os.name == "nt" else 0
_MB = 1024 * 1024
_CERROJO = threading.Lock()
_previo: dict = {}
_lento = {"t": 0.0, "vram": None, "ram": [], "en_curso": False}
VIGENCIA_S = 20.0                        # cada cuánto se rehace la lectura cara (procesos)

# Lo que es nuestro se nombra por su línea de órdenes; el resto, por el ejecutable
_NOSOTROS = (
    (r"-m\s+nucleo\.transformer\.server", "Servidor XEIRON"), (r"-m\s+mcp_server\.panel", "Panel"),
    (r"-m\s+mcp_server\.server", "Conector MCP"), (r"-m\s+mcp_basalt", "Conector Basalt"),
    (r"nucleo[./\\]transformer|experimentos[./\\]", "Trabajo de XEIRON"), (r"ComfyUI|comfy", "ComfyUI"),
    (r"hermes", "Hermes"), (r"openclaw", "OpenClaw"),
)


def etiqueta(nombre: str, orden: str = "") -> str:
    for patron, titulo in _NOSOTROS:
        if re.search(patron, orden or "", re.I):
            return titulo
    if (nombre or "").lower().startswith("basalt"):
        return "Basalt"
    return re.sub(r"\.exe$", "", nombre or "?", flags=re.I)


# ── Temperatura de CPU ─────────────────────────────────────────────────────

def leer_afterburner(datos: bytes) -> dict:
    """Sensores de la memoria compartida de Afterburner: {nombre: valor}. Formato MAHM v2 (cadenas de 260 bytes)."""
    if len(datos) < 20:
        return {}
    firma, _ver, cabecera, n, tam = struct.unpack_from("<5I", datos, 0)
    if firma != 0x4D41484D or tam < 1304 or len(datos) < cabecera + n * tam:
        return {}
    texto = lambda o: datos[o:o + 260].split(b"\0")[0].decode("latin-1")
    res = {}
    for i in range(n):
        o = cabecera + i * tam
        valor = struct.unpack_from("<f", datos, o + 1300)[0]
        if valor < 1e30:                 # FLT_MAX = sin lectura
            res[texto(o)] = round(valor, 1)
    return res


def _afterburner() -> dict:
    if os.name != "nt":
        return {}
    try:
        # Con access=READ y sin tamaño previo, abrir una etiqueta que no existe crea una vacía: la firma lo descarta
        with mmap.mmap(-1, 4096, tagname="MAHMSharedMemory", access=mmap.ACCESS_READ) as m:
            _f, _v, cabecera, n, tam = struct.unpack_from("<5I", m, 0)
        total = cabecera + n * tam
        if not 0 < total < 4 * _MB:
            return {}
        with mmap.mmap(-1, total, tagname="MAHMSharedMemory", access=mmap.ACCESS_READ) as m:
            return leer_afterburner(m[:])
    except (OSError, ValueError, struct.error):
        return {}


def buscar_temperatura(nodo: dict, en_cpu: bool = False) -> float | None:
    """La temperatura de CPU en el árbol JSON de LibreHardwareMonitor: la del encapsulado o, si no, la mayor de los núcleos."""
    hallados: list = []

    def recorre(x, cpu):
        cpu = cpu or "cpu" in str(x.get("ImageURL", "")).lower()
        valor = str(x.get("Value", ""))
        if cpu and "°C" in valor:
            try:
                hallados.append((not re.search(r"package|tctl|tdie", x.get("Text", ""), re.I),
                                 -float(valor.split()[0].replace(",", "."))))
            except ValueError:
                pass
        for h in x.get("Children") or []:
            recorre(h, cpu)

    recorre(nodo, en_cpu)
    return -min(hallados)[1] if hallados else None


_lhm_hasta = 0.0


def temperatura_cpu() -> tuple:
    """(°C o None, de dónde sale)."""
    global _lhm_hasta
    v = _afterburner().get("CPU temperature")
    if v:
        return v, "MSI Afterburner"
    if time.time() > _lhm_hasta:
        try:
            with urlrequest.urlopen("http://127.0.0.1:8085/data.json", timeout=0.4) as r:
                v = buscar_temperatura(json.loads(r.read().decode("utf-8")))
            if v:
                return v, "LibreHardwareMonitor"
        except (OSError, ValueError):
            pass
        _lhm_hasta = time.time() + 60    # no está: no volver a probar en un minuto
    if psutil is not None and hasattr(psutil, "sensors_temperatures"):          # Linux
        t = psutil.sensors_temperatures()
        for chip in ("coretemp", "k10temp", "zenpower"):
            if t.get(chip):
                return max(x.current for x in t[chip]), chip
    return None, ""


# ── Lecturas rápidas (cada sondeo) ─────────────────────────────────────────

def _ritmo(clave: str, valor: float, ahora: float) -> float | None:
    antes = _previo.get(clave)
    _previo[clave] = (ahora, valor)
    return max(valor - antes[1], 0.0) / (ahora - antes[0]) if antes and ahora > antes[0] else None


def procesador() -> dict:
    """{"cpu", "hilos", "ram_gb"}; lo que no se pueda leer queda vacío."""
    nombre = ""
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                nombre = winreg.QueryValueEx(k, "ProcessorNameString")[0]
        else:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                nombre = next((l.split(":", 1)[1] for l in f if l.startswith("model name")), "")
    except OSError:
        pass
    return {"cpu": " ".join(nombre.replace("(R)", "").replace("(TM)", "").split()), "hilos": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30) if psutil is not None else None}


def driver() -> str:
    try:
        v = pynvml.nvmlSystemGetDriverVersion()
        return v.decode() if isinstance(v, bytes) else str(v)
    except Exception:                        # sin pynvml o sin tarjeta NVIDIA
        return ""


def gpus() -> list:
    if pynvml is None:
        return []
    res = []
    for i in range(pynvml.nvmlDeviceGetCount()):
        def lee(f, *a):
            try:
                return f(h, *a)
            except Exception:            # cada GPU y controlador dan unas cosas y no otras
                return None
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        except Exception:
            continue
        nombre = lee(pynvml.nvmlDeviceGetName) or "GPU"
        uso, vatios = lee(pynvml.nvmlDeviceGetUtilizationRates), lee(pynvml.nvmlDeviceGetPowerUsage)
        limite = lee(pynvml.nvmlDeviceGetEnforcedPowerLimit)
        rx = lee(pynvml.nvmlDeviceGetPcieThroughput, pynvml.NVML_PCIE_UTIL_RX_BYTES)
        tx = lee(pynvml.nvmlDeviceGetPcieThroughput, pynvml.NVML_PCIE_UTIL_TX_BYTES)
        res.append({
            "indice": i, "nombre": nombre.decode() if isinstance(nombre, bytes) else nombre,
            "usada_mb": round(mem.used / _MB), "total_mb": round(mem.total / _MB),
            "uso": uso.gpu if uso else None, "uso_memoria": uso.memory if uso else None,
            "temp": lee(pynvml.nvmlDeviceGetTemperature, pynvml.NVML_TEMPERATURE_GPU),
            "vatios": round(vatios / 1000, 1) if vatios is not None else None,
            "limite_w": round(limite / 1000) if limite else None,
            "mhz": lee(pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_SM),
            "mhz_mem": lee(pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_MEM),
            "pantalla": bool(lee(pynvml.nvmlDeviceGetDisplayActive)),
            "ventilador": lee(pynvml.nvmlDeviceGetFanSpeed),
            "pcie_rx_mb": round(rx / 1024, 1) if rx is not None else None,
            "pcie_tx_mb": round(tx / 1024, 1) if tx is not None else None,
            "pcie": [lee(pynvml.nvmlDeviceGetCurrPcieLinkGeneration), lee(pynvml.nvmlDeviceGetCurrPcieLinkWidth)],
        })
    return res


def instantanea() -> dict:
    """Lectura barata para el historial. No lanza procesos."""
    r = {"gpus": gpus(), "cpu": None, "nucleos": [], "ram": None}
    r["cpu_temp"], r["cpu_temp_fuente"] = temperatura_cpu()
    if psutil is None:
        r["aviso"] = "falta psutil en este Python: pip install psutil"
        return r
    ahora = time.time()
    r["nucleos"] = psutil.cpu_percent(percpu=True)
    r["cpu"] = round(sum(r["nucleos"]) / max(len(r["nucleos"]), 1), 1)
    f = psutil.cpu_freq()
    r["cpu_mhz"] = round(f.current) if f else None
    m, s = psutil.virtual_memory(), psutil.swap_memory()
    r["ram"] = {"total_mb": round(m.total / _MB), "usada_mb": round((m.total - m.available) / _MB),
                "libre_mb": round(m.available / _MB), "pct": m.percent,
                "swap_usada_mb": round(s.used / _MB), "swap_total_mb": round(s.total / _MB)}
    d, n = psutil.disk_io_counters(), psutil.net_io_counters()
    for clave, valor in (("disco_lee", d and d.read_bytes), ("disco_escribe", d and d.write_bytes),
                         ("red_baja", n and n.bytes_recv), ("red_sube", n and n.bytes_sent)):
        v = _ritmo(clave, valor, ahora) if valor is not None else None
        r[clave] = round(v / _MB, 2) if v is not None else None
    r["encendido_s"] = round(ahora - psutil.boot_time())
    return r


def discos() -> list:
    if psutil is None:
        return []
    res = []
    for p in psutil.disk_partitions(all=False):
        try:
            u = psutil.disk_usage(p.mountpoint)
        except OSError:
            continue
        res.append({"unidad": p.mountpoint, "total_gb": round(u.total / 1e9, 1), "libre_gb": round(u.free / 1e9, 1), "pct": u.percent})
    return res


# ── Reparto por proceso (lectura cara, en segundo plano) ───────────────────

_CONTADOR = ("Get-CimInstance Win32_PerfRawData_GPUPerformanceCounters_GPUProcessMemory | "
             "Where-Object { $_.DedicatedUsage -gt 1MB } | ForEach-Object { \"$($_.Name) $($_.DedicatedUsage)\" }")


def pids_por_gpu() -> dict:
    """{índice de GPU: pids que NVIDIA ve en ella}. Windows no deja leer así su memoria, pero los pids sí salen."""
    res: dict = {}
    for i in range(pynvml.nvmlDeviceGetCount() if pynvml else 0):
        for f in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
            try:
                res.setdefault(i, set()).update(p.pid for p in getattr(pynvml, f)(pynvml.nvmlDeviceGetHandleByIndex(i)))
            except Exception:
                pass
    return res


def repartir_vram(lineas: list, tarjetas: list, vistos: dict | None = None) -> dict:
    """{índice de GPU: {pid: MB}}. El contador de Windows nombra las tarjetas por LUID: se emparejan por los pids que comparten
    con los que ve NVIDIA y, a igualdad, por la ocupación total más parecida."""
    vistos = vistos or {}
    por_luid: dict = {}
    for l in lineas:
        m = re.match(r"pid_(\d+)_luid_(\w+?)_phys_\d+ (\d+)$", l.strip())
        if m:
            p = por_luid.setdefault(m.group(2), {})
            p[int(m.group(1))] = p.get(int(m.group(1)), 0) + int(m.group(3)) / _MB
    res, libres = {}, {t["indice"]: t["usada_mb"] for t in tarjetas}
    for _luid, pids in sorted(por_luid.items(), key=lambda x: -sum(x[1].values())):
        if not libres:
            break
        i = min(libres, key=lambda k: (-len(vistos.get(k, set()) & pids.keys()), abs(libres[k] - sum(pids.values()))))
        libres.pop(i)
        res[i] = pids
    return res


def _leer_procesos() -> None:
    try:
        nombres, ram = {}, []
        for p in psutil.process_iter(["pid", "name", "memory_info", "cmdline"]):
            i = p.info
            titulo = etiqueta(i["name"] or "", " ".join(i["cmdline"] or []))
            nombres[i["pid"]] = titulo
            if i["memory_info"]:
                ram.append((titulo, i["memory_info"].rss / _MB))
        vram = None
        if os.name == "nt" and pynvml is not None:
            s = subprocess.run(["powershell", "-NoProfile", "-Command", _CONTADOR], capture_output=True, text=True, errors="replace", timeout=20,
                               creationflags=_NO_VENTANA)
            if s.returncode == 0:
                vram = {g: agrupar([(nombres.get(pid, f"PID {pid}"), mb) for pid, mb in pids.items()], 10)
                        for g, pids in repartir_vram(s.stdout.splitlines(), gpus(), pids_por_gpu()).items()}
        _lento.update(ram=agrupar(ram, 14), vram=vram)
    except Exception as e:               # una lectura fallida no puede dejar el panel sin monitor
        _lento["error"] = f"{type(e).__name__}: {e}"
    finally:
        _lento.update(t=time.time(), en_curso=False)


def agrupar(pares: list, maximo: int) -> list:
    """[(nombre, MB)] -> los mayores sumados por nombre, y el resto junto en «Otros»."""
    suma: dict = {}
    veces: dict = {}
    for n, mb in pares:
        suma[n] = suma.get(n, 0.0) + mb
        veces[n] = veces.get(n, 0) + 1
    orden = sorted(suma.items(), key=lambda x: -x[1])
    res = [{"nombre": n, "mb": round(mb, 1), "procesos": veces[n]} for n, mb in orden[:maximo]]
    if orden[maximo:]:
        res.append({"nombre": "Otros", "mb": round(sum(mb for _, mb in orden[maximo:]), 1), "procesos": sum(veces[n] for n, _ in orden[maximo:])})
    return res


def reparto() -> dict:
    """Memoria por proceso. Devuelve lo último leído y, si ha caducado, encarga otra lectura."""
    if psutil is None:
        return {"ram": [], "vram": None, "t": 0, "error": "falta psutil"}
    with _CERROJO:
        lanzar = not _lento["en_curso"] and time.time() - _lento["t"] > VIGENCIA_S
        if lanzar:
            _lento["en_curso"] = True
    if lanzar:
        threading.Thread(target=_leer_procesos, daemon=True, name="procesos").start()
    return {k: _lento.get(k) for k in ("ram", "vram", "t", "error")}
