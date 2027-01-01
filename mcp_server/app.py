# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# mcp_server/app.py
# -*- coding: utf-8 -*-
"""
XEIRON como aplicación: levanta el panel sin consola, lo abre en su propia ventana y enciende el servidor. Solo stdlib.

    python -m mcp_server.app             abrir XEIRON (lo que hace el acceso directo)
    python -m mcp_server.app --acceso    crear el acceso directo en el escritorio
    ... --sin-modelo                     lo mismo, con el servidor encendido pero sin cargar ningún modelo en la GPU

Si ya está abierto, solo trae otra ventana. La ventana es la del modo aplicación de Edge o Chrome; sin ellos, el navegador.
Se cierra del todo con el botón de apagado del panel: cerrar la ventana deja el servidor en marcha para otros programas.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib import request as urlrequest

from mcp_server import ajustes, panel_auto

_RAIZ = Path(__file__).resolve().parent.parent
ICONO = Path(__file__).resolve().parent / "panel_web" / "xeiron.ico"
_NO_VENTANA = 0x08000000 if os.name == "nt" else 0


def _python(con_consola: bool) -> str:
    """El python(w).exe del mismo entorno que ejecuta esto."""
    p = Path(sys.executable)
    otro = p.with_name("python.exe" if con_consola else "pythonw.exe")
    return str(otro if os.name == "nt" and otro.is_file() else p)


def _navegador() -> str | None:
    """Un navegador con modo aplicación (ventana sin pestañas ni barra de direcciones)."""
    if os.name == "nt":
        bases = [os.environ.get(v) for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
        for resto in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            for base in filter(None, bases):
                if (Path(base) / resto).is_file():
                    return str(Path(base) / resto)
        return None
    return next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"))), None)


def _ventanas() -> set:
    """Ventanas visibles de Edge o Chrome cuyo título empieza por XEIRON."""
    import ctypes
    from ctypes import wintypes
    u, vistas = ctypes.WinDLL("user32"), set()

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def mira(h, _):
        titulo, clase = ctypes.create_unicode_buffer(64), ctypes.create_unicode_buffer(64)
        u.GetWindowTextW(wintypes.HWND(h), titulo, 64)
        u.GetClassNameW(wintypes.HWND(h), clase, 64)
        if clase.value.startswith("Chrome_WidgetWin") and titulo.value.startswith("XEIRON") and u.IsWindowVisible(wintypes.HWND(h)):
            vistas.add(h)
        return True
    u.EnumWindows(mira, 0)
    return vistas


def _maximizar_nueva(antes: set, espera: float = 15.0) -> None:
    """Si el navegador ya estaba en marcha no hace caso del tamaño que se le pide: se maximiza la ventana en cuanto aparece."""
    import ctypes
    from ctypes import wintypes
    limite = time.time() + espera
    while time.time() < limite:
        nuevas = _ventanas() - antes
        if nuevas:
            for h in nuevas:
                ctypes.WinDLL("user32").ShowWindow(wintypes.HWND(h), 3)            # SW_MAXIMIZE
            return
        time.sleep(0.1)


def abrir_ventana(url: str) -> None:
    nav = _navegador()
    if nav:
        try:
            antes = _ventanas() if os.name == "nt" else set()
            subprocess.Popen([nav, f"--app={url}", "--start-maximized", "--no-first-run", "--no-default-browser-check"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.name == "nt":
                threading.Thread(target=_maximizar_nueva, args=(antes,)).start()
            return
        except OSError:
            pass
    webbrowser.open(url)


def _lanzar_panel(puerto: int, url_servidor: str) -> None:
    """Con consola oculta, no sin ella: así los programas que llama el panel (nvidia-smi…) no abren ventanas negras."""
    (_RAIZ / "logs").mkdir(exist_ok=True)
    with open(_RAIZ / "logs" / "panel_errores.txt", "w", encoding="utf-8") as errores:
        subprocess.Popen([_python(True), "-m", "mcp_server.panel", "--port", str(puerto), "--xeiron-url", url_servidor], cwd=str(_RAIZ),
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errores, creationflags=_NO_VENTANA, env=ajustes.entorno_limpio(),
                         start_new_session=os.name != "nt")


def _orden(url: str, ruta: str, datos: dict | None = None) -> None:
    urlrequest.urlopen(urlrequest.Request(url + ruta, data=json.dumps(datos or {}).encode(), headers={"Content-Type": "application/json"}), timeout=15).close()


def _avisar(texto: str) -> None:
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, texto, "XEIRON", 0x30)
    else:
        print(texto)


def abrir(espera: float = 30.0, sin_modelo: bool = False) -> bool:
    puerto = int(os.environ.get("PANEL_PORT") or 8765)
    url = f"http://127.0.0.1:{puerto}/"
    if panel_auto._version_abierta(url) is None:
        _lanzar_panel(puerto, os.environ.get("XEIRON_SERVER_URL") or "http://127.0.0.1:8080")
        limite = time.time() + espera
        while panel_auto._version_abierta(url) is None:
            if time.time() > limite:
                _avisar(f"El panel no ha arrancado en el puerto {puerto}.\n\nPuede que lo esté usando otro programa. "
                        f"El detalle está en logs\\panel_errores.txt.")
                return False
            time.sleep(0.25)
    abrir_ventana(url)
    if sin_modelo or panel_auto.leer_config()["encender"]:
        try:
            _orden(url, "api/ia/servidor/arrancar", {"modelo": "ninguno"} if sin_modelo else None)          # si ya está en marcha no hace nada; si la GPU está ocupada, se niega y el panel lo dice
        except OSError:
            pass                                             # el panel enseña el estado y tiene el botón de encender
    return True


_PS_ACCESO = """
$s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $env:X_CARPETA ($env:X_NOMBRE + '.lnk')))
$s.TargetPath = $env:X_PROGRAMA; $s.Arguments = $env:X_ARGUMENTOS; $s.WorkingDirectory = $env:X_RAIZ
$s.IconLocation = $env:X_ICONO; $s.Description = $env:X_NOMBRE; $s.Save(); $s.FullName
"""


def crear_acceso(carpeta: str = "", sin_modelo: bool = False) -> str:
    """Crea (o renueva) el acceso directo «XEIRON» (o «XEIRON sin modelo») y devuelve su ruta. Sin carpeta, en el escritorio."""
    if os.name != "nt":
        raise ValueError("el acceso directo solo se crea en Windows")
    ps = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; $ErrorActionPreference = 'Stop'\n"
    if not carpeta:
        ps += "$env:X_CARPETA = [Environment]::GetFolderPath('Desktop')\n"
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps + _PS_ACCESO], capture_output=True, text=True, encoding="utf-8",
                       timeout=30, stdin=subprocess.DEVNULL, creationflags=_NO_VENTANA,
                       env={**os.environ, "X_CARPETA": carpeta, "X_PROGRAMA": _python(False), "X_RAIZ": str(_RAIZ), "X_ICONO": str(ICONO),
                            "X_NOMBRE": "XEIRON sin modelo" if sin_modelo else "XEIRON", "X_ARGUMENTOS": "-m mcp_server.app" + (" --sin-modelo" if sin_modelo else "")})
    if r.returncode or not r.stdout.strip():
        raise ValueError("no se ha podido crear el acceso directo: " + (r.stderr.strip() or "sin detalle")[:300])
    return r.stdout.strip()


def main() -> None:
    sin_modelo = "--sin-modelo" in sys.argv[1:]
    if "--acceso" in sys.argv[1:]:
        print("Acceso directo creado: " + crear_acceso(sin_modelo=sin_modelo))
        return
    raise SystemExit(0 if abrir(sin_modelo=sin_modelo) else 1)


if __name__ == "__main__":
    main()
