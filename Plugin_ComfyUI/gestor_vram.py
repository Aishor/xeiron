# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Plugin_ComfyUI / gestor_vram.py
===============================================================================
Gestor de VRAM de los nodos Xeiron.

Solo para modelos cuyo cargador devuelve un `dict`: el DiT (XeironLoader) y los text encoders (XeironCLIPLoader)
los gestiona ComfyUI (modelo_nativo.py).

Problema: esos cargadores devuelven un `dict` (no un ModelPatcher), así que
ComfyUI nunca descarga esos modelos: se quedan en la GPU mientras la salida del
cargador siga en su caché. Un Krea2 4b (15 GB) residente + MiniMax-H3 (12 GB)
desborda 16 GB (WDDM pasa a memoria compartida y todo va 5-10x más lento).

Solución:
  - Cada carga pesada llama a `hacer_sitio(clave, estimado_bytes)`: libera por
    antigüedad los modelos registrados hasta que quepa (mide la memoria libre real
    de la GPU, no solo la de este plugin).
  - Liberar = soltar las referencias (no se baja a RAM: 15 GB de Krea2 no caben
    con otros en 32 GB). El `dict` queda con el modelo a `None`.
  - Para que ComfyUI no reutilice un cargador cuyo modelo ya se liberó, cada
    cargador declara `IS_CHANGED` -> `token_de(...)`, que cambia cuando se libera.
    Así, la siguiente ejecución vuelve a ejecutar ese cargador (recarga de disco)
    y el resto del grafo se reevalúa solo.
"""
import gc
from collections import OrderedDict

import torch

GIB = 1024 ** 3
HOLGURA_BYTES = int(1.5 * GIB)       # activaciones/kernels por encima de los pesos

_vivos = OrderedDict()                # clave -> {"bytes": int, "liberar": callable}
_generacion = {}                      # clave -> contador (cambia al liberar)


def clave_de(clase: str, kw: dict) -> str:
    """Clave estable entre IS_CHANGED (solo recibe los widgets del prompt) y la ejecución
    (recibe también los valores por defecto): solo el fichero del modelo."""
    return clase + "|" + str(kw.get("xeiron_model") or kw.get("text_encoder") or "")


def token_de(clase: str, kw: dict) -> str:
    """Valor de IS_CHANGED: estable mientras el modelo siga vivo."""
    return f"{_generacion.get(clave_de(clase, kw), 0)}"


def registrar(clave: str, bytes_: int, liberar) -> None:
    _vivos.pop(clave, None)
    _vivos[clave] = {"bytes": int(bytes_), "liberar": liberar}


def liberar(clave: str) -> None:
    ent = _vivos.pop(clave, None)
    if ent is None:
        return
    try:
        ent["liberar"]()
    except Exception as e:
        print(f"[XEIRON VRAM] [WARN] no se pudo liberar {clave[:60]}: {e!r}")
    _generacion[clave] = _generacion.get(clave, 0) + 1
    print(f"[XEIRON VRAM] liberado: {clave.split('|')[0]} (~{ent['bytes'] / GIB:.1f} GB)")


def _vaciar():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def hacer_sitio(clave: str, estimado_bytes: int) -> None:
    """Libera (los más antiguos primero) hasta que quepan `estimado_bytes` + holgura."""
    if not torch.cuda.is_available():
        return
    liberar(clave)                    # si se recarga el mismo, quitar el viejo antes
    _vaciar()
    _pedir_a_comfy(estimado_bytes + HOLGURA_BYTES)
    while _vivos:
        libre, _ = torch.cuda.mem_get_info()
        if libre >= estimado_bytes + HOLGURA_BYTES:
            return
        liberar(next(iter(_vivos)))
        _vaciar()
    _vaciar()


def _pedir_a_comfy(bytes_: int) -> None:
    """Que ComfyUI baje a RAM lo que gestiona él (DiT y text encoders XEIRON incluidos) antes de soltar modelos nuestros."""
    try:
        import comfy.model_management as mm
        mm.free_memory(bytes_, mm.get_torch_device())
    except Exception as e:
        print(f"[XEIRON VRAM] [WARN] ComfyUI no pudo liberar memoria: {e!r}")


def asegurar(bytes_: int) -> None:
    """Suelta modelos de este gestor hasta que quepan `bytes_` + holgura. Sin modelos vivos no hace nada."""
    while _vivos and torch.cuda.is_available() and bytes_ > 0:
        if torch.cuda.mem_get_info()[0] >= bytes_ + HOLGURA_BYTES:
            return
        liberar(next(iter(_vivos)))
        _vaciar()


def liberar_todos() -> None:
    for c in list(_vivos):
        liberar(c)
    _vaciar()


def medir_bytes(antes: int) -> int:
    return max(0, torch.cuda.memory_allocated() - antes) if torch.cuda.is_available() else 0
