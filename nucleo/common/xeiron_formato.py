# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
xeiron_formato.py
===============================================================================
Cabecera del contenedor .xeiron: lectura de las versiones 1.x, 3.0 y 3.1 en un solo sitio (antes cada herramienta repetia
"16 + 8 + 64 + toc_len").

1.0.0 (release publica): misma disposicion que v3.1 salvo los 16 primeros bytes:
    0   magic[8]   "XEIRON\\0\\0"     8  major u16 | 10 minor u16 | 12 patch u16 | 14 reservado[2]
    16+ identico a v3.1. Un lector rechaza un MAJOR distinto del suyo.

v3.0 (XEIRON_BIN_V30), 88 bytes de cabecera:
    magic[16] | toc_len u64 | sha256_hex[64] (SOLO del payload) | TOC JSON | payload (sin alinear)

v3.1 (XEIRON_BIN_V31), 256 bytes de cabecera fija:
    0   magic[16]          "XEIRON_BIN_V31\\0\\0"
    16  toc_len u64        longitud del TOC JSON (UTF-8)
    24  data_offset u64    inicio del payload, multiplo de 4096 (TOC en [256, 256+toc_len), relleno con ceros hasta data_offset)
    32  sha256_hex[64]     SHA-256 del TOC (bytes exactos). El TOC lleva a su vez "integridad.payload_sha256" (SHA-256 del payload
                           completo, relleno incluido): la cadena cubre indice + pesos; un cambio en cualquiera se detecta
    96  firma[64]          firma Ed25519 del digest binario del SHA-256 del TOC (ceros = sin firmar)
    160 clave_publica[32]  clave publica Ed25519 que firmo (ceros = sin firmar)
    192 reservado[64]      ceros
    Cada tensor empieza en un desplazamiento multiplo de 4096 dentro del payload (=> absoluto alineado): mmap por paginas.
===============================================================================
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, Optional

# Clave publica Ed25519 con la que xeiron firma sus .xeiron oficiales (publica: no permite firmar)
CLAVE_PUBLICA_OFICIAL = "eea050f4701fc3b210aecaa292414d1ae1cb8208c4a21ac0086208cdc120b948"

MAGIC_V30 = b"XEIRON_BIN_V30\x00\x00"
MAGIC_V31 = b"XEIRON_BIN_V31\x00\x00"
MAGIC = b"XEIRON\x00\x00"            # 1.0.0 en adelante: magic fijo + version semver en 3 enteros
CABECERA_V31 = 256                       # la cabecera 1.x mide lo mismo y tiene los mismos campos desde el byte 16
ALINEACION = 4096
VERSION_TOC_V31 = "3.1.0"
VERSION = (1, 0, 0)                      # version del formato que escribe este codigo
MAJOR_SOPORTADO = 1
MAX_AUTORIA = 64 * 1024                  # bytes del bloque "autoria" serializado


def alinear(n: int, a: int = ALINEACION) -> int:
    return (n + a - 1) // a * a


@dataclass
class Cabecera:
    version: str                 # "3.0" | "3.1" | "1.0.0" (semver desde la release publica)
    toc_len: int
    toc_offset: int
    data_offset: int
    sha256: str                  # hex
    firma: Optional[bytes]       # None si no esta firmado
    clave_publica: Optional[bytes]
    toc_bytes: bytes

    @property
    def toc(self) -> Dict[str, Any]:
        return json.loads(self.toc_bytes.decode("utf-8"))

    @property
    def indice_cubierto(self) -> bool:
        """True si el SHA de la cabecera cubre el TOC y admite firma (v3.1 y 1.x); False en v3.0."""
        return self.version != "3.0"


def leer_cabecera(f) -> Cabecera:
    """Lee la cabecera y el TOC de un .xeiron abierto en binario (posicion 0). Admite 1.x, v3.1 y v3.0."""
    f.seek(0)
    magic = f.read(16)
    if magic[:8] == MAGIC:
        major, minor, patch = struct.unpack("<HHH", magic[8:14])
        if major != MAJOR_SOPORTADO:
            raise ValueError(f"Formato .xeiron {major}.{minor}.{patch}: este lector solo abre la version {MAJOR_SOPORTADO}.x")
        toc_len, data_offset = struct.unpack("<QQ", f.read(16))
        sha = f.read(64).decode("ascii")
        firma = f.read(64)
        clave = f.read(32)
        f.seek(CABECERA_V31)
        toc_bytes = f.read(toc_len)
        firmado = any(firma) and any(clave)
        return Cabecera(f"{major}.{minor}.{patch}", toc_len, CABECERA_V31, data_offset, sha, firma if firmado else None,
                        clave if firmado else None, toc_bytes)
    if magic.startswith(b"XEIRON_BIN_V31"):
        toc_len, data_offset = struct.unpack("<QQ", f.read(16))
        sha = f.read(64).decode("ascii")
        firma = f.read(64)
        clave = f.read(32)
        f.seek(CABECERA_V31)
        toc_bytes = f.read(toc_len)
        firmado = any(firma) and any(clave)
        return Cabecera("3.1", toc_len, CABECERA_V31, data_offset, sha, firma if firmado else None,
                        clave if firmado else None, toc_bytes)
    if magic.startswith(b"XEIRON_BIN_V30"):
        toc_len = struct.unpack("<Q", f.read(8))[0]
        sha = f.read(64).decode("ascii")
        toc_bytes = f.read(toc_len)
        return Cabecera("3.0", toc_len, 88, 88 + toc_len, sha, None, None, toc_bytes)
    raise ValueError(f"Formato binario o magic no valido: {magic!r} (se esperaba XEIRON 1.x, XEIRON_BIN_V31 o XEIRON_BIN_V30)")


def empaquetar_cabecera(toc_len: int, data_offset: int, sha256_hex: str, firma: Optional[bytes] = None,
                        clave_publica: Optional[bytes] = None, version=VERSION) -> bytes:
    """Cabecera 1.x: magic[8] | major,minor,patch u16 | reservado[2] | resto identico a v3.1 desde el byte 16."""
    c = empaquetar_cabecera_v31(toc_len, data_offset, sha256_hex, firma, clave_publica)
    return MAGIC + struct.pack("<HHH", *version) + b"\x00\x00" + c[16:]


# ---- bits medios y nombre de variante --------------------------------------------
def bpw_medio(entries: Dict[str, Dict[str, Any]]) -> float:
    """Bits reales por peso: bytes de todos los tensores (cuantizados, bf16, cabeceras de bloque, anillos, act_scale) x 8 /
    parametros totales. No cuenta el relleno de alineacion ni el TOC. Puede diferir en centesimas del bpw del tribunal, que
    usa el tamano del fichero."""
    nbytes = sum(int(e.get("length", 0)) for e in entries.values())
    params = 0
    for e in entries.values():
        n = 1
        for s in e.get("shape", []):
            n *= int(s)
        params += n
    return round(nbytes * 8 / params, 3) if params else 0.0


def nombre_variante(bpw: float) -> str:
    """A<parte entera>-<S|L>: S si el decimal < 0,5 (primera mitad del escalon), L en otro caso."""
    import math
    e = math.floor(bpw)
    return f"A{e}-{'S' if bpw - e < 0.5 else 'L'}"


def empaquetar_cabecera_v31(toc_len: int, data_offset: int, sha256_hex: str,
                            firma: Optional[bytes] = None, clave_publica: Optional[bytes] = None) -> bytes:
    firma = firma or b"\x00" * 64
    clave_publica = clave_publica or b"\x00" * 32
    if len(firma) != 64 or len(clave_publica) != 32 or len(sha256_hex) != 64:
        raise ValueError("cabecera v3.1: firma 64 B, clave 32 B, sha256 64 caracteres hex")
    c = MAGIC_V31 + struct.pack("<QQ", toc_len, data_offset) + sha256_hex.encode("ascii") + firma + clave_publica
    return c + b"\x00" * (CABECERA_V31 - len(c))


# ---- caracteristicas del formato que necesita un lector para decodificar el fichero -------------------------------------
def caracteristicas(entries: Dict[str, Dict[str, Any]]) -> list:
    """Lista ordenada de capacidades que exige el fichero ("required_features" del TOC). Un lector que no conozca alguna
    debe fallar al abrir, no decodificar mal en silencio (p. ej. un lector anterior al 2026-09-20 leia mal w5a y _sub8)."""
    f = set()
    for e in entries.values():
        q = str(e.get("quant_fmt", ""))
        if q == "passthrough":
            continue
        if q.startswith("clifford_polar"):
            f.add("clifford_polar")
        elif q:
            f.add(q.split("_w")[0])
        if "_sub" in q:
            f.add("anillos")
        base = q.split("_sub")[0].split("_enr")[0]
        if base.endswith("a") and base.rsplit("_w", 1)[-1][:-1].isdigit():
            f.add("asimetrico")
        if "_enr" in q:
            f.add("enrejado")
        if "_sc_" in q:
            f.add("sin_centro")
        if e.get("disposicion") == "fila":           # cada fila acaba en un bloque corto: un lector que trocee el tensor aplanado lo leeria mal
            f.add("bloque_corto")
        if e.get("hadamard_group"):
            f.add("hadamard")
        if e.get("act_scale_len"):
            f.add("act_scale")
    return sorted(f)


AUTOR_POR_DEFECTO = "xeiron"
CONTACTO_POR_DEFECTO = "xeiron.forge@gmail.com"
URL_POR_DEFECTO = ["https://huggingface.co/xeiron", "https://github.com/Aishor/xeiron"]
CAMPOS_AUTORIA = ("autor", "contacto", "descripcion", "licencia", "url", "version_publicacion", "nota")


def limpiar_argv(argv) -> list:
    """Quita las rutas locales de un comando guardado en la procedencia: toda ruta absoluta o con barra invertida queda en
    su nombre final (tambien en la forma --opcion=ruta). Las URL y los valores normales no cambian."""

    def _uno(a: str) -> str:
        if "://" in a:
            return a
        if a.startswith("--") and "=" in a:
            opcion, valor = a.split("=", 1)
            return f"{opcion}={_uno(valor)}"
        plano = a.replace(chr(92), "/")
        if plano != a or plano.startswith(("/", "~/")) or plano[1:3] == ":/":
            return plano.rstrip("/").split("/")[-1]
        return a

    return [_uno(str(a)) for a in argv]


def construir_indice(entries: Dict[str, Dict[str, Any]], payload_sha256: str, payload_bytes: int, *,
                     arch_metadata: Optional[Dict[str, Any]] = None, arch: Optional[Dict[str, Any]] = None,
                     procedencia: Optional[Dict[str, Any]] = None, modelo: Optional[Dict[str, Any]] = None,
                     cuantizacion: Optional[Dict[str, Any]] = None, autoria: Optional[Dict[str, Any]] = None,
                     version=VERSION) -> Dict[str, Any]:
    """TOC 1.x. bpw_medio y variante se calculan de entries (nunca a mano). autoria (CAMPOS_AUTORIA): autor, contacto y url
    por defecto los publicos de xeiron; url siempre lista; licencia por defecto la del modelo base
    (modelo.fuente.licencia); version_publicacion sin defecto; maximo MAX_AUTORIA bytes. arch_metadata (bloque "metadata" de
    v3.x, eliminado en 1.0.0): su "custom" se fusiona en arch y el resto va a cuantizacion.detalles."""
    arch = dict(arch) if arch else {}
    cuant = dict(cuantizacion or {})
    if arch_metadata:
        legado = dict(arch_metadata)
        custom = legado.pop("custom", None)
        if custom:
            arch["custom"] = {**custom, **arch.get("custom", {})}
        if legado:
            cuant["detalles"] = {**legado, **cuant.get("detalles", {})}
    cuant.setdefault("familia", "XEIRON")
    if not cuant.get("receta"):
        print("[!] [XEIRON] cuantizacion.receta no indicada: se escribe 'desconocida' (pasa --receta al forjador)")
        cuant["receta"] = "desconocida"
    if any(cuant.get(f"{t}_integrada") for t in ("vision", "mtp", "dflash")):       # la variante nombra al modelo, no a sus anadidos
        cuant["bpw_fichero"] = bpw_medio(entries)
        cuant["bpw_medio"] = bpw_medio({k: v for k, v in entries.items() if not k.startswith(("visual.", "mtp.", "dflash."))})
    else:
        cuant["bpw_medio"] = bpw_medio(entries)
    cuant["variante"] = nombre_variante(cuant["bpw_medio"])

    modelo = dict(modelo or {})
    formas = [e.get("shape") for e in entries.values()]
    if formas and all(formas):
        modelo.setdefault("parametros", sum(math.prod(f) for f in formas))
    cfg_t = ((arch.get("custom") or {}).get("config_files") or {}).get("transformer/config.json")
    if cfg_t:
        try:
            clase = json.loads(cfg_t).get("_class_name")
        except ValueError:
            clase = None
        if clase:
            modelo.setdefault("arquitectura", clase)
    aut = {k: v for k, v in (autoria or {}).items() if v not in (None, "", [])}
    aut.setdefault("autor", AUTOR_POR_DEFECTO)
    aut.setdefault("contacto", CONTACTO_POR_DEFECTO)
    aut.setdefault("url", list(URL_POR_DEFECTO))
    if isinstance(aut["url"], str):                       # una o varias URL: siempre lista
        aut["url"] = [aut["url"]]
    lic_base = (modelo.get("fuente") or {}).get("licencia")
    if "licencia" not in aut and lic_base:
        aut["licencia"] = lic_base
    if len(json.dumps(aut, ensure_ascii=False).encode("utf-8")) > MAX_AUTORIA:
        raise ValueError(f"el bloque autoria supera {MAX_AUTORIA} bytes")

    toc: Dict[str, Any] = {
        "formato": {"nombre": "XEIRON", "version": "%d.%d.%d" % tuple(version),
                    "required_features": caracteristicas(entries)},
        "integridad": {"algoritmo": "sha256", "payload_sha256": payload_sha256, "payload_bytes": payload_bytes,
                       "cabecera_sha256": "SHA-256 de los bytes exactos de este TOC"},
        "modelo": modelo,
        "cuantizacion": cuant,
        "autoria": aut,
    }
    if procedencia:
        procedencia = dict(procedencia)
        if procedencia.get("argv"):
            procedencia["argv"] = limpiar_argv(procedencia["argv"])
        toc["procedencia"] = procedencia
    if arch:
        toc["arch"] = arch
    toc["entries"] = entries
    return toc


def required_features(toc: Dict[str, Any]) -> list:
    """Capacidades del TOC: 1.x las guarda en formato.required_features, v3.1 en la raiz."""
    return list((toc.get("formato") or {}).get("required_features", toc.get("required_features", [])))


CARACTERISTICAS_SOPORTADAS = {"clifford_polar", "hexagonal_a2", "anillos", "asimetrico", "hadamard", "act_scale", "enrejado", "sin_centro", "bloque_corto"}
