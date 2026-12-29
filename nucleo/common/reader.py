# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
reader.py
===============================================================================
XEIRON: Lector de Contenedores Binarios .XEIRON (Toroide de Clifford R^4)
===============================================================================
Lee las versiones 1.x (release publica), 3.0 (XEIRON_BIN_V30) y 3.1 (XEIRON_BIN_V31) del contenedor (cabecera en
nucleo/common/xeiron_formato.py).

Lectura de tensores por mmap (las dos versiones): el tensor se crea sobre la pagina del fichero y se copia UNA vez a su
destino (antes: read -> bytes -> bytearray -> tensor -> GPU, dos copias de mas). En v3.1 cada tensor empieza en un multiplo de
4096, asi que ocupa paginas propias. Si mmap no esta disponible se usa la lectura clasica.
"""

from __future__ import annotations
import base64
import os
import re
import json
import mmap
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional
import torch

from nucleo.common.xeiron_formato import (leer_cabecera, required_features, CARACTERISTICAS_SOPORTADAS,
                                         CLAVE_PUBLICA_OFICIAL)


_CEROS_CENTRO: Dict[str, torch.Tensor] = {}


def ceros_centro(n: int, device) -> torch.Tensor:
    """Centros de las matrices "_sc" (sin centro): el fichero no los guarda y todas comparten el mismo bloque de ceros (4 MB), asi que los
    kernels que suman el centro siguen valiendo sin cambios ni VRAM extra."""
    d = torch.device(device)
    clave = str(torch.device("cuda", torch.cuda.current_device()) if d.type == "cuda" and d.index is None else d)
    t = _CEROS_CENTRO.get(clave)
    if t is None or t.numel() < n:
        t = _CEROS_CENTRO[clave] = torch.zeros(max(n, 1 << 21), dtype=torch.float16, device=d)
    return t[:n]


class TensorEntryDescriptor:
    def __init__(self, key: str, info: Dict[str, Any]):
        self.key = key
        self.quant_fmt = info.get("quant_fmt", "passthrough")
        self.shape = info.get("shape", [])
        self.bits = info.get("bits", 16)
        self.block_size = info.get("block_size", 64)
        self.pad_len = info.get("pad_len", 0)
        self.offset = info.get("offset", 0)
        self.length = info.get("length", 0)
        self.len_packed = info.get("len_packed", 0)
        self.len_radii = info.get("len_radii", 0)
        self.len_centers = info.get("len_centers", 0)
        self.len_gravity = info.get("len_gravity", 0)
        self.act_scale_offset = info.get("act_scale_offset")
        self.act_scale_len = info.get("act_scale_len", 0)
        self.sqnr_db = info.get("sqnr_db")
        self.cos_sim = info.get("cos_sim")
        self.hadamard_group = info.get("hadamard_group", 0)
        self.is_passthrough = info.get("is_passthrough", False)
        self.encoder = info.get("encoder", "")


class XeironReader:
    """
    Lector de modelos .xeiron con soporte para decodificación analítica en GPU.
    """
    def __init__(self, xeiron_path: str, verify_sha256: bool = False):
        self.path = Path(xeiron_path)
        if not self.path.exists():
            raise FileNotFoundError(f"No existe el archivo: {xeiron_path}")

        self._file = open(self.path, "rb")
        self._cab = leer_cabecera(self._file)
        self.version = self._cab.version
        self._sha256 = self._cab.sha256
        self._toc = self._cab.toc
        self._data_base_offset = self._cab.data_offset

        faltan = set(required_features(self._toc)) - CARACTERISTICAS_SOPORTADAS
        if faltan:
            raise ValueError(f"{self.path.name} necesita capacidades que este lector no conoce: {sorted(faltan)} "
                             f"(actualiza nucleo/common/reader.py y el decodificador)")

        self._entries = {
            k: TensorEntryDescriptor(k, v)
            for k, v in self._toc.get("entries", {}).items()
        }
        self._mm = None
        self._f_mm = None
        if os.environ.get("XEIRON_SIN_MMAP") != "1":
            # Manejador PROPIO para el mapa: en Windows, mapear el mismo descriptor que usa self._file corrompe sus lecturas
            # posteriores (devolvia mas bytes de los que hay; el hash del payload salia mal).
            try:
                self._f_mm = open(self.path, "rb")
                self._mm = mmap.mmap(self._f_mm.fileno(), 0, access=mmap.ACCESS_COPY)   # copia en escritura: nunca toca el fichero
            except (OSError, ValueError):
                self._mm = None

        if verify_sha256:
            self._verify_integrity()

    # ---- metadatos --------------------------------------------------------------------------------------------------
    @property
    def arch_metadata(self) -> Dict[str, Any]:
        """Bloque "arch" del TOC (config y tokenizer embebidos en arch.custom.config_files). Lo usa engine/xeiron_loader.py,
        que antes preguntaba por este atributo sin que existiera y nunca veia la configuracion embebida."""
        return self._toc.get("arch", {}) or {}

    @property
    def procedencia(self) -> Dict[str, Any]:
        return self._toc.get("procedencia", {}) or {}

    @property
    def modelo(self) -> Dict[str, Any]:
        """1.x: nombre, arquitectura, parametros, fuente{repo, revision, licencia}. Vacio en v3.x."""
        return self._toc.get("modelo", {}) or {}

    @property
    def cuantizacion(self) -> Dict[str, Any]:
        """1.x: familia, receta, variante (A5-S...), bpw_medio, objetivo_forja, block_size. Vacio en v3.x."""
        return self._toc.get("cuantizacion", {}) or {}

    @property
    def autoria(self) -> Dict[str, Any]:
        """1.x: autor, descripcion, licencia, url, nota (firmado con el TOC). Vacio en v3.x."""
        return self._toc.get("autoria", {}) or {}

    def tensores_bf16(self) -> List[str]:
        """Nombres de los tensores guardados sin cuantizar (passthrough bf16), derivados de las entradas."""
        return [k for k, e in self._entries.items() if e.is_passthrough or e.quant_fmt == "passthrough"]

    def config_embebida(self) -> Dict[str, str]:
        """{ruta relativa: contenido} de los ficheros de configuracion/tokenizer embebidos (vacio si no hay)."""
        return dict(self.arch_metadata.get("custom", {}).get("config_files", {}) or {})

    def keys(self) -> List[str]:
        return list(self._entries.keys())

    def has_tensor(self, key: str) -> bool:
        return key in self._entries

    def get_entry(self, key: str) -> TensorEntryDescriptor:
        if key not in self._entries:
            raise KeyError(f"Tensor no encontrado en .xeiron: {key}")
        return self._entries[key]

    # ---- integridad y firma ------------------------------------------------------------------------------------------
    def _hash_payload(self) -> str:
        h = hashlib.sha256()
        self._file.seek(self._data_base_offset)
        while True:
            trozo = self._file.read(64 * 1024 * 1024)
            if not trozo:
                break
            h.update(trozo)
        return h.hexdigest()

    def _verify_integrity(self):
        """v3.0: SHA-256 del payload (el TOC no esta cubierto). v3.1: SHA-256 del TOC == cabecera Y SHA-256 del payload == el que
        declara el TOC (cubre indice + pesos). El resultado se recuerda en `<fichero>.sha_ok` (tamano, fecha, digest y version):
        mientras el fichero no cambie no se vuelve a hashear el payload (11 GB = ~76 s). `XEIRON_FORZAR_SHA=1` fuerza el hash
        completo. El hash del TOC (v3.1) es barato y se comprueba SIEMPRE."""
        if self._cab.indice_cubierto and hashlib.sha256(self._cab.toc_bytes).hexdigest() != self._sha256:
            raise ValueError("Fallo de integridad SHA-256 en el INDICE (TOC) del contenedor: el indice fue modificado.")
        st = self.path.stat()
        sello = self.path.with_name(self.path.name + ".sha_ok")
        firma = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": self._sha256}
        if self.version != "3.0":
            firma["version"] = self.version
        if os.environ.get("XEIRON_FORZAR_SHA") != "1":
            try:
                if json.loads(sello.read_text(encoding="utf-8")) == firma:
                    return
            except (OSError, ValueError):
                pass
        esperado = self._sha256 if self.version == "3.0" else self._toc.get("integridad", {}).get("payload_sha256")
        if self._hash_payload() != esperado:
            raise ValueError("Fallo de integridad SHA-256 en los datos de pesos del contenedor.")
        try:
            sello.write_text(json.dumps(firma), encoding="utf-8")
        except OSError:
            pass

    def firma(self) -> Dict[str, Any]:
        """Estado de la firma Ed25519 (v3.1): {"firmado", "valida", "clave_publica_hex"}. La firma cubre el SHA-256 del TOC, y el
        TOC el del payload: una firma valida + verify_sha256 garantizan el fichero entero. Que la clave sea de quien dice ser lo
        decide quien la publica (lista de claves de confianza), no este lector."""
        if not self._cab.indice_cubierto or self._cab.firma is None:
            return {"firmado": False, "valida": False, "clave_publica_hex": None}
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
            from cryptography.exceptions import InvalidSignature
        except ImportError:
            return {"firmado": True, "valida": None, "clave_publica_hex": self._cab.clave_publica.hex(),
                    "error": "falta el paquete 'cryptography'"}
        clave = Ed25519PublicKey.from_public_bytes(self._cab.clave_publica)
        try:
            clave.verify(self._cab.firma, bytes.fromhex(self._sha256))
            valida = hashlib.sha256(self._cab.toc_bytes).hexdigest() == self._sha256
        except InvalidSignature:
            valida = False
        return {"firmado": True, "valida": valida, "clave_publica_hex": self._cab.clave_publica.hex()}

    def aviso_autenticidad(self) -> str:
        """Linea informativa para el momento de la carga. NUNCA impide cargar. Comprueba la firma del indice (instantaneo);
        no relee los pesos: la comprobacion completa es verify_xeiron.py (o 'xeiron.py verificar')."""
        try:
            f = self.firma()
        except Exception as error:                                   # firma ilegible: se informa, no se bloquea
            return f"[XEIRON] SIGNATURE CHECK FAILED ({type(error).__name__}): authenticity unknown."
        if not f["firmado"]:
            return "[XEIRON] UNSIGNED file: not an official XEIRON release."
        if f["valida"] is None:
            return "[XEIRON] Signature NOT CHECKED: install the 'cryptography' package to check authenticity."
        if not f["valida"]:
            return ("[XEIRON] WARNING: INVALID SIGNATURE. The file was altered after signing; "
                    "download it again from the official source.")
        if f["clave_publica_hex"] != CLAVE_PUBLICA_OFICIAL:
            return f"[XEIRON] Signed by a THIRD-PARTY key ({f['clave_publica_hex'][:16]}...): not an official XEIRON release."
        return ("[XEIRON] OFFICIAL XEIRON release: signature valid. "
                "(Signed index only; run verify_xeiron to check the weights.)")

    def fingerprint(self) -> str:
        return self._sha256

    # ---- lectura de tensores ----------------------------------------------------------------------------------------
    def _tensor(self, inicio: int, nbytes: int, dtype: torch.dtype, device: str) -> torch.Tensor:
        """Tensor de `nbytes` desde la posicion absoluta `inicio`, copiado una vez a `device` (nunca aliasa el fichero)."""
        if nbytes == 0:
            return torch.empty(0, dtype=dtype, device=device)
        tam = torch.empty((), dtype=dtype).element_size()
        if self._mm is not None:
            t = torch.frombuffer(self._mm, dtype=dtype, count=nbytes // tam, offset=inicio)
        else:
            self._file.seek(inicio)
            t = torch.frombuffer(bytearray(self._file.read(nbytes)), dtype=dtype)
            if str(device) == "cpu":
                return t
        return t.clone() if str(device) == "cpu" else t.to(device)

    def load_tensor_raw(self, key: str, device: str = "cpu") -> torch.Tensor:
        """Carga un tensor passthrough directamente como BF16."""
        entry = self.get_entry(key)
        return self._tensor(self._data_base_offset + entry.offset, entry.length, torch.bfloat16, device).reshape(entry.shape)

    def load_clifford_tensors(self, key: str, device: str = "cuda") -> Dict[str, torch.Tensor]:
        """
        Carga los sub-tensores de una capa Clifford R^4 directamente a VRAM.
        """
        entry = self.get_entry(key)
        p = self._data_base_offset + entry.offset
        packed_bytes = self._tensor(p, entry.len_packed, torch.uint8, device)
        p += entry.len_packed
        es_anillos = "_sub" in entry.quant_fmt and entry.len_radii > 0
        r_packed = (self._tensor(p, entry.len_radii, torch.float16, device)
                    if (entry.len_radii > 0 and not es_anillos) else None)
        sub_scales = self._tensor(p, entry.len_radii, torch.uint8, device) if es_anillos else None
        p += entry.len_radii
        centers = (ceros_centro(entry.len_gravity // 2, device) if "_sc_" in entry.quant_fmt
                   else self._tensor(p, entry.len_centers, torch.float16, device))
        p += entry.len_centers
        gravity = self._tensor(p, entry.len_gravity, torch.float16, device)

        tabla_enr = None
        if "_enr" in entry.quant_fmt:
            # Polar con enrejado: la escala de la tabla int8 pasa a gravity y la tabla queda normalizada (127 = 1), como en el resto del motor.
            tabla_enr, escala = self._tabla_enrejado(entry, device)
            gravity.mul_(127.0 * escala)       # en el sitio: las copias temporales dejaban 76 MiB de huecos en el asignador (Muse 30B)

        act_scale = None
        if entry.act_scale_offset is not None and entry.act_scale_len > 0:
            act_scale = self._tensor(self._data_base_offset + entry.act_scale_offset, entry.act_scale_len, torch.float32, device)

        return {
            "packed_bytes": packed_bytes,
            "r_packed": r_packed,
            "sub_scales": sub_scales,
            "centers": centers,
            "gravity": gravity,
            "act_scale": act_scale,
            "tabla_enr": tabla_enr,
        }

    def _tabla_enrejado(self, entry: "TensorEntryDescriptor", device: str):
        """(puntos int8 [2^L, 2], escala) del bloque "enrejado" del TOC para los bits y la L de `entry`. Una copia por dispositivo."""
        L = int(re.search(r"_enr(\d+)", entry.quant_fmt).group(1))
        clave = (entry.bits, L, str(device))
        cache = self.__dict__.setdefault("_tablas_enr", {})
        if clave not in cache:
            t = self._toc["enrejado"][str(entry.bits)]
            puntos = torch.frombuffer(bytearray(base64.b64decode(t["puntos_int8_base64"])), dtype=torch.int8)
            if t["L"] != L or puntos.numel() != 2 << L:
                raise ValueError(f"tabla del enrejado de {entry.bits}b: se esperaba L={L}")
            cache[clave] = (puntos.view(-1, 2).to(device), float(t["escala"]))
        return cache[clave]

    def close(self):
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except (BufferError, ValueError):
                pass                      # algun tensor sin copiar aun apunta al mapa: se libera con el GC
            self._mm = None
        f_mm = getattr(self, "_f_mm", None)
        if f_mm is not None and not f_mm.closed:
            f_mm.close()
        if hasattr(self, "_file") and self._file and not self._file.closed:
            self._file.close()

    def __del__(self):
        self.close()
