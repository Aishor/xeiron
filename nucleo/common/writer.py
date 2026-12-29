# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
writer.py
===============================================================================
XEIRON: Serializador Binario XEIRON (.xeiron) para Toroide de Clifford R^4
===============================================================================
Gestiona el empaquetado atómico de tensores de fase, radios y escalas
en bloques alineados para descompresión directa en registros GPU.
"""

from __future__ import annotations
import os
import io
import struct
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import torch


class XeironWriter:
    """
    Escritor del contenedor binario .xeiron con soporte nativo para
    descomposición analítica en el Toroide de Clifford R^4.
    Utiliza escritura en streaming continuo a disco para evitar saturación de RAM
    y sobrecarga de I/O en SSD por paginación (pagefile).
    """
    def __init__(self, output_path: Union[str, Path]):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.temp_payload_path = self.output_path.with_name(f"{self.output_path.stem}.tmp_payload")
        self.entries: Dict[str, Dict[str, Any]] = {}
        
        # Buffer de escritura en streaming (16 MB buffer en disco)
        self._payload_file = open(self.temp_payload_path, "wb", buffering=16 * 1024 * 1024)
        self._sha256 = hashlib.sha256()
        self.current_offset = 0
        self.tablas_enrejado: Optional[Dict[str, Any]] = None    # bloque "enrejado" del TOC (SPEC 6.1)
        # v3.1 por defecto (cabecera de 256 B, SHA que cubre el TOC, tensores alineados a 4096). XEIRON_ESCRIBIR_V30=1 = formato anterior.
        self.v31 = os.environ.get("XEIRON_ESCRIBIR_V30", "0") != "1"

    def _alinear_payload(self):
        """v3.1: cada tensor empieza en un multiplo de 4096 del payload (relleno con ceros, incluido en el hash del payload)."""
        if not self.v31:
            return
        from nucleo.common.xeiron_formato import alinear
        relleno = alinear(self.current_offset) - self.current_offset
        if relleno:
            z = b"\x00" * relleno
            self._payload_file.write(z)
            self._sha256.update(z)
            self.current_offset += relleno

    def add_passthrough(self, key: str, tensor: torch.Tensor):
        """Almacena un tensor sin cuantizar (BF16/FP16/FP32) escribiendo directamente a disco."""
        t_cpu = tensor.detach().cpu().contiguous()
        t_bf16 = t_cpu.to(torch.bfloat16)
        raw_bytes = t_bf16.view(torch.uint8).numpy().tobytes()
        
        self._alinear_payload()
        offset = self.current_offset
        self._payload_file.write(raw_bytes)
        self._sha256.update(raw_bytes)
        self.current_offset += len(raw_bytes)
        
        self.entries[key] = {
            "quant_fmt": "passthrough",
            "shape": list(t_cpu.shape),
            "dtype": "bfloat16",
            "offset": offset,
            "length": len(raw_bytes),
            "is_passthrough": True,
        }
        del t_cpu, t_bf16, raw_bytes

    def add_clifford_layer(
        self,
        key: str,
        packed_bytes: torch.Tensor,   # [N_q, 2], [N_q, 3] o [N_q, 4] uint8
        centers: torch.Tensor,        # [N_blocks] fp16
        gravity: torch.Tensor,        # [N_blocks] fp16
        shape: List[int],
        r_packed: Optional[torch.Tensor] = None,       # [N_q, 4] fp16 (opcional)
        block_size: int = 64,
        pad_len: int = 0,
        sqnr_db: Optional[float] = None,
        cos_sim: Optional[float] = None,
        act_scale: Optional[torch.Tensor] = None,
        quant_fmt: str = "clifford_polar_w4",
        bits: int = 4,
        hadamard_group: int = 0,
        sub_scales: Optional[torch.Tensor] = None,     # [N_blocks, sub_blocks/2] uint8 (2 nibbles por byte)
        encoder: str = "",                             # procedencia: p.ej. "pond(p=1.0,lam=0.1)" (codificador ponderado)
    ):
        """
        Registra una capa lineal cuantizada en Toroide de Clifford R^4 (4.0 - 8.0 bits/peso).
        Escribe directamente los buffers comprimidos al archivo en disco.
        """
        b_packed = packed_bytes.detach().cpu().contiguous().numpy().tobytes()
        b_radii = r_packed.detach().cpu().to(torch.float16).contiguous().numpy().tobytes() if r_packed is not None else b""
        if sub_scales is not None:
            # Anillos anidados: las escalas por sub-bloque (uint8, 2 nibbles por byte) ocupan la ranura "radii",
            # que en clifford_polar esta vacia. El lector la distingue por quant_fmt "..._sub{N}".
            if r_packed is not None:
                raise ValueError("r_packed y sub_scales son excluyentes (ambos usan la ranura radii)")
            b_radii = sub_scales.detach().cpu().to(torch.uint8).contiguous().numpy().tobytes()
        b_centers = centers.detach().cpu().to(torch.float16).contiguous().numpy().tobytes()
        b_gravity = gravity.detach().cpu().to(torch.float16).contiguous().numpy().tobytes()
        
        self._alinear_payload()
        offset = self.current_offset
        
        self._payload_file.write(b_packed)
        self._sha256.update(b_packed)
        if len(b_radii) > 0:
            self._payload_file.write(b_radii)
            self._sha256.update(b_radii)
        self._payload_file.write(b_centers)
        self._sha256.update(b_centers)
        self._payload_file.write(b_gravity)
        self._sha256.update(b_gravity)
        
        act_scale_offset = None
        act_scale_len = 0
        if act_scale is not None:
            b_act = act_scale.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
            act_scale_offset = offset + len(b_packed) + len(b_radii) + len(b_centers) + len(b_gravity)
            act_scale_len = len(b_act)
            self._payload_file.write(b_act)
            self._sha256.update(b_act)
            del b_act

        total_layer_bytes = len(b_packed) + len(b_radii) + len(b_centers) + len(b_gravity) + act_scale_len
        self.current_offset += total_layer_bytes

        self.entries[key] = {
            "quant_fmt": quant_fmt,
            "shape": shape,
            "bits": bits,
            "block_size": block_size,
            "pad_len": pad_len,
            "offset": offset,
            "length": total_layer_bytes,
            "len_packed": len(b_packed),
            "len_radii": len(b_radii),
            "len_centers": len(b_centers),
            "len_gravity": len(b_gravity),
            "act_scale_offset": act_scale_offset,
            "act_scale_len": act_scale_len,
            "sqnr_db": float(sqnr_db) if sqnr_db is not None else None,
            "cos_sim": float(cos_sim) if cos_sim is not None else None,
            "hadamard_group": int(hadamard_group),
            "is_passthrough": False,
        }
        if encoder:
            self.entries[key]["encoder"] = encoder
        del b_packed, b_radii, b_centers, b_gravity

    def save(self, arch_metadata: Optional[Dict[str, Any]] = None, arch: Optional[Dict[str, Any]] = None,
             procedencia: Optional[Dict[str, Any]] = None, modelo: Optional[Dict[str, Any]] = None,
             cuantizacion: Optional[Dict[str, Any]] = None, autoria: Optional[Dict[str, Any]] = None):
        """Empaqueta la cabecera TOC y fusiona el payload final sin duplicar memoria en RAM.
        Formato 1.0.0 : modelo, cuantizacion (receta; bpw_medio y variante se
        calculan aqui), autoria y procedencia van al TOC, cubiertos por el SHA y la firma.
        arch_metadata es el bloque "metadata" de v3.x, que 1.0.0 elimina: su "custom" pasa a arch y el resto a
        cuantizacion.detalles (compatibilidad con forjadores antiguos)."""
        import json
        import shutil

        self._payload_file.flush()
        self._payload_file.close()
        if self.v31:
            self._save_10(arch_metadata, arch, procedencia, modelo, cuantizacion, autoria)
            return
        
        toc_dict = {
            "magic": "XEIRON_CLIFFORD_R4",
            "version": "3.0.0",
            "entries": self.entries,
            "metadata": arch_metadata or {},
        }
        if arch is not None:
            toc_dict["arch"] = arch
        
        toc_bytes = json.dumps(toc_dict, indent=2, ensure_ascii=False).encode("utf-8")
        toc_len = len(toc_bytes)
        sha256_hash = self._sha256.hexdigest()
        
        # Escribir contenedor final .xeiron
        with open(self.output_path, "wb", buffering=16 * 1024 * 1024) as f_out:
            # Cabecera global fija: Magic (16B) + TOC Length (8B uint64) + SHA256 (64B)
            magic_fixed = b"XEIRON_BIN_V30\x00\x00"
            f_out.write(magic_fixed)
            f_out.write(struct.pack("<Q", toc_len))
            f_out.write(sha256_hash.encode("ascii"))
            
            # Escribir Tabla de Contenidos (TOC)
            f_out.write(toc_bytes)
            
            # Transferir payload por streaming en bloques de 32 MB sin consumir RAM
            with open(self.temp_payload_path, "rb") as f_in:
                shutil.copyfileobj(f_in, f_out, length=32 * 1024 * 1024)
        
        # Eliminar archivo temporal de payload
        if self.temp_payload_path.exists():
            self.temp_payload_path.unlink()

        print(f"[*] [XeironWriter] Archivo sellado: {self.output_path.name} ({self.output_path.stat().st_size / (1024*1024):.2f} MB)")

    def _save_10(self, arch_metadata, arch, procedencia, modelo, cuantizacion, autoria):
        """Contenedor 1.0.0 (ver nucleo/common/xeiron_formato.py)."""
        import json
        import shutil
        from nucleo.common.xeiron_formato import (CABECERA_V31, alinear, empaquetar_cabecera, construir_indice)
        toc_dict = construir_indice(self.entries, self._sha256.hexdigest(), self.current_offset, arch_metadata=arch_metadata,
                                    arch=arch, procedencia=procedencia, modelo=modelo, cuantizacion=cuantizacion,
                                    autoria=autoria)
        if self.tablas_enrejado:
            toc_dict["enrejado"] = self.tablas_enrejado
        toc_bytes = json.dumps(toc_dict, indent=1, ensure_ascii=False).encode("utf-8")
        data_offset = alinear(CABECERA_V31 + len(toc_bytes))
        sha_toc = hashlib.sha256(toc_bytes).hexdigest()
        with open(self.output_path, "wb", buffering=16 * 1024 * 1024) as f_out:
            f_out.write(empaquetar_cabecera(len(toc_bytes), data_offset, sha_toc))
            f_out.write(toc_bytes)
            f_out.write(b"\x00" * (data_offset - CABECERA_V31 - len(toc_bytes)))
            with open(self.temp_payload_path, "rb") as f_in:
                shutil.copyfileobj(f_in, f_out, length=32 * 1024 * 1024)
        if self.temp_payload_path.exists():
            self.temp_payload_path.unlink()
