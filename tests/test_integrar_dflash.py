# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Pruebas de integrar(..., tipo="dflash") en nucleo/transformer/tools/integrar_mtp_xeiron.py.

Ficheros .xeiron diminutos en CPU (tensores passthrough) creados con XeironWriter;
el borrador lleva un config.json embebido en arch.custom.config_files y claves SIN
prefijo "dflash.". Se comprueba que las claves salen como "dflash.*", que los bytes
de cada tensor son identicos a los de su origen, que cuantizacion["dflash_integrada"]
guarda el config embebido y que un destino ya existente levanta FileExistsError.
"""
import json
import os
import sys
from pathlib import Path

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nucleo.common.reader import XeironReader
from nucleo.common.writer import XeironWriter
from nucleo.transformer.tools.integrar_mtp_xeiron import integrar

CONFIG_DFLASH = {
    "model_type": "dflash_test",
    "hidden_size": 4,
    "num_layers": 1,
    "num_heads": 2,
    "vocab_size": 16,
}


def _escribir_xeiron(path, tensores, *, arch_metadata=None, cuantizacion=None):
    """Escribe un .xeiron diminuto con tensores passthrough (CPU)."""
    w = XeironWriter(str(path))
    for clave, tensor in tensores.items():
        w.add_passthrough(clave, tensor)
    w.save(arch_metadata=arch_metadata, cuantizacion=cuantizacion)
    return path


def _bytes(r, k):
    """Bytes crudos del payload de un tensor, como hace integrar()."""
    e = r.get_entry(k)
    r._file.seek(r._data_base_offset + e.offset)
    b = r._file.read(e.length)
    assert len(b) == e.length, f"tensor {k} truncado"
    return b


def _crear_cuerpo_y_borrador(tmp_path):
    cuerpo = tmp_path / "cuerpo.xeiron"
    _escribir_xeiron(
        cuerpo,
        {
            "model.embed_tokens": torch.arange(8, dtype=torch.float32).reshape(2, 4),
            "model.norm": torch.ones(4, dtype=torch.float32),
        },
        cuantizacion={"receta": "cuerpo-test"},
    )
    borrador = tmp_path / "borrador.xeiron"
    _escribir_xeiron(
        borrador,
        {
            "draft.weight": torch.arange(8, dtype=torch.float32).reshape(2, 4) + 100.0,
            "draft.bias": torch.arange(4, dtype=torch.float32) + 200.0,
        },
        arch_metadata={"custom": {"config_files": {"config.json": json.dumps(CONFIG_DFLASH)}}},
        cuantizacion={"receta": "dflash-test"},
    )
    return cuerpo, borrador


def test_integra_dflash(tmp_path):
    cuerpo, borrador = _crear_cuerpo_y_borrador(tmp_path)
    salida = tmp_path / "integrado.xeiron"

    integrar(str(cuerpo), str(borrador), str(salida), tipo="dflash")

    rc = XeironReader(str(cuerpo), verify_sha256=True)
    rm = XeironReader(str(borrador), verify_sha256=True)
    rs = XeironReader(str(salida), verify_sha256=True)
    try:
        # Nombres: el cuerpo intacto y el borrador con prefijo "dflash.".
        assert set(rs.keys()) == set(rc.keys()) | {"dflash." + k for k in rm.keys()}
        assert all(k.startswith("dflash.") for k in rs.keys() if k not in rc.keys())

        # Bytes identicos a los de su origen.
        for k in rc.keys():
            assert _bytes(rs, k) == _bytes(rc, k), k
        for k in rm.keys():
            assert _bytes(rs, "dflash." + k) == _bytes(rm, k), k

        # El config.json embebido del borrador queda en cuantizacion.
        integrada = rs.cuantizacion["dflash_integrada"]
        assert integrada["config"] == CONFIG_DFLASH
        assert integrada["receta"] == "dflash-test"
        assert integrada["fichero_origen"] == borrador.name
        assert integrada["bits"] == []  # todos passthrough

        # La variante sale solo del modelo de texto; la media de todo el fichero va aparte.
        assert rs.cuantizacion["bpw_medio"] == rc.cuantizacion["bpw_medio"]
        assert rs.cuantizacion["variante"] == rc.cuantizacion["variante"]
        assert "bpw_fichero" in rs.cuantizacion
    finally:
        rc.close()
        rm.close()
        rs.close()


def test_destino_existente(tmp_path):
    cuerpo, borrador = _crear_cuerpo_y_borrador(tmp_path)
    salida = tmp_path / "integrado.xeiron"
    salida.write_bytes(b"ya existe")

    with pytest.raises(FileExistsError):
        integrar(str(cuerpo), str(borrador), str(salida), tipo="dflash")


def test_segunda_integracion_sobre_salida_existente(tmp_path):
    cuerpo, borrador = _crear_cuerpo_y_borrador(tmp_path)
    salida = tmp_path / "integrado.xeiron"

    integrar(str(cuerpo), str(borrador), str(salida), tipo="dflash")
    with pytest.raises(FileExistsError):
        integrar(str(cuerpo), str(borrador), str(salida), tipo="dflash")
