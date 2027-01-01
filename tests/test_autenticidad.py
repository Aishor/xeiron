# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Pruebas de la marca de firma de los .xeiron (CPU, ficheros diminutos en tmp y claves de prueba generadas aquí)."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("cryptography")
from cryptography.hazmat.primitives import serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402

from mcp_server import firmas, informe_bench  # noqa: E402
from nucleo.common import xeiron_formato as formato  # noqa: E402

autenticidad = firmas.autenticidad


def _publica(clave) -> bytes:
    return clave.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


@pytest.fixture
def oficial(monkeypatch):
    """Una clave de prueba que hace de oficial: la privada de verdad no se toca."""
    clave = Ed25519PrivateKey.generate()
    monkeypatch.setattr(autenticidad, "CLAVE_PUBLICA_OFICIAL", _publica(clave).hex())
    return clave


def _fichero(ruta: Path, clave=None, datos: bytes = b"\x01" * 64) -> Path:
    toc = json.dumps({"integridad": {"payload_sha256": hashlib.sha256(datos).hexdigest(), "payload_bytes": len(datos)}, "entries": {}}).encode()
    digest = hashlib.sha256(toc).digest()
    inicio = formato.alinear(formato.CABECERA_V31 + len(toc))
    cabecera = formato.empaquetar_cabecera(len(toc), inicio, digest.hex(), clave.sign(digest) if clave else None, _publica(clave) if clave else None)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes((cabecera + toc).ljust(inicio, b"\x00") + datos)
    return ruta


def _sellar(ruta: Path) -> None:
    """El sello que deja XeironReader tras comprobar los datos."""
    with open(ruta, "rb") as f:
        cab = formato.leer_cabecera(f)
    sello = autenticidad.contenido_sello(ruta.stat(), cab.sha256, cab.version)
    ruta.with_name(ruta.name + ".sha_ok").write_text(json.dumps(sello), encoding="utf-8")


def test_oficial_solo_dice_verificado_con_los_datos_comprobados(tmp_path, oficial):
    f = _fichero(tmp_path / "m.xeiron", oficial)
    m = autenticidad.estado(f)
    assert (m["estado"], m["datos"], m["etiqueta"]) == ("oficial", False, "Firma oficial")
    assert "todavía no se han releído" in m["explicacion"]
    _sellar(f)                                  # el sello llega despues: la cache del indice no lo tapa
    m = autenticidad.estado(f)
    assert m["datos"] and m["etiqueta"] == "✔ Verificado: oficial"
    f.with_name("m.xeiron.sha_ok").write_text('{"size": 1}', encoding="utf-8")
    assert autenticidad.estado(f)["datos"] is False


def test_firmado_por_otra_clave_aunque_el_fichero_traiga_su_clave(tmp_path, oficial):
    m = autenticidad.estado(_fichero(tmp_path / "m.xeiron", Ed25519PrivateKey.generate()))
    assert m["estado"] == "otra_clave" and "no es de la clave oficial" in m["explicacion"]


def test_sin_firmar_no_es_verificado_aunque_los_datos_coincidan(tmp_path, oficial):
    f = _fichero(tmp_path / "m.xeiron")
    _sellar(f)
    m = autenticidad.estado(f)
    assert (m["estado"], m["datos"], m["etiqueta"]) == ("sin_firmar", True, "Sin firmar")


@pytest.mark.parametrize("dano", ["indice", "tamano", "firma"])
def test_alterado(tmp_path, oficial, dano):
    f = _fichero(tmp_path / "m.xeiron", oficial)
    b = bytearray(f.read_bytes())
    if dano == "indice":
        b[b.index(b'"entries"') + 1] = ord("E")
    elif dano == "tamano":
        b = b[:-1]
    else:
        b[100] ^= 1
    f.write_bytes(bytes(b))
    m = autenticidad.estado(f)
    assert (m["estado"], m["clase"]) == ("invalida", "err"), m


def test_lo_que_no_se_puede_comprobar(tmp_path, oficial, monkeypatch):
    assert autenticidad.estado(tmp_path / "no.xeiron")["estado"] == "no_comprobado"
    (tmp_path / "basura.xeiron").write_bytes(b"esto no es un modelo" * 10)
    assert autenticidad.estado(tmp_path / "basura.xeiron")["estado"] == "no_comprobado"
    enorme = tmp_path / "enorme.xeiron"         # longitud de indice disparatada: no se intenta leer
    enorme.write_bytes(formato.empaquetar_cabecera(1 << 50, 4096, "0" * 64))
    assert autenticidad.estado(enorme)["estado"] == "no_comprobado"
    f = _fichero(tmp_path / "m.xeiron", oficial)
    verificar = autenticidad._verificar_firma
    monkeypatch.setattr(autenticidad, "_verificar_firma", lambda *a: None)       # un Python sin `cryptography`
    m = autenticidad.estado(f)
    assert m["estado"] == "no_comprobado" and "cryptography" in m["explicacion"]
    monkeypatch.setattr(autenticidad, "_verificar_firma", verificar)
    assert autenticidad.estado(f)["estado"] == "oficial"                         # no se quedo en cache


def test_cache_se_rehace_si_el_fichero_cambia(tmp_path, oficial):
    f = _fichero(tmp_path / "m.xeiron", oficial)
    assert autenticidad.estado(f)["estado"] == "oficial"
    _fichero(f, None, b"\x02" * 80)
    assert autenticidad.estado(f)["estado"] == "sin_firmar"


def test_el_sello_del_lector_es_el_que_se_comprueba(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from nucleo.common.reader import XeironReader
    from nucleo.common.writer import XeironWriter
    monkeypatch.delenv("XEIRON_FORZAR_SHA", raising=False)
    f = tmp_path / "m.xeiron"
    w = XeironWriter(str(f))
    w.add_passthrough("a", torch.arange(4096, dtype=torch.float32).to(torch.bfloat16))
    w.save()
    assert autenticidad.estado(f)["datos"] is False
    XeironReader(str(f), verify_sha256=True).close()
    assert autenticidad.estado(f)["datos"] is True


def test_completar_no_presta_la_marca_a_otro_fichero(tmp_path, oficial, monkeypatch):
    monkeypatch.setattr(firmas, "MODELOS", tmp_path)
    f = _fichero(tmp_path / "carpeta" / "Mi_Modelo-A4.xeiron", oficial)
    sha = autenticidad.estado(f)["sha256"]
    mismo, otro, ausente = firmas.completar([{"model_id": "Mi-Modelo-A4", "sha256": sha}, {"model_id": "Mi-Modelo-A4", "sha256": "0" * 16},
                                             {"model_id": "no-esta", "sha256": sha}])
    assert mismo["firma"]["estado"] == "oficial"
    assert otro["firma"]["estado"] == ausente["firma"]["estado"] == "no_comprobado"
    # la del servidor manda, salvo que no haya podido comprobarla
    suya = autenticidad.marca("sin_firmar")
    assert firmas.completar([{"model_id": "Mi-Modelo-A4", "sha256": sha, "firma": suya}])[0]["firma"] == suya
    ciega = autenticidad.marca("no_comprobado")
    assert firmas.completar([{"model_id": "Mi-Modelo-A4", "sha256": sha, "firma": ciega}])[0]["firma"]["estado"] == "oficial"


def test_informe_solo_marca_el_fichero_que_se_midio(tmp_path, oficial):
    f = _fichero(tmp_path / "c" / "m.xeiron", oficial)
    ficheros, sha = autenticidad.ficheros(tmp_path), autenticidad.estado(f)["sha256"]
    assert "datos sin releer" in informe_bench._firma({"modelo": {"id": "m", "sha256": sha}}, ficheros)
    assert "Sin comprobar" in informe_bench._firma({"modelo": {"id": "m", "sha256": "f" * 16}}, ficheros)


def test_mismo_identificador_que_el_servidor():
    from nucleo.transformer.server.model_manager import _normalizar_id_modelo
    for nombre in ("Qwen3.8-27B-A3-S.xeiron", "Muse_Glimmer-A4.xeiron"):
        assert autenticidad.id_modelo(nombre) == _normalizar_id_modelo(nombre)


def test_todos_los_textos_tienen_traduccion():
    textos = (Path(__file__).resolve().parents[1] / "mcp_server" / "panel_web" / "idioma.js").read_text(encoding="utf-8")
    es = {linea.split("|")[0] for linea in textos.splitlines() if "|" in linea}
    for estado in ("oficial", "otra_clave", "sin_firmar", "invalida", "no_comprobado"):
        for datos in (False, True):
            m = autenticidad.marca(estado, datos, motivo="La firma no corresponde a este fichero.")
            frases = [m["etiqueta"]] + [x if x.endswith(".") else x + "." for x in m["explicacion"].split(". ")]
            assert not [x for x in frases if x not in es], (estado, datos)
