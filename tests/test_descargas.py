# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Panel: bajar modelos (SHA-256, cortes, espacio, nada que pisar). Con un servidor de mentira, sin GPU ni red."""
import hashlib
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_server import descargas

DATOS = bytes(range(256)) * 20000                     # ~5 MB
SHA = hashlib.sha256(DATOS).hexdigest()
REPO, NOMBRE = "muse-glimmer-1.5-30b-xeiron", "Muse-Glimmer-1.5-30B-A3-L.xeiron"


def _servir(manejador):
    s = ThreadingHTTPServer(("127.0.0.1", 0), manejador)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_port}"


@pytest.fixture
def hf(tmp_path, monkeypatch):
    """Un Hugging Face de mentira. `op` cambia su comportamiento."""
    op = {"sha": SHA, "cortes": 0, "rangos": [], "lento": 0.0, "pedidas": []}

    class M(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            op["pedidas"].append((self.path, dict(self.headers)))
            if "/resolve/" not in self.path:
                if "/tree/" in self.path:
                    d = [{"type": "file", "path": NOMBRE, "size": len(DATOS), "lfs": {"oid": op["sha"]}},
                         {"type": "file", "path": "../malo.xeiron", "size": 5, "lfs": {"oid": SHA}},
                         {"type": "file", "path": "README.md", "size": 5}]
                else:
                    d = [{"id": "Xeiron/" + REPO, "sha": "abc", "pipeline_tag": "image-text-to-text", "tags": ["license:apache-2.0"]},
                         {"id": "Otro/modelo", "sha": "abc"}]
                b = json.dumps(d).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                return self.wfile.write(b)
            r = self.headers.get("Range")
            ini = int(r[6:-1]) if r else 0
            op["rangos"].append(ini)
            self.send_response(206 if r else 200)
            self.send_header("Content-Length", str(len(DATOS) - ini))
            self.end_headers()
            fin = len(DATOS)
            if op["cortes"]:
                op["cortes"] -= 1
                fin = ini + 1_500_000                  # se corta a medias
            for i in range(ini, fin, 250_000):
                try:
                    self.wfile.write(DATOS[i:min(i + 250_000, fin)])
                except OSError:
                    return
                time.sleep(op["lento"])
            self.close_connection = True

    s, url = _servir(M)
    monkeypatch.setattr(descargas, "WEB", url)
    monkeypatch.setattr(descargas, "MODELOS", tmp_path / "models-export")
    monkeypatch.setattr(descargas, "_ESPERA_S", 0.01)
    monkeypatch.setattr(descargas, "MARGEN_DISCO", 0)
    descargas._lista.update(t=0.0, repos=[])
    descargas._actual.clear()
    yield op
    descargas._parar.set()
    _esperar(descargas)
    s.shutdown()
    descargas._lista.update(t=0.0, repos=[])
    descargas._actual.clear()


def _esperar(modulo, segundos=20):
    fin = time.time() + segundos
    while modulo.estado().get("en_curso") and time.time() < fin:
        time.sleep(0.02)
    assert not modulo.estado().get("en_curso")
    return modulo.estado()


def _final():
    return descargas.MODELOS / REPO / NOMBRE


def test_baja_comprueba_y_avisa_al_servidor(hf):
    avisado = []
    descargas.descargar({"repo": REPO, "nombre": NOMBRE}, lambda: avisado.append(1))
    e = _esperar(descargas)
    assert e["fase"] == "lista" and avisado == [1]
    assert _final().read_bytes() == DATOS
    assert not list(_final().parent.glob("*.part"))
    fila = descargas.lista(16303)["repos"][0]["ficheros"][0]
    assert fila["local"] == "igual"
    assert not any("Authorization" in c for _, c in hf["pedidas"])


def test_solo_modelos_de_la_cuenta_y_nombres_limpios(hf):
    r = descargas.lista(16303)["repos"]
    assert [x["repo"] for x in r] == [REPO] and [f["nombre"] for f in r[0]["ficheros"]] == [NOMBRE]
    for repo, nombre in (("Otro/modelo", NOMBRE), (REPO, "../malo.xeiron"), (REPO, "README.md"), (None, None)):
        with pytest.raises(descargas.ErrorDescarga):
            descargas.descargar({"repo": repo, "nombre": nombre})


def test_sigue_tras_un_corte_de_red(hf):
    hf["cortes"] = 2
    descargas.descargar({"repo": REPO, "nombre": NOMBRE})
    assert _esperar(descargas)["fase"] == "lista"
    assert len(hf["rangos"]) == 3 and hf["rangos"][1] > 0 and hf["rangos"][2] > hf["rangos"][1]
    assert _final().read_bytes() == DATOS


def test_pausar_y_continuar(hf):
    hf["lento"] = 0.05
    descargas.descargar({"repo": REPO, "nombre": NOMBRE})
    while not descargas._tam(descargas._parcial(_final(), SHA)):
        time.sleep(0.02)
    descargas.pausar()
    e = _esperar(descargas)
    assert e["fase"] == "pausada" and 0 < e["hecho"] < len(DATOS) and not _final().exists()
    hf["lento"] = 0
    descargas.descargar({"repo": REPO, "nombre": NOMBRE})
    assert _esperar(descargas)["fase"] == "lista"
    assert hf["rangos"][-1] == e["hecho"] and _final().read_bytes() == DATOS


def test_un_fichero_danado_no_se_queda(hf):
    hf["sha"] = "0" * 64
    descargas.descargar({"repo": REPO, "nombre": NOMBRE})
    e = _esperar(descargas)
    assert e["fase"] == "error" and "SHA-256" in e["error"]
    assert not list(_final().parent.iterdir())


@pytest.mark.parametrize("pide, vale", [(["clifford_polar", "enrejado", "sin_centro"], True), (["clifford_polar", "del_futuro"], False)])
def test_avisa_al_principio_si_el_motor_es_antiguo(hf, monkeypatch, pide, vale):
    toc = json.dumps({"formato": {"nombre": "XEIRON", "required_features": pide}}, indent=1).encode()
    datos = b"XEIRON\0\0".ljust(256, b"\0") + toc + DATOS[256 + len(toc):]
    monkeypatch.setattr(sys.modules[__name__], "DATOS", datos)
    hf["sha"] = hashlib.sha256(datos).hexdigest()
    hf["lento"] = 0.05
    descargas.descargar({"repo": REPO, "nombre": NOMBRE})
    e = _esperar(descargas)
    if vale:
        assert e["fase"] == "lista" and _final().read_bytes() == datos
    else:
        assert e["fase"] == "error" and "del_futuro" in e["error"] and "clifford_polar" not in e["error"]
        assert e["hecho"] == 0 and not list(_final().parent.iterdir())


def test_no_pisa_lo_que_ya_hay_y_mira_el_disco(hf, monkeypatch):
    otro = descargas.MODELOS / "mi-carpeta" / NOMBRE
    otro.parent.mkdir(parents=True)
    otro.write_bytes(b"mio")
    assert descargas.lista(None)["repos"][0]["ficheros"][0]["local"] == "otra"
    with pytest.raises(descargas.ErrorDescarga, match="no se sustituye"):
        descargas.descargar({"repo": REPO, "nombre": NOMBRE})
    assert otro.read_bytes() == b"mio"
    otro.unlink()
    monkeypatch.setattr(descargas, "_libre", lambda: 1000)
    with pytest.raises(descargas.ErrorDescarga, match="sitio"):
        descargas.descargar({"repo": REPO, "nombre": NOMBRE})


def test_descartar_solo_borra_lo_que_esta_a_medias(hf):
    p = descargas._parcial(_final(), SHA)
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x" * 10)
    _final().write_bytes(b"completo")
    descargas.descartar({"repo": REPO, "nombre": NOMBRE})
    assert not p.exists() and _final().read_bytes() == b"completo"


@pytest.mark.parametrize("nombre,vram,estado", [
    ("Muse-Glimmer-1.5-30B-A3-L.xeiron", 16303, "si"), ("Muse-Glimmer-1.5-30B-A4-S.xeiron", 16303, "justo"),
    ("Muse-Glimmer-1.5-30B-A4-L.xeiron", 16303, "no"), ("Muse-Glimmer-1.5-30B-A4-L.xeiron", 24576, "si"),
    ("Muse-Glimmer-1.5-30B-A2-L.xeiron", 8192, "no"), ("Qwen3.8-27B-A3-S.xeiron", 16303, "si")])
def test_cabida_de_los_modelos_de_lenguaje(nombre, vram, estado):
    assert descargas.cabida("llm", nombre, 1, vram)["estado"] == estado


def test_cabida_por_tamano_y_sin_tarjeta():
    assert descargas.cabida("imagen", "x.xeiron", 4 * 2 ** 30, 8192)["estado"] == "si"
    assert descargas.cabida("imagen", "x.xeiron", 12 * 2 ** 30, 12288)["estado"] == "no"
    assert descargas.cabida("llm", "nuevo.xeiron", 30 * 2 ** 30, 16303)["estado"] == "no"
    assert descargas.cabida("llm", NOMBRE, 1, None) == {"estado": "nose"}


@pytest.fixture
def modelos(tmp_path, monkeypatch):
    """MODELOS de mentira: un modelo con su .sha_ok y ficheros ajenos que no deben tocarse."""
    monkeypatch.setattr(descargas, "MODELOS", tmp_path)
    carpeta = tmp_path / "repo"
    carpeta.mkdir()
    (carpeta / "modelo.xeiron").write_bytes(b"0123456789")
    (carpeta / "modelo.xeiron.sha_ok").write_bytes(b"12345")
    (carpeta / "otro.xeiron").write_bytes(b"otro")
    (carpeta / "modelo.xeiron2").write_bytes(b"no")
    return carpeta


def test_borrar_previa(modelos):
    r = descargas.borrar_previa({"model_id": "modelo"})
    assert r == {"ficheros": [{"nombre": "modelo.xeiron", "bytes": 10},
                              {"nombre": "modelo.xeiron.sha_ok", "bytes": 5}],
                 "total": 15, "carpeta": str(modelos)}


def test_borrar_borra_solo_lo_del_modelo(modelos):
    avisado = []

    def al_acabar():
        avisado.append(1)
        raise RuntimeError("fallo al avisar")

    r = descargas.borrar({"model_id": "modelo", "ficheros": ["modelo.xeiron.sha_ok", "modelo.xeiron"]},
                         set(), al_acabar)
    assert r == {"ok": True, "borrados": ["modelo.xeiron", "modelo.xeiron.sha_ok"]}
    assert avisado == [1]
    assert not (modelos / "modelo.xeiron").exists()
    assert not (modelos / "modelo.xeiron.sha_ok").exists()
    assert (modelos / "otro.xeiron").read_bytes() == b"otro"
    assert (modelos / "modelo.xeiron2").read_bytes() == b"no"


def test_borrar_no_borra_si_esta_cargado(modelos):
    with pytest.raises(descargas.ErrorDescarga):
        descargas.borrar({"model_id": "modelo", "ficheros": ["modelo.xeiron", "modelo.xeiron.sha_ok"]},
                         {"modelo"}, lambda: None)
    assert (modelos / "modelo.xeiron").exists()


@pytest.mark.parametrize("malo", ["../modelo", "a/b", "a..b", "", None, 123, "modelo/xeiron", "modelo xeiron"])
def test_borrar_id_malicioso(modelos, malo):
    with pytest.raises(ValueError):
        descargas.borrar_previa({"model_id": malo})
    with pytest.raises(ValueError):
        descargas.borrar({"model_id": malo, "ficheros": []}, set(), lambda: None)


def test_borrar_lista_distinta(modelos):
    with pytest.raises(descargas.ErrorDescarga):
        descargas.borrar({"model_id": "modelo", "ficheros": ["modelo.xeiron"]}, set(), lambda: None)
    assert (modelos / "modelo.xeiron").exists()
    assert (modelos / "modelo.xeiron.sha_ok").exists()
