# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Monitor del equipo, estadísticas ampliadas, cambios del agente, orquestadores e imágenes. Sin GPU, sin red."""
import json
import sqlite3
import struct
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp_server import analisis, equipo, estadisticas, imagenes, orquestadores, panel_api


@pytest.fixture
def datos(tmp_path, monkeypatch):
    monkeypatch.setattr(estadisticas, "FICHERO", tmp_path / "e.db")
    monkeypatch.delenv("XEIRON_ESTADISTICAS", raising=False)
    monkeypatch.setattr(analisis, "REGISTRO", tmp_path / "servidor")
    monkeypatch.setattr(analisis, "AGENTES", tmp_path / "agente")
    monkeypatch.setattr(panel_api, "AGENTES", tmp_path / "agente")
    monkeypatch.setattr(panel_api, "PLANTILLAS", tmp_path / "pl.json")
    monkeypatch.setattr(orquestadores, "SALIDAS", tmp_path / "orq")
    return tmp_path


def _registro(carpeta, filas):
    carpeta.mkdir(exist_ok=True)
    (carpeta / f"peticiones-{datetime.now():%Y-%m}.jsonl").write_text("\n".join(
        ["{roto"] + [json.dumps(dict({"fecha": datetime.now().isoformat(), "model_id": "m", "prompt_tokens": 3000, "reused_tokens": 2000,
                                      "generated_tokens": 100, "ttft_ms": 500, "prefill_tok_s": 1000, "tok_s": 50, "total_s": 3,
                                      "finish_reason": "stop"}, **f)) for f in filas]), encoding="utf-8")


# ── Estadísticas ──

def test_detalle_desde_el_registro_del_servidor(datos):
    _registro(datos / "servidor", [{}, {"model_id": "otro", "tok_s": 10}, {"generated_tokens": 2, "tok_s": 999, "finish_reason": "length"}])
    d = analisis.detalle(30)
    assert d["total"]["peticiones"] == 3 and d["total"]["ahorro_s"] == pytest.approx(6)      # 3 x 2000 tokens a 1000 tok/s
    assert d["velocidad"]["tok_s"]["max"] == 50                                             # la de 2 tokens no cuenta
    assert sum(map(sum, d["calor"])) == 3 and {f["fin"]: f["n"] for f in d["finales"]} == {"stop": 2, "length": 1}
    uno = analisis.detalle(30, "otro")
    assert uno["total"]["peticiones"] == 1 and uno["modelos_vistos"] == ["m", "otro"]
    assert analisis.csv_texto("peticiones").count("\n") == 4


def test_detalle_sin_datos_y_con_la_base_del_panel(datos):
    assert analisis.detalle(30)["total"]["peticiones"] == 0
    estadisticas.guardar_peticiones([{"t": time.time(), "model_id": "m", "prompt_tokens": 2000, "generated_tokens": 50, "tok_per_sec": 80, "ttft_ms": 1000}])
    d = analisis.detalle(0)
    assert d["modelos"][0]["tok_s"] == 80 and d["anterior"] is None


def test_los_dias_sin_uso_salen_a_cero(datos):
    hace3 = datetime.fromtimestamp(time.time() - 3 * 86400).isoformat()
    _registro(datos / "servidor", [{"fecha": hace3}, {}])
    f = datos / "servidor"
    # el registro de hace tres días puede caer en el fichero del mes anterior: da igual, se lee por contenido
    assert [x["peticiones"] for x in analisis.detalle(7)["por_dia"]] == [1, 0, 0, 1] and f.is_dir()


def test_histograma_y_percentiles():
    assert sum(c["n"] for c in analisis.histograma([1, 2, 3, 3])) == 4 and analisis.histograma([]) == []
    assert analisis.histograma([5, 5])[0]["n"] == 2 and analisis.percentiles([0, None]) == {"n": 0}


def test_equipo_guarda_medias_y_energia(datos, monkeypatch):
    analisis.guardar_equipo([{"cpu": 10, "vatios": 200}, {"cpu": 30, "vatios": 400}], 3600)
    d = analisis.detalle(1)
    assert d["equipo"][0]["cpu"] == 20 and d["equipo"][0]["cpu_temp"] is None and d["kwh"] == pytest.approx(0.3)
    monkeypatch.setenv("XEIRON_ESTADISTICAS", "off")
    analisis.guardar_equipo([{"cpu": 1}], 60)
    monkeypatch.delenv("XEIRON_ESTADISTICAS")
    assert analisis.detalle(1)["lecturas"] == 1


# ── Agente: estadísticas, diferencias y deshacer ──

@pytest.fixture
def encargo(datos):
    proy, reg = datos / "proy", datos / "agente" / "e1"
    (reg / "originales").mkdir(parents=True)
    proy.mkdir()
    (reg / "originales" / "a.txt").write_text("uno\ndos\n", encoding="utf-8")
    (proy / "a.txt").write_text("uno\nDOS\n", encoding="utf-8")
    (proy / "nuevo.txt").write_text("x\n", encoding="utf-8")
    (reg / "estado.json").write_text(json.dumps({"id": "e1", "estado": "terminado", "carpeta": str(proy), "paso": 4, "tokens_entrada": 9,
                                                 "inicio": time.strftime("%Y-%m-%d %H:%M:%S"), "fin": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    (reg / "conversacion.json").write_text(json.dumps({"originales": {"a.txt": False, "nuevo.txt": True, "../fuera.txt": False}}), encoding="utf-8")
    (reg / "pasos.jsonl").write_text('{"tipo":"herramienta","nombre":"edit_file","ok":false}\n{"tipo":"turno"}\n{"a medias', encoding="utf-8")
    return proy, reg


def test_agentes(encargo):
    g = analisis.agentes(1)
    assert g["herramientas"] == [{"nombre": "edit_file", "veces": 1, "fallos": 1}] and g["encargos"][0]["pasos"] == 4


def test_diff_y_deshacer(encargo):
    proy, reg = encargo
    with pytest.raises(panel_api.ErrorPanel):        # una ruta que se sale de la carpeta no se lee
        panel_api.agente_diff("e1")
    (reg / "conversacion.json").write_text(json.dumps({"originales": {"a.txt": False, "nuevo.txt": True}}), encoding="utf-8")
    a, n = panel_api.agente_diff("e1")["ficheros"]
    assert (a["mas"], a["menos"]) == (1, 1) and "+DOS" in a["lineas"] and n["nuevo"]
    r = panel_api.agente_deshacer({"id": "e1", "ruta": "a.txt"})
    assert (proy / "a.txt").read_text(encoding="utf-8") == "uno\ndos\n" and Path(r["copia"]).read_text(encoding="utf-8") == "uno\nDOS\n"
    r = panel_api.agente_deshacer({"id": "e1", "ruta": "nuevo.txt"})
    assert not (proy / "nuevo.txt").exists() and Path(r["copia"]).is_file()
    for malo in ({"id": "e1", "ruta": "../fuera.txt"}, {"id": "../e1", "ruta": "a.txt"}, {"id": "e1", "ruta": "otro"}):
        with pytest.raises(panel_api.ErrorPanel):
            panel_api.agente_deshacer(malo)


def test_no_deshace_en_marcha_ni_sin_original(encargo):
    proy, reg = encargo
    (reg / "conversacion.json").write_text(json.dumps({"originales": {"a.txt": False}}), encoding="utf-8")
    (reg / "originales" / "a.txt").unlink()
    with pytest.raises(panel_api.ErrorPanel):
        panel_api.agente_deshacer({"id": "e1", "ruta": "a.txt"})
    e = json.loads((reg / "estado.json").read_text(encoding="utf-8"))
    (reg / "estado.json").write_text(json.dumps(dict(e, estado="en_curso")), encoding="utf-8")
    with pytest.raises(panel_api.ErrorPanel, match="marcha"):
        panel_api.agente_deshacer({"id": "e1", "ruta": "a.txt"})
    assert (proy / "a.txt").read_text(encoding="utf-8") == "uno\nDOS\n"


def test_plantillas(datos):
    panel_api.plantilla_guardar({"nombre": "r", "tipo": "chat", "texto": "resume"})
    panel_api.plantilla_guardar({"nombre": "r", "tipo": "chat", "texto": "resume 2"})
    assert [p["texto"] for p in panel_api.plantillas_lista()] == ["resume 2"]
    panel_api.plantilla_guardar({"nombre": "r", "tipo": "chat", "texto": ""})
    assert panel_api.plantillas_lista() == []


# ── Equipo ──

def test_vram_se_empareja_por_pid_antes_que_por_ocupacion():
    lineas = ["pid_10_luid_0x00000000_0x0000AAAA_phys_0 1048576000", "pid_20_luid_0x00000000_0x0000BBBB_phys_0 1048576000"]
    tarjetas = [{"indice": 0, "usada_mb": 1000}, {"indice": 1, "usada_mb": 1000}]
    r = equipo.repartir_vram(lineas, tarjetas, {0: {20}, 1: {10}})
    assert set(r[0]) == {20} and set(r[1]) == {10}


def test_afterburner_ilegible_no_rompe():
    assert equipo.leer_afterburner(b"") == {} == equipo.leer_afterburner(struct.pack("<8I", *[7] * 8))


# ── Orquestadores ──

def test_hermes_se_lee_sin_tocarlo(datos, monkeypatch):
    casa = datos / "hermes"
    casa.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(casa))
    (casa / "config.yaml").write_text("providers:\n  xeiron:\n    base_url: http://127.0.0.1:8080/v1\nmcp_servers:\n  otro:\n    command: x\n  xeiron:\n    command: y\n", encoding="utf-8")
    with sqlite3.connect(casa / "kanban.db") as c:
        c.execute("CREATE TABLE tasks (title, status, assignee, created_at)")
        c.execute("INSERT INTO tasks VALUES ('t', 'todo', NULL, 1)")
    c.close()
    h = orquestadores._hermes()
    assert h["modelo_local"] and h["mcp"] and h["pasarela"] == "parada" and h["tareas"][0]["titulo"] == "t" and h["uso"] == []
    (casa / "config.yaml").write_text("mcp_servers:\n  otro:\n    command: x\notra:\n  xeiron: 1\n", encoding="utf-8")
    assert not orquestadores._hermes()["mcp"]


def test_conectar_guarda_copia_y_no_cambia_el_modelo_por_defecto(datos, monkeypatch):
    casa, ordenes = datos / "hermes", []
    casa.mkdir()
    (casa / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(casa))
    monkeypatch.setattr(orquestadores.shutil, "which", lambda n: n)
    monkeypatch.setattr(orquestadores, "_ejecutar", lambda o, s=90: ordenes.append(o) or (0, ""))
    r = orquestadores.conectar("hermes", "m", 81920)
    assert Path(r["copia"]).read_text(encoding="utf-8") == "a: 1\n" and ordenes and not any(o[3].startswith("model.") for o in ordenes)
    orquestadores.conectar("hermes", "m", 81920, True)
    assert any(o[3] == "model.default" for o in ordenes)
    for mal in (("hermes", "m", 8192), ("hermes", "", 0), ("hermes", "-m; x", 0), ("cmd", "m", 0)):
        with pytest.raises(orquestadores.ErrorOrquestador):
            orquestadores.conectar(*mal)


def test_encargo_con_un_programa_de_mentira(datos, monkeypatch):
    monkeypatch.setattr(orquestadores.shutil, "which", lambda n: n)
    monkeypatch.setattr(orquestadores, "orden_encargo", lambda c, e, m, f: [sys.executable, "-c", "import sys; print(open(sys.argv[1], encoding='utf-8').read())", f])
    i = orquestadores.encargar("hermes", "m", "hola")["id"]
    fin = time.time() + 20
    while orquestadores.salida(i)["estado"] == "en curso" and time.time() < fin:
        time.sleep(0.05)
    assert orquestadores.salida(i) == {"texto": "hola\n", "estado": "terminado"}
    with pytest.raises(orquestadores.ErrorOrquestador):
        orquestadores.salida("../x")


def test_hermes_nunca_se_lanza_sin_aprobaciones():
    assert "-z" not in orquestadores.orden_encargo("hermes", "hermes", "m", "f") and "--yolo" not in orquestadores.orden_encargo("hermes", "hermes", "m", "f")


# ── Imágenes ──

def test_flujos_a_formato_api():
    assert imagenes.flujos()
    for f in imagenes.flujos():
        api = imagenes.preparar({"flujo": f, "prompt": "un gato", "semilla": "7", "pasos": 500, "ancho": 1030})
        m = next(n["inputs"] for n in api.values() if "steps" in n["inputs"])
        assert (m["seed"], m["steps"], m["sampler_name"]) == (7, 100, "euler") and api[m["positive"][0]]["inputs"]["text"] == "un gato"
        assert next(n for n in api.values() if n["class_type"].startswith("Empty"))["inputs"]["width"] == 1024
        assert all(v[0] in api for n in api.values() for v in n["inputs"].values() if isinstance(v, list))


def test_imagenes_solo_en_esta_maquina(monkeypatch):
    monkeypatch.setenv("PANEL_COMFYUI_URL", "http://ejemplo.invalid:8188")
    assert not imagenes.estado()["abierto"]
    for q in ({"filename": "a.txt", "type": "output"}, {"filename": "a.png", "type": "input"}, {}):
        with pytest.raises(imagenes.ErrorImagen):
            imagenes.imagen(q)
