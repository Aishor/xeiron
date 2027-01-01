# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Benchmark del panel y su envío. Servidor XEIRON y hoja de Google de mentira: sin GPU ni red."""
import base64
import json
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_server import benchmark, benchmark_textos as textos, descargas, informe_bench

GS = ROOT / "mcp_server" / "benchmark_google" / "Codigo.gs"
INFO = {"model_id": "Muse-A3-L", "type": "llm", "sha256": "12e45678", "file_size_gb": 14.7}


PROSA = " ".join(textos.documento(9000, 77).split())
PRODUCTOS = ", ".join(json.dumps({"id": i, "name": f"Tool {i}", "price": 1.5, "description": f"Good for job {i}."}) for i in range(1, 60))
LLAMADA = [{"index": 0, "id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lisbon", "unit": "celsius"}'}}]
BUENAS = {"dato": "ANSWER: QUARTZ-4718", "cruce": "Pier 7.\n**ANSWER: Ilse Moreau**", "extraer": "```json\n" + json.dumps(textos.ESTACIONES) + "\n```",
          "ordenar": "ANSWER: apple, cherry, date, fig, kiwi, pear, plum", "cuentas": "48 x 6 = 288...\nANSWER: 630 euros", "logica": "ANSWER: Bruno.",
          "python": "```python\ndef merge_intervals(intervals):\n    return sorted(intervals)\n```", "formato": "* The sea is wide\n* It moves\n* It sings\n* This is the END",
          "revisar": "ANSWER: 2, 5, 7, 9", "herramienta": ""}


def _contesta(texto, png):
    """Lo que diría un modelo sano: (texto, llamadas, motivo del final)."""
    for clave, pregunta in textos.PREGUNTAS.items():
        if texto.endswith(pregunta):
            return BUENAS[clave], LLAMADA if clave == "herramienta" else [], "tool_calls" if clave == "herramienta" else "stop"
    if texto.endswith(textos.PIDE_LADO):
        return f"ANSWER: yellow, {next(textos.lado_del_sol(x) for x in range(501, 1000) if textos.lado_del_sol(x) and textos.imagen(x) == png).upper()}", [], "stop"
    if texto.endswith(textos.PIDE_JSON):
        return "[" + PRODUCTOS + ', {"id": 60, "na', [], "length"
    return PROSA, [], "length"


class _Base(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def da(self, d, codigo=200, **cab):
        b = json.dumps(d).encode()
        self.send_response(codigo)
        self.send_header("Content-Length", str(len(b)))
        for k, v in cab.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def cuerpo(self):
        return json.loads(self.rfile.read(int(self.headers["Content-Length"])))


def _servir(m):
    s = ThreadingHTTPServer(("127.0.0.1", 0), m)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_port}"


@pytest.fixture
def xeiron(tmp_path, monkeypatch):
    op = {"cargado": [], "cargas": [], "bajas": [], "peticiones": [], "sesiones": [], "ritmo": lambda c, n: 100.0, "max_ctx": 65536, "borrador": True,
          "falla_carga": False, "ajena": False, "uso": 0, "activo": False, "espera": 0.0, "gen": 2048, "cambia": {}, "car_token": 3.6, "plantilla": 150, "muere": False, "sin_memoria": None}

    class M(_Base):
        def do_GET(self):
            if self.path == "/xeiron/models":
                return self.da({"models": [INFO, {"model_id": "Z-Image", "type": "diffusion"}]})
            if self.path.endswith("/history"):
                return self.da({"sessions": op["sesiones"][-100:]})
            self.da({"gpu": {"name": "RTX 5070 Ti", "vram_total_mb": 16303, "vram_used_mb": 512, "power_limit_w": 300, "gpu_utilization": op["uso"]},
                     "inference": {"active": op["activo"]}, "queued": {}, "models": op["cargado"]})

        def do_POST(self):
            c = self.cuerpo()
            if self.path.startswith("/xeiron/plan/"):
                a = c["ajustes"]
                b = a["borrador"] == "si" and op["borrador"]
                return self.da({"ctx": a["ctx"], "vision": a["vision"], "borrador": b, "cabe": a["ctx"] <= op["max_ctx"],
                                "avisos": [] if a["ctx"] <= op["max_ctx"] else ["No cabe: hacen falta ~20.0 GB."]})
            if self.path == "/xeiron/unload":
                op["bajas"].append(c["model_id"])
                op["cargado"] = [m for m in op["cargado"] if m["model_id"] != c["model_id"]]
                return self.da({"status": "unloaded"})
            if self.path == "/xeiron/load":
                op["cargas"].append(c)
                if op["falla_carga"] and c.get("draft") == "si":
                    return self.da({"detail": r"Error cargando C:\Users\alguien\modelo"}, 503)
                op["cargado"] = [{"model_id": c["model_id"], "variant": c.get("variant") or ("dflash" if c.get("draft") == "si" else "normal"),
                                  "ctx": c.get("ctx"), "vision": c.get("vision")}]
                return self.da({"variant": op["cargado"][0]["variant"]})
            if op["muere"]:
                return self.connection.close()
            time.sleep(op["espera"])
            t = c["messages"][0]["content"]
            img = isinstance(t, list)
            texto = t[1]["text"] if img else t
            ctx = op["cargado"][0]["ctx"]
            tokens = int(len(texto) / op["car_token"]) + op["plantilla"] + (800 if img else 0)
            if tokens + 17 > ctx:
                return self.trozos([{"error": {"message": "context_length_exceeded: demasiado"}}])
            if op["sin_memoria"] == (ctx, op["cargado"][0]["variant"]):
                op["sesiones"].append({"request_id": f"e{len(op['sesiones'])}", "t": time.time(), "finish_reason": "error"})
                return self.trozos([{"error": {"message": "Inferencia fallida: CUDA driver error: out of memory"}}])
            n = len(op["peticiones"])
            op["peticiones"].append({"tokens": tokens, "ctx": ctx, "texto": texto, "img": t[0]["image_url"]["url"] if img else None, "max": c["max_tokens"], "tools": c.get("tools"),
                                     "directo": c["stream"], "temperatura": c["temperature"], "piensa": c["chat_template_kwargs"]["enable_thinking"]})
            op["sesiones"].append({"request_id": f"r{n}", "t": time.time(), "prompt_tokens": tokens, "reused_tokens": 0, "generated_tokens": op["gen"],
                                   "tok_per_sec": op["ritmo"](ctx, n), "prefill_tok_s": 2000.0, "vram_peak_mb": 15000, "vision_ms": 420.0 if img else 0})
            if op["ajena"] and n == 4:
                op["sesiones"].append({"request_id": "otro", "t": time.time()})
            texto, llamadas, fin = _contesta(texto, base64.b64decode(t[0]["image_url"]["url"].split(",")[1]) if img else None)
            texto = next((v for k, v in op["cambia"].items() if op["peticiones"][-1]["texto"].endswith(k)), texto)
            deltas = [{"content": texto[i:i + 3000]} for i in range(0, len(texto), 3000)] + [{"tool_calls": [x]} for x in llamadas]
            self.trozos([{"id": f"r{n}", "choices": [{"delta": d, "finish_reason": None}]} for d in [{"role": "assistant"}, *deltas]]
                        + [{"id": f"r{n}", "choices": [{"delta": {}, "finish_reason": fin}]}])

        def trozos(self, lista):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b": keep-alive\n\n" + b"".join(b"data: " + json.dumps(d).encode() + b"\n\n" for d in lista) + b"data: [DONE]\n\n")

    s, url = _servir(M)
    monkeypatch.setenv("XEIRON_SERVER_URL", url)
    monkeypatch.setenv("PANEL_BENCHMARK_URL", "")
    monkeypatch.setattr(benchmark, "CARPETA", tmp_path / "benchmark")
    benchmark._actual.clear()
    descargas._actual.clear()
    yield op
    benchmark.cancelar()
    _esperar()
    s.shutdown()
    benchmark._actual.clear()
    descargas._actual.clear()


def _esperar(segundos=40):
    fin = time.time() + segundos
    while benchmark.estado().get("en_curso") and time.time() < fin:
        time.sleep(0.02)
    assert not benchmark.estado().get("en_curso")
    return benchmark.estado()


def _hacer(tipo="rapida"):
    benchmark.probar({"modelo": "Muse-A3-L", "tipo": tipo})
    return _esperar()


def test_rapida_llena_el_contexto_repite_y_guarda_el_json(xeiron):
    e = _hacer()
    assert e["fase"] == "lista", e
    assert e["hechas"] == e["total"]
    d = benchmark.leer(e["resultado"])
    r = d["reporte"]
    assert Path(d["fichero"]).is_file() and r["esquema"] == benchmark.ESQUEMA and r["fiable"]
    assert [p["prueba"] for p in r["pruebas"]] == ["base_32k", "borrador_32k", "vision_32k", "borrador_vision_32k"]
    base, borr, vis, bvis = r["pruebas"]
    assert (base["prueba"], base["texto"]["n"], base["lectura"]["n"], base["variante"]) == ("base_32k", 1, 1, "normal")
    assert (borr["prueba"], borr["texto"]["n"], borr["json"]["n"], borr["variante"]) == ("borrador_32k", 1, 1, "dflash")
    assert "json" not in base and vis["con_imagen"]["n"] == bvis["con_imagen"]["n"] == 1 and "tras_imagen" not in bvis
    llenas = [p for p in xeiron["peticiones"] if p["max"] > 256]
    assert len(llenas) == 1 + 2 + 10 + 2 + 1 and all(32768 - 450 < p["tokens"] + p["max"] <= 32768 - 17 for p in llenas)       # con la salida, 32K justos
    assert {p["max"] for p in llenas} == {2048} and all((p["directo"], p["temperatura"], p["piensa"]) == (True, 0, False) for p in llenas)
    assert [c["clave"] for c in r["comprobaciones"]] == list(textos.COMPROBACIONES) and all(c["ok"] for c in r["comprobaciones"])
    assert (e["etapa"], e["etapas"]) == (5, 5)
    q = r["equipo"]
    assert q["cpu"] and q["hilos"] and q["ram_gb"] and q["vram_otros_gb"] == 0.5
    assert set(q) == {"gpu", "vram_gb", "vram_otros_gb", "limite_w", "gpu_temp", "pcie", "cpu", "hilos", "ram_gb", "driver", "so"}
    assert q["vram_gb"] == 15.9 and r["modelo"]["sha256"] == "12e45678"


def test_completa_hace_las_seis_y_cada_imagen_es_distinta(xeiron):
    e = _hacer("completa")
    r = benchmark.leer(e["resultado"])["reporte"]
    assert [p["prueba"] for p in r["pruebas"]] == list(benchmark.PRUEBAS) and all(p["estado"] == "ok" for p in r["pruebas"])
    assert e["hechas"] == e["total"]
    assert [c["ctx"] for c in xeiron["cargas"][:6]] == [32768, 32768, 65536, 65536, 32768, 32768]
    vis = r["pruebas"][5]
    assert vis["imagen_ms"]["n"] == 2 and vis["tras_imagen"]["n"] == 2 and vis["con_imagen"]["n"] == 2
    imgs = [p["img"] for p in xeiron["peticiones"] if p["img"]]
    assert len(set(imgs[:4])) == 4                                   # calentamiento, dos repeticiones y la pregunta


def test_a_64k_repite_una_tercera_vez_si_no_coinciden(xeiron):
    xeiron["ritmo"] = lambda ctx, n: 100.0 if ctx < 65536 else 80.0 + 15 * (n % 3)
    e = _hacer("completa")
    r = benchmark.leer(e["resultado"])["reporte"]
    assert r["pruebas"][2]["texto"]["n"] == 3 and r["pruebas"][0]["texto"]["n"] == 3
    assert e["hechas"] == e["total"]
    assert not r["fiable"] and "muy distintas" in r["avisos"][0]


def test_lo_que_no_cabe_o_falla_se_anota_y_se_sigue(xeiron):
    xeiron.update(max_ctx=32768, falla_carga=True)
    e = _hacer("completa")
    d = benchmark.leer(e["resultado"])
    assert [p["estado"] for p in d["reporte"]["pruebas"]] == ["ok", "error", "no_cabe", "no_cabe", "ok", "error"]
    assert e["hechas"] == e["total"]
    assert "alguien" in d["detalles"]["borrador_32k"] and "alguien" not in json.dumps(d["reporte"])     # las rutas no salen del equipo


def test_modelo_sin_borrador(xeiron):
    xeiron["borrador"] = False
    r = benchmark.leer(_hacer()["resultado"])["reporte"]
    assert [p["estado"] for p in r["pruebas"]] == ["ok", "no_admite", "ok", "no_admite"]


@pytest.mark.parametrize("antes", [[], [{"model_id": "Muse-A3-L", "variant": "dflash", "ctx": 65536, "vision": "off"}],
                                   [{"model_id": "Qwen", "variant": "mtp-kv4", "ctx": 32768, "vision": "demanda"}]])
def test_deja_cargado_lo_que_habia(xeiron, antes):
    xeiron["cargado"] = list(antes)
    _hacer()
    assert xeiron["cargado"] == antes


def test_corrige_si_el_texto_se_pasa_del_contexto(xeiron, monkeypatch):
    original = benchmark._Medidor.ajustar

    def ajustar(self, ctx, vision):
        original(self, ctx, vision)
        self.fijos = -3000                                                                   # se cree que cabe más de lo que cabe
    monkeypatch.setattr(benchmark._Medidor, "ajustar", ajustar)
    e = _hacer()
    assert e["fase"] == "lista" and e["hechas"] == e["total"]


@pytest.mark.parametrize("cambio,texto", [({"ajena": True}, "Otro programa"), ({"uso": 60}, "ya estaba trabajando")])
def test_avisa_si_no_es_de_fiar(xeiron, cambio, texto):
    xeiron.update(cambio)
    r = benchmark.leer(_hacer()["resultado"])["reporte"]
    assert not r["fiable"] and any(texto in a for a in r["avisos"])


def test_se_niega_cuando_no_toca(xeiron):
    for malo in ({"modelo": "Z-Image"}, {"modelo": "nada"}, {"modelo": "Muse-A3-L", "tipo": "otra"}):
        with pytest.raises(benchmark.ErrorBenchmark):
            benchmark.probar(malo)
    xeiron["activo"] = True
    with pytest.raises(benchmark.ErrorBenchmark, match="contestando"):
        benchmark.probar({"modelo": "Muse-A3-L"})
    descargas._actual.update(en_curso=True)
    with pytest.raises(benchmark.ErrorBenchmark, match="descarga"):
        benchmark.probar({"modelo": "Muse-A3-L"})


def test_cancelar_y_errores_no_guardan_nada(xeiron):
    xeiron["espera"] = 0.05
    benchmark.probar({"modelo": "Muse-A3-L"})
    benchmark.cancelar()
    assert _esperar()["fase"] == "cancelada" and benchmark.resultados() == [] and xeiron["cargado"] == []
    xeiron.update(espera=0, gen=5)
    e = _hacer()
    assert e["fase"] == "error" and "corto" in e["error"] and benchmark.resultados() == []
    xeiron["muere"] = True
    assert "no responde" in _hacer()["error"]


def test_los_textos_no_cambian_sin_cambiar_el_esquema():
    import hashlib
    h = hashlib.sha256((textos.documento(90000, 1) + textos.PIDE_TEXTO + textos.PIDE_JSON + textos.PIDE_IMAGEN + textos.PIDE_LADO + json.dumps(textos.PREGUNTAS)
                        + json.dumps(textos.HERRAMIENTAS)).encode() + textos.imagen(1)).hexdigest()[:16]
    assert (benchmark.ESQUEMA, h) == ("xeiron-benchmark/2", "9fc8d5f26b421acc")


def test_version_de_xeiron(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "RAIZ", tmp_path)
    assert benchmark._version() == ""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "xeiron"\nversion = "1.0.0"\n', encoding="utf-8")
    assert benchmark._version() == "1.0.0"                            # descargado en un zip
    (tmp_path / ".git" / "refs" / "heads").mkdir(parents=True)
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (tmp_path / ".git" / "packed-refs").write_text("# pack-refs\n" + "b" * 40 + " refs/heads/main\n")
    assert benchmark._version() == "1.0.0 bbbbbbb"
    (tmp_path / ".git" / "refs" / "heads" / "main").write_text("a" * 40 + "\n")
    assert benchmark._version() == "1.0.0 aaaaaaa"


# ── Envío ──

@pytest.fixture
def google(xeiron, monkeypatch):
    """Contesta como Apps Script: el POST redirige y el resultado se recoge con un GET."""
    op = {"recibidos": [], "respuesta": {"ok": True}, "html": False}

    class M(_Base):
        def do_POST(self):
            op["recibidos"].append(self.cuerpo())
            self.da({}, 302, Location="/eco")

        def do_GET(self):
            if op["html"]:
                self.send_response(200)
                self.end_headers()
                return self.wfile.write(b"<html>error</html>")
            self.da(op["respuesta"])

    s, url = _servir(M)
    monkeypatch.setenv("PANEL_BENCHMARK_URL", url + "/exec")
    yield op
    s.shutdown()


def test_envia_solo_el_reporte_y_una_vez(google):
    id_ = _hacer()["resultado"]
    assert google["recibidos"] == []                                 # medir no envía nada
    benchmark.enviar({"id": id_, "nombre": "  Ana \n R. "})
    assert google["recibidos"] == [{"reporte": benchmark.leer(id_)["reporte"], "nombre": "Ana R."}]
    assert benchmark.resultados()[0]["enviado"]
    with pytest.raises(benchmark.ErrorBenchmark, match="ya está enviado"):
        benchmark.enviar({"id": id_})
    benchmark.borrar({"id": id_})
    assert benchmark.resultados() == []


def test_si_el_envio_falla_se_puede_repetir(google, monkeypatch):
    id_ = _hacer()["resultado"]
    google["respuesta"] = {"ok": False, "error": "demasiados reportes en esta hora: prueba más tarde"}
    with pytest.raises(benchmark.ErrorBenchmark, match="demasiados"):
        benchmark.enviar({"id": id_})
    google["html"] = True
    with pytest.raises(benchmark.ErrorBenchmark, match="no se ha podido enviar"):
        benchmark.enviar({"id": id_})
    google.update(html=False, respuesta={"ok": True})
    benchmark.enviar({"id": id_})
    monkeypatch.setenv("PANEL_BENCHMARK_URL", "http://ejemplo.invalid/x")
    with pytest.raises(benchmark.ErrorBenchmark, match="https"):
        benchmark.enviar({"id": id_})
    for malo in ("../../config", "", None, "0" * 32):
        with pytest.raises(benchmark.ErrorBenchmark, match="desconocido"):
            benchmark.leer(malo)


HOJA = r"""
const fs = require("fs"), hojas = {}, props = {};
class Rango { constructor(h, f, c, n, m) { Object.assign(this, { h, f, c, n, m }); }
  setValues(v) { if (v.length !== this.n || v.some(x => x.length !== this.m)) throw Error("tamaño"); v.forEach((x, i) => { const y = this.h.d[this.f - 1 + i] = this.h.d[this.f - 1 + i] || []; x.forEach((z, j) => y[this.c - 1 + j] = z); }); return this; }
  setFontWeight() { return this; }
  setNumberFormat(f) { this.h.formato = [this.f, this.c, this.n, this.m, f]; return this; }
  createTextFinder(t) { const d = this.h.d.slice(1).map(x => x[this.c - 1]); return { matchEntireCell() { return this; }, findNext: () => d.some(x => String(x).replace(/^'/, "") === t) ? {} : null }; } }
class Hoja { constructor() { this.d = []; } getLastRow() { return this.d.length; } getRange(f, c, n, m) { return new Rango(this, f, c, n, m); } setFrozenRows() {} }
global.SpreadsheetApp = { getActiveSpreadsheet: () => ({ getSheetByName: n => hojas[n], insertSheet: n => hojas[n] = new Hoja() }), flush() {} };
global.LockService = { getScriptLock: () => ({ tryLock: () => true, releaseLock() {} }) };
global.PropertiesService = { getScriptProperties: () => ({ getProperty: k => props[k] || null, setProperty: (k, v) => props[k] = v }) };
global.ContentService = { MimeType: { JSON: 1 }, createTextOutput: t => ({ t, setMimeType() { return this; } }) };
(0, eval)(fs.readFileSync(process.argv[2], "utf8"));
const casos = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify({ res: casos.map(c => JSON.parse(doPost({ postData: { contents: typeof c === "string" ? c : JSON.stringify(c) } }).t)), hojas: Object.fromEntries(Object.entries(hojas).map(([k, h]) => [k, h.d])), formatos: Object.fromEntries(Object.entries(hojas).map(([k, h]) => [k, h.formato])) }));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="necesita node")
def test_el_script_de_google_valida_y_guarda(xeiron, tmp_path):
    r = benchmark.leer(_hacer("completa")["resultado"])["reporte"]
    guion = tmp_path / "hoja.js"
    guion.write_text(HOJA, encoding="utf-8")

    def cambia(**c):
        return {"reporte": {**r, "id": "f" * 32, **c}, "nombre": ""}
    casos = [{"reporte": r, "nombre": '=+HYPERLINK("http://x")'}, {"reporte": r}, "basura", "x" * 30000, cambia(esquema="otro/9"), cambia(id="1"),
             cambia(pruebas=[]), cambia(pruebas=[dict(r["pruebas"][0], texto={"mediana": "=1+1"})]), cambia(pruebas=[r["pruebas"][0]] * 2),
             cambia(equipo={"gpu": ""})]
    base, vision = (next(p for p in r["pruebas"] if p["prueba"] == c) for c in ("base_32k", "vision_32k"))
    m = base["texto"]
    casos += [cambia(id=["f" * 32]), cambia(fecha=[r["fecha"]]), cambia(fecha="2026-99-99T99:99:99Z"), cambia(fecha="2026-02-31T10:00:00Z"),
              cambia(equipo=dict(r["equipo"], vram_gb=0))]
    casos += [cambia(pruebas=[p]) for p in (
        dict(base, texto=dict(m, min=m["max"] + 1)), dict(base, texto=dict(m, n=1.7)), dict(base, texto=dict(m, mediana=99999, max=99999)),
        dict(base, texto=None), dict(base, texto={"mediana": 5}), dict(base, estado="no_cabe"), dict(base, tras_imagen=m), dict(vision, texto=m))]
    casos += [cambia(comprobaciones=c) for c in (None, [], [{"clave": "otra", "ok": True}], [{"clave": "dato", "ok": "=1"}], [{"clave": "dato", "ok": True}] * 2)]
    malos = len(casos)
    casos += [cambia(id=f"{i:032d}") for i in range(61)]                                         # solo cifras: Sheets los haría número
    casos.insert(malos + 1, casos[malos])
    p = subprocess.run(["node", str(guion), str(GS)], input=json.dumps(casos).encode(), capture_output=True, timeout=30)
    assert p.returncode == 0, p.stderr.decode()
    d = json.loads(p.stdout)
    assert d["res"][0] == {"ok": True} and d["res"][1] == {"ok": True, "repetido": True}
    assert all(x["ok"] is False and x["error"] != "error interno" for x in d["res"][2:malos]), d["res"][2:malos]
    assert d["res"][malos + 1] == {"ok": True, "repetido": True}
    assert sum(x["ok"] for x in d["res"][malos:]) == 60 and "demasiados" in d["res"][-1]["error"]
    filas, pruebas = d["hojas"]["Reportes 2"], d["hojas"]["Pruebas 2"]
    assert len(filas) == 61 and len(pruebas) == 1 + 60 * 6 and len(set(map(len, pruebas))) == 1
    assert d["formatos"] == {"Reportes 2": [2, 1, 60, 1, "dd/mm/yyyy hh:mm:ss"], "Pruebas 2": [2, 1, 360, 1, "dd/mm/yyyy hh:mm:ss"]}      # se ve la hora
    f = dict(zip(filas[0], filas[1]))
    assert f["gb"] == 15.78                                                                      # 14,7 GiB, en GB
    assert f["nombre"].startswith("'+") and "=" not in f["nombre"]                               # nunca como fórmula
    assert (f["correctas"], f["preguntas"], f["fallos"]) == (12, 12, "")
    assert len(filas[0]) == len(filas[1]) and f["cpu"] and f["ram_gb"] and f["hilos"] and f["so"]
    assert f["sha256"] == "'12e45678" and filas[2][2] == pruebas[7][2] == "'" + "0" * 32
    assert filas[0][:3] == pruebas[0][:3] == ["recibido", "nombre", "id"] and filas[1][:3] == pruebas[1][:3]      # se ve de quién es cada prueba
    assert filas[2][1] == pruebas[7][1] == "(sin nombre)"
    fila = dict(zip(pruebas[0], pruebas[1]))
    assert fila["prueba"] == "base_32k" and fila["texto"] == 100 and fila["lectura_n"] == 3 and fila["json"] == 100 and fila["tokens_json"] == 2048


def test_con_borrador_se_admite_mas_variacion_al_escribir_pero_no_al_leer():
    def p(borrador, **medidas):
        return {"prueba": "x", "borrador": borrador, **{k: {"variacion": v} for k, v in medidas.items()}}
    assert not benchmark._inestable(p(True, lectura=0.8, texto=3.1, json=10.1))     # medido con Muse A3-L el 2026-12-26
    assert benchmark._inestable(p(True, lectura=10.1, texto=3.1))
    assert benchmark._inestable(p(True, json=25.1))
    assert benchmark._inestable(p(False, texto=10.1))
    assert not benchmark._inestable(p(False, con_imagen=0.4, imagen_ms=19.2)) and benchmark._inestable(p(False, imagen_ms=25.1))


@pytest.mark.parametrize("ajena,avisa", [(False, False), (True, True)])
def test_una_peticion_propia_que_falla_no_es_de_otro_programa(xeiron, ajena, avisa):
    """Visto el 2026-12-26: con borrador a 64K faltó memoria y el reporte culpó a otro programa."""
    xeiron.update(sin_memoria=(65536, "dflash"), ajena=ajena)
    d = benchmark.leer(_hacer("completa")["resultado"])
    assert {p["prueba"]: p["estado"] for p in d["reporte"]["pruebas"]}["borrador_64k"] == "error" and "out of memory" in d["detalles"]["borrador_64k"]
    assert any("Otro programa" in a for a in d["reporte"]["avisos"]) is avisa


def test_una_consulta_perdida_se_repite_pero_una_orden_no(monkeypatch):
    llamadas = []

    def una(ruta, cuerpo, segundos):
        llamadas.append(ruta)
        if len(llamadas) == 1:
            raise benchmark._SinServidor("tiempo agotado")
        return {"ok": True}
    monkeypatch.setattr(benchmark, "_pide_una", una)
    assert benchmark._pide("/x") == {"ok": True} and len(llamadas) == 2
    llamadas.clear()
    with pytest.raises(benchmark._SinServidor):
        benchmark._pide("/x", {"a": 1})
    assert len(llamadas) == 1


def test_informe_compara_el_ultimo_de_cada_modelo(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "CARPETA", tmp_path)
    with pytest.raises(benchmark.ErrorBenchmark):
        informe_bench.crear()

    def rep(i, modelo, fecha, v, esquema=benchmark.ESQUEMA):
        benchmark._escribir({"reporte": {"esquema": esquema, "comprobaciones": [{"clave": "dato", "ok": True}, {"clave": "logica", "ok": False}], "id": f"{i:032x}", "fecha": fecha, "tipo": "rapida", "xeiron": "x", "modelo": {"id": modelo, "gb": 9.5},
                                         "equipo": {"gpu": "G"}, "fiable": True, "avisos": [],
                                         "pruebas": [{"prueba": "base_32k", "estado": "ok", "vram_mb": 2048, "texto": {"mediana": v}}]},
                             "detalles": {"base_32k": "C:\\Users\\alguien"}, "enviado": None})
    rep(1, "A<b>", "2026-01-01", 11.1)
    rep(2, "A<b>", "2026-02-01", 22.2)
    rep(3, "B", "2026-01-15", 33.3)
    rep(4, "B", "2026-03-15", 44.4, "xeiron-benchmark/1")                                         # la prueba anterior no se mezcla
    r = informe_bench.crear()
    h = Path(r["ruta"]).read_text(encoding="utf-8")
    assert h == r["html"] and "22,2" in h and "33.3" in h and "11,1" not in h and "44,4" not in h and "<td>1/2</td>" in h
    assert "A&lt;b&gt;" in h and "A<b>" not in h and "alguien" not in h and "http" not in h


def test_lote_se_cancela_y_se_reanuda(tmp_path, monkeypatch):
    medidos, parar_en = [], {"B"}
    monkeypatch.setattr(benchmark, "CARPETA", tmp_path)
    monkeypatch.setattr(benchmark, "modelos", lambda: [{"model_id": m} for m in "ABC"])
    monkeypatch.setattr(benchmark, "_pide", lambda *a, **k: {"models": [], "gpu": {}})
    monkeypatch.setattr(benchmark, "_dejar_como_estaba", lambda *a: None)
    monkeypatch.setattr(descargas, "estado", lambda: {})

    def medir(info, tipo, tel):
        if info["model_id"] in parar_en:
            return "cancelada", ""
        medidos.append(info["model_id"])
        return "lista", ""
    monkeypatch.setattr(benchmark, "_medir", medir)

    def espera():
        for _ in range(500):
            if not benchmark.estado()["en_curso"]:
                return benchmark.estado()
            time.sleep(0.01)
        raise AssertionError("no acaba")

    benchmark.probar({"modelos": ["A", "B", "C"], "tipo": "rapida"})
    assert espera()["fase"] == "cancelada"
    assert medidos == ["A"] and benchmark.lote()["pendientes"] == ["B", "C"] and benchmark.resultados() == []
    parar_en.clear()
    benchmark.probar({"reanudar": True})
    e = espera()
    assert e["fase"] == "lista" and e["posicion"] == 3 and medidos == ["A", "B", "C"] and benchmark.lote() is None
    with pytest.raises(benchmark.ErrorBenchmark):
        benchmark.probar({"reanudar": True})


# ── Comprobaciones y directo ──

def test_un_modelo_roto_se_nota_pero_la_velocidad_se_guarda(xeiron):
    bucle = "the river the river the river " * 400
    xeiron["cambia"] = {textos.PIDE_TEXTO: bucle, textos.PREGUNTAS["cuentas"]: "ANSWER: 7", textos.PIDE_LADO: "ANSWER: green, UP"}
    e = _hacer()
    d = benchmark.leer(e["resultado"])
    assert e["fase"] == "lista" and e["hechas"] == e["total"]
    assert [c["clave"] for c in d["reporte"]["comprobaciones"] if not c["ok"]] == ["cuentas", "largo", "imagen"]
    assert d["respuestas"]["cuentas"] == ["ANSWER: 7"] and "respuestas" not in d["reporte"]        # lo que contestó no sale del equipo


@pytest.mark.parametrize("clave,mala", [
    ("dato", "ANSWER: QUARTZ-4781"), ("cruce", "ANSWER: Tobias Renn"), ("extraer", '{"Alder": 412}'), ("extraer", "no lo sé"),
    ("ordenar", "ANSWER: apple, apple, cherry, date, fig, kiwi, pear, plum"), ("cuentas", "ANSWER: 63"), ("cuentas", ""), ("logica", "ANSWER: Carla"),
    ("python", "```python\ndef merge_intervals(intervals:\n```"), ("python", "def otra(x): pass"), ("formato", "* a\n* b\n* c, d\n* END"),
    ("formato", "* a\n* b\n* END"), ("revisar", "ANSWER: 2, 5, 9"), ("herramienta", "Hace sol")])
def test_las_respuestas_malas_no_cuelan(clave, mala):
    assert textos.corregir(clave, mala) is False


def test_las_respuestas_buenas_si():
    assert all(textos.corregir(k, v, LLAMADA if k == "herramienta" else []) for k, v in BUENAS.items())
    otra = [{"function": {"name": "send_message", "arguments": "{}"}}]
    assert not textos.corregir("herramienta", "", otra) and not textos.corregir("herramienta", "", LLAMADA * 2)
    assert 48 * 6 * 7 // 8 // 14 * 35 == 630 and 48 * 6 * 7 // 8 % 14 == 0


def test_textos_largos():
    assert textos.texto_sano(PROSA) and not textos.texto_sano("la la la " * 500) and not textos.texto_sano("corto") and not textos.texto_sano("海 " * 900)
    assert textos.json_sano("```json\n[" + PRODUCTOS + "]\n```", False) and textos.json_sano("[" + PRODUCTOS + ', {"id"', True)
    assert not textos.json_sano("[" + PRODUCTOS + ', {"id"', False) and not textos.json_sano("[" + PRODUCTOS.replace("1.5", "1.5.2") + "]", True)
    igual = '{"id": 1, "name": "a", "price": 1, "description": "b"}'
    assert not textos.json_sano("[" + ", ".join([igual] * 100) + "]", False)


def test_el_directo_se_lee_a_trozos(xeiron):
    _hacer()
    t = benchmark.vivo()
    assert t["estado"]["fase"] == "lista" and [p["n"] for p in t["peticiones"]] == sorted(p["n"] for p in t["peticiones"])
    u = t["peticiones"][-2]
    r = benchmark.vivo(u["n"], 100)["peticiones"]
    assert len(r) == 2 and r[0]["texto"] == u["texto"][100:] and r[1]["texto"] == t["peticiones"][-1]["texto"]
    assert u["estado"] == "hecho" and u["tok_s"] == 100.0 and [p["bien"] for p in t["peticiones"] if p["que"] == "pregunta_imagen"] == [True]


def test_no_se_envia_un_reporte_de_la_prueba_anterior(google):
    benchmark._escribir({"reporte": {"esquema": "xeiron-benchmark/1", "id": "a" * 32, "fecha": "2026-01-01", "modelo": {"id": "A"}}, "enviado": None})
    with pytest.raises(benchmark.ErrorBenchmark, match="versión anterior"):
        benchmark.enviar({"id": "a" * 32})
    assert google["recibidos"] == []
