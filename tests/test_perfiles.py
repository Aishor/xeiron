# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# -*- coding: utf-8 -*-
"""Ficha de carga por modelo, plan de memoria, cambio de modelo sin cortar respuestas y rutas del servidor. Sin GPU."""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nucleo.transformer.server import api_xeiron, perfiles as P
from nucleo.transformer.server.config import ServerConfig
from nucleo.transformer.server.inference_queue import InferenceQueue
from nucleo.transformer.server import perfiles
from nucleo.transformer.server.model_manager import ModelInfo, ModelManager

TARJETA = 15907.0      # libre con la tarjeta de 16 GB vacía: el controlador se queda 396 MiB


def _muse(pesos, extras=True):
    return P.Capacidades("muse", pesos, 15800.0, vision=extras, vision_mb=976, borrador=extras, borrador_mb=1152, calibrado=True)


G16 = (12120, 240, 215)      # Qwen3.8-27B-A3-G16: pesos, vision, MTP (MiB, del fichero)
A2L, A3S, A3L, A4S, A4L = (_muse(p) for p in (8379, 10765, 11921, 14113, 14937))


@pytest.fixture(autouse=True)
def _limpio(monkeypatch):
    for v in ("XEIRON_VARIANT", "XEIRON_VISION", "XEIRON_CTX", "XEIRON_DFLASH_DRAFT"):
        monkeypatch.delenv(v, raising=False)


# Picos medidos en la RTX 5070 Ti el 2026-12-21 (MiB)
@pytest.mark.parametrize("cap,ctx,vision,borrador,real", [
    (A2L, 8192, "demanda", False, 10690), (A2L, 32768, "demanda", False, 11030), (A2L, 8192, "demanda", True, 12080),
    (A2L, 32768, "demanda", True, 12458), (A2L, 102400, "demanda", True, 13458), (A3S, 32768, "demanda", True, 14802),
    (A3S, 102400, "demanda", True, 15842), (A3L, 32768, "demanda", False, 14656), (A3L, 65536, "demanda", False, 15076),
    (A3L, 102400, "demanda", False, 15556), (A3L, 8192, "demanda", True, 15666), (A4S, 8192, "off", False, 15658)])
def test_estimacion_frente_a_lo_medido(cap, ctx, vision, borrador, real):
    assert abs(P.estimar_mb(cap, ctx, vision, borrador, False) - real) < 250


def test_automatico_en_una_tarjeta_de_16gb():
    p = P.planificar(A2L, {}, TARJETA)
    assert (p.ctx, p.vision, p.borrador, p.cabe) == (102400, "demanda", True, True)
    p = P.planificar(A3L, {}, TARJETA)                       # con borrador fallaba a 16K: lo sacrifica
    assert p.cabe and not p.borrador and p.vision == "demanda" and p.ctx >= 32768
    p = P.planificar(A4S, {}, TARJETA)                       # con visión o borrador desbordaba
    assert p.cabe and p.vision == "off" and not p.borrador and p.ctx == 8192
    assert not P.planificar(A4L, {}, TARJETA).cabe


def test_con_windows_usando_la_tarjeta_baja_solo():
    libre = P.planificar(A3S, {}, TARJETA)
    ocupada = P.planificar(A3S, {}, TARJETA - 1500)
    assert ocupada.cabe and ocupada.estimado_mb <= TARJETA - 1500 - 256 and ocupada.estimado_mb < libre.estimado_mb


def test_lo_fijado_a_mano_se_respeta_o_se_rechaza():
    p = P.planificar(A3L, {"ctx": 16384, "borrador": "si", "vision": "demanda"}, TARJETA)
    assert not p.cabe and (p.ctx, p.borrador, p.vision) == (16384, True, "demanda") and "No cabe" in p.avisos[-1]
    p = P.planificar(A3L, {"borrador": "si"}, TARJETA)
    assert p.cabe and p.borrador
    assert "contexto" in P.alternativa(A3L, TARJETA)
    p = P.planificar(A3L, {"ctx": 8192, "borrador": "si", "vision": "demanda"}, TARJETA)       # medido: cabe, muy justo
    assert p.cabe and "justo" in p.avisos[-1]
    assert not P.planificar(A4S, {"ctx": 32768}, TARJETA).cabe                                  # medido: desborda


def test_pedir_lo_que_el_modelo_no_lleva_avisa():
    p = P.planificar(_muse(8000, extras=False), {"vision": "demanda", "borrador": "si", "kv4": "si"}, TARJETA)
    assert p.cabe and p.vision == "off" and not p.borrador and not p.kv4 and len(p.avisos) == 3


def test_lo_del_servidor_es_preferencia_y_lo_de_la_ficha_es_estricto(tmp_path):
    f = P.Fichas(tmp_path / "f.json")
    servidor = {"ctx": 81920, "borrador": "si", "kv4": "si", "vision": "off"}         # lo que fija launch_server.bat
    p = P.planificar(A3S, f.efectivos("m", servidor, {}), TARJETA)
    assert p.cabe and (p.ctx, p.borrador, p.vision, p.avisos) == (81920, True, "off", [])
    p = P.planificar(A4S, f.efectivos("m", servidor, {}), TARJETA)
    assert p.cabe and (p.ctx, p.borrador) == (8192, False) and "reducido" in p.avisos[-1]
    assert not P.planificar(A4S, f.efectivos("m", servidor, {"ctx": 81920}), TARJETA).cabe
    f.guardar("m", ajustes={"ctx": "auto"})                                           # auto en la ficha tapa al servidor
    assert "ctx" not in f.efectivos("m", servidor, {})


def test_27b_de_produccion_no_cambia(tmp_path):
    """G16 con mtp-kv4 a 81920: medido pico 15,41 GiB contando los ~396 MiB del controlador."""
    g16 = P.Capacidades("g16", G16[0], 65536.0, vision=True, vision_mb=G16[1], borrador=True, borrador_mb=G16[2], kv4=True, calibrado=True)
    a = P.Fichas(tmp_path / "f.json").efectivos("m", {"ctx": 81920, "borrador": "si", "kv4": "si", "vision": "off"}, {})
    p = P.planificar(g16, a, TARJETA)
    assert p.cabe and (p.ctx, p.borrador, p.kv4, p.vision) == (81920, True, True, "off")
    assert abs(p.estimado_mb - (15.41 * 1024 - 396)) < 250


def test_sin_gpu_el_plan_se_puede_serializar():
    assert P.planificar(A4L, {}, None).a_dict()["presupuesto_mb"] is None


def test_contexto_mayor_que_el_del_modelo_se_recorta():
    cap = P.Capacidades("m", 2000, 1000.0, ctx_max=40960)
    p = P.planificar(cap, {"ctx": 102400}, None)
    assert p.ctx == 40960 and "como mucho 40960" in p.avisos[0]


def test_ajustes_no_validos():
    for malo in ({"ctx": "mucho"}, {"ctx": 10}, {"vision": "si"}, {"otro": 1}):
        with pytest.raises(ValueError):
            P.limpiar(malo)
    assert P.limpiar({"ctx": "auto", "vision": None, "borrador": True}) == {"borrador": "si"}


def test_ficha_perfiles_y_precedencia(tmp_path):
    f = P.Fichas(tmp_path / "f.json")
    f.guardar("m", perfil="rapido", ajustes={"ctx": 8192})
    assert f.efectivos("m", {"borrador": "no", "vision": "demanda"}, {}) == {
        "borrador": "no", "vision": "off", "ctx": 8192, "razonamiento": "no"}
    assert f.efectivos("m", {}, {"ctx": 4096})["ctx"] == 4096
    f.guardar("m", guardar_como="mio")
    assert P.Fichas(tmp_path / "f.json").ficha("m") == {
        "perfil": "mio", "ajustes": {}, "mis_perfiles": {"mio": {"vision": "off", "ctx": 8192, "razonamiento": "no"}}}
    f.guardar("m", borrar="mio")
    assert f.ficha("m")["perfil"] == "auto"
    for malo in (dict(guardar_como="rapido"), dict(perfil="nada"), dict(borrar="rapido")):
        with pytest.raises(ValueError):
            f.guardar("m", **malo)


def test_ajustes_del_servidor():
    assert P.del_servidor(ServerConfig(variante="normal", vision="off", ctx=None)) == {}
    assert P.del_servidor(ServerConfig(variante="dflash", ctx=32768)) == {"borrador": "si", "kv4": "no", "ctx": 32768}


def _gestor(tmp_path, monkeypatch, libre=TARJETA):
    """Gestor con dos modelos de mentira: el interior (pesos, decodificador) está simulado."""
    tele = SimpleNamespace(lleva_pantalla=lambda: False, gpu_info=lambda: SimpleNamespace(vram_total_mb=TARJETA, vram_free_mb=libre, vram_used_mb=TARJETA - libre))
    m = ModelManager(ServerConfig(models_dir=tmp_path, log_dir=tmp_path / "l"), tele)
    for nombre, cap in (("muse-l", A2L), ("muse-p", A3L), ("muse-xl", A4L)):
        m.registry[nombre] = ModelInfo(nombre, tmp_path / f"{nombre}.xeiron", model_type="llm", capacidades=cap)
    m.cargas = []
    monkeypatch.setattr(m, "_load_llm", lambda info: (m.cargas.append(info.model_id), object(), "")[0:1] + (object(), ""))
    monkeypatch.setattr(m, "_crear_vision", lambda *a: None)
    monkeypatch.setattr(m, "_calentar", lambda *a: None)
    monkeypatch.setattr(m, "_crear_decodificador", lambda i, mo, b, cfg: (object(), cfg.variante, cfg.ctx))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    return m


def test_carga_automatica_recarga_y_rechazo(tmp_path, monkeypatch):
    m = _gestor(tmp_path, monkeypatch)

    async def f():
        c = await m.load_model("muse-l")
        assert (c.ctx, c.variante) == (102400, "dflash")
        m.fichas.guardar("muse-l", ajustes={"ctx": 8192})
        assert await m.load_model("muse-l") is c                                   # una petición normal no recarga
        c = await m.load_model("muse-l", aplicar_ficha=True)
        assert c.ctx == 8192
        with pytest.raises(ValueError, match="No cabe.*En automático cabe"):
            await m.load_model("muse-p", ctx=32768, borrador="si", vision="demanda")
        assert m.is_loaded("muse-l")                                               # el rechazo no descarga lo que había
        assert (await m.load_model("muse-p", ctx=32768, borrador="si", vision="demanda", forzar=True)).ctx == 32768
    asyncio.run(f())


def test_con_el_modelo_cargado_el_plan_es_el_mismo(tmp_path, monkeypatch):
    """La memoria que soltaría al descargarse cuenta entera (también el contexto CUDA, que torch no ve)."""
    m = _gestor(tmp_path, monkeypatch)
    info = m.registry["muse-l"]
    antes = m.plan_de(info, {})
    libre = [TARJETA]
    m.telemetry.gpu_info = lambda: SimpleNamespace(vram_total_mb=16303.0, vram_free_mb=libre[0], vram_used_mb=0)
    monkeypatch.setattr(m, "_calentar", lambda *a: libre.__setitem__(0, 1800.0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 13000 * 2**20)
    asyncio.run(m.load_model("muse-l"))
    assert m.plan_de(info, {}).a_dict() == antes.a_dict()


def test_falta_de_memoria_reintenta_una_vez_con_menos(tmp_path, monkeypatch):
    m = _gestor(tmp_path, monkeypatch)
    pedidos = []

    def crear(info, modelo, base, cfg):
        pedidos.append(cfg.ctx)
        if len(pedidos) == 1:
            raise torch.cuda.OutOfMemoryError("sin memoria")
        return object(), cfg.variante, cfg.ctx
    monkeypatch.setattr(m, "_crear_decodificador", crear)
    c = asyncio.run(m.load_model("muse-l"))
    assert pedidos == [102400, 25600] and c.ctx == 25600 and "reintentado" in c.avisos[-1]


def test_tarjeta_llena_avisa(tmp_path, monkeypatch):
    m = _gestor(tmp_path, monkeypatch, libre=100.0)
    c = asyncio.run(m.load_model("muse-l", forzar=True))
    assert any("muy lento" in a for a in c.avisos)


def test_roles(tmp_path, monkeypatch):
    m = _gestor(tmp_path, monkeypatch)
    assert m.get_model_info("xeiron-light").model_id == "muse-l"
    assert m.get_model_info("xeiron-heavy").model_id == "muse-p"                   # muse-xl no cabe
    m.fichas.guardar_roles({"ligero": "muse-p"})
    assert m.get_model_info("XEIRON-LIGHT:latest").model_id == "muse-p"


def test_no_se_cambia_de_modelo_a_mitad_de_una_respuesta(tmp_path, monkeypatch):
    """Ligero y pesado a la vez: cada respuesta termina entera y con SU modelo cargado de principio a fin."""
    m = _gestor(tmp_path, monkeypatch, libre=TARJETA)
    # con el otro cargado no queda sitio: obliga a descargar
    m.telemetry.gpu_info = lambda: SimpleNamespace(vram_total_mb=TARJETA, vram_free_mb=TARJETA - 13000 * len(m.loaded),
                                                   vram_used_mb=13000 * len(m.loaded))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 13000 * 2**20 * len(m.loaded))
    q = InferenceQueue(m, None)

    async def generar(loaded, *a):
        for i in range(5):
            assert list(m.loaded.values()) == [loaded]
            await asyncio.sleep(0.02)
            yield {"token_id": i, "modelo": loaded.info.model_id}
    monkeypatch.setattr(q, "_generate", generar)

    async def pedir(modelo):
        if not m.is_loaded(modelo):
            await m.load_model(modelo)
        return [c["modelo"] async for c in q.submit(modelo, [])]

    async def f():
        return await asyncio.wait_for(asyncio.gather(*(pedir(x) for x in ["muse-l", "muse-p", "muse-l", "xeiron-heavy", "muse-p"])), 20)
    r = asyncio.run(f())
    assert r == [["muse-l"] * 5, ["muse-p"] * 5, ["muse-l"] * 5, ["muse-p"] * 5, ["muse-p"] * 5]


def test_rutas(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    m = _gestor(tmp_path, monkeypatch)
    api_xeiron.init(m, InferenceQueue(m, None), None)
    app = FastAPI()
    app.include_router(api_xeiron.router)
    c = TestClient(app)
    d = c.get("/xeiron/ficha/muse-p").json()
    assert d["perfil"] == "auto" and d["plan"]["cabe"] and d["cargado"] is None
    assert c.post("/xeiron/ficha/muse-p", json={"ajustes": {"ctx": 8192}}).json()["plan"]["ctx"] == 8192
    assert c.post("/xeiron/plan/muse-p", json={"perfil": "auto", "ajustes": {"ctx": 16384}}).json()["ctx"] == 16384
    assert c.get("/xeiron/ficha/muse-p").json()["ajustes"] == {"ctx": 8192}         # /plan no guarda
    assert c.post("/xeiron/ficha/muse-p", json={"ajustes": {"ctx": "x"}}).status_code == 400
    assert c.get("/xeiron/ficha/nada").status_code == 404
    r = c.post("/xeiron/load", json={"model_id": "muse-p", "profile": "rapido"}).json()
    assert r["ctx"] == 16384 and r["vision"] == "off" and r["avisos"] == []
    assert c.post("/xeiron/load", json={"model_id": "muse-p", "profile": "nada"}).status_code == 400
    r = c.post("/xeiron/load", json={"model_id": "muse-p", "ctx": 32768, "draft": "si", "vision": "demanda"})
    assert r.status_code == 400 and "No cabe" in r.json()["detail"]
    assert c.post("/xeiron/roles", json={"ligero": "muse-l"}).json()["elegidos"]["ligero"] == "muse-l"
    assert c.post("/xeiron/roles", json={"ligero": ""}).json()["elegidos"]["ligero"] is None


def test_mcp_refinar_borrador_y_revision(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from mcp_server import server as S
    llamadas = []

    def tarea(instruccion, archivos, salida="", max_tokens=0, model="", **k):
        llamadas.append((model, len(archivos)))
        if model == "xeiron-light":
            Path(salida).write_text("borrador", encoding="utf-8")
            return "Guardado"
        assert Path(archivos[-1]).read_text(encoding="utf-8") == "borrador"
        return "final"
    monkeypatch.setattr(S, "xeiron_tarea", tarea)
    assert S.xeiron_refinar("resume", ["a.md"]) == "final" and llamadas == [("xeiron-light", 1), ("xeiron-heavy", 2)]


def test_al_descargar_se_vacian_las_caches_que_guardan_capas():
    """_CAT_CACHE guarda las capas: sin vaciarla quedaban ~7 GB de Muse en la tarjeta y el siguiente modelo no cabía."""
    from nucleo.transformer.Code_Triton import gemm_xeiron
    gemm_xeiron._CAT_CACHE[("prueba",)] = (None, None, [object()])
    ModelManager._vaciar_caches_globales()
    assert not gemm_xeiron._CAT_CACHE


def test_normal_y_off_pedidos_a_proposito_cuentan(monkeypatch):
    """--variant normal y --vision off marcan la variable de entorno (main.py): no son "sin preferencia"."""
    monkeypatch.setenv("XEIRON_VARIANT", "normal")
    monkeypatch.setenv("XEIRON_VISION", "off")
    assert P.del_servidor(ServerConfig(variante="normal", vision="off", ctx=None)) == {"borrador": "no", "kv4": "no", "vision": "off"}


def test_auto_gana_al_valor_del_servidor(tmp_path):
    f = perfiles.Fichas(tmp_path / "f.json")
    a = f.efectivos("m", {"ctx": 81920, "borrador": "si"}, perfiles.limpiar({"ctx": "auto"}, con_auto=True))
    assert dict(a) == {"borrador": "si"} and a.blandos == {"borrador"}


def test_fichero_danado_se_aparta(tmp_path):
    f = perfiles.Fichas(tmp_path / "f.json")
    f.ruta.write_text('{"modelos": ', encoding="utf-8")
    assert f.ficha("m")["perfil"] == "auto"
    f.guardar("m", perfil="rapido")
    assert f.ficha("m")["perfil"] == "rapido"
    assert (tmp_path / "f.danado.json").read_text(encoding="utf-8") == '{"modelos": '


def _info_muse(**kw):
    from types import SimpleNamespace as N
    return N(model_id="Muse-x", has_dflash=True, has_vision=False, xeiron_path="x.xeiron", file_size_bytes=2**30, **kw)


def test_cache_kv_a_8_bits_de_muse(monkeypatch):
    normal = perfiles.capacidades(_info_muse(), {})
    monkeypatch.setenv("XEIRON_KV_DTYPE", "int8")
    c = perfiles.capacidades(_info_muse(), {})
    assert c.kv_bytes_token < 0.6 * normal.kv_bytes_token
    assert normal.borrador and not c.borrador          # el borrador solo sabe leer la caché normal


def test_modelo_que_este_entorno_no_sabe_abrir():
    from types import SimpleNamespace as N
    raro = N(model_id="r", capacidades=N(arquitectura="arquitectura_inventada"))
    assert "arquitectura_inventada" in ModelManager.no_soportado(raro)
    assert ModelManager.no_soportado(N(model_id="q", capacidades=N(arquitectura="qwen3"))) == ""


def test_dos_nombres_del_mismo_modelo_no_generan_a_la_vez():
    import asyncio
    from types import SimpleNamespace as N
    from nucleo.transformer.server.inference_queue import InferenceQueue
    info = N(model_id="m")
    cargado = N(info=info, pensar=None)
    cola = InferenceQueue(N(get_loaded=lambda i: cargado, get_model_info=lambda i: info, config=N(thinking=False)), None)
    activas, maximo = 0, 0

    async def generar(*a):
        nonlocal activas, maximo
        activas += 1
        maximo = max(maximo, activas)
        await asyncio.sleep(0.02)
        yield {}
        activas -= 1
    cola._generate = generar

    async def pedir(nombre):
        return [c async for c in cola.submit(nombre, [])]

    async def todo():
        await asyncio.gather(pedir("m"), pedir("xeiron-light"))
    asyncio.run(todo())
    assert maximo == 1 and not cola.ocupado("xeiron-light")


def test_pedir_a_proposito_lo_que_se_redujo_recarga(monkeypatch):
    previos, nuevos = P.Ajustes(ctx=100000), P.Ajustes(ctx=100000)
    previos.blandos = frozenset({"ctx"})
    cargado = SimpleNamespace(info=None, pedido=previos, plan=SimpleNamespace(reducido=True))
    falso = SimpleNamespace(get_loaded=lambda i: cargado, ajustes_de=lambda info, **op: nuevos)
    assert ModelManager.necesita_recarga(falso, "m", ctx=100000)
    cargado.plan.reducido = False
    assert not ModelManager.necesita_recarga(falso, "m", ctx=100000)


def test_el_ligero_automatico_no_elige_un_modelo_malo():
    def info(nombre, pesos, sqnr):
        return SimpleNamespace(model_id=nombre, model_type="llm", sqnr_db_avg=sqnr, capacidades=P.Capacidades(nombre, pesos))
    reg = {i.model_id: i for i in (info("malo", 7000, 8.4), info("bueno", 8000, 15.0), info("grande", 12000, 20.0))}
    falso = SimpleNamespace(registry=reg, no_soportado=lambda i: "", _reserva=lambda c: 256.0, fichas=SimpleNamespace(roles=lambda: {}),
                            telemetry=SimpleNamespace(gpu_info=lambda: SimpleNamespace(vram_total_mb=16303.0)))
    assert ModelManager.modelo_de_rol(falso, "ligero") == "bueno"
    assert ModelManager.modelo_de_rol(falso, "pesado") == "grande"
    del reg["bueno"], reg["grande"]
    assert ModelManager.modelo_de_rol(falso, "ligero") == "malo"      # si no hay otro, mejor ese que ninguno


def test_vision_y_borrador_por_turnos_caben_juntos():
    base = dict(pesos_mb=11921.0, kv_bytes_token=15800.0, vision=True, vision_mb=980.0, borrador=True, borrador_mb=1152.0, calibrado=True)
    turnos, juntos = P.Capacidades("m", **base, por_turnos=True), P.Capacidades("m", **base)
    p = P.planificar(turnos, {}, 15907.0)
    assert (p.vision, p.borrador, p.ctx) == ("demanda", True, 32768)
    assert not P.planificar(juntos, {}, 15907.0).borrador                        # sin turnos había que elegir
    assert P.estimar_mb(turnos, 4096, "demanda", False, False) == P.estimar_mb(juntos, 4096, "demanda", False, False)
