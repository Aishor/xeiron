# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Pruebas del agente autónomo (mcp_server/agente.py) con un modelo simulado: sin GPU ni servidor."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mcp_server import agente as ag  # noqa: E402


def llamada(nombre, /, **args):
    return {"id": f"c_{nombre}", "name": nombre, "arguments": json.dumps(args)}


def turno(texto="", llamadas=(), finish="stop", salida=50):
    return {"text": texto, "tool_calls": list(llamadas), "finish_reason": "tool_calls" if llamadas else finish,
            "prompt_tokens": 1000, "completion_tokens": salida}


class Guion:
    """Modelo simulado: devuelve los turnos en orden y guarda lo que recibe."""

    def __init__(self, *turnos):
        self.turnos, self.recibido = list(turnos), []

    def __call__(self, mensajes, herramientas, max_tokens, temperature):
        self.recibido.append((json.loads(json.dumps(mensajes)), herramientas))
        return self.turnos.pop(0) if self.turnos else turno("Fin.")

    def resultados(self):
        """Contenido de los mensajes de herramienta del último turno recibido."""
        return [m["content"] for m in self.recibido[-1][0] if m["role"] in ("tool",)]


@pytest.fixture(autouse=True)
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(ag, "DIR_LOGS", tmp_path / "_logs")


@pytest.fixture
def obra(tmp_path):
    d = tmp_path / "obra"
    d.mkdir()
    (d / "mod.py").write_text("def suma(a, b):\n    return a - b\n", encoding="utf-8")
    (d / ".env").write_text("CLAVE=1", encoding="utf-8")
    (tmp_path / "fuera.txt").write_text("secreto", encoding="utf-8")
    return d


def correr(obra, guion, **kw):
    a = ag.Agente("tarea", str(obra), guion, **kw)
    a.ejecutar()
    return a


def test_lee_y_termina(obra):
    g = Guion(turno(llamadas=[llamada("read_file", path="mod.py")]), turno("Hecho: suma resta."))
    a = correr(obra, g)
    assert a.estado["estado"] == "terminado"
    assert "return a - b" in g.resultados()[0]
    assert "Hecho" in a.informe() and "No modificó" in a.informe()
    assert (a.dir / "informe.md").exists() and (a.dir / "pasos.jsonl").exists()


def test_edita_y_el_informe_trae_el_diff(obra):
    g = Guion(turno(llamadas=[llamada("edit_file", path="mod.py", old_text="return a - b", new_text="return a + b")]),
              turno("Arreglado."))
    a = correr(obra, g, modo="edicion")
    assert (obra / "mod.py").read_text() == "def suma(a, b):\n    return a + b\n"
    assert "+    return a + b" in a.informe()
    assert (a.dir / "originales" / "mod.py").read_text() == "def suma(a, b):\n    return a - b\n"


def test_edicion_que_rompe_la_sintaxis_no_se_aplica(obra):
    g = Guion(turno(llamadas=[llamada("edit_file", path="mod.py", old_text="return a - b", new_text="return (a +")]))
    correr(obra, g, modo="edicion")
    assert "return a - b" in (obra / "mod.py").read_text()
    assert "NO se ha aplicado" in g.resultados()[0]


def test_tolera_espacios_finales_y_conserva_crlf(obra):
    (obra / "w.py").write_bytes(b"x = 1   \r\ny = 2\r\n")
    g = Guion(turno(llamadas=[llamada("edit_file", path="w.py", old_text="x = 1\ny = 2", new_text="x = 3\ny = 2")]))
    correr(obra, g, modo="edicion")
    assert (obra / "w.py").read_bytes() == b"x = 3\r\ny = 2\r\n"


def test_no_encontrado_da_pista_y_ambiguo_pide_contexto(obra):
    (obra / "d.py").write_text("a = 1\na = 1\n", encoding="utf-8")
    g = Guion(turno(llamadas=[llamada("edit_file", path="mod.py", old_text="return a * b", new_text="x"),
                              llamada("edit_file", path="d.py", old_text="a = 1", new_text="a = 2")]))
    correr(obra, g, modo="edicion")
    r = g.resultados()
    assert "No encontré" in r[0] and "return a - b" in r[0]
    assert "aparece 2 veces" in r[1]


@pytest.mark.parametrize("ruta", ["../fuera.txt", ".env", "\\\\servidor\\c$\\x", "mod.py:flujo"])
def test_rutas_prohibidas(obra, ruta):
    g = Guion(turno(llamadas=[llamada("read_file", path=ruta)]))
    correr(obra, g)
    assert g.resultados()[0].startswith("ERROR")


def test_ruta_absoluta_fuera_y_enlace(obra, tmp_path):
    destino = tmp_path / "fuera_dir"
    destino.mkdir()
    (destino / "x.txt").write_text("fuera", encoding="utf-8")
    enlace = obra / "enlace"
    try:
        if os.name == "nt":
            import subprocess
            subprocess.run(["cmd", "/c", "mklink", "/J", str(enlace), str(destino)], check=True, capture_output=True)
        else:
            enlace.symlink_to(destino)
    except Exception:
        pytest.skip("no se pudo crear el enlace")
    g = Guion(turno(llamadas=[llamada("read_file", path=str(tmp_path / "fuera.txt")),
                              llamada("read_file", path="enlace/x.txt")]))
    correr(obra, g)
    assert all(r.startswith("ERROR") and "fuera de la carpeta" in r for r in g.resultados())


def test_modo_lectura_no_ofrece_ni_acepta_escritura(obra):
    g = Guion(turno(llamadas=[llamada("create_file", path="n.py", content="x=1")]))
    correr(obra, g)
    nombres = {h["function"]["name"] for h in g.recibido[0][1]}
    assert nombres == {"plan", "list_dir", "find_files", "outline", "search_text", "read_file"}
    assert "no permitida" in g.resultados()[0] and not (obra / "n.py").exists()


def test_create_file_no_sobrescribe(obra):
    g = Guion(turno(llamadas=[llamada("create_file", path="mod.py", content="x = 1\n"),
                              llamada("create_file", path="sub/nuevo.py", content="x = 1\n")]))
    a = correr(obra, g, modo="edicion")
    assert "ya existe" in g.resultados()[0]
    assert (obra / "sub" / "nuevo.py").read_text() == "x = 1\n"
    assert "sub/nuevo.py (nuevo)" in a.informe()


def test_llamada_truncada_no_se_ejecuta(obra):
    corte = turno(llamadas=[llamada("create_file", path="t.py", content="def f():\n    retur")])
    corte["completion_tokens"] = ag.MAX_SALIDA_TURNO
    g = Guion(corte)
    correr(obra, g, modo="edicion")
    assert not (obra / "t.py").exists()
    assert "NO se ha ejecutado" in g.resultados()[0]


def test_repeticion_avisa_y_para(obra):
    g = Guion(*[turno(llamadas=[llamada("list_dir", path=".")]) for _ in range(6)])
    a = correr(obra, g)
    assert a.estado["estado"] == "bloqueado" and "Repitió" in a.estado["motivo"]
    assert any("AVISO" in m["content"] for m in g.recibido[-1][0] if m["role"] == "tool")


def test_errores_seguidos_paran(obra):
    g = Guion(*[turno(llamadas=[llamada("read_file", path=f"no{i}.py")]) for i in range(6)])
    a = correr(obra, g)
    assert a.estado["estado"] == "bloqueado" and "errores" in a.estado["motivo"]


def test_json_roto_se_devuelve_como_error(obra):
    g = Guion(turno(llamadas=[{"id": "x", "name": "read_file", "arguments": "{path: mod.py"}]), turno("Fin."))
    a = correr(obra, g)
    assert "no son JSON válido" in g.recibido[1][0][-1]["content"]
    assert a.estado["estado"] == "terminado"


def test_agota_pasos_y_pide_resumen(obra):
    g = Guion(*[turno(llamadas=[llamada("read_file", path="mod.py", start_line=i)]) for i in range(1, 4)],
              turno("Me faltó terminar."))
    a = correr(obra, g, max_pasos=3)
    assert a.estado["estado"] == "inacabado"
    assert "Me faltó" in a.respuesta_final
    assert g.recibido[-1][1] is None  # el resumen se pide sin herramientas


def test_modo_texto_entiende_tool_call_en_texto_y_ignora_think(obra):
    t = ('<think><tool_call>{"name": "create_file", "arguments": {"path": "malo.py", "content": "x"}}</tool_call></think>'
         'Voy a leer.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "mod.py"}}\n</tool_call>')
    g = Guion(turno(t), turno("Listo."))
    a = correr(obra, g, modo="edicion", modo_llamadas="texto")
    assert g.recibido[0][1] is None and "<tool_call>" in g.recibido[0][0][0]["content"]
    assert "Resultado de read_file" in g.recibido[1][0][-1]["content"]
    assert not (obra / "malo.py").exists() and a.estado["estado"] == "terminado"


def test_comandos_permitidos_y_prohibidos(obra):
    g = Guion(turno(llamadas=[llamada("run_command", command="python -m py_compile mod.py"),
                              llamada("run_command", command="del mod.py"),
                              llamada("run_command", command="python -m pytest -q & del mod.py"),
                              llamada("run_command", command="git diff --output=x.txt")]))
    a = correr(obra, g, permitir_comandos=True, python=sys.executable)
    r = g.resultados()
    assert r[0].startswith("Código de salida: 0")
    assert all(x.startswith("ERROR") for x in r[1:])
    assert (obra / "mod.py").exists() and a.h.comandos[0]["codigo"] == 0


def test_sin_permiso_no_hay_comandos(obra):
    g = Guion(turno(llamadas=[llamada("run_command", command="git status")]))
    correr(obra, g, modo="edicion")
    assert "no permitida" in g.resultados()[0]


def test_trabajo_en_segundo_plano_y_cancelacion(obra):
    import threading
    pausa = threading.Event()

    def lento(mensajes, herramientas, max_tokens, temperature):
        pausa.wait(5)
        return turno(llamadas=[llamada("list_dir", path=".")])

    a = ag.Agente("tarea", str(obra), lento, max_pasos=10)
    id_ = ag.lanzar(a)
    with pytest.raises(RuntimeError):
        ag.lanzar(ag.Agente("otra", str(obra), lento))
    assert ag.cancelar(id_)
    pausa.set()
    e = ag.esperar(id_, 10)
    assert e["estado"] == "cancelado"
    assert "cancelado" in ag.informe(id_)
    ag._trabajos.clear()


# ── Agente: plan, orientación, edición tolerante, avisos, contexto, verificación y continuación ──

def avisos(g):
    return " ".join(str(m.get("content")) for m in g.recibido[-1][0] if m["role"] in ("tool", "user"))


def test_plan_find_files_y_outline(obra):
    g = Guion(turno(llamadas=[llamada("plan", steps=["mirar", "informar"], done=1),
                              llamada("find_files", pattern="*.py"),
                              llamada("outline", path="mod.py")]))
    a = correr(obra, g)
    r = g.resultados()
    assert "[x] 1. mirar" in r[0] and r[1] == "mod.py" and "1-2\tdef suma(a, b):" in r[2]
    assert a.estado["plan"] == ["mirar", "informar"] and "[ ] 2. informar" in a.informe()


def test_edita_aunque_la_sangria_venga_desplazada(obra):
    (obra / "c.py").write_text("class C:\n    def f(self):\n        if self:\n            return 1\n", encoding="utf-8")
    g = Guion(turno(llamadas=[llamada("edit_file", path="c.py", old_text="if self:\n    return 1",
                                      new_text="if self:\n    return 2\nreturn 3")]))
    correr(obra, g, modo="edicion")
    assert (obra / "c.py").read_text() == ("class C:\n    def f(self):\n        if self:\n            return 2\n"
                                           "        return 3\n")


def test_sangria_ambigua_no_edita(obra):
    original = "if a:\n    x = 1\nif b:\n        x = 1\n"
    (obra / "d.txt").write_text(original, encoding="utf-8")
    g = Guion(turno(llamadas=[llamada("edit_file", path="d.txt", old_text="  x = 1", new_text="  x = 2")]))
    correr(obra, g, modo="edicion")
    assert (obra / "d.txt").read_text() == original and g.resultados()[0].startswith("ERROR")


def test_restore_file(obra):
    g = Guion(turno(llamadas=[llamada("edit_file", path="mod.py", old_text="a - b", new_text="a * b"),
                              llamada("restore_file", path="mod.py")]))
    a = correr(obra, g, modo="edicion")
    assert "return a - b" in (obra / "mod.py").read_text() and a.h.cambiados() == []


def test_avisa_de_divagar_y_de_pasos(obra):
    (obra / "largo.txt").write_text("x\n" * 50, encoding="utf-8")
    g = Guion(*[turno(llamadas=[llamada("read_file", path="largo.txt", start_line=i)]) for i in range(1, 10)])
    correr(obra, g, modo="edicion", max_pasos=12)
    t = avisos(g)
    assert "6 lecturas sin cambiar nada" in t and "Te quedan 6 pasos" in t and "Te quedan 3 pasos" in t


def test_en_lectura_no_avisa_de_divagar(obra):
    g = Guion(*[turno(llamadas=[llamada("read_file", path="mod.py", start_line=i)]) for i in range(1, 9)])
    correr(obra, g)
    assert "sin cambiar nada" not in avisos(g)


def test_avisa_de_alternancia(obra):
    par = [llamada("list_dir", path="."), llamada("read_file", path="mod.py")]
    g = Guion(*[turno(llamadas=[par[i % 2]]) for i in range(4)])
    a = correr(obra, g)
    assert "alternando" in avisos(g) and a.estado["estado"] == "terminado"


def test_no_acepta_edicion_sin_cambios_a_la_primera(obra):
    g = Guion(turno("Hecho."), turno("No hacía falta."))
    a = correr(obra, g, modo="edicion")
    assert "No has modificado" in avisos(g) and a.respuesta_final == "No hacía falta."


def test_exige_probar_despues_del_ultimo_cambio(obra):
    cambio = llamada("edit_file", path="mod.py", old_text="a - b", new_text="a + b")
    g = Guion(turno(llamadas=[cambio]), turno("Listo."),
              turno(llamadas=[llamada("run_command", command="python -m py_compile mod.py")]), turno("Probado."))
    a = correr(obra, g, modo="edicion", permitir_comandos=True, python=sys.executable)
    assert "no has ejecutado las pruebas" in avisos(g)
    assert a.estado["verificado"] is True and "la última prueba pasó" in a.informe()


def test_vacia_resultados_antiguos_en_vez_de_parar(obra):
    (obra / "g.txt").write_text("dato largo\n" * 200, encoding="utf-8")
    turnos = [turno(llamadas=[llamada("read_file", path="g.txt", start_line=i)]) for i in range(1, 7)]
    turnos[-1]["prompt_tokens"] = 9000
    g = Guion(*turnos)
    a = correr(obra, g, ventana=10000)
    r = g.resultados()
    assert a.estado["estado"] == "terminado"
    assert "omitido" in r[0] and "omitido" in r[1] and all("dato largo" in x for x in r[2:])


def test_prompt_rechazado_por_largo_se_compacta_y_sigue(obra):
    (obra / "g.txt").write_text("dato largo\n" * 200, encoding="utf-8")

    class Revienta(Guion):
        fallado = False

        def __call__(self, mensajes, *a):
            if len(self.recibido) == 2 and not self.fallado:
                self.fallado = True
                raise ag.ErrorModelo("HTTP 400: context_length_exceeded")
            return super().__call__(mensajes, *a)

    g = Revienta(*[turno(llamadas=[llamada("read_file", path="g.txt", start_line=i)]) for i in range(1, 3)])
    a = correr(obra, g)
    assert a.estado["estado"] == "terminado" and "omitido" in g.resultados()[0]


def test_el_registro_de_agentes_no_se_puede_escribir(tmp_path, monkeypatch):
    monkeypatch.setattr(ag, "DIR_LOGS", tmp_path / "logs")
    g = Guion(turno(llamadas=[llamada("create_file", path="logs/x/estado.json", content="{}")]))
    correr(tmp_path, g, modo="edicion")
    assert "solo lectura" in g.resultados()[0] and not (tmp_path / "logs" / "x").exists()


def test_continuar_conserva_conversacion_cambios_y_permisos(obra):
    g = Guion(turno(llamadas=[llamada("plan", steps=["arreglar"]),
                              llamada("edit_file", path="mod.py", old_text="a - b", new_text="a + b")]), turno("Uno."))
    a = correr(obra, g, modo="edicion")
    g2 = Guion(turno(llamadas=[llamada("edit_file", path="mod.py", old_text="def suma", new_text="def total")]),
               turno("Dos."))
    b = ag.continuar(a.id, "renombra la función", g2)
    b.ejecutar()
    primero = g2.recibido[0][0]
    assert primero[-1]["content"] == "renombra la función" and any(m.get("content") == "Uno." for m in primero)
    assert b.h.modo == "edicion" and b.h.plan == ["arreglar"]
    assert "-def suma(a, b):" in b.informe() and "+    return a + b" in b.informe()   # diff acumulado
    assert (b.dir / "originales" / "mod.py").read_text() == "def suma(a, b):\n    return a - b\n"


def test_continuar_tras_bloqueo_descarta_llamadas_sin_respuesta(obra):
    a = correr(obra, Guion(*[turno(llamadas=[llamada("list_dir", path=".")]) for _ in range(6)]))
    g = Guion(turno("Vale."))
    b = ag.continuar(a.id, "termina", g)
    b.ejecutar()
    m = g.recibido[0][0]
    assert sum(len(x.get("tool_calls") or []) for x in m) == sum(1 for x in m if x["role"] == "tool")
    with pytest.raises(KeyError):
        ag.continuar("../x", "y", g)


def test_razonamiento_sin_etiqueta_de_apertura(obra):
    pensado = 'Creo que <tool_call>{"name": "create_file", "arguments": {"path": "m.py", "content": "x"}}</tool_call>\n</think>'
    g = Guion(turno(pensado + "Informe limpio."))
    a = correr(obra, g, modo="lectura")
    assert a.respuesta_final == "Informe limpio." and not (obra / "m.py").exists()


def test_tope_de_exploracion_cierra_busquedas_pero_deja_leer_y_editar(obra):
    (obra / "largo.txt").write_text("x\n" * 50, encoding="utf-8")
    turnos = [turno(llamadas=[llamada("read_file", path="largo.txt", start_line=i)]) for i in range(1, 19)]
    turnos += [turno(llamadas=[llamada("search_text", pattern="x")]),
               turno(llamadas=[llamada("read_file", path="mod.py")]),
               turno(llamadas=[llamada("edit_file", path="mod.py", old_text="a - b", new_text="a + b")]),
               turno(llamadas=[llamada("search_text", pattern="suma")])]
    g = Guion(*turnos)
    correr(obra, g, modo="edicion", max_pasos=30)
    r = g.resultados()
    assert "búsquedas cerradas" in r[18] and "return a - b" in r[19] and "mod.py:1" in r[21]


def test_no_compila_sin_cambios_ni_python_c(obra):
    g = Guion(turno(llamadas=[llamada("run_command", command="python -m py_compile mod.py"),
                              llamada("run_command", command='python -c "import os; print(1)"')]))
    correr(obra, g, modo="edicion", permitir_comandos=True, python=sys.executable)
    r = g.resultados()
    assert "nada que compilar" in r[0] and "python -c no está permitido" in r[1]


def test_no_compacta_por_poco_y_al_compactar_quita_razonamiento_antiguo(obra):
    (obra / "g.txt").write_text("dato\n" * 120, encoding="utf-8")        # ~1.3 kB por lectura
    leer = lambda i: llamada("read_file", path="g.txt", start_line=i)
    poco = [turno(llamadas=[leer(i)]) for i in range(1, 8)]
    for t in poco:
        t["prompt_tokens"] = 7500                                          # >70 % pero poco que liberar
    g = Guion(*poco)
    correr(obra, g, ventana=10000)
    assert not any("omitido" in x for x in g.resultados())

    pensados = [turno("razono " * 300 + "</think>", llamadas=[leer(i)]) for i in range(1, 8)]
    for t in pensados:
        t["prompt_tokens"] = 7500
    g = Guion(*pensados)
    correr(obra, g, ventana=10000)
    antiguos = [m for m in g.recibido[-1][0] if m["role"] == "assistant" and m.get("tool_calls")]
    assert "razono" not in (antiguos[0]["content"] or "") and "razono" in antiguos[-1]["content"]


# ── Memoria permanente ──
from mcp_server.memoria import MemoriaAgente  # noqa: E402


@pytest.fixture
def mem(tmp_path):
    return MemoriaAgente(tmp_path / "memoria")


def test_sin_memoria_no_ofrece_las_herramientas(obra):
    g = Guion(turno("Fin."))
    correr(obra, g)
    nombres = [e["function"]["name"] for e in g.recibido[0][1]]
    assert "recordar" not in nombres and "olvidar" not in nombres
    assert "memoria permanente" not in g.recibido[0][0][0]["content"]


def test_con_memoria_ofrece_las_herramientas_tambien_en_lectura(obra, mem):
    g = Guion(turno("Fin."))
    correr(obra, g, memoria=mem)
    nombres = [e["function"]["name"] for e in g.recibido[0][1]]
    assert "recordar" in nombres and "olvidar" in nombres
    assert "edit_file" not in nombres


def test_recordar_guarda_y_el_siguiente_encargo_lo_ve_en_el_prompt(obra, mem):
    g = Guion(turno(llamadas=[llamada("recordar", nombre="Trampa pytest", descripcion="usar CUDA_VISIBLE_DEVICES vacío",
                                      tipo="error", texto="Sin la variable, pytest toca la GPU.")]),
              turno("Anotado."))
    a = correr(obra, g, memoria=mem)
    assert "Guardado en la memoria" in g.resultados()[0]
    assert "Sin la variable" in mem.leer("Trampa pytest")
    assert "guardó trampa-pytest.md" in a.informe()
    g2 = Guion(turno("Fin."))
    correr(obra, g2, memoria=mem)
    sistema = g2.recibido[0][0][0]["content"]
    assert "Trampa pytest" in sistema and "desfasados" in sistema


def test_el_prompt_no_cambia_durante_el_encargo(obra, mem):
    g = Guion(turno(llamadas=[llamada("recordar", nombre="Uno", descripcion="d", tipo="proyecto", texto="t")]),
              turno(llamadas=[llamada("read_file", path="mod.py")]), turno("Fin."))
    correr(obra, g, memoria=mem)
    assert g.recibido[0][0][0] == g.recibido[-1][0][0]          # el mensaje de sistema es idéntico
    assert "- [Uno]" not in g.recibido[-1][0][0]["content"]


def test_memoria_llena_devuelve_error_al_modelo_y_no_guarda(obra, mem):
    for i in range(200):
        try:
            mem.recordar(f"Relleno {i}", f"descripcion numero {i} con algo de longitud", "proyecto", "x")
        except Exception:
            break
    antes = len(mem.listar())
    g = Guion(turno(llamadas=[llamada("recordar", nombre="Otro", descripcion="d", tipo="error", texto="t")]),
              turno("No cupo."))
    a = correr(obra, g, memoria=mem)
    assert "llena" in g.resultados()[0] and "No se guardó" in g.resultados()[0]
    assert len(mem.listar()) == antes
    assert "guardó" not in a.informe()


def test_recordar_con_marca_de_herramienta_se_rechaza(obra, mem):
    marca = "<" + "tool_call" + ">"
    g = Guion(turno(llamadas=[llamada("recordar", nombre="x", descripcion="d", tipo="error", texto="a " + marca)]),
              turno("Fin."))
    correr(obra, g, memoria=mem)
    assert "No se guardó" in g.resultados()[0]
    assert mem.listar() == []


def test_olvidar_y_olvidar_inexistente(obra, mem):
    mem.recordar("Viejo", "d", "proyecto", "t")
    g = Guion(turno(llamadas=[llamada("olvidar", nombre="Viejo"), llamada("olvidar", nombre="Nunca existió")]),
              turno("Fin."))
    a = correr(obra, g, memoria=mem)
    res = g.resultados()
    assert any("Borrado" in r for r in res) and any("No se borró" in r for r in res)
    assert mem.listar() == []
    assert "olvidó viejo.md" in a.informe()


def test_memoria_no_cuenta_como_lectura_ni_como_edicion(obra, mem):
    llamadas = [turno(llamadas=[llamada("recordar", nombre=f"n{i}", descripcion="d", tipo="proyecto", texto="t")])
                for i in range(8)]
    g = Guion(*llamadas, turno("Fin."))
    a = correr(obra, g, modo="edicion", memoria=mem, max_pasos=12)
    assert "lecturas sin cambiar nada" not in avisos(g)      # guardar recuerdos no es explorar
    assert a.estado["estado"] == "terminado" and len(mem.listar()) == 8


def test_turno_gastado_razonando_se_reintenta_sin_razonar(obra):
    class Razonador(Guion):
        razonar = True

        def __call__(self, *a):
            self.modos = getattr(self, "modos", []) + [self.razonar]
            return super().__call__(*a)

    corte = turno(finish="length", salida=ag.MAX_SALIDA_RAZONANDO)
    g = Razonador(corte, turno(llamadas=[llamada("list_dir", path=".")]), turno("Fin."))
    a = correr(obra, g)
    assert g.modos == [True, False, True]      # solo el reintento va sin razonar
    assert a.estado["estado"] == "terminado"


def test_cliente_toma_la_temperatura_del_modelo_y_apaga_el_razonamiento_de_forma_explicita(obra, monkeypatch):
    enviados = []

    def resp(datos):
        return type("R", (), {"status_code": 200, "text": "", "json": lambda self: datos})()
    monkeypatch.setattr(ag.httpx, "get", lambda *a, **k: resp({"data": [{"id": "c", "meta": {"context_window": 65536, "temperature": 1.0}},
                                                                       {"id": "q", "meta": {"context_window": 32768, "temperature": None}}]}))
    monkeypatch.setattr(ag.httpx, "post", lambda *a, **k: enviados.append(k["json"]) or resp(
        {"choices": [{"message": {"content": "Fin.", "reasoning_content": "pienso"}, "finish_reason": "stop"}]}))
    for modelo, t in (("c", 1.0), ("q", 0.2)):
        c = ag.ClienteOpenAI("http://x", modelo, razonar=True)
        a = ag.Agente("tarea", str(obra), c, ventana=c.ventana())
        a.ejecutar()
        assert enviados[-1]["temperature"] == t and a.respuesta_final == "Fin."
        assert enviados[-1]["chat_template_kwargs"] == {"enable_thinking": True}
        a._cerrar("Se acabó.")                                    # el resumen final va sin razonar y luego se repone
        assert enviados[-1]["chat_template_kwargs"] == {"enable_thinking": False} and c.razonar is True
    ag.ClienteOpenAI("http://x", "q")([], None, 10, 0.2)          # servidor ajeno: el campo no se manda
    assert "chat_template_kwargs" not in enviados[-1]
