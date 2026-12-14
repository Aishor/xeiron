# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Pruebas de la memoria persistente del agente (mcp_server/memoria.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mcp_server import memoria as mem  # noqa: E402


def marca(nombre="tool_call", cierre=False):
    """Marca de herramienta construida por partes (nunca literal en el archivo)."""
    return ("</" + nombre + ">") if cierre else ("<" + nombre + ">")


@pytest.fixture
def memoria(tmp_path):
    return mem.MemoriaAgente(tmp_path / "mem")


def test_crear_y_leer(memoria):
    archivo = memoria.recordar("Mi Proyecto", "hace cosas", "proyecto", "cuerpo del recuerdo")
    assert archivo == "mi-proyecto.md"
    assert (memoria.carpeta / archivo).is_file()
    texto = memoria.leer("Mi Proyecto")
    assert "cuerpo del recuerdo" in texto
    assert "name: Mi Proyecto" in texto
    assert "description: hace cosas" in texto
    assert "tipo: proyecto" in texto
    assert "fecha:" in texto


def test_actualizar_no_duplica_indice(memoria):
    memoria.recordar("Mi Proyecto", "primera versión", "proyecto", "v1")
    memoria.recordar("Mi Proyecto", "segunda versión", "proyecto", "v2")
    lineas = [l for l in memoria.indice_texto().splitlines() if l.strip()]
    assert len(lineas) == 1
    assert "segunda versión" in lineas[0]
    assert "v2" in memoria.leer("Mi Proyecto")


def test_olvidar_quita_archivo_e_indice(memoria):
    memoria.recordar("Uno", "d", "proyecto", "t1")
    memoria.recordar("Dos", "d", "proyecto", "t2")
    memoria.olvidar("Uno")
    assert not (memoria.carpeta / "uno.md").exists()
    assert (memoria.carpeta / "dos.md").exists()
    indice = memoria.indice_texto()
    assert "uno.md" not in indice
    assert "dos.md" in indice


def test_olvidar_inexistente(memoria):
    with pytest.raises(mem.ErrorMemoria):
        memoria.olvidar("No Existe")


def test_nombre_con_slashes_no_escapa(memoria, tmp_path):
    archivo = memoria.recordar("../../etc/passwd", "d", "proyecto", "t")
    ruta = memoria.carpeta / archivo
    assert ruta.is_file()
    assert ruta.resolve().is_relative_to(memoria.carpeta.resolve())
    assert not (tmp_path / "etc" / "passwd.md").exists()
    assert not (tmp_path / "passwd.md").exists()
    assert not (tmp_path / "etc").exists()


def test_nombre_vacio_o_sin_slug(memoria):
    with pytest.raises(mem.ErrorMemoria):
        memoria.recordar("   ", "d", "proyecto", "t")
    with pytest.raises(mem.ErrorMemoria):
        memoria.recordar("///", "d", "proyecto", "t")


def test_tipo_no_valido(memoria):
    with pytest.raises(mem.ErrorMemoria):
        memoria.recordar("Uno", "d", "fantasia", "t")


def test_texto_demasiado_largo(memoria):
    with pytest.raises(mem.ErrorMemoria):
        memoria.recordar("Uno", "d", "proyecto", "x" * (mem.MAX_RECUERDO_CARACTERES + 1))


def test_marca_de_herramienta_rechazada(memoria):
    with pytest.raises(mem.ErrorMemoria):
        memoria.recordar("Uno", "d", "proyecto", "hola " + marca() + " mundo")
    with pytest.raises(mem.ErrorMemoria):
        memoria.recordar("Uno", "d " + marca("think"), "proyecto", "t")
    with pytest.raises(mem.ErrorMemoria):
        memoria.recordar("Uno " + marca("parameter", cierre=True), "d", "proyecto", "t")
    assert memoria.listar() == []


def _llenar(memoria):
    """Guarda recuerdos hasta que la memoria se niega; devuelve cuántos cupieron."""
    n = 0
    with pytest.raises(mem.ErrorMemoria, match="llena"):
        for i in range(200):
            memoria.recordar(f"Proyecto {i}", f"descripcion numero {i} con algo de longitud", "proyecto", "cuerpo")
            n += 1
    return n


def test_memoria_llena_da_error_y_no_deja_huerfanos(memoria):
    n = _llenar(memoria)
    assert n > 5
    assert len(memoria.listar()) == n                    # el recuerdo rechazado no quedó en disco
    assert len(memoria.indice_texto()) <= mem.MAX_INDICE_CARACTERES
    assert f"proyecto-{n}.md" not in memoria.indice_texto()


def test_memoria_llena_no_rompe_la_actualizacion_ni_el_olvido(memoria):
    n = _llenar(memoria)
    memoria.olvidar("Proyecto 0")
    memoria.recordar(f"Proyecto {n}", "nuevo", "proyecto", "cabe ahora")
    assert len(memoria.listar()) == n


def test_actualizar_con_error_conserva_el_texto_anterior(memoria):
    memoria.recordar("Uno", "d", "proyecto", "texto original")
    _llenar(memoria)
    with pytest.raises(mem.ErrorMemoria):
        memoria.recordar("Uno", "x" * 3000, "proyecto", "texto nuevo")
    assert "texto original" in memoria.leer("Uno")


def test_nombre_indice_reservado(memoria):
    for nombre in ("indice", "INDICE", "Indice"):
        with pytest.raises(mem.ErrorMemoria, match="reservado"):
            memoria.recordar(nombre, "d", "proyecto", "t")
    assert memoria.listar() == []


def test_bloque_para_prompt(memoria):
    assert mem.bloque_para_prompt(memoria) == ""
    memoria.recordar("Mi Proyecto", "hace cosas", "proyecto", "cuerpo")
    bloque = mem.bloque_para_prompt(memoria)
    assert bloque.startswith(
        "Memoria de encargos anteriores (pueden estar desfasados: compruébalo contra el código "
        "antes de fiarte; abre el archivo con read_file solo si te hace falta):"
    )
    assert "mi-proyecto.md" in bloque
    assert str(memoria.carpeta) in bloque


def test_persistencia_entre_instancias(tmp_path):
    carpeta = tmp_path / "mem"
    a = mem.MemoriaAgente(carpeta)
    a.recordar("Mi Proyecto", "hace cosas", "proyecto", "cuerpo")
    b = mem.MemoriaAgente(carpeta)
    assert [r["nombre"] for r in b.listar()] == ["Mi Proyecto"]
    assert "cuerpo" in b.leer("Mi Proyecto")
    assert "mi-proyecto.md" in b.indice_texto()


def test_descripcion_en_una_linea(memoria):
    memoria.recordar("Uno", "dos\nlineas", "proyecto", "cuerpo")
    indice = memoria.indice_texto()
    assert "dos lineas" in indice
    assert len([l for l in indice.splitlines() if l.strip()]) == 1
