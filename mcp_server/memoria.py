# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Memoria persistente en disco para el agente local.

Cada recuerdo es un archivo ``<slug>.md`` con frontmatter simple
(name, description, tipo, fecha ISO) y un cuerpo. ``INDICE.md`` lleva
una línea por recuerdo: ``- [nombre](slug.md) — descripción``.

Las marcas de herramienta se construyen por partes para que este
archivo no las contenga literalmente.
"""
import os
import re
from datetime import datetime, timezone
from pathlib import Path

MAX_INDICE_CARACTERES = 2000
MAX_RECUERDO_CARACTERES = 1500
TIPOS_VALIDOS = ("proyecto", "convencion", "error")

RAIZ = Path(__file__).resolve().parent.parent
DIR_MEMORIA = Path(os.environ.get("XEIRON_AGENTE_MEMORIA", str(RAIZ / "memoria" / "agente")))

NOMBRE_INDICE = "INDICE.md"

_MARCAS = (
    tuple("<" + n + ">" for n in ("tool_call", "think", "function", "parameter"))
    + tuple("</" + n + ">" for n in ("tool_call", "think", "function", "parameter"))
)

ENCABEZADO_BLOQUE = (
    "Memoria de encargos anteriores (pueden estar desfasados: compruébalo contra el código "
    "antes de fiarte; abre el archivo con read_file solo si te hace falta):"
)


class ErrorMemoria(Exception):
    """Error de la memoria del agente (nombre inválido, ruta fuera, etc.)."""


def _slug(nombre: str) -> str:
    """Minúsculas, solo [a-z0-9-]; nunca produce '..' ni '/'."""
    s = nombre.strip().lower()
    s = re.sub(r"[^a-z0-9-]", "-", s)
    s = re.sub(r"-{2,}", "-", s)
    return s.strip("-")


def _contiene_marca(texto: str) -> bool:
    return any(m in texto for m in _MARCAS)


def _una_linea(texto: str) -> str:
    return " ".join(texto.split())


class MemoriaAgente:
    """Memoria del agente: un archivo .md por recuerdo más un índice."""

    def __init__(self, carpeta: Path):
        self.carpeta = Path(carpeta)
        self.carpeta.mkdir(parents=True, exist_ok=True)

    # -- helpers internos --------------------------------------------------
    def _destino(self, nombre_archivo: str) -> Path:
        """Ruta dentro de la carpeta de memoria; ErrorMemoria si escapara."""
        raiz = self.carpeta.resolve()
        destino = (self.carpeta / nombre_archivo).resolve()
        if destino != raiz and raiz not in destino.parents:
            raise ErrorMemoria(f"ruta fuera de la carpeta de memoria: {destino}")
        return destino

    def _escribir(self, ruta: Path, contenido: str) -> None:
        """Escritura atómica: escribe a .tmp y os.replace."""
        tmp = ruta.with_name(ruta.name + ".tmp")
        tmp.write_text(contenido, encoding="utf-8")
        os.replace(tmp, ruta)

    def _ruta_indice(self) -> Path:
        return self._destino(NOMBRE_INDICE)

    @staticmethod
    def _frontmatter(ruta: Path) -> dict:
        datos = {}
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            if not linea.strip():
                break
            if ":" in linea:
                clave, _, valor = linea.partition(":")
                datos[clave.strip()] = valor.strip()
        return datos

    def _actualizar_indice(self, slug: str, nombre: str, descripcion: str) -> None:
        ruta = self._ruta_indice()
        lineas = []
        if ruta.exists():
            for linea in ruta.read_text(encoding="utf-8").splitlines():
                if f"]({slug}.md)" in linea:
                    continue
                lineas.append(linea)
        lineas.append(f"- [{nombre}]({slug}.md) — {descripcion}")
        nuevo = "\n".join(lineas) + "\n"
        if len(nuevo) > MAX_INDICE_CARACTERES:
            raise ErrorMemoria(
                f"la memoria está llena ({len(nuevo)} > {MAX_INDICE_CARACTERES} caracteres de índice): "
                "olvida o consolida recuerdos antiguos antes de guardar otro")
        self._escribir(ruta, nuevo)

    def _quitar_indice(self, slug: str) -> None:
        ruta = self._ruta_indice()
        if not ruta.exists():
            return
        lineas = [
            l for l in ruta.read_text(encoding="utf-8").splitlines()
            if f"]({slug}.md)" not in l
        ]
        if lineas:
            self._escribir(ruta, "\n".join(lineas) + "\n")
        else:
            ruta.unlink()

    # -- API pública --------------------------------------------------------
    def recordar(self, nombre: str, descripcion: str, tipo: str, texto: str) -> str:
        """Crea o actualiza un recuerdo; devuelve el nombre del archivo."""
        if not isinstance(nombre, str) or not nombre.strip():
            raise ErrorMemoria("nombre vacío")
        for campo, valor in (("nombre", nombre), ("descripcion", descripcion), ("texto", texto)):
            if _contiene_marca(valor):
                raise ErrorMemoria(f"{campo} contiene una marca de herramienta")
        if tipo not in TIPOS_VALIDOS:
            raise ErrorMemoria(f"tipo no válido: {tipo!r} (usa uno de {', '.join(TIPOS_VALIDOS)})")
        if len(texto) > MAX_RECUERDO_CARACTERES:
            raise ErrorMemoria(
                f"texto demasiado largo ({len(texto)} > {MAX_RECUERDO_CARACTERES})"
            )
        slug = _slug(nombre)
        if not slug:
            raise ErrorMemoria(f"nombre sin slug válido: {nombre!r}")
        if slug + ".md" == NOMBRE_INDICE.lower():
            raise ErrorMemoria(f"nombre reservado: {nombre!r}")
        nombre = _una_linea(nombre)
        descripcion = _una_linea(descripcion)
        ruta = self._destino(slug + ".md")
        fecha = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        contenido = (
            f"name: {nombre}\n"
            f"description: {descripcion}\n"
            f"tipo: {tipo}\n"
            f"fecha: {fecha}\n"
            f"\n"
            f"{texto.rstrip()}\n"
        )
        existia = ruta.exists()
        previo = ruta.read_text(encoding="utf-8") if existia else None
        self._escribir(ruta, contenido)
        try:
            self._actualizar_indice(slug, nombre, descripcion)
        except ErrorMemoria:
            if previo is None:
                ruta.unlink()
            else:
                self._escribir(ruta, previo)
            raise
        return ruta.name

    def olvidar(self, nombre: str) -> str:
        """Borra el recuerdo y su línea del índice; ErrorMemoria si no existe."""
        slug = _slug(nombre)
        if not slug:
            raise ErrorMemoria(f"nombre sin slug válido: {nombre!r}")
        ruta = self._destino(slug + ".md")
        if not ruta.exists():
            raise ErrorMemoria(f"no existe el recuerdo {nombre!r}")
        ruta.unlink()
        self._quitar_indice(slug)
        return ruta.name

    def leer(self, nombre: str) -> str:
        """Contenido completo del recuerdo (frontmatter + cuerpo)."""
        slug = _slug(nombre)
        if not slug:
            raise ErrorMemoria(f"nombre sin slug válido: {nombre!r}")
        ruta = self._destino(slug + ".md")
        if not ruta.exists():
            raise ErrorMemoria(f"no existe el recuerdo {nombre!r}")
        return ruta.read_text(encoding="utf-8")

    def indice_texto(self) -> str:
        """Índice recortado a MAX_INDICE_CARACTERES sin cortar una línea a la mitad."""
        ruta = self._ruta_indice()
        if not ruta.exists():
            return ""
        texto = ruta.read_text(encoding="utf-8")
        if len(texto) <= MAX_INDICE_CARACTERES:
            return texto
        resultado = ""
        for linea in texto.splitlines():
            candidato = resultado + ("\n" if resultado else "") + linea
            if len(candidato) > MAX_INDICE_CARACTERES:
                break
            resultado = candidato
        return resultado

    def listar(self) -> list[dict]:
        """Un dict por recuerdo: nombre, descripcion, tipo, fecha, archivo."""
        recuerdos = []
        for ruta in sorted(self.carpeta.glob("*.md")):
            if not ruta.is_file() or ruta.name == NOMBRE_INDICE:
                continue
            datos = self._frontmatter(ruta)
            recuerdos.append({
                "nombre": datos.get("name", ruta.stem),
                "descripcion": datos.get("description", ""),
                "tipo": datos.get("tipo", ""),
                "fecha": datos.get("fecha", ""),
                "archivo": ruta.name,
            })
        return recuerdos


def bloque_para_prompt(memoria: MemoriaAgente) -> str:
    """Bloque para el prompt del agente; '' si no hay recuerdos."""
    if not memoria.listar():
        return ""
    indice = memoria.indice_texto()
    return (
        f"{ENCABEZADO_BLOQUE}\n"
        f"{indice.rstrip()}\n"
        f"Carpeta de memoria: {memoria.carpeta}"
    )
