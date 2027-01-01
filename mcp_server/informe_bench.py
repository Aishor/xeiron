# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Informe HTML del benchmark: una página suelta (sin ficheros al lado ni nada de internet) para presentar o subir a la web.

Lee los resultados guardados en logs/benchmark/ y compara el último de cada modelo y tipo de prueba. Solo usa la parte
«reporte» de cada fichero, que no lleva rutas ni datos personales. Oscuro por defecto, con tema claro y español/inglés.
"""
from __future__ import annotations

import html
import os
from datetime import datetime

from mcp_server import benchmark, firmas

COLORES = ("#7dd3fc", "#34d399", "#a78bfa", "#f472b6", "#fbbf24", "#fb7185", "#22d3ee", "#a3e635")

CSS = """
:root{--fondo:#0b0f19;--panel:#121826;--linea:#263045;--tinta:#e6e9f0;--suave:#8b93a7}
:root[data-tema=claro]{--fondo:#f6f7fb;--panel:#fff;--linea:#dde1ea;--tinta:#161a23;--suave:#5b6478}
*{box-sizing:border-box}body{margin:0;background:var(--fondo);color:var(--tinta);font:15px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 18px}section,header{background:var(--panel);border:1px solid var(--linea);border-radius:12px;padding:18px 22px;margin-bottom:16px}
h1{font-size:1.35rem;margin:0 0 4px}h2{font-size:1.05rem;margin:0 0 12px}.suave{color:var(--suave);font-size:.85rem}
.tabla{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:.9rem}th,td{padding:7px 10px;border-bottom:1px solid var(--linea);text-align:right;white-space:nowrap}
th{color:var(--suave);font-weight:600}th:first-child,td:first-child{text-align:left}
.fila{display:grid;grid-template-columns:minmax(120px,280px) 1fr 80px;gap:10px;align-items:center;margin:6px 0;font-size:.85rem}
.fila span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.fila b{text-align:right}
.via{background:var(--linea);border-radius:5px;height:14px}.via i{display:block;height:100%;border-radius:5px}
nav{display:flex;gap:8px;justify-content:flex-end;margin-bottom:10px}button{background:var(--panel);color:var(--tinta);border:1px solid var(--linea);border-radius:8px;padding:5px 12px;cursor:pointer}
html[lang=es] [data-l=en],html[lang=en] [data-l=es]{display:none}
"""

JS = """
var r=document.documentElement;
function tema(){var c=r.getAttribute('data-tema')==='claro';if(c)r.removeAttribute('data-tema');else r.setAttribute('data-tema','claro')}
function idioma(){r.lang=r.lang==='es'?'en':'es'}
"""


def _t(es: str, en: str) -> str:
    return f'<span data-l="es">{es}</span><span data-l="en">{en}</span>'


def _n(x, decimales: int = 0) -> str:
    if x is None:
        return "—"
    return _t(*(f"{x:,.{decimales}f}".translate(str.maketrans(",.", sep)) for sep in (".,", ",.")))


def elegir(resultados: list) -> list:
    """El reporte más reciente de cada modelo y tipo de prueba. `resultados` viene del más nuevo al más viejo."""
    visto = {}
    for d in resultados:
        r = d["reporte"]
        if r.get("esquema") != benchmark.ESQUEMA:                        # otra versión de la prueba: no se puede comparar
            continue
        visto.setdefault((r["modelo"]["id"], r.get("tipo")), r)
    return sorted(visto.values(), key=lambda r: (r["modelo"]["id"].lower(), r.get("tipo") or ""))


def _prueba(r: dict, clave: str) -> dict:
    return next((p for p in r["pruebas"] if p["prueba"] == clave and p.get("estado") == "ok"), {})


def _med(r: dict, clave: str, campo: str):
    return (_prueba(r, clave).get(campo) or {}).get("mediana")


def _nombres(reportes: list) -> list:
    ids = [r["modelo"]["id"] for r in reportes]
    return [html.escape(m) + (f' <span class="suave">({html.escape(r.get("tipo") or "")})</span>' if ids.count(m) > 1 else "") for m, r in zip(ids, reportes)]


# La marca de cada estado, en los dos idiomas. Solo los datos sin releer cambian el texto de la oficial.
FIRMAS = {"oficial": ("✔ Verificado: oficial", "✔ Verified: official"), "solo_indice": ("Firma oficial (datos sin releer)", "Official signature (data not re-read)"),
          "otra_clave": ("Firmado por otra clave", "Signed with another key"), "sin_firmar": ("Sin firmar", "Unsigned"),
          "invalida": ("Firma no válida o fichero alterado", "Invalid signature or altered file"), "no_comprobado": ("Sin comprobar", "Not checked")}


def _firma(r: dict, ficheros: dict) -> str:
    """La marca del fichero de este equipo, solo si es el mismo que se midió (mismo SHA-256 del índice)."""
    ruta, sha = ficheros.get(r["modelo"]["id"]), r["modelo"].get("sha256")
    f = firmas.autenticidad.estado(ruta) if ruta else None
    if not f or not sha or f["sha256"] != sha:
        return _t(*FIRMAS["no_comprobado"])
    return _t(*FIRMAS["solo_indice" if f["estado"] == "oficial" and not f["datos"] else f["estado"]])


def _barras(reportes: list, titulo: str, valores: list, decimales: int = 0) -> str:
    tope = max((v for v in valores if v), default=0)
    if not tope:
        return ""
    filas = "".join(f'<div class="fila"><span>{nombre}</span><div class="via"><i style="width:{100 * v / tope:.1f}%;background:{COLORES[i % len(COLORES)]}"></i></div>'
                    f"<b>{_n(v, decimales)}</b></div>" for i, (nombre, v) in enumerate(zip(_nombres(reportes), valores)) if v)
    return f"<section><h2>{titulo}</h2>{filas}</section>"


# (título es, en, prueba, campo, decimales)
COLUMNAS = (("Escribe (tok/s)", "Writing (tok/s)", "base_32k", "texto", 1), ("Con borrador (tok/s)", "With draft (tok/s)", "borrador_32k", "texto", 1),
            ("JSON (tok/s)", "JSON (tok/s)", "base_32k", "json", 1), ("JSON con borrador", "JSON with draft", "borrador_32k", "json", 1),
            ("Lee (tok/s)", "Reading (tok/s)", "base_32k", "lectura", 0),
            ("Escribe a 64K", "Writing at 64K", "base_64k", "texto", 1), ("Con visión", "With vision", "vision_32k", "con_imagen", 1),
            ("Visión y borrador", "Vision and draft", "borrador_vision_32k", "con_imagen", 1))


def construir(resultados: list) -> str:
    reportes = elegir(resultados)
    if not reportes:
        raise benchmark.ErrorBenchmark("todavía no hay pruebas de esta versión con las que hacer el informe")
    columnas = [c for c in COLUMNAS if any(_med(r, c[2], c[3]) for r in reportes)]
    cab = "".join(f"<th>{_t(c[0], c[1])}</th>" for c in columnas)
    filas, avisos = "", ""
    ficheros = firmas.autenticidad.ficheros(firmas.MODELOS)
    for nombre, r in zip(_nombres(reportes), reportes):
        vram = max((p.get("vram_mb") or 0 for p in r["pruebas"]), default=0)
        celdas = "".join(f"<td>{_n(_med(r, c[2], c[3]), c[4])}</td>" for c in columnas)
        dudoso = "" if r.get("fiable", True) else " *"
        notas = r.get("comprobaciones") or []
        correctas = f'{sum(c["ok"] for c in notas)}/{len(notas)}' if notas else "—"
        filas += f'<tr><td>{nombre}{dudoso}</td><td>{correctas}</td><td>{_firma(r, ficheros)}</td><td>{_n(r["modelo"].get("gb"), 2)}</td>{celdas}<td>{_n(vram / 1024 if vram else None, 1)}</td></tr>'
        if dudoso:
            avisos += f'<li>{html.escape(r["modelo"]["id"])}: {html.escape(" ".join(r.get("avisos") or []))}</li>'
    equipos = dict.fromkeys(" · ".join(str(x) for x in (e.get("gpu"), f'{e.get("vram_gb")} GB', e.get("cpu"), f'RAM {e.get("ram_gb")} GB', e.get("so")) if x)
                            for e in (r["equipo"] for r in reportes))
    versiones = ", ".join(dict.fromkeys(str(r.get("xeiron") or "") for r in reportes))
    nota_avisos = f'<p class="suave">* {_t("Resultado orientativo:", "Indicative result:")}</p><ul class="suave">{avisos}</ul>' if avisos else ""
    barras = "".join(_barras(reportes, _t(es, en), [_med(r, p, c) for r in reportes], d) for es, en, p, c, d in (
        ("Escritura con 32K llenos (tok/s)", "Writing with 32K full (tok/s)", "base_32k", "texto", 1),
        ("Escritura con borrador, 32K llenos (tok/s)", "Writing with draft, 32K full (tok/s)", "borrador_32k", "texto", 1),
        ("JSON con borrador, 32K llenos (tok/s)", "JSON with draft, 32K full (tok/s)", "borrador_32k", "json", 1),
        ("Lectura con 32K llenos (tok/s)", "Reading with 32K full (tok/s)", "base_32k", "lectura", 0)))
    return f"""<!DOCTYPE html>
<html lang="es">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>XEIRON · benchmark</title><style>{CSS}</style></head>
<body><main>
<nav><button onclick="idioma()">ES / EN</button><button onclick="tema()">{_t("Tema", "Theme")}</button></nav>
<header><h1>{_t("Velocidad de modelos en XEIRON", "Model speed on XEIRON")}</h1>
<div class="suave">XEIRON {html.escape(versiones)} · {datetime.now():%Y-%m-%d}</div>
<div class="suave">{"<br>".join(html.escape(e) for e in equipos)}</div></header>
<section><h2>{_t("Todos los datos", "All the data")}</h2><div class="tabla"><table>
<thead><tr><th>{_t("Modelo", "Model")}</th><th>{_t("Correctas", "Correct")}</th><th>{_t("Firma", "Signature")}</th><th>GB</th>{cab}<th>{_t("VRAM pico (GiB)", "Peak VRAM (GiB)")}</th></tr></thead><tbody>{filas}</tbody></table></div>
<p class="suave">{_t("Mediana de las repeticiones, con el contexto lleno y el mismo texto para todos. «—»: no medido o no cabe en la tarjeta. «Correctas»: preguntas con respuesta conocida, corregidas por el programa. «Firma»: la del fichero de este equipo al crear el informe.",
                    "Median of the repetitions, with a full context and the same text for every model. “—”: not measured or does not fit the card. “Correct”: questions with a known answer, graded by the program. “Signature”: of the file on this computer when the report was made.")}</p>{nota_avisos}</section>
{barras}
</main><script>{JS}</script></body></html>
"""


def crear(_datos: dict | None = None) -> dict:
    """Escribe el informe en logs/benchmark/informes/ y lo devuelve para que el panel lo pueda abrir."""
    texto = construir(benchmark.resultados(maximo=10_000))
    f = benchmark.CARPETA / "informes" / f"informe_{datetime.now():%Y-%m-%d_%H%M%S}.html"
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(texto, encoding="utf-8")
    os.replace(tmp, f)
    return {"ruta": str(f), "nombre": f.name, "html": texto}
