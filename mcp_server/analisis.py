# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# -*- coding: utf-8 -*-
"""
Cálculos de la pestaña Estadísticas: peticiones, velocidades, reparto por horas, agentes y equipo.

Las peticiones salen del registro que escribe el propio servidor (logs/servidor/peticiones-AAAA-MM.jsonl), que está completo
aunque el panel estuviera cerrado; si no existe (servidor en otra máquina), de las que el panel fue recogiendo en SQLite.
Solo nombres, cifras y tiempos: nunca el contenido de las conversaciones.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

from mcp_server import estadisticas

RAIZ = Path(__file__).resolve().parent.parent
REGISTRO = RAIZ / "logs" / "servidor"
AGENTES = Path(os.environ.get("XEIRON_AGENTE_LOGS") or RAIZ / "logs" / "agente")
DIAS_EQUIPO = 90                         # lo que se guardan las lecturas del equipo (una por minuto)
CAMPOS_EQUIPO = ("cpu", "cpu_temp", "ram_mb", "gpu_uso", "vram_mb", "gpu_temp", "vatios",
                 "gpu2_uso", "vram2_mb", "gpu2_temp", "vatios2")
_SQL = "CREATE TABLE IF NOT EXISTS equipo (t REAL PRIMARY KEY, seg REAL, " + ", ".join(f"{c} REAL" for c in CAMPOS_EQUIPO) + ")"


@contextlib.contextmanager
def _base():
    with contextlib.closing(estadisticas._conectar()) as con:
        con.execute(_SQL)
        yield con


def guardar_equipo(muestras: list, segundos: float) -> None:
    """Una fila con la media de las lecturas del último minuto (None = sin sensor)."""
    if estadisticas._apagado() or not muestras:
        return
    fila = []
    for c in CAMPOS_EQUIPO:
        v = [m[c] for m in muestras if m.get(c) is not None]
        fila.append(sum(v) / len(v) if v else None)
    try:
        with _base() as con:
            con.execute(f"INSERT OR REPLACE INTO equipo VALUES ({', '.join('?' * (2 + len(fila)))})", (time.time(), segundos, *fila))
            con.execute("DELETE FROM equipo WHERE t < ?", (time.time() - DIAS_EQUIPO * 86400,))
            con.commit()
    except (sqlite3.Error, OSError):
        pass


def _del_registro(desde: float) -> list:
    res = []
    for f in sorted(REGISTRO.glob("peticiones-*.jsonl")) if REGISTRO.is_dir() else []:
        try:
            mes = datetime.strptime(f.stem[-7:], "%Y-%m")
            if mes.replace(day=28).timestamp() + 5 * 86400 < desde:
                continue
            lineas = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except (OSError, ValueError):
            continue
        for linea in lineas:
            try:
                p = json.loads(linea)
                t = datetime.fromisoformat(p["fecha"]).timestamp() - float(p.get("total_s") or 0)
            except (ValueError, KeyError, TypeError):
                continue
            if t >= desde:
                res.append({"t": t, "modelo": p.get("model_id") or "", "prompt": p.get("prompt_tokens") or 0,
                            "reutilizados": p.get("reused_tokens") or 0, "generados": p.get("generated_tokens") or 0,
                            "tok_s": p.get("tok_s") or 0, "prefill_tok_s": p.get("prefill_tok_s") or 0,
                            "ttft_ms": p.get("ttft_ms") or 0, "total_s": p.get("total_s") or 0, "cola_s": p.get("cola_s") or 0,
                            "vram_mb": p.get("vram_peak_mb") or 0, "fin": p.get("finish_reason") or ""})
    return res


def peticiones(desde: float = 0.0) -> list:
    res = _del_registro(desde)
    if not res:
        try:
            with _base() as con:
                cur = con.execute("SELECT * FROM peticiones WHERE t >= ?", (desde,))
                cols = [d[0] for d in cur.description]
                res = [{**{k: v or 0 for k, v in zip(cols, f)}, "cola_s": 0, "vram_mb": 0} for f in cur]
        except (sqlite3.Error, OSError):
            return []
        for p in res:
            nuevos = p["prompt"] - p["reutilizados"]
            p["modelo"], p["fin"] = p["modelo"] or "", p["fin"] or ""
            p["prefill_tok_s"] = nuevos / (p["ttft_ms"] / 1000) if nuevos > 0 and p["ttft_ms"] > 0 else 0
    return sorted(res, key=lambda p: p["t"])


MIN_LECTURA = 512         # con menos tokens nuevos el tiempo es casi todo fijo y la velocidad de lectura no dice nada


def velocidades(modelo: str, cuantas: tuple = (10, 100)) -> dict:
    """Última petición de un modelo y medias de las últimas 10 y 100. Salen de lo guardado: no se pierden al reiniciar.

    Las medias son tokens totales entre tiempo total: una respuesta de tres palabras no pesa como una de mil."""
    ps = [p for p in peticiones(time.time() - 90 * 86400) if p["modelo"] == modelo]
    gen = [(p["generados"], p["generados"] / p["tok_s"]) for p in ps if p["tok_s"] > 0 and p["generados"] > 1]
    lee = [(p["prompt"] - p["reutilizados"], p["ttft_ms"] / 1000) for p in ps if p["ttft_ms"] > 0 and p["prompt"] - p["reutilizados"] >= MIN_LECTURA]
    primero = [(p["ttft_ms"] / 1000, 1) for p in ps if p["ttft_ms"] > 0]

    def medias(filas: list) -> dict:
        def media(n):
            v = filas[-n:]
            return {"n": len(v), "valor": round(sum(a for a, _ in v) / sum(b for _, b in v), 3)} if v else {"n": 0, "valor": None}
        return {"ultima": media(1)["valor"], "corta": media(cuantas[0]), "larga": media(cuantas[1])}
    return {"modelo": modelo, "generacion": medias(gen), "lectura": medias(lee), "primero": medias(primero)}


def percentiles(valores: list) -> dict:
    v = sorted(x for x in valores if x and x > 0)
    if not v:
        return {"n": 0}
    en = lambda q: v[min(int(q * len(v)), len(v) - 1)]
    return {"n": len(v), "min": v[0], "p10": en(.1), "p50": en(.5), "p90": en(.9), "p99": en(.99), "max": v[-1], "media": sum(v) / len(v)}


def histograma(valores: list, cubos: int = 24) -> list:
    v = [x for x in valores if x and x > 0]
    if not v:
        return []
    a, b = min(v), max(v)
    ancho = (b - a) / cubos or 1.0
    cuenta = [0] * cubos
    for x in v:
        cuenta[min(int((x - a) / ancho), cubos - 1)] += 1
    return [{"desde": a + i * ancho, "hasta": a + (i + 1) * ancho, "n": n} for i, n in enumerate(cuenta)]


def _sumas(ps: list) -> dict:
    return {"peticiones": len(ps), "prompt": sum(p["prompt"] for p in ps), "reutilizados": sum(p["reutilizados"] for p in ps),
            "generados": sum(p["generados"] for p in ps), "horas": sum(p["total_s"] for p in ps) / 3600,
            # lo que habría costado releer lo reutilizado, a la velocidad de lectura de cada petición (solo lecturas largas:
            # con pocos tokens nuevos esa velocidad no significa nada)
            "ahorro_s": sum(p["reutilizados"] / p["prefill_tok_s"] for p in ps
                            if p["prefill_tok_s"] > 0 and p["prompt"] - p["reutilizados"] >= 512)}


def _velocidades(ps: list) -> dict:
    v = {k: percentiles([p[k] for p in ps]) for k in ("ttft_ms", "cola_s")}
    v["tok_s"] = percentiles([p["tok_s"] for p in ps if p["generados"] >= 16])        # con 2 o 3 tokens es ruido
    v["prefill_tok_s"] = percentiles([p["prefill_tok_s"] for p in ps if p["prompt"] - p["reutilizados"] >= 512])
    return v


def _equipo(desde: float) -> tuple:
    try:
        with _base() as con:
            n = con.execute("SELECT COUNT(*) FROM equipo WHERE t >= ?", (desde,)).fetchone()[0]
            kwh = con.execute("SELECT COALESCE(SUM((COALESCE(vatios, 0) + COALESCE(vatios2, 0)) * seg), 0) / 3.6e6 "
                              "FROM equipo WHERE t >= ?", (desde,)).fetchone()[0]
            campos = ", ".join(f"MAX({c})" if "temp" in c else f"AVG({c})" for c in CAMPOS_EQUIPO)
            filas = con.execute(f"SELECT MAX(t), {campos} FROM (SELECT *, ROW_NUMBER() OVER (ORDER BY t) - 1 AS i FROM equipo "
                                f"WHERE t >= ?) GROUP BY i / {max(n // 400, 1)} ORDER BY 1", (desde,)).fetchall()
        return [dict(zip(("t", *CAMPOS_EQUIPO), f)) for f in filas], kwh, n
    except (sqlite3.Error, OSError):
        return [], 0.0, 0


def detalle(dias: int = 30, modelo: str = "") -> dict:
    """Todo lo de la pestaña Estadísticas en los últimos `dias` días (<= 0: todo) y, si se pide, de un solo modelo."""
    ahora = time.time()
    desde = ahora - dias * 86400 if dias > 0 else 0.0
    todas = peticiones(ahora - 2 * dias * 86400 if dias > 0 else 0.0)
    vistos = sorted({p["modelo"] for p in todas if p["t"] >= desde})
    if modelo:
        todas = [p for p in todas if p["modelo"] == modelo]
    ps, antes = [p for p in todas if p["t"] >= desde], [p for p in todas if p["t"] < desde]
    por_dia, por_modelo, finales = {}, {}, {}
    calor = [[0] * 24 for _ in range(7)]
    if ps:                               # los días sin uso también cuentan: sin ellos el eje engañaría
        dia, hoy = datetime.fromtimestamp(ps[0]["t"]).date(), datetime.now().date()
        while dia <= hoy:
            por_dia[dia.isoformat()] = {"peticiones": 0, "leidos": 0, "reutilizados": 0, "generados": 0, "horas": 0.0}
            dia += timedelta(days=1)
    for p in ps:
        t = time.localtime(p["t"])
        d = por_dia.setdefault(time.strftime("%Y-%m-%d", t), {"peticiones": 0, "leidos": 0, "reutilizados": 0, "generados": 0, "horas": 0.0})
        d["peticiones"] += 1
        d["leidos"] += p["prompt"] - p["reutilizados"]
        d["reutilizados"] += p["reutilizados"]
        d["generados"] += p["generados"]
        d["horas"] += p["total_s"] / 3600
        calor[t.tm_wday][t.tm_hour] += 1
        por_modelo.setdefault(p["modelo"], []).append(p)
        finales[p["fin"] or "?"] = finales.get(p["fin"] or "?", 0) + 1
    equipo, kwh, lecturas = _equipo(desde)
    return {
        "desde": desde, "modelos_vistos": vistos, "total": _sumas(ps), "anterior": _sumas(antes) if dias > 0 and antes else None,
        "velocidad": _velocidades(ps),
        "histogramas": {"tok_s": histograma([p["tok_s"] for p in ps if p["generados"] >= 16]),
                        "ttft_s": histograma([p["ttft_ms"] / 1000 for p in ps])},
        "por_dia": [dict(d, dia=k) for k, d in sorted(por_dia.items())], "calor": calor,
        "finales": [{"fin": k, "n": n} for k, n in sorted(finales.items(), key=lambda x: -x[1])],
        "modelos": sorted(({"modelo": m, **_sumas(x), **{k: v.get("p50") for k, v in _velocidades(x).items()}}
                           for m, x in por_modelo.items()), key=lambda x: -x["peticiones"]),
        "puntos": [{k: p[k] for k in ("t", "modelo", "prompt", "reutilizados", "generados", "tok_s", "prefill_tok_s", "ttft_ms", "total_s")}
                   for p in ps[-600:]],
        "usos": estadisticas.resumen(dias)["usos"], "equipo": equipo, "kwh": kwh, "lecturas": lecturas,
    }


_pasos_vistos: dict = {}                 # id -> (mtime, herramientas): un encargo terminado no cambia


def agentes(dias: int = 30) -> dict:
    """Trabajo del agente local: encargos, resultado, duración, tokens y herramientas que usa."""
    desde, lista, herramientas = time.time() - dias * 86400 if dias > 0 else 0.0, [], {}
    for d in sorted((x for x in AGENTES.iterdir() if x.is_dir()), reverse=True)[:400] if AGENTES.is_dir() else []:
        try:
            e = json.loads((d / "estado.json").read_text(encoding="utf-8"))
            inicio = time.mktime(time.strptime(e["inicio"], "%Y-%m-%d %H:%M:%S"))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if inicio < desde:
            continue
        try:
            fin = time.mktime(time.strptime(e.get("fin") or "", "%Y-%m-%d %H:%M:%S"))
        except (ValueError, TypeError):
            fin = None
        usadas: dict = {}
        f = d / "pasos.jsonl"
        try:
            marca = f.stat().st_mtime
            if _pasos_vistos.get(d.name, (0,))[0] == marca:
                usadas = _pasos_vistos[d.name][1]
            else:
                for linea in f.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        p = json.loads(linea)
                    except ValueError:       # última línea a medio escribir
                        continue
                    if p.get("tipo") == "herramienta":
                        u = usadas.setdefault(str(p.get("nombre") or "(sin nombre)"), [0, 0])
                        u[0] += 1
                        u[1] += p.get("ok") is False
                _pasos_vistos[d.name] = (marca, usadas)
        except OSError:
            pass
        for n, (v, fallos) in usadas.items():
            h = herramientas.setdefault(n, [0, 0])
            h[0] += v
            h[1] += fallos
        lista.append({"id": e.get("id", d.name), "t": inicio, "segundos": max(fin - inicio, 0) if fin else None, "estado": e.get("estado"),
                      "modo": e.get("modo"), "pasos": e.get("paso") or 0, "entrada": e.get("tokens_entrada") or 0,
                      "salida": e.get("tokens_salida") or 0, "tarea": str(e.get("tarea") or "")[:120]})
    estados: dict = {}
    for a in lista:
        estados[a["estado"]] = estados.get(a["estado"], 0) + 1
    return {"encargos": lista[::-1], "estados": [{"estado": k, "n": n} for k, n in sorted(estados.items(), key=lambda x: -x[1])],
            "herramientas": [{"nombre": k, "veces": v, "fallos": f} for k, (v, f) in sorted(herramientas.items(), key=lambda x: -x[1][0])]}


def csv_texto(tabla: str) -> str:
    if tabla == "usos":
        return estadisticas.csv_texto("usos")
    if tabla == "peticiones":
        filas = peticiones()
        cols = list(filas[0]) if filas else ["t", "modelo", "prompt", "generados"]
        filas = [[f.get(c, "") for c in cols] for f in filas]
    elif tabla == "equipo":
        with _base() as con:
            cur = con.execute("SELECT * FROM equipo ORDER BY t")
            cols, filas = [d[0] for d in cur.description], cur.fetchall()
    else:
        raise ValueError(f"tabla desconocida: {tabla!r}")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(cols)
    w.writerows(filas)
    return buf.getvalue()
