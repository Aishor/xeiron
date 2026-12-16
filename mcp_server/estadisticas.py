# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Estadísticas de uso del servidor MCP, guardadas en SQLite.

Solo usa la librería estándar. La base de datos vive en
<raiz>/logs/panel/estadisticas.db, salvo que la variable de entorno
XEIRON_ESTADISTICAS apunte a otro fichero (o a "off" para desactivar
las escrituras).
"""

from __future__ import annotations

import contextlib
import csv
import io
import os
import sqlite3
import time
from pathlib import Path

raiz_del_proyecto = Path(__file__).resolve().parent.parent
_PEDIDO = os.environ.get("XEIRON_ESTADISTICAS")
FICHERO = Path(_PEDIDO if _PEDIDO and _PEDIDO != "off" else raiz_del_proyecto / "logs" / "panel" / "estadisticas.db")
ORIGEN = "mcp"

_SQL_USOS = (
    "CREATE TABLE IF NOT EXISTS usos ("
    "t REAL, origen TEXT, accion TEXT, ok INTEGER, ms REAL, modelo TEXT)"
)
_SQL_PETICIONES = (
    "CREATE TABLE IF NOT EXISTS peticiones ("
    "t REAL, modelo TEXT, prompt INTEGER, reutilizados INTEGER, "
    "generados INTEGER, tok_s REAL, ttft_ms REAL, total_s REAL, fin TEXT, "
    "UNIQUE(t, modelo, prompt, generados))"
)


def _apagado() -> bool:
    """True si las estadísticas están desactivadas por entorno."""
    return os.environ.get("XEIRON_ESTADISTICAS") == "off"


def _conectar() -> sqlite3.Connection:
    """Abre la BD, creando la carpeta y las tablas si no existen.

    El llamador debe cerrar siempre la conexión con contextlib.closing
    y confirmar las escrituras con commit.
    """
    FICHERO.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(FICHERO), timeout=5)
    con.execute(_SQL_USOS)
    con.execute(_SQL_PETICIONES)
    con.commit()
    return con


def registrar(
    accion: str,
    ok: bool = True,
    ms: float = 0.0,
    modelo: str = "",
    t: float | None = None,
) -> None:
    """Añade un uso a la tabla usos (con ORIGEN). Nunca lanza excepciones."""
    if _apagado():
        return
    try:
        with contextlib.closing(_conectar()) as con:
            con.execute(
                "INSERT INTO usos (t, origen, accion, ok, ms, modelo) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    t if t is not None else time.time(),
                    ORIGEN,
                    accion,
                    1 if ok else 0,
                    ms,
                    modelo,
                ),
            )
            con.commit()
    except (sqlite3.Error, OSError):
        pass


def guardar_peticiones(sesiones: list) -> int:
    """Guarda sesiones en peticiones (INSERT OR IGNORE).

    Cada sesión es un dict con claves t, model_id, prompt_tokens,
    reused_tokens, generated_tokens, tok_per_sec, ttft_ms, total_time_s
    y finish_reason (pueden faltar). Devuelve cuántas filas nuevas se
    insertaron; 0 si está apagado o si falla.
    """
    if _apagado():
        return 0
    try:
        with contextlib.closing(_conectar()) as con:
            nuevas = 0
            for s in sesiones:
                if not isinstance(s, dict) or "t" not in s:
                    continue
                antes = con.total_changes
                con.execute(
                    "INSERT OR IGNORE INTO peticiones "
                    "(t, modelo, prompt, reutilizados, generados, "
                    "tok_s, ttft_ms, total_s, fin) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        s["t"],
                        s.get("model_id", ""),
                        s.get("prompt_tokens", 0),
                        s.get("reused_tokens", 0),
                        s.get("generated_tokens", 0),
                        s.get("tok_per_sec", 0.0),
                        s.get("ttft_ms", 0.0),
                        s.get("total_time_s", 0.0),
                        s.get("finish_reason", ""),
                    ),
                )
                nuevas += con.total_changes - antes
            con.commit()
            return nuevas
    except (sqlite3.Error, OSError):
        return 0


def resumen(dias: int = 30) -> dict:
    """Resumen de los últimos `dias` días (dias<=0: todo el histórico)."""
    try:
        with contextlib.closing(_conectar()) as con:
            desde = time.time() - dias * 86400 if dias > 0 else 0.0
            # Desplazamiento a hora local para agrupar por día.
            off = time.localtime().tm_gmtoff

            usos = [
                {
                    "accion": a,
                    "origen": o,
                    "veces": v,
                    "errores": e,
                    "ms_medio": m,
                    "ultima": u,
                }
                for a, o, v, e, m, u in con.execute(
                    "SELECT accion, origen, COUNT(*), "
                    "COALESCE(SUM(1 - ok), 0), COALESCE(AVG(ms), 0.0), MAX(t) "
                    "FROM usos WHERE t >= ? "
                    "GROUP BY accion, origen ORDER BY COUNT(*) DESC",
                    (desde,),
                )
            ]

            modelos = [
                {
                    "modelo": m,
                    "peticiones": p,
                    "prompt": pr,
                    "reutilizados": ru,
                    "generados": ge,
                    "tok_s_medio": ts,
                }
                for m, p, pr, ru, ge, ts in con.execute(
                    "SELECT modelo, COUNT(*), COALESCE(SUM(prompt), 0), "
                    "COALESCE(SUM(reutilizados), 0), COALESCE(SUM(generados), 0), "
                    "COALESCE(AVG(tok_s), 0.0) "
                    "FROM peticiones WHERE t >= ? "
                    "GROUP BY modelo ORDER BY COUNT(*) DESC",
                    (desde,),
                )
            ]

            # Agrupación por día (hora local) de cada tabla, unidas después.
            por_dia: dict[str, dict] = {}
            for dia, n in con.execute(
                "SELECT strftime('%Y-%m-%d', t + ?, 'unixepoch'), COUNT(*) "
                "FROM usos WHERE t >= ? GROUP BY 1",
                (off, desde),
            ):
                por_dia.setdefault(dia, {"dia": dia, "usos": 0, "peticiones": 0, "generados": 0})
                por_dia[dia]["usos"] = n
            for dia, n, ge in con.execute(
                "SELECT strftime('%Y-%m-%d', t + ?, 'unixepoch'), COUNT(*), "
                "COALESCE(SUM(generados), 0) "
                "FROM peticiones WHERE t >= ? GROUP BY 1",
                (off, desde),
            ):
                por_dia.setdefault(dia, {"dia": dia, "usos": 0, "peticiones": 0, "generados": 0})
                por_dia[dia]["peticiones"] = n
                por_dia[dia]["generados"] = ge

            n_usos = con.execute(
                "SELECT COUNT(*) FROM usos WHERE t >= ?", (desde,)
            ).fetchone()[0]
            n_pet, tot_prompt, tot_gen = con.execute(
                "SELECT COUNT(*), COALESCE(SUM(prompt), 0), COALESCE(SUM(generados), 0) "
                "FROM peticiones WHERE t >= ?",
                (desde,),
            ).fetchone()

            return {
                "desde": desde,
                "usos": usos,
                "modelos": modelos,
                "por_dia": sorted(por_dia.values(), key=lambda d: d["dia"]),
                "total": {
                    "usos": n_usos,
                    "peticiones": n_pet,
                    "prompt": tot_prompt,
                    "generados": tot_gen,
                },
            }
    except (sqlite3.Error, OSError):
        return {
            "desde": 0.0,
            "usos": [],
            "modelos": [],
            "por_dia": [],
            "total": {"usos": 0, "peticiones": 0, "prompt": 0, "generados": 0},
        }


def csv_texto(tabla: str) -> str:
    """Devuelve la tabla "usos" o "peticiones" como CSV (con cabecera)."""
    if tabla not in ("usos", "peticiones"):
        raise ValueError(f"tabla desconocida: {tabla!r}")
    with contextlib.closing(_conectar()) as con:
        cur = con.execute(f"SELECT * FROM {tabla}")
        cols = [d[0] for d in cur.description]
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(cols)
        w.writerows(cur.fetchall())
        return buf.getvalue()
