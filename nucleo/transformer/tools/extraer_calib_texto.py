# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
extraer_calib_texto.py
===================================================================
Genera el .txt de calibracion (una muestra por linea) que espera
las herramientas de calibracion de LLM, a partir de un dataset de conversaciones en
Parquet con un campo "messages_json" (formato usado por
r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation y similares).

Muestrea de forma estratificada por dominio (math/code/reasoning/instruction/
agent_tool/...) para que el texto de calibracion sea representativo de la
variedad real de uso, no solo del dominio mas frecuente en el primer shard.
Aplana cada conversacion (system+user+assistant) en una sola linea de texto
plano -- no hace falta el JSON de roles para medir activaciones, solo texto
real que el modelo procesaria en produccion.

Uso:
    python extraer_calib_texto.py \
        --parquet-glob "models-work/qwen3.8-max-glm5.2-kimi-k3-distillation/data/canonical/train-*-of-00006.parquet" \
        --out "models-work/Setup_files/calib_texto_qwen3.8_27b.txt" \
        --n-muestras 200
"""
from __future__ import annotations

import sys
import json
import glob
import random
import argparse
from pathlib import Path

import pandas as pd


def aplanar_mensajes(messages_json: str) -> str:
    """Convierte la lista de turnos (system/user/assistant) en una sola linea
    de texto plano, en el orden real de la conversacion."""
    try:
        msgs = json.loads(messages_json)
    except Exception:
        return ""
    partes = []
    for m in msgs:
        contenido = (m.get("content") or "").strip()
        if contenido:
            partes.append(contenido)
    texto = " ".join(partes)
    # una sola linea: el formato de calibracion es 1 muestra/linea
    return " ".join(texto.split())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet-glob", type=str, required=True,
                     help="Patron glob de los .parquet de origen (config 'canonical', no pre-tokenizada)")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--n-muestras", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-chars", type=int, default=20, help="Descartar muestras mas cortas que esto")
    ap.add_argument("--max-chars", type=int, default=8000, help="Truncar muestras mas largas que esto")
    args = ap.parse_args()

    archivos = sorted(glob.glob(args.parquet_glob))
    if not archivos:
        raise RuntimeError(f"Ningun fichero encontrado con el patron: {args.parquet_glob}")
    print(f"[*] {len(archivos)} shards de origen")

    marcos = []
    for f in archivos:
        df = pd.read_parquet(f, columns=["messages_json", "domain"])
        marcos.append(df)
    df = pd.concat(marcos, ignore_index=True)
    print(f"[*] {len(df)} filas totales cargadas")

    dominios = df["domain"].value_counts()
    print("[*] Distribucion de dominios disponibles:")
    for dom, n in dominios.items():
        print(f"      {dom:<24}{n}")

    # Muestreo estratificado: reparto proporcional a la presencia de cada
    # dominio, con un minimo de 1 muestra por dominio si hay --n-muestras
    # suficiente margen.
    rng = random.Random(args.seed)
    n_dominios = len(dominios)
    cuota_base = max(1, args.n_muestras // max(n_dominios, 1))

    seleccion = []
    for dom, grupo in df.groupby("domain"):
        n = min(cuota_base, len(grupo))
        idx = grupo.index.tolist()
        rng.shuffle(idx)
        seleccion.extend(idx[:n])

    rng.shuffle(seleccion)
    seleccion = seleccion[:args.n_muestras]
    print(f"[*] {len(seleccion)} muestras seleccionadas (estratificado por dominio)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_escritas = 0
    n_descartadas = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for idx in seleccion:
            texto = aplanar_mensajes(df.loc[idx, "messages_json"])
            if len(texto) < args.min_chars:
                n_descartadas += 1
                continue
            if len(texto) > args.max_chars:
                texto = texto[:args.max_chars]
            fh.write(texto + "\n")
            n_escritas += 1

    print(f"[OK] {n_escritas} muestras escritas en {out_path} ({n_descartadas} descartadas por ser demasiado cortas)")


if __name__ == "__main__":
    main()
