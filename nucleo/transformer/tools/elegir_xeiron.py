# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Menu de seleccion de un .xeiron de una carpeta (lo usan los lanzadores de inferencia).

Uso: elegir_xeiron.py <carpeta> <fichero_de_salida> [variante]
`variante` puede ser A5-L o el nombre completo; sin ella se muestra el menu. La ruta elegida
se escribe en <fichero_de_salida>.
"""
import re
import sys
from pathlib import Path


def orden(p):
    m = re.search(r"-A(\d+)-([SL])$", p.stem)
    return (0, int(m.group(1)), "SL".index(m.group(2)), p.name) if m else (1, 0, 0, p.name)


def main():
    carpeta, salida = Path(sys.argv[1]), sys.argv[2]
    variante = sys.argv[3] if len(sys.argv) > 3 else ""
    modelos = sorted(carpeta.glob("*.xeiron"), key=orden)
    if not modelos:
        print(f"[ERROR] No hay ningun .xeiron en {carpeta}")
        return 1
    if variante:
        v = variante.lower().removesuffix(".xeiron")
        hallados = [p for p in modelos if p.stem.lower() == v or p.stem.lower().endswith("-" + v)]
        if len(hallados) != 1:
            print(f"[ERROR] No existe la variante '{variante}'. Disponibles: " + ", ".join(p.stem for p in modelos))
            return 1
        elegido = hallados[0]
    else:
        print(f"\nModelos .xeiron en {carpeta.name}:\n")
        ancho = max(len(p.stem) for p in modelos)
        for i, p in enumerate(modelos, 1):
            print(f"  {i:>2}) {p.stem:<{ancho}}  {p.stat().st_size / 1e9:5.1f} GB")
        while True:
            try:
                r = input("\nElige un numero (Intro para salir): ").strip()
            except (EOFError, KeyboardInterrupt):
                return 1
            if not r:
                return 1
            if r.isdigit() and 1 <= int(r) <= len(modelos):
                elegido = modelos[int(r) - 1]
                break
            print(f"Escribe un numero entre 1 y {len(modelos)}.")
    Path(salida).write_text(str(elegido) + "\n", encoding="oem" if sys.platform == "win32" else "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
