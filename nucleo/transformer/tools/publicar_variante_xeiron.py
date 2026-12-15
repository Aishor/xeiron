# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Mueve un .xeiron recien forjado a <destino>/<Modelo>-<variante>.xeiron, con la variante leida de su TOC.
No sobrescribe. Falla si la variante no es la esperada."""
import argparse
import json
import shutil
import sys
from pathlib import Path

from nucleo.common.reader import XeironReader

ap = argparse.ArgumentParser()
ap.add_argument("--xeiron", required=True)
ap.add_argument("--destino", required=True)
ap.add_argument("--modelo", required=True)
ap.add_argument("--esperada", required=True)
ap.add_argument("--ppl-json", default=None)
a = ap.parse_args()

r = XeironReader(a.xeiron, verify_sha256=True)
q = dict(r.cuantizacion)
r.close()
del r
var, bpw = q["variante"], q["bpw_medio"]
gb = Path(a.xeiron).stat().st_size / 1e9
ppl = json.loads(Path(a.ppl_json).read_text(encoding="utf-8"))["ppl"] if a.ppl_json else None
print(f"[*] variante {var} | {bpw} bpw | {gb:.3f} GB | PPL {ppl}")
if var != a.esperada:
    sys.exit(f"[ERROR] se esperaba {a.esperada} y ha salido {var}: no se mueve ({a.xeiron})")
dest = Path(a.destino) / f"{a.modelo}-{var}.xeiron"
if dest.exists():
    sys.exit(f"[ERROR] ya existe {dest}: no se sobrescribe")
shutil.move(a.xeiron, dest)
print(f"[OK] {dest}")
