# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
xeiron.py
===============================================================================
XEIRON: herramientas del contenedor .xeiron 1.0.0 (formatos previos v3.0/v3.1: XEIRON_formato_v3.1.md)

  info       <fichero>                                  version, alineacion, integridad, firma, modelo, cuantizacion,
                                                         autoria, procedencia y config embebida (completo)
  migrar     <entrada> <salida> --receta vN [...]       v3.0/v3.1/1.x -> 1.0.0: realinea cada tensor a 4096, SHA que cubre el
                                                         TOC, embebe config/tokenizer (recursivo), rellena modelo/cuantizacion/
                                                         autoria y anota la procedencia. Sin --receta (ni receta previa en el
                                                         fichero) FALLA: no se inventa. Copia por streaming; NUNCA sobrescribe
                                                         la entrada; verifica al final que todos los tensores son identicos.
                                                         El indice cambia: cualquier firma anterior deja de ser valida.
  verificar  <fichero> [--clave-publica HEX]            hash completo + firma (y que la firma sea de esa clave)
===============================================================================
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from nucleo.common.xeiron_formato import (CABECERA_V31, CAMPOS_AUTORIA, alinear, construir_indice,  # noqa: E402
                                         empaquetar_cabecera, leer_cabecera)

SUFIJOS_CONFIG = (".json", ".txt", ".jinja", ".py")
EXCLUIR = ("safetensors.index.json",)
MAX_FICHERO = 64 * 1024 * 1024


def recoger_config(directorio: Path) -> dict:
    """{ruta relativa con '/': texto} de los ficheros de configuracion/tokenizer de un modelo (recursivo; sin pesos)."""
    out = {}
    for p in sorted(directorio.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in SUFIJOS_CONFIG or any(p.name.endswith(e) for e in EXCLUIR):
            continue
        if p.stat().st_size > MAX_FICHERO or any(part.startswith(".") for part in p.relative_to(directorio).parts):
            continue
        try:
            out[p.relative_to(directorio).as_posix()] = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            print(f"  [aviso] {p} no es UTF-8: no se embebe")
    return out


def leer_ficha(ruta: str) -> dict:
    """Ficha de publicacion (.json). Las claves que empiezan por '_' y los valores vacios
    se ignoran. modelo.fuente.licencia_fichero (relativo a la ficha) se lee y se guarda como modelo.fuente.licencia_texto."""
    ruta = Path(ruta)

    def _limpio(x):
        if isinstance(x, dict):
            return {k: _limpio(v) for k, v in x.items() if not k.startswith("_") and v not in ("", None, [], {})}
        return x

    ficha = _limpio(json.loads(ruta.read_text(encoding="utf-8")))
    fuente = ficha.get("modelo", {}).get("fuente", {})
    fichero = fuente.pop("licencia_fichero", None)
    if fichero:
        fuente["licencia_texto"] = (ruta.parent / fichero).read_text(encoding="utf-8")
    else:
        print("  [aviso] la ficha no trae licencia_fichero: el texto de la licencia base NO se incrusta")
    return ficha


def hashear_fuente(fuente: list, directorio: Path, revision: str = None) -> list:
    """Anade el SHA-256 a cada fichero de procedencia.fuente. Aborta si falta, si el tamano no coincide o, cuando la descarga
    de HuggingFace dejo su .metadata (revision y etag = SHA-256 en LFS), si el hash o la revision no cuadran."""
    salida = []
    for f in fuente:
        p = directorio / f["fichero"]
        if not p.is_file() or p.stat().st_size != f["bytes"]:
            sys.exit(f"[ERROR] {p}: no existe o no tiene los {f['bytes']} bytes con los que se forjo")
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for trozo in iter(lambda: fh.read(64 * 1024 * 1024), b""):
                h.update(trozo)
        digest = h.hexdigest()
        meta = directorio.parent / ".cache" / "huggingface" / "download" / directorio.name / (f["fichero"] + ".metadata")
        if meta.is_file():
            rev_hf, etag = meta.read_text(encoding="utf-8").split()[:2]
            if len(etag) == 64 and etag != digest:
                sys.exit(f"[ERROR] {p.name}: el SHA-256 no coincide con el de la descarga de HuggingFace")
            if revision and rev_hf != revision:
                sys.exit(f"[ERROR] {p.name}: la revision descargada es {rev_hf}, la ficha dice {revision}")
        salida.append({**f, "sha256": digest})
        print(f"  origen {p.name}: {digest[:16]}...{' (= HuggingFace)' if meta.is_file() else ''}")
    return salida


def info(ruta: str) -> None:
    from nucleo.common.reader import XeironReader
    from nucleo.common.xeiron_formato import required_features
    r = XeironReader(ruta)
    toc = r._toc
    desal = sum(1 for e in toc["entries"].values() if (r._data_base_offset + e["offset"]) % 4096)
    print(f"{Path(ruta).name}: v{r.version} | {len(toc['entries'])} tensores | datos en byte {r._data_base_offset} "
          f"(mod 4096 = {r._data_base_offset % 4096}) | tensores sin alinear: {desal}")
    print(f"  capacidades: {required_features(toc) or '(no declaradas: v3.0)'}")
    for nombre, bloque in (("modelo", r.modelo), ("cuantizacion", r.cuantizacion), ("autoria", r.autoria),
                           ("procedencia", r.procedencia)):
        texto = (bloque.get("fuente") or {}).get("licencia_texto") if nombre == "modelo" else None
        if texto:
            bloque = {**bloque, "fuente": {**bloque["fuente"], "licencia_texto": f"({len(texto)} caracteres incrustados)"}}
        print(f"  {nombre}: {json.dumps(bloque, ensure_ascii=False, indent=2) if bloque else '(vacio)'}")
    bf16 = r.tensores_bf16()
    print(f"  tensores bf16 ({len(bf16)}): {bf16}")
    print(f"  config embebida: {sorted(r.config_embebida())}")
    print(f"  firma: {r.firma()}")
    r.close()


def migrar(entrada: str, salida: str, config_dir: str = None, nota: str = None, receta: str = None,
           modelo: dict = None, autoria: dict = None, ficha: str = None, fuente_dir: str = None) -> None:
    ent, sal = Path(entrada).resolve(), Path(salida).resolve()
    if ent == sal:
        sys.exit("[ERROR] la salida no puede ser la entrada (nunca se sobrescribe el original)")
    with open(ent, "rb") as f:
        cab = leer_cabecera(f)
        toc = cab.toc
        entries = toc["entries"]
        datos_ficha = leer_ficha(ficha) if ficha else {}
        mod_ficha = datos_ficha.get("modelo", {})
        nombre_previo = (toc.get("modelo") or {}).get("nombre")
        if nombre_previo and mod_ficha.get("nombre") and nombre_previo != mod_ficha["nombre"]:
            sys.exit(f"[ERROR] la ficha es de {mod_ficha['nombre']} y el fichero es de {nombre_previo}")
        cuant = dict(toc.get("cuantizacion") or {})
        if receta:
            cuant["receta"] = receta
        if not cuant.get("receta") or cuant["receta"] == "desconocida":
            sys.exit("[ERROR] falta la receta (--receta v2/v4...): la migracion no la inventa.")
        # nuevo payload: cada tensor alineado a 4096; act_scale conserva su posicion relativa dentro del tramo del tensor
        nuevas, cur, plan = {}, 0, []
        for k, e in entries.items():
            cur = alinear(cur)
            d = dict(e)
            d["offset"] = cur
            if e.get("act_scale_offset") is not None:
                d["act_scale_offset"] = cur + (e["act_scale_offset"] - e["offset"])
            plan.append((k, cab.data_offset + e["offset"], e["length"], cur))
            nuevas[k] = d
            cur += e["length"]
        total = cur
        # hash del payload nuevo (con relleno) en una pasada previa: el TOC tiene que llevarlo antes de escribirse
        h = hashlib.sha256()
        pos = 0
        for k, src, n, dst in plan:
            if dst > pos:
                h.update(b"\x00" * (dst - pos))
            f.seek(src)
            resto = n
            while resto:
                t = f.read(min(resto, 32 * 1024 * 1024))
                h.update(t)
                resto -= len(t)
            pos = dst + n
        arch = dict(toc.get("arch") or {})
        if config_dir:
            cfg = recoger_config(Path(config_dir))
            custom = dict(arch.get("custom") or {})
            custom["config_files"] = {**custom.get("config_files", {}), **cfg}
            arch["custom"] = custom
            print(f"  config embebida: {len(cfg)} ficheros de {config_dir}")
        mod = dict(toc.get("modelo") or {})
        for origen in (mod_ficha, modelo or {}):        # los argumentos mandan sobre la ficha
            for k, v in origen.items():
                if k == "fuente":
                    mod["fuente"] = {**mod.get("fuente", {}), **{a: b for a, b in v.items() if b}}
                elif v:
                    mod[k] = v
        aut = dict(toc.get("autoria") or {})
        aut.update(datos_ficha.get("autoria", {}))
        aut.update({k: v for k, v in (autoria or {}).items() if v})
        proc = dict(toc.get("procedencia") or {})
        proc.update(datos_ficha.get("procedencia", {}))
        if fuente_dir and proc.get("fuente"):
            proc["fuente"] = hashear_fuente(proc["fuente"], Path(fuente_dir), mod.get("fuente", {}).get("revision"))
        proc.setdefault("migraciones", []).append({
            "desde": f"v{cab.version} {ent.name} (sha256 {cab.sha256[:16]})",
            "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
            **({"nota": nota} if nota else {})})
        nuevo_toc = construir_indice(nuevas, h.hexdigest(), total, arch_metadata=toc.get("metadata"), arch=arch,
                                     procedencia=proc, modelo=mod, cuantizacion=cuant, autoria=aut)
        toc_bytes = json.dumps(nuevo_toc, indent=1, ensure_ascii=False).encode("utf-8")
        data_offset = alinear(CABECERA_V31 + len(toc_bytes))
        tmp = sal.with_name(sal.name + ".tmp")
        with open(tmp, "wb", buffering=16 * 1024 * 1024) as o:
            o.write(empaquetar_cabecera(len(toc_bytes), data_offset, hashlib.sha256(toc_bytes).hexdigest()))
            o.write(toc_bytes)
            o.write(b"\x00" * (data_offset - CABECERA_V31 - len(toc_bytes)))
            pos = 0
            for k, src, n, dst in plan:
                if dst > pos:
                    o.write(b"\x00" * (dst - pos))
                f.seek(src)
                resto = n
                while resto:
                    t = f.read(min(resto, 32 * 1024 * 1024))
                    o.write(t)
                    resto -= len(t)
                pos = dst + n
    # verificacion: integridad completa y cada tensor identico byte a byte al original
    from nucleo.common.reader import XeironReader
    os.environ["XEIRON_FORZAR_SHA"] = "1"
    nuevo = XeironReader(str(tmp), verify_sha256=True)
    with open(ent, "rb") as f:
        for k, src, n, dst in plan:
            f.seek(src)
            nuevo._file.seek(nuevo._data_base_offset + dst)
            if f.read(n) != nuevo._file.read(n):
                nuevo.close()
                tmp.unlink()
                sys.exit(f"[ERROR] el tensor {k} no coincide tras migrar: abortado, el original queda intacto")
    variante = nuevo.cuantizacion.get("variante")
    nuevo.close()
    for sello in (tmp.with_name(tmp.name + ".sha_ok"),):
        if sello.exists():
            sello.unlink()
    os.replace(tmp, sal)
    print(f"[OK] {sal.name}: v{nuevo.version}, variante {variante}, {len(plan)} tensores verificados byte a byte, "
          f"datos en byte {data_offset}. Sin firmar.")


def verificar(ruta: str, clave_hex: str = None) -> int:
    from nucleo.common.reader import XeironReader
    os.environ["XEIRON_FORZAR_SHA"] = "1"
    try:
        r = XeironReader(ruta, verify_sha256=True)
    except ValueError as e:
        print(f"[FALLO] {e}")
        return 1
    fi = r.firma()
    cubierto = r._cab.indice_cubierto
    r.close()
    print(f"[OK] integridad completa (v{r.version}{': TOC + datos' if cubierto else ': solo datos'})")
    if not fi["firmado"]:
        print("[--] sin firma")
        return 0 if not clave_hex else 1
    if not fi["valida"]:
        print("[FALLO] firma NO valida")
        return 1
    if clave_hex and fi["clave_publica_hex"] != clave_hex.lower():
        print(f"[FALLO] firma valida pero de OTRA clave ({fi['clave_publica_hex']})")
        return 1
    print(f"[OK] firma valida de {fi['clave_publica_hex']}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("info"); a.add_argument("fichero")
    a = sub.add_parser("migrar"); a.add_argument("entrada"); a.add_argument("salida")
    a.add_argument("--config-dir", default=None); a.add_argument("--nota-migracion", default=None)
    a.add_argument("--receta", default=None)
    a.add_argument("--ficha", default=None, help="ficha de publicacion .json")
    a.add_argument("--fuente-dir", default=None, help="carpeta transformer del modelo base: anade el SHA-256 del origen")
    for c in ("modelo-nombre", "arquitectura", "fuente-repo", "fuente-revision", "licencia-base"):
        a.add_argument(f"--{c}", default=None)
    for c in CAMPOS_AUTORIA:
        a.add_argument(f"--{c.replace('_', '-')}", dest=c, default=None, action="append" if c == "url" else "store")
    a = sub.add_parser("verificar"); a.add_argument("fichero"); a.add_argument("--clave-publica", default=None)
    x = ap.parse_args()
    if x.cmd == "info":
        info(x.fichero)
    elif x.cmd == "migrar":
        modelo = {"nombre": x.modelo_nombre, "arquitectura": x.arquitectura,
                  "fuente": {"repo": x.fuente_repo, "revision": x.fuente_revision, "licencia": x.licencia_base}}
        autoria = {c: getattr(x, c) for c in CAMPOS_AUTORIA}
        migrar(x.entrada, x.salida, x.config_dir, x.nota_migracion, x.receta, modelo, autoria, x.ficha, x.fuente_dir)
    else:
        sys.exit(verificar(x.fichero, x.clave_publica))


if __name__ == "__main__":
    main()
