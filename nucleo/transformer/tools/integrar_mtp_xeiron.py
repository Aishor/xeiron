# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Integra la capa MTP (.xeiron de forjar_mtp_xeiron.py) en el .xeiron del cuerpo del modelo, sin recuantizar nada: copia los
bytes de cada tensor tal cual y verifica despues que cada uno es identico al de su origen. Las claves MTP empiezan por "mtp.".
Con --tipo vision integra la torre de vision (claves "visual.*", forjada desde extraer_qwen_vision.py) y guarda en
cuantizacion.vision_integrada la configuracion que hace falta para usarla (--base-vision: directorio con config.json y preprocessor_config.json).
Con --tipo dflash integra el borrador DFlash-2 de Muse: sus claves llegan SIN prefijo y se escriben como "dflash." + clave,
y en cuantizacion.dflash_integrada se guarda el config.json embebido del borrador.
Uso: python integrar_mtp_xeiron.py cuerpo.xeiron mtp.xeiron salida.xeiron [--receta NOMBRE]
     python integrar_mtp_xeiron.py cuerpo.xeiron vision.xeiron salida.xeiron --tipo vision --base-vision DIR
     python integrar_mtp_xeiron.py cuerpo.xeiron dflash.xeiron salida.xeiron --tipo dflash"""
import sys, argparse, hashlib, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from nucleo.common.reader import XeironReader
from nucleo.common.writer import XeironWriter


def _bytes(r: XeironReader, k: str) -> bytes:
    e = r.get_entry(k)
    r._file.seek(r._data_base_offset + e.offset)
    b = r._file.read(e.length)
    if len(b) != e.length:
        raise RuntimeError(f"{r.path.name}: tensor {k} truncado")
    return b


PREFIJOS = {"mtp": "mtp.", "vision": "visual.", "dflash": "dflash."}


def _config_vision(base: str) -> dict:
    c = json.loads((Path(base) / "config.json").read_text(encoding="utf-8"))
    if c.get("model_type") == "muse_glimmer":           # vision_muse.py: el runtime necesita la config entera y su preprocesador
        p = json.loads((Path(base) / "processor_config.json").read_text(encoding="utf-8"))
        return {"familia": "muse_glimmer", "config": c, "preprocesador": p["image_processor"]}
    return {"vision_config": c["vision_config"], "preprocesador": json.loads((Path(base) / "preprocessor_config.json").read_text(encoding="utf-8")),
            **{k: c[k] for k in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")}}


def _config_dflash(rm: XeironReader) -> dict:
    """config.json embebido del borrador, como diccionario (misma lectura que BorradorDFlash.__init__ en decode_dflash_muse.py)."""
    c = rm.config_embebida
    c = c() if callable(c) else c
    c = json.loads(c) if isinstance(c, (str, bytes)) else c
    if isinstance(c, dict) and "config.json" in c:
        c = c["config.json"]
    c = json.loads(c) if isinstance(c, (str, bytes)) else c
    if not isinstance(c, dict):
        raise ValueError("el borrador dflash no trae un config.json embebido legible")
    return c


def integrar(cuerpo: str, mtp: str, salida: str, receta: str = None, tipo: str = "mtp", base_vision: str = None) -> None:
    prefijo = PREFIJOS[tipo]
    destino = Path(salida)
    if destino.exists() or destino.resolve() in (Path(cuerpo).resolve(), Path(mtp).resolve()):
        raise FileExistsError(f"{destino} ya existe: no se sobrescribe")
    rc, rm = XeironReader(cuerpo, verify_sha256=True), XeironReader(mtp, verify_sha256=True)
    if any(k.startswith(prefijo) for k in rc.keys()):
        raise ValueError(f"el cuerpo ya lleva tensores {prefijo}*")
    if tipo == "dflash":
        if not rm.keys() or any(k.startswith(prefijo) for k in rm.keys()):
            raise ValueError("el borrador dflash debe tener claves SIN prefijo 'dflash.'")
        extra = {"config": _config_dflash(rm)}
    else:
        if not rm.keys() or not all(k.startswith(prefijo) for k in rm.keys()):
            raise ValueError(f"el fichero a integrar debe tener solo claves '{prefijo}*'")
        extra = _config_vision(base_vision) if tipo == "vision" else {}
    w = XeironWriter(str(destino))
    if not w.v31:
        raise RuntimeError("XEIRON_ESCRIBIR_V30=1 no esta soportado al integrar")
    huellas = {}
    for r in (rc, rm):
        for k in r.keys():
            info = dict(r._toc["entries"][k])
            b = _bytes(r, k)
            w._alinear_payload()
            if info.get("act_scale_offset") is not None:
                info["act_scale_offset"] += w.current_offset - info["offset"]
            info["offset"] = w.current_offset
            w._payload_file.write(b)
            w._sha256.update(b)
            w.current_offset += len(b)
            clave = prefijo + k if (r is rm and tipo == "dflash") else k
            w.entries[clave] = info
            huellas[clave] = hashlib.sha256(b).digest()
    cuant = {k: v for k, v in rc.cuantizacion.items() if k not in ("bpw_medio", "variante")}
    if receta:
        cuant["receta"] = receta
    cuant[f"{tipo}_integrada"] = {**extra, "receta": rm.cuantizacion.get("receta"), "fichero_origen": Path(mtp).name, "sha256_indice_origen": rm.fingerprint(),
                              "bits": sorted({rm.get_entry(k).bits for k in rm.keys() if rm.get_entry(k).quant_fmt != "passthrough"})}
    w.save(arch=rc.arch_metadata or None, procedencia=rc.procedencia or None, modelo=rc.modelo or None,
           cuantizacion=cuant, autoria=rc.autoria or None)
    rc.close(); rm.close()
    rs = XeironReader(str(destino), verify_sha256=True)
    malos = [k for k, h in huellas.items() if hashlib.sha256(_bytes(rs, k)).digest() != h]
    if malos or set(rs.keys()) != set(huellas):
        raise RuntimeError(f"verificacion FALLIDA: {len(malos)} tensores distintos, p. ej. {malos[:3]}")
    rs.close()
    print(f"[OK] {destino.name}: {len(huellas)} tensores identicos a su origen, {destino.stat().st_size / 1e9:.3f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cuerpo"); ap.add_argument("mtp"); ap.add_argument("salida")
    ap.add_argument("--receta", default=None)
    ap.add_argument("--tipo", choices=sorted(PREFIJOS), default="mtp")
    ap.add_argument("--base-vision", default=None)
    a = ap.parse_args()
    if a.tipo == "vision" and not a.base_vision:
        ap.error("--tipo vision necesita --base-vision")
    if a.tipo == "dflash" and a.base_vision:
        ap.error("--tipo dflash no admite --base-vision")
    integrar(a.cuerpo, a.mtp, a.salida, a.receta, a.tipo, a.base_vision)
