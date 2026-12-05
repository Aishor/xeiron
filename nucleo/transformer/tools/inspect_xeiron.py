# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
inspect_xeiron.py — Inspector del formato XEIRON
=============================================
Muestra: cabecera global, sello SHA-256, metadatos de arquitectura,
lista de tensores con dimensiones y calidad de forjado de tensores en espacio XEIRON,
y conectores BRIDGE si existen.
"""
import sys
import argparse
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from nucleo.transformer import XeironReader, QuantFmt, Flags
    from nucleo.transformer.constants import TensorQuantFmt
except ImportError:
    from nucleo.transformer import XeironReader, QuantFmt, Flags
    from nucleo.transformer.constants import TensorQuantFmt


def print_sep(char="-", width=70):
    print(char * width)


def _fmt_bytes(n):
    for unidad in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.2f} {unidad}"
        n /= 1024
    return f"{n:.2f} TB"


def inspeccionar_safetensors_plano(path, mostrar_tensores):
    """
    Fallback para los .xeiron que produce compiler.py hoy: safetensors plano con
    claves sufijadas (.spins/.gravity/.center/.lut/.gamma/.meta), NO el binario XEIRON
    real (ver _Docs/xeiron_specification.md §3 -- el nombre .xeiron es solo la extension
    del archivo en este caso, no implica el contenedor binario con magic+TOC).
    """
    from safetensors import safe_open
    import os

    print()
    print("  [WARN] No es un binario XEIRON real (magic invalido). Inspeccionando como")
    print("         .safetensors plano (formato legacy que produce compiler.py hoy).")
    print()

    claves_por_capa = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for k in keys:
            if k.endswith((".spins", ".gravity", ".center", ".lut", ".gamma", ".meta", ".bias")):
                base, suf = k.rsplit(".", 1)
                claves_por_capa.setdefault(base, set()).add(suf)
            else:
                claves_por_capa.setdefault(k, set()).add("weight")

        rvq_layers = sorted(c for c, sufijos in claves_por_capa.items() if "spins" in sufijos)
        passthrough_layers = sorted(c for c, sufijos in claves_por_capa.items() if sufijos == {"weight"})

        print("  RESUMEN")
        print_sep()
        print(f"  Claves totales     : {len(keys)}")
        print(f"  Tamano archivo     : {_fmt_bytes(os.path.getsize(str(path)))}")
        print(f"  Capas RVQ          : {len(rvq_layers)}")
        print(f"  Capas passthrough  : {len(passthrough_layers)}")

        bits_counts = {}
        for base in rvq_layers:
            meta_key = f"{base}.meta"
            if meta_key in keys:
                meta = f.get_tensor(meta_key)
                bits = int(meta[3].item())
                bits_counts[bits] = bits_counts.get(bits, 0) + 1

        if bits_counts:
            print()
            print("  DISTRIBUCION DE BITS")
            print_sep()
            for bits, n in sorted(bits_counts.items()):
                print(f"  {bits}b: {n} capas")

        if mostrar_tensores:
            print()
            print("  LISTA DE CAPAS RVQ")
            print_sep()
            for base in rvq_layers:
                meta_key = f"{base}.meta"
                bits_str = "?"
                if meta_key in keys:
                    bits_str = str(int(f.get_tensor(meta_key)[3].item()))
                print(f"  {base:<60} {bits_str}b")


def main():
    parser = argparse.ArgumentParser(description="XEIRON — Inspector XEIRON")
    parser.add_argument("file", help="Archivo .xeiron a inspeccionar")
    parser.add_argument("--no-verify", action="store_true",
                        help="Omitir verificación SHA-256")
    parser.add_argument("--tensors", action="store_true",
                        help="Mostrar lista completa de tensores")
    args = parser.parse_args()

    print()
    print_sep("=")
    print("  XEIRON - Inspector XEIRON (Mesh Hyper-Quantization 5)")
    print_sep("=")

    try:
        reader = XeironReader(args.file, verify_sha256=not args.no_verify)
    except ValueError as e:
        if "Magic" in str(e):
            inspeccionar_safetensors_plano(args.file, args.tensors)
            print()
            print_sep("=")
            print()
            return
        raise
    h = reader.header

    # -- Cabecera ------------------------------------------------------
    print()
    print("  CABECERA GLOBAL")
    print_sep()
    print(f"  Formato        : XEIRON v{h.fmt_major}.{h.fmt_minor}")
    print(f"  Tensores       : {h.toc_entries}")
    print(f"  Bloque físico  : {h.block_align} bytes")
    print(f"  TOC offset     : {h.toc_offset} bytes")
    print(f"  BRIDGE         : {'Sí (offset=' + str(h.bridge_offset) + ')' if h.has_flag(Flags.BRIDGE_OK) else 'No'}")
    fp = reader.fingerprint()
    sha_ok = "OK VALIDO" if h.has_flag(Flags.SHA256_VALID) else "? No verificado"
    print(f"  SHA-256 sello  : {sha_ok}")
    if fp:
        print(f"    {fp}")

    # -- Metadatos de arquitectura -------------------------------------
    arch = reader.get_arch_metadata()
    if arch:
        print()
        print("  METADATOS DE ARQUITECTURA")
        print_sep()
        for k, v in arch.items():
            if k != "custom":
                print(f"  {k:<20}: {v}")
        custom = arch.get("custom") or {}
        # No volcar layer_profile/forge_report en bruto (pueden ser enormes) -- solo
        # confirmar que estan embebidos y su tamano (contenedor autodescriptivo, §19).
        if "layer_profile" in custom:
            print(f"  {'layer_profile':<20}: embebido, {len(custom['layer_profile'])} capas")
        if "forge_report" in custom:
            fr = custom["forge_report"].get("global", {})
            print(f"  {'forge_report':<20}: embebido, "
                  f"{fr.get('capas_forjadas', '?')}/{fr.get('capas_totales', '?')} capas forjadas, "
                  f"{fr.get('elapsed_min', '?')} min")
        if "moe" in custom:
            print(f"  {'moe':<20}: {custom['moe'].get('num_experts')} expertos, "
                  f"{custom['moe'].get('experts_per_token')} activos/token")

    # -- Estadísticas de tensores --------------------------------------
    keys = reader.keys()
    n_2d   = sum(1 for k in keys if not reader.get_entry(k).is_passthrough)
    n_pass = len(keys) - n_2d

    print()
    print("  RESUMEN DE TENSORES")
    print_sep()
    print(f"  Total          : {len(keys)}")
    print(f"  Tiles 2D/RVQ   : {n_2d}")
    print(f"  Passthrough    : {n_pass}")

    entries = {k: reader.get_entry(k) for k in keys}
    ceq_entries = {k: e for k, e in entries.items() if e.quant_fmt == TensorQuantFmt.CEQ_V11}

    if ceq_entries:
        bits_counts = {}
        sqnr_por_bits = {}
        for k, e in ceq_entries.items():
            if e.bits is not None:
                bits_counts[e.bits] = bits_counts.get(e.bits, 0) + 1
                if e.sqnr_db is not None:
                    sqnr_por_bits.setdefault(e.bits, []).append(e.sqnr_db)

        print()
        print("  DISTRIBUCIÓN DE BITS (Campos Cuantizados CEQ v11)")
        print_sep()
        for bits, n in sorted(bits_counts.items()):
            sqnrs = sqnr_por_bits.get(bits, [])
            sqnr_avg = sum(sqnrs) / len(sqnrs) if sqnrs else None
            sqnr_str = f", SQNR medio={sqnr_avg:.2f} dB" if sqnr_avg is not None else ""
            print(f"  {bits}b: {n} capas{sqnr_str}")
    # -- Lista de tensores ---------------------------------------------
    if args.tensors:
        print()
        print("  LISTA DE TENSORES")
        print_sep()
        print(f"  {'Clave':<50} {'Shape':<15} {'Fmt':<16} {'Nivel/Bit':<10} {'SQNR(dB)'}")
        print_sep("-")
        for k in sorted(keys):
            e = entries[k]
            shape_str = "×".join(str(s) for s in e.shape)
            fmt_str   = "PASS" if e.is_passthrough else e.quant_fmt
            if e.fsq_levels is not None:
                bits_str = f"FSQ-{e.fsq_levels}L"
            elif e.bits is not None:
                bits_str = f"{e.bits}b"
            else:
                bits_str = "-"
            sqnr_str = f"{e.sqnr_db:.2f}" if e.sqnr_db is not None else "-"
            print(f"  {k:<50} {shape_str:<15} {fmt_str:<16} {bits_str:<10} {sqnr_str}")

    # -- BRIDGE --------------------------------------------------------
    connectors = reader.get_bridge_connectors()
    if connectors:
        print()
        print("  SECCIÓN BRIDGE")
        print_sep()
        for c in connectors:
            lora_str = f" [LoRA rank={c.lora_rank}]" if c.lora_rank else ""
            print(f"  [{c.id}] role={c.role} dim={c.vector_dim} "
                  f"proj={c.proj_type}{lora_str}")

    print()
    print_sep("=")
    print()


if __name__ == "__main__":
    main()
