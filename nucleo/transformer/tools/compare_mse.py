# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
compare_mse.py
===============================================================================
XEIRON: Tribunal Forense de Precisión Espectral y Error Cuadrático (MSE)
===============================================================================
Compara tensor a tensor el modelo denso original contra el binario .xeiron
en Toroide de Clifford R^4 (4b, 6b, 8b). Calcula MSE, SQNR y Similitud de Coseno.

===============================================================================
AVISO DE INTERPRETACION -- ESTA HERRAMIENTA MIDE EN ESPACIO DE **PESO**
===============================================================================
Sus cifras NO son interpretables como calidad para modelos forjados con
calibracion por activacion (--calib, estilo AWQ). AWQ sacrifica fidelidad de
peso en canales de activacion ~0 A PROPOSITO, porque ese error se multiplica
por x_c ~ 0 y desaparece de la salida. Medir el peso es medir justo lo que el
metodo regala.

Caso real (Z-Image-Turbo 4b, calib+H64, 2026-08-31): esta herramienta reporto
23 tensores "catastroficos" con coseno < 0.5, encabezados por
layers.0.feed_forward.w2 con coseno 0.037. Medido en espacio de SALIDA con
activaciones reales, ese mismo tensor daba coseno 0.9973, y las columnas
"destrozadas" transportaban 0.0000% de la energia de activacion: los 23 eran
FALSOS POSITIVOS.

Peor aun: mientras inventaba esas catastrofes, ocultaba la degradacion real
(la incompatibilidad calib x Hadamard, -14.8 dB de SQNR de salida a 8b), que
es invisible en espacio de peso. Ver XEIRON_Clifford_Torus_Paper.md §8.

Para evaluar calibracion o cualquier precondicionamiento por columna, hay que
medir la SALIDA de la capa con activaciones reales, no el peso reconstruido.
===============================================================================
"""

from __future__ import annotations
import os
import sys
import glob
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from nucleo.common.reader import XeironReader
from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Tribunal Forense de Comparación Espectral XEIRON")
    parser.add_argument("--src-dir", type=str, required=True, help="Directorio con el modelo original .safetensors")
    parser.add_argument("--xeiron-model", type=str, required=True, help="Ruta al binario .xeiron transcodificado")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json-out", type=str, default=None, help="Ruta para guardar el informe JSON")
    parser.add_argument("--log-file", type=str, default=None)
    parser.add_argument("--model-arch", type=str, default="auto", choices=["auto", "z_image", "krea"],
                        help="arquitectura del GGUF (mapeo de nombres); auto = krea si la ruta lo dice, si no z_image")
    parser.add_argument("--max-layers", type=int, default=0, help="(depuracion) limita a las N primeras capas; 0 = todas")
    args, unknown = parser.parse_known_args()

    device = torch.device(args.device)
    print("=" * 95)
    print(" [TRIBUNAL FORENSE] COMPARACIÓN ESPECTRAL: MODELO DENSO vs TOROIDE CLIFFORD")
    print("=" * 95)
    print(f"[*] Modelo Base : {args.src_dir}")
    print(f"[*] Modelo XEIRON: {args.xeiron_model}")
    print(f"[*] Dispositivo : {str(device).upper()}\n")

    base_files = sorted(glob.glob(os.path.join(args.src_dir, "*.safetensors"))) if os.path.isdir(args.src_dir) else [args.src_dir]
    base_tensors = {}
    for f in base_files:
        with safe_open(f, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if ".weight" in k and "bias" not in k.lower():
                    base_tensors[k] = (f, sf.get_slice(k).get_shape())

    if str(args.xeiron_model).lower().endswith(".gguf"):
        return _main_gguf(args, device, base_tensors)

    reader = XeironReader(args.xeiron_model, verify_sha256=False)
    xeiron_keys = set(reader.keys())

    mse_list, sqnr_list, cos_list = [], [], []
    capas_detalle = []
    matched_count = 0
    n_calibradas = 0  # capas con act_scale: invalidan la lectura en espacio de peso (ver docstring)

    print(f"{'Capa Auditada':<45} | {'Formato':<10} | {'MSE':<12} | {'SQNR (dB)':<10} | {'Cos Sim':<10}")
    print("-" * 95)

    for name in sorted(base_tensors.keys()):
        if name not in xeiron_keys:
            continue

        fpath_base, shape = base_tensors[name]
        with safe_open(fpath_base, framework="pt", device="cpu") as sf:
            base_w = sf.get_tensor(name).float()

        entry = reader.get_entry(name)
        if entry.is_passthrough:
            xeiron_w = reader.load_tensor_raw(name, device="cpu").float()
            fmt = "BF16"
        else:
            tensors = reader.load_clifford_tensors(name, device=str(device))
            bits_val = getattr(entry, "bits", 4)
            hadamard_group = getattr(entry, "hadamard_group", 0)
            capa = LinearCliffordPolar(
                in_features=entry.shape[1],
                out_features=entry.shape[0],
                packed_bytes=tensors["packed_bytes"],
                centers=tensors["centers"],
                gravity=tensors["gravity"],
                r_packed=tensors.get("r_packed"),
                sub_scales=tensors.get("sub_scales"), tabla_enr=tensors.get("tabla_enr"),
                block_size=entry.block_size,
                pad_len=entry.pad_len,
                bits=bits_val,
                quant_fmt=entry.quant_fmt,
            )
            xeiron_w = capa.reconstruir_peso(device=device)
            # El peso almacenado es W*s_col (calibracion) rotado por Hadamard (si aplica);
            # deshacer AMBAS transformaciones (orden inverso a la forja) para comparar
            # contra el peso original, o el MSE/SQNR saldria falso sin relacion con la
            # fidelidad real de la cuantizacion.
            if hadamard_group and hadamard_group > 0 and xeiron_w.shape[1] % hadamard_group == 0:
                from nucleo.transformer.Code_Triton.dequantizer import _hadamard_matrix
                H = _hadamard_matrix(hadamard_group, xeiron_w.device, xeiron_w.dtype)
                Kd = xeiron_w.shape[1]
                xeiron_w = (xeiron_w.view(-1, Kd // hadamard_group, hadamard_group) @ H).view(-1, Kd)
            act_scale = tensors.get("act_scale")
            if act_scale is not None:
                n_calibradas += 1
                xeiron_w = xeiron_w / act_scale.view(1, -1).clamp(min=1e-8)
            xeiron_w = xeiron_w.cpu().float()
            fmt = f"W{bits_val}-Hopf" if "hopf" in entry.quant_fmt else f"W{bits_val}-Clifford"

        diff = xeiron_w - base_w
        mse = torch.mean(diff ** 2).item()
        var_base = base_w.var().item()
        var_err = diff.var().item()
        sqnr = 10.0 * math.log10(var_base / var_err) if var_err > 1e-12 and var_base > 1e-12 else 99.99
        # F.cosine_similarity sobre tensores aplanados de decenas de millones de
        # elementos en CPU/float32 acumula error de redondeo de suma secuencial
        # (~sqrt(N)*eps_fp32) que puede empujar el resultado fracciones por encima
        # de 1.0 cuando xeiron_w y base_w son casi identicos (SQNR alto). El coseno
        # esta acotado matematicamente a [-1,1]; clamp corrige el artefacto sin
        # tocar el calculo.
        cos_sim = F.cosine_similarity(xeiron_w.flatten().unsqueeze(0), base_w.flatten().unsqueeze(0)).clamp(max=1.0).item()

        mse_list.append(mse)
        sqnr_list.append(sqnr)
        cos_list.append(cos_sim)
        matched_count += 1

        capas_detalle.append({
            "name": name,
            "format": fmt,
            "shape": [int(d) for d in shape],
            "mse": mse,
            "sqnr_db": sqnr,
            "cos_sim": cos_sim,
        })

        print(f"{name[:45]:<45} | {fmt:<10} | {mse:>12.4e} | {sqnr:>10.2f} | {cos_sim:>10.6f}")

    reader.close()

    if not mse_list:
        print("[!] No se encontraron capas coincidentes para auditar.")
        return

    mse_medio = sum(mse_list) / len(mse_list)
    sqnr_medio = sum(sqnr_list) / len(sqnr_list)
    cos_medio = sum(cos_list) / len(cos_list)
    pass_status = "PASS (>= 0.9990)" if cos_medio >= 0.9990 else "WARN (< 0.9990)"

    print("=" * 95)
    print(" RESUMEN GLOBAL DEL TRIBUNAL")
    print("=" * 95)
    print(f" -> Capas Evaluadas   : {matched_count}")
    print(f" -> MSE Medio         : {mse_medio:.4e}")
    print(f" -> SQNR Medio        : {sqnr_medio:.2f} dB")
    print(f" -> Similitud Coseno  : {cos_medio:.6f}")
    print(f" -> Estado Aceptación : {pass_status}")
    if n_calibradas:
        print("=" * 95)
        print(f" [!] AVISO: {n_calibradas} capas fueron forjadas CON calibracion por activacion (AWQ).")
        print("     Las cifras de arriba miden fidelidad en espacio de PESO, que es exactamente")
        print("     lo que AWQ sacrifica a proposito en canales de activacion ~0. Un coseno bajo")
        print("     aqui NO implica perdida de calidad: en el forjado de 2026-08-31 esta")
        print("     herramienta marco 23 tensores 'catastroficos' que medidos en espacio de")
        print("     SALIDA daban coseno > 0.99. Para juzgar calibracion mide la salida de la")
        print("     capa con activaciones reales. Ver XEIRON_Clifford_Torus_Paper.md §8.")
    print("=" * 95)

    # Exportar informe JSON si se solicita o por defecto
    json_path = args.json_out
    if not json_path:
        base_name = Path(args.xeiron_model).stem
        json_path = os.path.join(_PROJECT_ROOT, "logs", f"{base_name}_mse.json")

    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    report = {
        "model": str(args.xeiron_model),
        "src": str(args.src_dir),
        "total_layers": matched_count,
        "mse_mean": mse_medio,
        "sqnr_mean_db": sqnr_medio,
        "cos_sim_mean": cos_medio,
        "status": pass_status,
        "layers": capas_detalle,
    }
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(report, jf, indent=2)
    print(f"[OK] Reporte JSON guardado en: {json_path}\n")


def _descuantizar_gguf(t, device):
    """Tensor de un .gguf -> float32 en `device`, con el mismo descuantizador GPU que usa el tribunal."""
    import numpy as np
    import gguf
    from nucleo.transformer.tools import dequant_gguf_gpu as dq
    qt = t.tensor_type
    oshape = tuple(int(x) for x in reversed(t.shape))
    if qt in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        return torch.from_numpy(np.array(t.data)).reshape(oshape).to(device).float()
    raw = torch.from_numpy(np.frombuffer(t.data, dtype=np.uint8).copy()).to(device)
    return dq.dequantize(raw, qt, oshape, dtype=torch.float32).float()


def _main_gguf(args, device, base_tensors):
    """Mismo analisis que para un .xeiron, pero con un .gguf: descuantiza cada tensor en GPU y lo compara con el
    peso denso original (MSE, SQNR y coseno en espacio de peso). Los nombres se mapean con el mismo mapeador que
    usa la carga real del tribunal (z_image_gguf_key_map) y el QKV fusionado se reparte en to_q/to_k/to_v (orden
    Q,K,V). Los tensores que el .gguf guarda sin cuantizar (F32/F16/BF16) se etiquetan con su tipo."""
    from nucleo.transformer.tools.load_gguf import (
        _build_quantized_tensor_map, z_image_gguf_key_map, _ZIMAGE_GGUF_FUSED_QKV_SUFFIX as SUFIJO_QKV)

    arch = getattr(args, "model_arch", "auto")
    if arch == "auto":
        arch = "krea" if "krea" in (str(args.xeiron_model) + str(args.src_dir)).lower() else "z_image"
    # Krea2 usa el mapeo por defecto (q/k/v separados, sin QKV fusionado); Z-Image, el suyo (igual que el tribunal)
    mapa = _build_quantized_tensor_map(str(args.xeiron_model), key_mapper=z_image_gguf_key_map if arch == "z_image" else None)
    print(f"[*] Arquitectura GGUF: {arch}")
    piezas = {}                       # nombre del modelo denso -> (tensor gguf, fila inicial, n filas | None)
    for clave, tg in mapa.items():
        if clave.endswith(SUFIJO_QKV):
            pref = clave[: -len(SUFIJO_QKV)]
            filas = int(list(reversed(tg.shape))[0])
            tercio = filas // 3
            for j, nombre in enumerate(("to_q", "to_k", "to_v")):
                piezas[f"{pref}.attention.{nombre}.weight"] = (tg, j * tercio, tercio)
        else:
            piezas[clave] = (tg, 0, None)

    nombres = [n for n in sorted(base_tensors) if n in piezas]
    sin_gguf = [n for n in base_tensors if n not in piezas]
    huerfanos = [n for n in piezas if n not in base_tensors]
    if args.max_layers:
        nombres = nombres[: args.max_layers]
    print(f"[*] Tensores GGUF: {len(mapa)} | emparejados con el modelo denso: {len(nombres)} | "
          f"del denso sin pareja en el GGUF: {len(sin_gguf)} | del GGUF sin pareja en el denso: {len(huerfanos)}\n")
    print(f"{'Capa Auditada':<45} | {'Formato':<10} | {'MSE':<12} | {'SQNR (dB)':<10} | {'Cos Sim':<10}")
    print("-" * 95)

    mse_list, sqnr_list, cos_list, capas = [], [], [], []
    tipos = {}
    for name in nombres:
        fpath_base, shape = base_tensors[name]
        with safe_open(fpath_base, framework="pt", device="cpu") as sf:
            base_w = sf.get_tensor(name).to(device).float()
        tg, ini, n = piezas[name]
        w = _descuantizar_gguf(tg, device)
        if n is not None:
            w = w[ini: ini + n]
        if tuple(w.shape) != tuple(base_w.shape):
            print(f"[!] {name}: forma {tuple(w.shape)} en el GGUF frente a {tuple(base_w.shape)} en el denso; se omite")
            continue
        diff = w - base_w
        mse = torch.mean(diff ** 2).item()
        var_base, var_err = base_w.var().item(), diff.var().item()
        sqnr = 10.0 * math.log10(var_base / var_err) if var_err > 1e-12 and var_base > 1e-12 else 99.99
        cos = F.cosine_similarity(w.flatten().unsqueeze(0), base_w.flatten().unsqueeze(0)).clamp(max=1.0).item()
        fmt = tg.tensor_type.name
        tipos[fmt] = tipos.get(fmt, 0) + 1
        mse_list.append(mse); sqnr_list.append(sqnr); cos_list.append(cos)
        capas.append({"name": name, "format": fmt, "shape": [int(d) for d in shape], "mse": mse,
                      "sqnr_db": sqnr, "cos_sim": cos})
        print(f"{name[:45]:<45} | {fmt:<10} | {mse:>12.4e} | {sqnr:>10.2f} | {cos:>10.6f}")
        del w, base_w, diff

    if not mse_list:
        print("[!] No se encontraron capas coincidentes para auditar.")
        return
    cuant = [c["sqnr_db"] for c in capas if c["format"] not in ("F32", "F16", "BF16")]
    print("=" * 95)
    print(" RESUMEN GLOBAL DEL TRIBUNAL (GGUF)")
    print("=" * 95)
    print(f" -> Capas Evaluadas   : {len(mse_list)}   (tipos: {', '.join(f'{k} x{v}' for k, v in sorted(tipos.items()))})")
    print(f" -> MSE Medio         : {sum(mse_list) / len(mse_list):.4e}")
    print(f" -> SQNR Medio        : {sum(sqnr_list) / len(sqnr_list):.2f} dB (todas) | "
          f"{(sum(cuant) / len(cuant)) if cuant else 0.0:.2f} dB (solo capas cuantizadas)")
    print(f" -> Similitud Coseno  : {sum(cos_list) / len(cos_list):.6f}")
    print("=" * 95)

    json_path = args.json_out or os.path.join(_PROJECT_ROOT, "logs", f"{Path(args.xeiron_model).stem}_mse.json")
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    report = {
        "model": str(args.xeiron_model), "src": str(args.src_dir), "total_layers": len(mse_list),
        "mse_mean": sum(mse_list) / len(mse_list), "sqnr_mean_db": sum(sqnr_list) / len(sqnr_list),
        "cos_sim_mean": sum(cos_list) / len(cos_list), "status": "GGUF", "layers": capas,
        "sin_pareja_en_gguf": len(sin_gguf), "gguf_sin_pareja_en_denso": len(huerfanos),
    }
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(report, jf, indent=2)
    print(f"[OK] Reporte JSON guardado en: {json_path}\n")


if __name__ == "__main__":
    main()