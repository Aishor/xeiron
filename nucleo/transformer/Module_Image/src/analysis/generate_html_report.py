#!/usr/bin/env python3
# coding: utf-8
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
XEIRON - GENERADOR DE DASHBOARD INTERACTIVO PREMIUM
Iteración 3: Unificación de la web antigua de tomografía (visor de capas con tarjetas, buscador y filtros rápidos).
"""

import os
import sys
import json
from pathlib import Path

import cv2
import scipy.linalg
import torch
import numpy as np

# --- FORENSIC MODELS GLOBALS ---
LPIPS_MODEL = None
INCEPTION_MODEL = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Raiz del proyecto (xeiron-fragua): nucleo/transformer/Module_Image/src/analysis/<este>.py
# -> 5 niveles arriba. Sobreescribible con XEIRON_ROOT para ejecutar el reporte fuera del arbol.
PROJECT_ROOT = Path(os.environ.get("XEIRON_ROOT", Path(__file__).resolve().parents[5]))
# Este script se invoca como "python generate_html_report.py" (no "-m"), asi que Python solo
# pone en sys.path la carpeta del propio fichero, no la raiz del proyecto -- "from nucleo...."
# (get_total_params, mas abajo) fallaria con ModuleNotFoundError en silencio (capturado por su
# propio try/except) y dejaria "bits/peso" en N/A sin avisar de la causa real. [2026-09-23]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_MODELOS_LOTE = set()


def etq(m):
    """Etiqueta para tablas y graficas. Krea-2-Turbo 6b: la carpeta `krea_2_turbo_6b` es la v2
    antigua y `krea_2_turbo_v6_6b` la de produccion; se muestran como _V2 y _V6 para no confundir."""
    s = str(m).lower()
    # Solo se distingue V2/V6 si el lote trae las dos; con una sola (p.ej. la de produccion
    # `krea_2_turbo_6b` ya promovida a v6) el nombre queda tal cual para no etiquetarla mal.
    if not (_MODELOS_LOTE & {"krea_2_turbo_v6_6b"} and _MODELOS_LOTE & {"krea_2_turbo_6b"}):
        return s.upper()
    if s.startswith("krea_2_turbo_v6_6b"):
        s = s.replace("krea_2_turbo_v6_6b", "krea_2_turbo_6b_v6", 1)
    elif s.startswith("krea_2_turbo_6b"):
        s = s.replace("krea_2_turbo_6b", "krea_2_turbo_6b_v2", 1)
    return s.upper()


def _sqnr_peso_fallback(model):
    """SQNR medio de PESO cuando no hay compare_mse del lote. Orden: (1) logs/<modelo>_mse.json
    de compare_mse.py (nombre comparado sin mayusculas: sirve para los GGUF); (2) certificado
    sqnr_db por tensor embebido en el .xeiron (lo escribe la forja). Devuelve 0.0 si no hay."""
    model = _quita_fusion(model)[0]   # la ronda con fusion usa los mismos pesos que la sin fusion
    try:
        # Media SOLO de las capas cuantizadas: las que van sin cuantizar salen con 99,99 dB y
        # inflaban la media (Z-Image-Turbo 4b: 62,9 dB con ellas, 25,6 dB sin ellas).
        import capas_peso
        v = capas_peso.sqnr_medio_cuantizado(PROJECT_ROOT, model)
        if v > 0:
            return v
        for k in (PROJECT_ROOT / "models-export").glob(f"**/{model}.xeiron"):
            if any(x.lower().endswith("-old") or x.lower().startswith("old") for x in k.parts[:-1]):
                continue
            from nucleo.common.reader import XeironReader
            toc = XeironReader(str(k), verify_sha256=False)._toc
            ent = toc.get("entries") or toc.get("tensors", {})
            sq = [e["sqnr_db"] for e in ent.values() if isinstance(e, dict) and e.get("sqnr_db") is not None]
            if sq:
                return float(sum(sq) / len(sq))
    except Exception as e:
        print(f"[WARN] SQNR de peso no disponible para {model}: {e}")
    return 0.0


def _quita_fusion(m):
    """('nombre-fusion') -> ('nombre', True). Las rondas con fusion llevan el sufijo -fusion en su carpeta."""
    s = str(m)
    return (s[:-7], True) if s.lower().endswith("-fusion") else (s, False)


def etq_graf(m):
    """Etiqueta corta y legible para las graficas (XEIRON 4B, GGUF Q4_K_S, Original); las rondas con fusion
    llevan ' +fusión'."""
    s, fus = _quita_fusion(m)
    return _etq_graf_base(s) + (" +fusión" if fus else "")


def _etq_graf_base(m):
    s = str(m)
    low = s.lower()
    if low.startswith("baseline"):
        return "Original"
    if low.startswith("gguf_"):
        t = s[5:]
        t = re.sub(r"^[A-Za-z0-9]+?[-_]?(?:turbo)[-_]", "", t, flags=re.I)
        return "GGUF " + t.upper()
    m2 = re.match(r"^(?:krea_2_turbo|z_image_turbo|z_image_base|krea_2_raw)_(.+)$", low)
    if m2:
        return "XEIRON " + m2.group(1).upper()
    return etq(m)


def nombre_visible(m):
    """Nombre neutro de un modelo para mostrar (los identificadores internos no se enseñan)."""
    s = str(m)
    if s.lower() == "baseline":
        return "Original"
    if s.lower().startswith("gguf_"):
        return "GGUF " + s[5:].upper()
    if s.lower().startswith("z_image_turbo_"):
        return "XEIRON " + s[len("z_image_turbo_"):].upper()
    return s.replace("_", " ").upper()


_FASES = []            # [(nombre, segundos)] en orden
_FASE_ACT = [None, 0.0]
_ACUM = {}             # funciones costosas: nombre -> [llamadas, segundos]


def _fase(nombre=None):
    """Cierra la fase en curso (imprime su duracion) y abre la siguiente. _fase(None) solo cierra."""
    import time as _t
    ahora = _t.perf_counter()
    if _FASE_ACT[0] is not None:
        dt = ahora - _FASE_ACT[1]
        _FASES.append((_FASE_ACT[0], dt))
        print(f"[TIEMPO] {_FASE_ACT[0]}: {dt:.1f} s", flush=True)
    _FASE_ACT[0], _FASE_ACT[1] = nombre, ahora


def _cronometrada(f):
    import functools, time as _t

    @functools.wraps(f)
    def w(*a, **k):
        t0 = _t.perf_counter()
        try:
            return f(*a, **k)
        finally:
            r = _ACUM.setdefault(f.__name__, [0, 0.0])
            r[0] += 1
            r[1] += _t.perf_counter() - t0
    return w


def _resumen_tiempos():
    total = sum(s for _, s in _FASES) or 1.0
    print("\n============ TIEMPO POR FASE ============")
    for n, s in _FASES:
        print(f"  {s:8.1f} s  {100 * s / total:5.1f} %  {n}")
    print(f"  {total:8.1f} s  100.0 %  TOTAL ({total / 60:.1f} min)")
    if _ACUM:
        print("  -- dentro de las fases (acumulado por funcion) --")
        for n, (c, s) in sorted(_ACUM.items(), key=lambda kv: -kv[1][1]):
            print(f"  {s:8.1f} s  {c:6d} llamadas  {n}")
    print("=========================================")


def init_forensic_models():
    global LPIPS_MODEL, INCEPTION_MODEL
    try:
        import lpips
        import torchvision.models as models
        print("[*] Cargando LPIPS (VGG)...")
        LPIPS_MODEL = lpips.LPIPS(net='vgg').to(DEVICE)
        LPIPS_MODEL.eval()
        print("[*] Cargando InceptionV3 para FID...")
        INCEPTION_MODEL = models.inception_v3(pretrained=True, transform_input=False)
        INCEPTION_MODEL.fc = torch.nn.Identity()
        INCEPTION_MODEL.to(DEVICE)
        INCEPTION_MODEL.eval()
    except Exception as e:
        print(f"[WARN] Error inicializando modelos forenses: {e}")

def get_inception_features(img_paths):
    import torchvision.transforms as TF
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    transform = TF.Compose([
        TF.Resize((299, 299)),
        TF.ToTensor(),
        TF.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    def cargar(p):
        try:
            return transform(Image.open(p).convert("RGB"))
        except Exception:
            return None

    features = []
    # El decodificado de PNG de 1024 px domina el tiempo: en hilos (PIL suelta el GIL) y la red en lotes.
    with torch.no_grad(), ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        tensores = [x for x in ex.map(cargar, img_paths) if x is not None]
        for i in range(0, len(tensores), 25):
            lote = torch.stack(tensores[i:i + 25]).to(DEVICE)
            features.extend(INCEPTION_MODEL(lote).cpu().numpy().reshape(len(lote), -1))
    return np.array(features)

def fid_rapida(f1, f2):
    """FID exacta sin sqrtm de 2048x2048 (34 s por modelo): con n muestras las covarianzas tienen rango <= n-1,
    y tr(sqrtm(S1 S2)) = suma de valores singulares de (X1c X2c^T) / sqrt((n1-1)(n2-1)). Mismo resultado en ms."""
    f1, f2 = np.asarray(f1, dtype=np.float64), np.asarray(f2, dtype=np.float64)
    mu1, mu2 = f1.mean(axis=0), f2.mean(axis=0)
    a, b = f1 - mu1, f2 - mu2
    n1, n2 = len(f1), len(f2)
    tr_cov1 = float((a * a).sum() / (n1 - 1))
    tr_cov2 = float((b * b).sum() / (n2 - 1))
    tr_covmean = float(np.linalg.svd(a @ b.T, compute_uv=False).sum() / np.sqrt((n1 - 1) * (n2 - 1)))
    diff = mu1 - mu2
    return max(0.0, float(diff.dot(diff) + tr_cov1 + tr_cov2 - 2 * tr_covmean))


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    diff = mu1 - mu2
    covmean = scipy.linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = scipy.linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    tr_covmean = np.trace(covmean)
    fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
    # FID es matematicamente >=0 (distancia); cuando las dos distribuciones
    # son practicamente identicas (p.ej. baseline-MDL comparado contra si
    # mismo) el error numerico de sqrtm puede dar un -0.00 espurio.
    return max(0.0, fid)

_FID_BASE_CACHE = {}

@_cronometrada
def compute_fid_for_model(model_name, target_dir):
    if INCEPTION_MODEL is None: return 999.99
    base_folder = "baseline"
    if "mdl" in model_name.lower():
        if (target_dir / "baseline-MDL").exists() and any((target_dir / "baseline-MDL").glob("*.png")):
            base_folder = "baseline-MDL"
        elif (target_dir / "baseline-mdl").exists() and any((target_dir / "baseline-mdl").glob("*.png")):
            base_folder = "baseline-mdl"
            
    base_imgs = list((target_dir / base_folder).glob(f"*{base_folder}.png"))
    test_imgs = list((target_dir / model_name).glob(f"*{model_name}.png"))
    if not base_imgs or not test_imgs: return 999.99
    # Las features del baseline son las mismas para todos los modelos: calcularlas una sola vez
    _clave_fid = (str(target_dir), base_folder, len(base_imgs))
    if _clave_fid not in _FID_BASE_CACHE:
        print(f"     -> [FID] Extrayendo Inception features para {base_folder} ({len(base_imgs)} imágenes)...")
        _FID_BASE_CACHE[_clave_fid] = get_inception_features(base_imgs)
    feat1 = _FID_BASE_CACHE[_clave_fid]
    print(f"     -> [FID] Extrayendo Inception features para {model_name} ({len(test_imgs)} imágenes)...")
    feat2 = get_inception_features(test_imgs)
    if len(feat1) < 2 or len(feat2) < 2: return 999.99
    return fid_rapida(feat1, feat2)

@_cronometrada
def compute_lpips(base_path, test_path):
    if LPIPS_MODEL is None: return 0.0
    import torchvision.transforms as TF
    from PIL import Image
    transform = TF.Compose([
        TF.ToTensor(), 
        TF.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
    ])
    try:
        img1 = transform(Image.open(base_path).convert("RGB")).unsqueeze(0).to(DEVICE)
        img2 = transform(Image.open(test_path).convert("RGB")).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            dist = LPIPS_MODEL(img1, img2)
            return dist.item()
    except Exception as e:
        print(f"       [WARN] Error en LPIPS: {e}")
        return 0.0

@_cronometrada
def generate_sobel_diff(base_path, test_path, out_path):
    img1 = cv2.imread(str(base_path), cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(str(test_path), cv2.IMREAD_GRAYSCALE)
    if img1 is None or img2 is None: return
    sobelx1 = cv2.Sobel(img1, cv2.CV_64F, 1, 0, ksize=3)
    sobely1 = cv2.Sobel(img1, cv2.CV_64F, 0, 1, ksize=3)
    mag1 = cv2.magnitude(sobelx1, sobely1)
    sobelx2 = cv2.Sobel(img2, cv2.CV_64F, 1, 0, ksize=3)
    sobely2 = cv2.Sobel(img2, cv2.CV_64F, 0, 1, ksize=3)
    mag2 = cv2.magnitude(sobelx2, sobely2)
    diff = cv2.absdiff(mag1, mag2)
    diff = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    heatmap = cv2.applyColorMap(diff, cv2.COLORMAP_MAGMA)
    cv2.imwrite(str(out_path), heatmap)

@_cronometrada
def generate_fft_diff(base_path, test_path, out_path):
    img1 = cv2.imread(str(base_path), cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(str(test_path), cv2.IMREAD_GRAYSCALE)
    if img1 is None or img2 is None: return 0.0
    
    # Transformadas de Fourier
    f1 = np.fft.fft2(img1)
    fshift1 = np.fft.fftshift(f1)
    mag1 = 20 * np.log(np.abs(fshift1) + 1)
    
    f2 = np.fft.fft2(img2)
    fshift2 = np.fft.fftshift(f2)
    mag2 = 20 * np.log(np.abs(fshift2) + 1)
    
    diff = cv2.absdiff(mag1.astype(np.float32), mag2.astype(np.float32))
    fft_loss = np.mean(diff)
    
    # Imagen unica y cuadrada: diferencia de espectros (cuantizado menos base), en dB y con signo.
    #   rojo  = el cuantizado tiene MAS energia en esa frecuencia (p.ej. ruido de alta frecuencia anadido)
    #   azul  = tiene MENOS energia (perdida de detalle fino); oscuro = sin diferencia.
    # Se suaviza (la diferencia punto a punto es ruido de fase) y la escala es FIJA para que los modelos sean comparables.
    signed = (mag2 - mag1).astype(np.float32)
    suave = cv2.GaussianBlur(signed, (0, 0), 8)
    x = np.clip(suave / 5.0, -1.0, 1.0)
    fondo = np.array([25, 15, 11], np.float32)       # BGR
    rojo = np.array([70, 70, 255], np.float32)
    azul = np.array([255, 170, 60], np.float32)
    a = np.abs(x)[..., None]
    color = np.where((x >= 0)[..., None], rojo, azul)
    img = (fondo * (1 - a) + color * a).astype(np.uint8)
    img = cv2.resize(img, (384, 384), interpolation=cv2.INTER_AREA)   # ~200 KB, la mitad que el PNG de 3 paneles anterior
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])

    return float(fft_loss)


import re
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from pathlib import Path
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import torch
import gc
import math
from scipy.stats import entropy as scipy_entropy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def generate_drift_chart(model_dir):
    cert_path = model_dir / "reports" / "integrity_certificate.json"
    if not cert_path.exists():
        return
        
    try:
        with open(cert_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        layers_data = data.get("layers", {})
        if not layers_data:
            return
            
        names = sorted(layers_data.keys())
        di_vals = [layers_data[n].get("Di", 0.0) for n in names]
        sqnr_vals = [layers_data[n].get("SQNR_dB", 0.0) for n in names]
        
        # Generar gráfico con Matplotlib
        fig, ax1 = plt.subplots(figsize=(12, 4.5), facecolor='#0b0f19')
        ax1.set_facecolor('#111625')
        ax2 = ax1.twinx()
        
        c_di = '#ff4d4d'  # rojo suave
        c_sqnr = '#4da6ff' # azul suave
        
        ax1.plot(range(len(names)), di_vals, '-', color=c_di, label='Drift Index (Di)', linewidth=1.8)
        ax2.plot(range(len(names)), sqnr_vals, '--', color=c_sqnr, label='SQNR (dB)', linewidth=1.2, alpha=0.85)
        
        # Encontrar la rodilla de colapso
        if len(di_vals) >= 2:
            jumps = [abs(di_vals[i+1] - di_vals[i]) / max(di_vals[i], 1e-10) for i in range(len(di_vals)-1)]
            if jumps:
                knee_idx = jumps.index(max(jumps)) + 1
                knee_layer = names[knee_idx]
                ax1.axvline(knee_idx, color='#ffa500', linestyle=':', label=f'Rodilla: {knee_layer[:20]}')
        
        ax1.set_xlabel("Capas del Transformer", color='#9ca3af', fontsize=10, fontweight='bold', labelpad=6)
        ax1.set_ylabel("Drift Index (Di)", color=c_di, fontsize=10, fontweight='bold')
        ax2.set_ylabel("SQNR (dB)", color=c_sqnr, fontsize=10, fontweight='bold')
        
        ax1.tick_params(colors='#9ca3af', labelsize=9)
        ax2.tick_params(colors='#9ca3af', labelsize=9)
        
        for spine in ax1.spines.values():
            spine.set_color((1.0, 1.0, 1.0, 0.05))
        for spine in ax2.spines.values():
            spine.set_color((1.0, 1.0, 1.0, 0.05))
            
        ax1.grid(True, axis='both', linestyle='--', alpha=0.05, color='#ffffff')
        
        ax1.set_title(f"Propagación del Error de Cuantización — {etq(model_dir.name)}", color='#f3f4f6', fontsize=12, fontweight='bold', pad=10)
        
        # Combinar leyendas
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', facecolor='#111625', edgecolor=(1.0, 1.0, 1.0, 0.05), labelcolor='#f3f4f6', fontsize=8.5)
        
        plt.tight_layout()
        plots_dir = model_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        chart_path = plots_dir / "drift_chart.png"
        plt.savefig(str(chart_path), dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close()
        print(f"     [+] Drift chart generado: {chart_path.name}")
    except Exception as e:
        print(f"     [WARN] Error generando drift_chart para {model_dir.name}: {e}")

def generate_markdown_report(target_dir, models, prompts_list, model_stats):
    md_path = target_dir / "tribunal_report.md"
    md = [
        "<style>img { max-width: 500px; height: auto; display: block; margin: 20px auto; }</style>",
        "# Informe de evaluación",
        f"**Lote de evaluación:** {target_dir.name.replace('Tribunal_Batch_', 'Lote ')}",
        "---",
        "## 1. Resumen Ejecutivo"
    ]
    
    # 1. Resumen
    md.append("| Modelo | Bits/peso | VRAM Peak (GB) | Latencia Media (s) | Ahorro VRAM (%) | Ahorro Latencia (%) | PSNR (dB) | SSIM | LPIPS | FID |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    hay_no_ejecutados = False
    ahorros_invalidados = False
    sin_baseline_global = False
    for m in models:
        stats = model_stats.get(m, {})
        bpw = stats.get("bits_per_weight", 0.0)
        bpw_str = f"{bpw:.3f}" if bpw > 0 else "N/A"
        vram = stats.get("avg_vram_gb", 0.0)
        time_s = stats.get("avg_time_s", 0.0)
        sv = stats.get("vram_saved_percent", 0.0)
        st = stats.get("time_saved_percent", 0.0)
        psnr = stats.get("avg_psnr_db", 0.0)
        ssim = stats.get("avg_ssim", 0.0)
        lpips_avg = stats.get("avg_lpips", 0.0)
        fid = stats.get("fid_score", 0.0)

        # Una variante que no llego a ejecutarse no publica una fila de ceros con FID
        # centinela (999.99): se marca explicitamente como fallida.
        if stats.get("no_ejecutado"):
            hay_no_ejecutados = True
            md.append(f"| **{etq(m)}** | {bpw_str} | — | — | — | — | — | — | — | *no ejecutado* |")
            continue

        sv_str = "N/A" if sv is None else f"{sv:.1f}%"
        st_str = "N/A" if st is None else f"{st:.1f}%"
        if sv is None or st is None:
            ahorros_invalidados = True
        if stats.get("sin_baseline") and m.lower() not in ("baseline", "baseline-mdl"):
            # Sin ronda baseline no hay contra que medir: los 99.99 / 1.0000 / 999.99 son
            # centinelas internos, no resultados.
            sin_baseline_global = True
            md.append(f"| **{etq(m)}** | {bpw_str} | {vram:.2f} | {time_s:.2f} | {sv_str} | {st_str} | N/A | N/A | N/A | N/A |")
            continue
        md.append(f"| **{etq(m)}** | {bpw_str} | {vram:.2f} | {time_s:.2f} | {sv_str} | {st_str} | {psnr:.2f} | {ssim:.4f} | {lpips_avg:.4f} | {fid:.2f} |")

    md.append("\n> **Bits/peso** = (tamaño del archivo en bits) / (parámetros totales del transformer), leído del TOC "
              "de cualquier `.xeiron`/`.gguf` del lote (no de los pesos, ni siquiera se cargan). Incluye TODO el coste real "
              "(cabecera, anillos, tensores en bf16 sin cuantizar...), así que es comparable directamente entre XEIRON y "
              "GGUF (p.ej. frente a Q4_K/Q6_K/Q8_0) y sirve de control: `baseline` en bf16 debe salir ~16.000.")
    md.append("\n> **Ahorros.** Ahorro VRAM = 1 − (VRAM pico del modelo / VRAM pico de la referencia), con las mismas cifras de la "
              "columna *VRAM Peak*; el ahorro de latencia se calcula igual con la latencia media. Las filas `-FUSION` se comparan con "
              "`BASELINE-FUSION` cuando existe (así el ahorro mide solo la cuantización); si no existe, con `BASELINE`.")

    # Kernels fusionados propios (XEIRON_FUSION): que ruta de calculo usa cada fila y que mide su PSNR
    hay_xeiron = any(not m.lower().startswith(("baseline", "gguf_")) for m in models)
    hay_fus_nuevo = any(m.lower().endswith("-fusion") for m in models)
    if hay_xeiron and hay_fus_nuevo:
        md.append("\n> **Kernels fusionados (XEIRON_FUSION).** Cada modelo (`BASELINE`, los `.xeiron` y los `GGUF_*`) se mide "
                  "dos veces. La fila **sin sufijo** es **sin fusion**: usa el forward original de diffusers, asi que mide solo "
                  "el modelo (pesos cuantizados + GEMM int8 en los `.xeiron`) y es la que se compara con los GGUF en fidelidad. "
                  "La fila con sufijo **-FUSION** es **con fusion**: usa nuestros kernels Triton fusionados (normas + adaLN, "
                  "norma q/k + RoPE, gate + residual, SwiGLU), tambien en `BASELINE` y en `GGUF_*`. Hacen la misma operacion "
                  "matematica pero redondean en otro orden en bf16, asi que la imagen **no es bit-identica**: cambia la "
                  "trayectoria, no la calidad del modelo. Toda la calidad (PSNR/SSIM/LPIPS/FID) se mide contra el `BASELINE` "
                  "sin fusion; por eso `BASELINE-FUSION` no es un competidor, sino la referencia vista con fusion. "
                  "La latencia de las filas -FUSION es la de produccion.")
        if not any(m.lower() == "baseline-fusion" for m in models):
            md.append("\n> **Aviso:** `BASELINE-FUSION` no se ejecuto en este lote: el modelo original no cabe en la VRAM "
                      "de la tarjeta con los kernels fusionados. Por eso no hay medida de cuanto mueve la fusion al original; "
                      "el resto de modelos se mide, igualmente, contra `BASELINE` sin fusion.")
    pares = [(m, m[:-len("-fusion")]) for m in models
              if m.lower().endswith("-fusion") and not m.lower().startswith(("baseline", "gguf_")) and m[:-len("-fusion")] in models]
    if pares:
        md.append("\n**Con fusion frente a sin fusion (misma variante XEIRON):**\n")
        md.append("| Variante | Latencia con fusion (s) | Latencia sin fusion (s) | Ganancia de velocidad | PSNR con fusion (dB) | PSNR sin fusion (dB) | Diferencia PSNR (dB) |")
        md.append("|---|---|---|---|---|---|---|")
        for con, sin in pares:
            a, b = model_stats.get(con, {}), model_stats.get(sin, {})
            ta, tb = a.get("avg_time_s", 0.0), b.get("avg_time_s", 0.0)
            pa, pb = a.get("avg_psnr_db", 0.0), b.get("avg_psnr_db", 0.0)
            gan = f"{tb / ta:.2f}x" if ta > 0 and tb > 0 else "N/A"
            md.append(f"| **{etq(con)}** | {ta:.2f} | {tb:.2f} | {gan} | {pa:.2f} | {pb:.2f} | {pa - pb:+.2f} |")
        md.append("\n> La diferencia de PSNR es lo que cuesta, en parecido al original, la ruta de calculo propia; "
                  "no es perdida de calidad del modelo (comprobar a ojo con las miniaturas).")

    if sin_baseline_global:
        md.append("\n> **Aviso:** este lote no incluye ronda **baseline**: no hay referencia para el ahorro "
                  "de VRAM/latencia ni para PSNR/SSIM/LPIPS/FID (se muestran como `N/A`). Solo son validas "
                  "las comparaciones de recursos **entre variantes**.")
    elif ahorros_invalidados:
        md.append("\n> **Aviso:** las columnas de *Ahorro VRAM/Latencia* aparecen como `N/A` porque el "
                  "baseline de este lote consume **menos** VRAM que las variantes cuantizadas — señal de que "
                  "no se ejecutó residente (offload a CPU/disco) y por tanto no es una referencia válida ni "
                  "de memoria ni de tiempo. Las comparaciones **entre variantes** de la tabla sí son válidas.")
    if hay_no_ejecutados:
        md.append("\n> **Aviso:** una o más variantes marcadas con `—` no llegaron a ejecutarse en este lote "
                  "(sin tiempo ni VRAM medidos); se listan para que su ausencia sea visible, pero no tienen "
                  "métricas asociadas.")
    
    # 2. Análisis de Fidelidad Latente por Bloque
    md.append("\n## 2. Análisis de Fidelidad Espectral por Bloque")
    # Las variantes -FUSION comparten pesos con su pareja: no repiten el analisis de bloques.
    _con_bloques = [m for m in models if not m.lower().startswith("baseline") and not m.lower().endswith("-fusion")
                    and (model_stats.get(m, {}).get("blocks") or model_stats.get(m, {}).get("criticas"))]
    if not _con_bloques:
        md.append("\n_Este lote no trae datos por bloque (faltan los ficheros `_mse` de los modelos, que genera "
                  "`compare_mse`). La fidelidad medida en imagen está en las secciones 1 y 3._")
    else:
        md.append("\n> Las variantes `-FUSION` usan los mismos pesos que su pareja sin fusión; el análisis por bloque "
                  "se muestra una sola vez.")
    for m in _con_bloques:
        stats = model_stats.get(m, {})
        md.append(f"\n### {etq(m)}")
        blocks = stats.get('blocks', {})
        if blocks:
            md.append("| Bloque | MSE | SQNR (dB) | Sim. Coseno | Desv. Ortogonal | Núm. Condición SVD |")
            md.append("|---|---|---|---|---|---|")
            for b_name, b_data in sorted(blocks.items()):
                b_mse = b_data.get('mse', 0)
                b_sqnr = b_data.get('sqnr', 0)
                b_cos = b_data.get('cos', 0)
                b_ortho = b_data.get('ortho', 0)
                b_cond = b_data.get('cond', 0)
                cond_str = "Inf" if b_cond > 900.0 else f"{b_cond:.2f}"
                md.append(f"| `{b_name}` | {b_mse:.6f} | {b_sqnr:.2f} | {b_cos:.6f} | {b_ortho:.4f} | {cond_str} |")
        
        criticas = stats.get('criticas', [])
        if criticas:
            md.append("\n**Capas Críticas (Riesgo de Degradación, SQNR < 15 dB):**")
            for c in criticas:
                md.append(f"- `{c['capa']}` (Shape: {c['shape']}, Tipo: {c['dtype']}) - SQNR: {c['sqnr']:.2f} dB (MSE: {c['mse']:.6f})")
    
    # 3. Desglose Detallado por Prompt
    md.append("\n## 3. Desglose Forense por Prompt")
    for p in prompts_list:
        md.append(f"\n### Prompt {p['id']}: {p['dimension']}")
        md.append(f"> {p['prompt']}\n")
        
        md.append("| Modelo | PSNR (dB) | SSIM | LPIPS | Pérdida FFT | SQNR Latente | Entropía Latente | Tiempo (s) | Kernels GPU (ms) | Overhead CUDA (ms) | Ops CPU |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|")

        for m in models:
            metrics = p['metrics'].get(m)
            if not metrics: continue

            psnr = f"{metrics.get('psnr_db', 0):.2f}" if metrics.get('psnr_db') is not None else "N/A"
            ssim = f"{metrics.get('ssim', 0):.4f}" if metrics.get('ssim') is not None else "N/A"
            lpips_p = f"{metrics.get('lpips', 0):.4f}" if metrics.get('lpips') is not None else "N/A"
            fft_p = f"{metrics.get('fft_loss', 0):.4f}" if metrics.get('fft_loss') is not None else "N/A"
            l_sqnr = f"{metrics.get('latent_sqnr', 0):.2f}" if metrics.get('latent_sqnr') is not None else "N/A"
            l_ent = f"{metrics.get('latent_entropy', 0):.4f}" if metrics.get('latent_entropy') is not None else "N/A"
            t = f"{metrics.get('time_s', 0):.2f}" if metrics.get('time_s') is not None else "N/A"
            k_gpu = f"{metrics.get('gpu_kernel_time_ms', 0):.2f}" if metrics.get('gpu_kernel_time_ms') is not None else "N/A"
            k_launch = f"{metrics.get('launch_overhead_ms', 0):.2f}" if metrics.get('launch_overhead_ms') is not None else "N/A"
            cpu_ops = f"{metrics.get('cpu_op_count', 0)}" if metrics.get('cpu_op_count') is not None else "N/A"

            md.append(f"| **{m}** | {psnr} | {ssim} | {lpips_p} | {fft_p} | {l_sqnr} | {l_ent} | {t} | {k_gpu} | {k_launch} | {cpu_ops} |")
        
        # Añadir comparación visual reducida (miniaturas de Baseline y mQeCa INT4 si existen)
        img_baseline = p['images'].get('baseline')
        img_mqeca = p['images'].get('mqeca_int4')
        img_diff = p['images_diff'].get('mqeca_int4')
        
        if img_baseline or img_mqeca or img_diff:
            md.append("\n**Visualización Comparativa (Miniaturas):**\n")
            md.append("| Baseline (BF16) | mQeCa INT4 | Mapa de Diferencia |")
            md.append("|---|---|---|")
            
            cells = []
            if img_baseline and (target_dir / img_baseline).exists():
                cells.append(f'<img src="{img_baseline}" width="160" />')
            else:
                cells.append("N/A")
                
            if img_mqeca and (target_dir / img_mqeca).exists():
                cells.append(f'<img src="{img_mqeca}" width="160" />')
            else:
                cells.append("N/A")
                
            if img_diff and (target_dir / img_diff).exists():
                cells.append(f'<img src="{img_diff}" width="160" />')
            else:
                cells.append("N/A")
                
            md.append(f"| {cells[0]} | {cells[1]} | {cells[2]} |")
            md.append("\n")
    
    md.append("\n## 4. Gráficas de Análisis Forense\n")
    plots = [
        ("Curva de Pareto: Fidelidad Espectral vs Recursos", "plots/pareto_spectral.png"),
        ("Latencia Promedio de Inferencia", "plots/latency_bar.png"),
        ("Huella y Peak de VRAM", "plots/vram_bar.png"),
        ("Decaimiento Espectral SVD por Bloque", "plots/spectral_decay.png"),
        ("Perfil de Inferencia GPU (Trazas del Sistema)", "plots/execution_profile.png")
    ]
    for title, fname in plots:
        img_file = target_dir / fname
        if img_file.exists():
            md.append(f"### {title}")
            md.append(f'<img src="{fname}" style="width: 100%; max-width: 530px; height: auto; display: block; margin: 15px auto;" />\n')
    
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"     -> {md_path}")
    return md_path

# Mapeo local de prompts de benchmark (alineado con precompute_embeddings.py)
BENCHMARK_PROMPTS = [
    {"id": 1, "dimension": "Geometry_HighFreq", "prompt": "A highly detailed paradox, a floating hyper-orb in a glowing forge, complex sacred geometry, 8k"},
    {"id": 2, "dimension": "Geometry_HighFreq", "prompt": "An intricate infinite Mandelbrot fractal carved out of polished white marble, perfect symmetry, raytracing, ultra-detailed, 8k"},
    {"id": 3, "dimension": "Geometry_HighFreq", "prompt": "Top-down blueprint of a complex futuristic cyberpunk city, crisp thin lines, technical architectural drawing, vector style, white background"},
    {"id": 4, "dimension": "Geometry_HighFreq", "prompt": "An isometric transparent glass cube containing a miniature floating castle, sharp edges, internal reflections, light refraction, photorealistic, 4k"},
    {"id": 5, "dimension": "Anatomy_Outliers", "prompt": "Cinematic portrait of an ancient cyborg warrior woman, neon reflections on wet skin, ultra-realistic, 85mm lens, 8k"},
    {"id": 6, "dimension": "Anatomy_Outliers", "prompt": "Close-up portrait of an old wrinkled fisherman, dramatic Caravaggio chiaroscuro lighting, every pore, leather skin and white beard hair visible, 85mm, ultra-realistic"},
    {"id": 7, "dimension": "Anatomy_Outliers", "prompt": "A ballerina dancing in a violent splash of colorful neon water, high speed photography, highly dynamic pose, dark atmosphere, masterpiece"},
    {"id": 8, "dimension": "Anatomy_Outliers", "prompt": "Extreme close-up of a human eye, a spiral galaxy swirling inside the iris, macro lens, perfect cornea reflection, volumetric light, 8k"},
    {"id": 9, "dimension": "Atmosphere_BiasShift", "prompt": "A lush alien landscape with bioluminescent plants and a massive ringed planet in the sky, cinematic lighting"},
    {"id": 10, "dimension": "Atmosphere_BiasShift", "prompt": "Gothic cathedral interior lit by moonlight, volumetric fog, dramatic shadows, symmetrical, photorealistic"},
    {"id": 11, "dimension": "Atmosphere_BiasShift", "prompt": "A misty pine forest at sunrise, dramatic god rays cutting through the dense volumetric fog, morning dew, soft pastel color gradients, cinematic atmosphere"},
    {"id": 12, "dimension": "Atmosphere_BiasShift", "prompt": "An old dusty library with thousands of books, sunbeams illuminating millions of floating dust motes, warm vintage color grading, photorealistic"},
    {"id": 13, "dimension": "Artistic_KDrift", "prompt": "Anime style illustration of a cyberpunk city street in the rain, vibrant colors, Studio Ghibli style, 4k"},
    {"id": 14, "dimension": "Artistic_KDrift", "prompt": "Thick impasto oil painting of a stormy ocean, heavy brushstrokes, vibrant dramatic colors, masterpiece"},
    {"id": 15, "dimension": "Artistic_KDrift", "prompt": "A detailed charcoal sketch of a roaring lion, heavy textured paper, crosshatching technique, expressive smudges, high contrast, masterpiece"},
    {"id": 16, "dimension": "Artistic_KDrift", "prompt": "A vibrant watercolor painting of a Parisian cafe, color bleeding, wet-on-wet technique, elegant artistic splatters, high quality"},
    {"id": 17, "dimension": "Macro_3DRender", "prompt": "Macro photography of a mechanical insect made of gold and sapphire resting on a leaf, shallow depth of field"},
    {"id": 18, "dimension": "Macro_3DRender", "prompt": "Abstract fluid simulation, mixing metallic gold and matte black paint, 8k resolution, photorealistic"},
    {"id": 19, "dimension": "Macro_3DRender", "prompt": "A cute fluffy red panda wearing steampunk goggles, 3d render, Unreal Engine 5, Pixar style"},
    {"id": 20, "dimension": "Macro_3DRender", "prompt": "An astronaut floating in the ruins of an ancient temple floating in deep space, glowing cosmic dust, 8k"},
    {"id": 21, "dimension": "ATHQ_Signature_Core", "prompt": "A hyper-detailed macro photography of a physical quantum processor core shaping an energetic toroidal manifold. Glowing golden micro-circuits and neon-blue fiber optics weaving into a perfect, flawless mathematical torus. A dense mesh of crystalline INT4 quantization lattices wrapping the continuous surface. Sparks of pure floating data like burning embers, deep volumetric shadows, textures of liquid mercury and plasma, high-contrast chiaroscuro, 8k resolution, photorealistic masterpiece."}
]

def generate_slug(text, max_len=15):
    slug = text.lower()
    slug = re.sub(r'[^a-z0-9\s_]', '', slug)
    slug = re.sub(r'[\s_]+', '_', slug).strip('_')
    words = [w for w in slug.split('_') if w not in ['a', 'an', 'the', 'style', 'cinematic']]
    clean_slug = "_".join(words)
    return clean_slug[:max_len].strip('_')

def get_model_size_gb(model_name, target_dir=None, runs_dict=None, family_hint=None):
    # 0. Baseline / bf16 exacto: PRIORIDAD MAXIMA, antes que runs_dict/telemetria.
    # El checkpoint HF fragmentado (models/<Modelo>/transformer/*.safetensors)
    # esta en FP32 real (verificado en Z-Image-Turbo: 23GB transformer solo, o
    # ~30GB si la telemetria del run sumo tambien VAE+text_encoder), el doble
    # o mas del tamaño bf16 real (6.2B params x 2B = ~11.46 GiB). La telemetria
    # de runs_dict/telemetry_stats.json mide bytes en disco reales del run --
    # correcto para XEIRON/GGUF, pero para "baseline" siempre queremos el
    # tamaño real bf16 (lo que de verdad se despliega), no lo que ocupo en
    # disco el checkpoint de origen sin castear.
    # baseline-fusion es el mismo modelo bf16 original: mismo tamano que baseline (sin esto salia 57,7 GB / 38,7 bits por peso).
    model_lower_temprano = re.sub(r"-fusion$", "", model_name.lower())
    if model_lower_temprano in ("baseline", "baseline-mdl", "z_image_turbo_bf16exact", "krea_2_turbo_bf16exact"):
        # [BUG PREVIO] El glob generico "models/*_bf16/*" devolvia el PRIMER modelo
        # alfabetico (krea_2_turbo, 23.9GB) aunque el tribunal fuera de Z-Image
        # (11.5GB). Se acota por familia: la explicita del nombre, o la deducida de
        # los hermanos del tribunal (family_hint, ver model_stats), o cualquiera
        # solo si el tribunal tiene un unico *_bf16 en disco.
        familia = None
        if family_hint and "minimax" in family_hint:
            # MiniMax-H3 no tiene models/*_bf16: el tribunal escribe el tamano real del
            # transformer denso en telemetry_stats.json (models_info), que se lee abajo.
            family_hint = None
        for cand in ("krea_2_turbo", "z_image_turbo"):
            if cand in model_lower_temprano or (family_hint and cand in family_hint):
                familia = cand
                break
        patron = f"models/{familia}*_bf16/*_bf16.safetensors" if familia else "models/*_bf16/*_bf16.safetensors"
        bf16_files = sorted(PROJECT_ROOT.glob(patron))
        if bf16_files and (familia or len(bf16_files) == 1):
            return bf16_files[0].stat().st_size / (1024 ** 3)

    if runs_dict:
        for r_id, r_data in runs_dict.items():
            if isinstance(r_data, dict) and r_data.get("file_size_gb", 0.0) > 0:
                return float(r_data["file_size_gb"])

    if target_dir:
        telemetry_file = Path(target_dir) / "telemetry_stats.json"
        if telemetry_file.exists():
            try:
                with open(telemetry_file, "r", encoding="utf-8") as f:
                    t_data = json.load(f)
                    m_info = t_data.get("metadata", {}).get("models_info", {}).get(model_name, {})
                    if m_info.get("file_size_gb", 0.0) > 0:
                        return float(m_info["file_size_gb"])
            except:
                pass

    # Resolver directorios candidato
    candidate_roots = [PROJECT_ROOT]
    
    model_lower = model_name.lower()

    # 1. Buscar físicamente en el sistema de archivos
    for root in candidate_roots:
        if not root.exists():
            continue
        search_dirs = [
            root / "models-export",
            root / "models_export",
            root / "models"
        ]
        for s_dir in search_dirs:
            if not s_dir.exists():
                continue
            # Buscar archivo .xeiron específico o por comodín
            for k_file in s_dir.glob(f"**/*{model_lower}*.xeiron"):
                if k_file.exists():
                    return k_file.stat().st_size / (1024 ** 3)
            # Buscar por directorio/fichero de modelo
            for m_path in s_dir.glob(f"**/{model_name}"):
                if m_path.is_file():
                    return m_path.stat().st_size / (1024 ** 3)
                elif m_path.is_dir():
                    total_size = sum(f.stat().st_size for f in m_path.glob("**/*") if f.is_file())
                    if total_size > 0:
                        return total_size / (1024 ** 3)

    # 2. Tablas de fallback estimadas en disco (GB) si el fichero no está en la ruta local estándar
    fallbacks = {
        # 11.46 GiB = tamaño real bf16 (6.2B params x 2 bytes), no el
        # checkpoint HF fragmentado en FP32 (23GB) -- ver nota arriba.
        "baseline": 11.46,
        "baseline-mdl": 11.46,
        "z_image_turbo_4b": 4.27,
        "z_image_turbo_6b": 5.50,
        "z_image_turbo_8b": 7.00,
        "z_image_turbo_12b": 10.50,
        "z_image_turbo_bf16exact": 11.46,
        "krea_2_turbo_4b": 4.27,
        "krea_2_turbo_6b": 5.50,
        "krea_2_turbo_8b": 7.00,
        "krea_2_turbo_12b": 10.50,
        "krea_2_turbo_bf16exact": 23.88,  # 25.64e9 bytes reales del .safetensors bf16
        "gguf_q2_k": 3.39,
        "gguf_q4_0": 4.27,
        "gguf_q5_0": 4.90,
        "gguf_q6_k": 5.50,
        "gguf_q8_0": 6.73,
    }
    
    if model_lower in fallbacks:
        return fallbacks[model_lower]
        
    # Nomenclatura nueva <Modelo>-A<E>-<S|L>: estimación bpw/8 x 6.2B params (solo si no hay fichero)
    m_a = re.search(r"-a(\d)-([sl])\b", model_lower)
    if m_a and "turbo" in model_lower:
        bpw = int(m_a.group(1)) + (0.25 if m_a.group(2) == "s" else 0.75)
        return 6.2e9 * bpw / 8 / (1024 ** 3)

    # Extracción por patrón "4b", "6b", "8b", "12b"
    match = re.search(r"(\d+b)", model_lower)
    if match:
        pattern_map = {
            "4b": 4.27,
            "6b": 5.50,
            "8b": 7.00,
            "12b": 10.50
        }
        if match.group(1) in pattern_map:
            return pattern_map[match.group(1)]

    return 0.0


def _resolve_model_weight_file(model_name, family_hint=None):
    """Ruta al .xeiron o .gguf de ESTA variante (None si no aplica, p.ej. baseline o un
    modelo del que solo tenemos el tamaño por fallback). Misma búsqueda que el paso 1 de
    get_model_size_gb(), pero devolviendo la ruta en vez del tamaño en disco."""
    model_lower = re.sub(r"-fusion$", "", model_name.lower())
    for s_dir_name in ("models-export", "models_export", "models"):
        s_dir = PROJECT_ROOT / s_dir_name
        if not s_dir.exists():
            continue
        for ext in ("xeiron", "gguf"):
            for f in sorted(s_dir.glob(f"**/*{model_lower}*.{ext}")):
                if f.exists() and not any(x.lower().endswith("-old") or x.lower().startswith("old") for x in f.parts[:-1]):
                    return f
    return None


def _bpw_real_xeiron(model_name):
    """Bits por peso REALES que midió el codificador (TOC del .xeiron: cuantizacion.bpw_medio).
    0.0 si el modelo no es un .xeiron o su contenedor no lo trae."""
    try:
        f = _resolve_model_weight_file(model_name)
        if f is None or f.suffix != ".xeiron":
            return 0.0
        from nucleo.common.reader import XeironReader
        toc = XeironReader(str(f), verify_sha256=False)._toc
        v = (toc.get("cuantizacion") or {}).get("bpw_medio")
        return float(v) if v else 0.0
    except Exception as e:
        print(f"[WARN] bpw real no disponible para {model_name}: {e}")
        return 0.0


def get_total_params(models, family_hint=None):
    """Nº total de parámetros del transformer, leído del TOC (sin cargar tensores) de
    CUALQUIER .xeiron/.gguf presente en el lote -- todas las variantes de un mismo modelo
    comparten arquitectura, solo cambian los bits por tensor, así que basta con encontrar
    una. Con esto, 'bits/peso reales' = tamaño_archivo_bytes*8/total_params es comparable
    directamente entre XEIRON y GGUF (y sirve de control: baseline bf16 debería salir ~16.0)."""
    for model in models:
        f = _resolve_model_weight_file(model, family_hint=family_hint)
        if f is None:
            continue
        try:
            if f.suffix == ".xeiron":
                from nucleo.common.reader import XeironReader
                reader = XeironReader(str(f))
                total = 0
                for k in reader.keys():
                    entry = reader.get_entry(k)
                    n = 1
                    for d in entry.shape:
                        n *= int(d)
                    total += n
                if total > 0:
                    return total
            elif f.suffix == ".gguf":
                import gguf
                reader = gguf.GGUFReader(str(f))
                total = sum(int(t.n_elements) for t in reader.tensors)
                if total > 0:
                    return total
        except Exception as e:
            print(f"   [WARN] No se pudo leer {f.name} para contar parametros: {e}")
            continue

    # Ultimo recurso: ningun nombre de variante caso con un .xeiron/.gguf real (p.ej. lote
    # solo con GGUF, cuyos ficheros no llevan el prefijo "gguf_" del nombre de la variante).
    # Cualquier .xeiron/.gguf de la MISMA familia sirve igual, asi que se coge el primero que haya.
    for patron, ext in ((PROJECT_ROOT / "models-export").glob("**/*.xeiron"), "xeiron"), \
                       ((PROJECT_ROOT / "models").glob("gguf-*/**/*.gguf"), "gguf"):
        for f in sorted(patron):
            if family_hint and not any(tok in f.stem.lower() for tok in family_hint.split() if len(tok) > 3):
                continue
            try:
                if ext == "xeiron":
                    from nucleo.common.reader import XeironReader
                    reader = XeironReader(str(f))
                    total = sum(int(math.prod(reader.get_entry(k).shape)) for k in reader.keys())
                else:
                    import gguf
                    total = sum(int(t.n_elements) for t in gguf.GGUFReader(str(f)).tensors)
                if total > 0:
                    return total
            except Exception:
                continue
    return 0


def get_bits_per_weight(size_gb, total_params):
    """bits/peso REALES (incluye header, anillos, tensores passthrough en bf16, todo):
    tamaño de archivo en bits / parámetros totales. Directamente comparable al 'Q4_K',
    'Q6_K' etc. de GGUF, que igualmente promedia bits distintos por tensor."""
    if total_params <= 0 or size_gb <= 0:
        return 0.0
    return (size_gb * (1024 ** 3) * 8) / total_params


def load_shapes_and_dtypes(capas=None):
    """Devuelve (shapes, dtypes) por nombre de capa para las tarjetas del reporte.

    Fuente principal: el propio listado de capas del .json de compare_mse.py (campo
    'shape' por capa, escrito desde el header safetensors del modelo base). Fuente
    secundaria (legado): un manifiesto mQeCa_quantization_manifest.json DENTRO del
    proyecto (models-work/**). Antes apuntaba a un repo externo
    que ya no existe, con lo que TODAS las shapes salian 'N/A' en silencio."""
    shapes = {}
    dtypes = {}
    for capa in (capas or []):
        nombre = capa.get("name")
        if nombre and capa.get("shape"):
            shapes[nombre] = "x".join(map(str, capa["shape"]))
    if shapes:
        return shapes, dtypes
    manifest_path = next(PROJECT_ROOT.glob("models-work/**/mQeCa_quantization_manifest.json"), None)
    if manifest_path is not None and manifest_path.exists():
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            layers = data.get("layers", {})
            for name, info in layers.items():
                shapes[name] = "x".join(map(str, info.get("shape", [])))
                dtypes[name] = str(info.get("dtype", "")).replace("torch.", "")
        except Exception:
            pass
    return shapes, dtypes

def _parse_mse_json(log_path):
    """Lee el .json que compare_mse.py genera junto al .txt (mismo nombre base) y lo
    traduce al dict que espera el reporte. Preferido sobre el parseo de texto: esquema
    estable ({total_layers, mse_mean, sqnr_mean_db, cos_sim_mean, layers:[{name, format,
    mse, sqnr_db, cos_sim}]}) y sin regex que se desincronice al cambiar el formato de
    impresion. Devuelve None si no hay json utilizable, para que el llamante siga con el
    parseo de texto."""
    candidatos = [log_path.with_suffix(".json")]
    try:
        base_dir = Path(__file__).resolve().parents[5]
        candidatos.append(base_dir / "logs" / (log_path.stem + ".json"))
    except Exception:
        pass

    for cand in candidatos:
        try:
            if not cand.exists():
                continue
            with open(cand, "r", encoding="utf-8") as f:
                data = json.load(f)
            capas = data.get("layers")
            if not capas:
                continue
            shapes_map, dtypes_map = load_shapes_and_dtypes(capas)
            metrics = {
                "ok": True,
                "total_capas": int(data.get("total_layers", len(capas))),
                "mse_medio": float(data.get("mse_mean", 0.0)),
                "mae_medio": 0.0,
                "sqnr_medio": float(data.get("sqnr_mean_db", 0.0)),
                "cos_medio": float(data.get("cos_sim_mean", 0.0)),
                "ortho_medio": 0.0,
                "cond_medio": 1.0,
                "blocks": {},
                "criticas": [],
                "capas_list": [],
            }
            for capa in capas:
                nombre = capa.get("name", "")
                clean_name = nombre.replace("transformer.", "")
                entry = {
                    "capa": nombre,
                    "mse": float(capa.get("mse", 0.0)),
                    "sqnr": float(capa.get("sqnr_db", 0.0)),
                    "cos": float(capa.get("cos_sim", 0.0)),
                    "shape": shapes_map.get(clean_name, "N/A"),
                    "dtype": capa.get("format") or dtypes_map.get(clean_name, "N/A"),
                    "clean_name": clean_name,
                }
                metrics["capas_list"].append(entry)
                if entry["sqnr"] < 15.0:
                    metrics["criticas"].append(entry)
            return metrics
        except Exception:
            continue
    return None


def parse_mse_log(log_path):
    metrics = {
        "ok": False,
        "total_capas": 0,
        "mse_medio": 0.0,
        "mae_medio": 0.0,
        "sqnr_medio": 0.0,
        "cos_medio": 0.0,
        "ortho_medio": 0.0,
        "cond_medio": 1.0,
        "blocks": {},
        "criticas": [],
        "capas_list": []
    }
    
    if not log_path.exists():
        return metrics

    # [FIX 2026-09-14] compare_mse.py escribe HOY una tabla de columnas fijas
    # ("<capa> | <formato> | <mse> | <sqnr> | <cos>") y un resumen titulado
    # "RESUMEN GLOBAL DEL TRIBUNAL", pero el parser de texto de mas abajo espera el
    # formato ANTIGUO ("Capa: X | MSE: Y | SQNR: Z dB | Cos: W" y
    # "[TRIBUNAL] RESUMEN GLOBAL DEL TRIBUNAL GEOMETRICO"). Resultado: 0 lineas casaban,
    # `capas_list`/`criticas` quedaban vacias y la seccion 2 del reporte
    # ("Analisis de Fidelidad Espectral por Bloque") salia con 13 cabeceras y ni una
    # tabla -- incluida la lista de "Capas Criticas (SQNR < 15 dB)", que es el detector
    # que en su dia encontro los 23 tensores catastroficos de calib x Hadamard.
    # Se prioriza el .json que compare_mse.py ya genera (esquema estable, sin regex);
    # si no existe, se parsea la tabla actual; el formato antiguo se sigue soportando.
    json_metrics = _parse_mse_json(log_path)
    if json_metrics is not None:
        return json_metrics

    try:
        with open(log_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        in_summary = False
        in_depth_scanner = False

        # Cargar mapeo de formas y dtypes para completar tarjetas
        shapes_map, dtypes_map = load_shapes_and_dtypes()

        for line in lines:
            # Formato TABLA actual: "<capa> | <formato> | <mse> | <sqnr> | <cos>".
            # Se exige que el primer campo parezca un nombre de capa (con punto) y que
            # los tres ultimos sean numeros, para no tragarse la cabecera ni los
            # separadores de "===".
            if "|" in line and "Capa Auditada" not in line and not line.startswith("-"):
                partes = [p.strip() for p in line.split("|")]
                if len(partes) == 5 and "." in partes[0]:
                    try:
                        t_mse, t_sqnr, t_cos = float(partes[2]), float(partes[3]), float(partes[4])
                    except ValueError:
                        t_mse = None
                    if t_mse is not None:
                        clean_name = partes[0].replace("transformer.", "")
                        shapes_map_l, dtypes_map_l = shapes_map, dtypes_map
                        entry = {
                            "capa": partes[0],
                            "mse": t_mse,
                            "sqnr": t_sqnr,
                            "cos": t_cos,
                            "shape": shapes_map_l.get(clean_name, "N/A"),
                            "dtype": partes[1] or dtypes_map_l.get(clean_name, "N/A"),
                            "clean_name": clean_name,
                        }
                        metrics["capas_list"].append(entry)
                        metrics["ok"] = True
                        if t_sqnr < 15.0:
                            metrics["criticas"].append(entry)
                        continue

            # Resumen del formato actual ("RESUMEN GLOBAL DEL TRIBUNAL", campos con "->")
            if "Capas Evaluadas" in line:
                try:
                    metrics["total_capas"] = int(line.split(":")[-1].strip())
                except ValueError:
                    pass
            elif "MSE Medio" in line and "->" in line:
                try:
                    metrics["mse_medio"] = float(line.split(":")[-1].strip())
                except ValueError:
                    pass
            elif "SQNR Medio" in line and "->" in line:
                try:
                    metrics["sqnr_medio"] = float(line.split(":")[-1].strip().replace("dB", "").strip())
                except ValueError:
                    pass
            elif "Similitud Coseno" in line and "->" in line:
                try:
                    metrics["cos_medio"] = float(line.split(":")[-1].strip())
                except ValueError:
                    pass

            if "Capa:" in line and "MSE:" in line:
                match = re.search(r"Capa:\s*([^\s|]+)\s*\|\s*MSE:\s*([^\s|]+)\s*\|\s*SQNR:\s*([^\s|]+)\s*dB\s*\|\s*Cos:\s*([^\s|]+)", line)
                if match:
                    layer_name = match.group(1)
                    try:
                        l_mse = float(match.group(2))
                        l_sqnr = float(match.group(3))
                        l_cos = float(match.group(4))
                        
                        # Limpiar nombre para buscar en manifiesto
                        clean_name = layer_name.replace("transformer.", "")
                        shape_str = shapes_map.get(clean_name, "N/A")
                        dtype_str = dtypes_map.get(clean_name, "N/A")
                        
                        entry = {
                            "capa": layer_name,
                            "mse": l_mse,
                            "sqnr": l_sqnr,
                            "cos": l_cos,
                            "shape": shape_str,
                            "dtype": dtype_str,
                            "clean_name": clean_name
                        }
                        
                        metrics["capas_list"].append(entry)
                        if l_sqnr < 15.0:
                            metrics["criticas"].append(entry)
                    except ValueError:
                        pass

            if "[TRIBUNAL] RESUMEN GLOBAL DEL TRIBUNAL GEOMÉTRICO" in line:
                in_summary = True
                metrics["ok"] = True
                continue
            if in_summary:
                if "Total Capas Comparadas" in line:
                    metrics["total_capas"] = int(line.split(":")[-1].strip())
                elif "MSE Medio" in line:
                    metrics["mse_medio"] = float(line.split(":")[-1].strip())
                elif "MAE Medio" in line:
                    metrics["mae_medio"] = float(line.split(":")[-1].strip())
                elif "SQNR Medio" in line:
                    val = line.split(":")[-1].replace("dB", "").strip()
                    metrics["sqnr_medio"] = float(val)
                elif "Similitud de Coseno Media" in line:
                    metrics["cos_medio"] = float(line.split(":")[-1].strip())
                elif "Desviación Ortogonal Med" in line:
                    metrics["ortho_medio"] = float(line.split(":")[-1].strip())
                elif "Nro Condicionamiento SVD" in line:
                    metrics["cond_medio"] = float(line.split(":")[-1].strip())
                elif "--------------------------------------------------------" in line or "ESCÁNER DE PROFUNDIDAD" in line:
                    in_summary = False
                    
            if "ESCÁNER DE PROFUNDIDAD: ANÁLISIS ESPECTRAL POR BLOQUE" in line:
                in_depth_scanner = True
                continue
            if in_depth_scanner:
                if "==========================================================" in line:
                    in_depth_scanner = False
                elif "|" in line and "Bloque Identificado" not in line and "---" not in line:
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) >= 5:
                        block_name = parts[0]
                        try:
                            b_mse = float(parts[1])
                            b_sqnr = float(parts[2])
                            b_ortho = float(parts[3])
                            b_cond = float(parts[4]) if "inf" not in parts[4].lower() else 999.0
                            metrics["blocks"][block_name] = {
                                "mse": b_mse,
                                "sqnr": b_sqnr,
                                "ortho": b_ortho,
                                "cond": b_cond
                            }
                        except ValueError:
                            pass
    except Exception as e:
        print(f"   [WARN] Error parseando log MSE {log_path}: {e}")
        metrics["ok"] = False
        
    return metrics

_MEMO_IMG = {}


def _memo_imagen(f):
    import functools

    @functools.wraps(f)
    def w(base_path, test_path):
        k = (str(base_path), str(test_path))
        if k not in _MEMO_IMG:
            _MEMO_IMG[k] = f(base_path, test_path)
        return _MEMO_IMG[k]
    return w


@_cronometrada
@_memo_imagen
def compute_image_metrics(base_path, test_path):
    try:
        img_base = cv2.imread(str(base_path))
        img_test = cv2.imread(str(test_path))
        if img_base is None or img_test is None:
            return None, None, None, None
            
        if img_base.shape != img_test.shape:
            img_test = cv2.resize(img_test, (img_base.shape[1], img_base.shape[0]))
            
        p = psnr(img_base, img_test)
        if not np.isfinite(p):
            # Imagenes pixel-identicas (MSE=0, p.ej. baseline-MDL vs baseline en
            # algun prompt donde ambos motores no divergen) -- psnr() de skimage
            # devuelve inf sin capar, rompiendo el formato de las tablas y
            # cualquier calculo de promedio/percentil aguas abajo.
            p = 99.99
        s_base = cv2.resize(img_base, (256, 256))
        s_test = cv2.resize(img_test, (256, 256))
        s = ssim(s_base, s_test, channel_axis=2)
        
        # Calcular diferencia absoluta media de píxeles
        diff = cv2.absdiff(img_base, img_test)
        mean_pixel_diff = float(np.mean(diff))
        
        # Calcular correlación de histograma de Value/Luminancia en HSV
        base_hsv = cv2.cvtColor(img_base, cv2.COLOR_BGR2HSV)
        test_hsv = cv2.cvtColor(img_test, cv2.COLOR_BGR2HSV)
        hist_base = cv2.calcHist([base_hsv], [2], None, [256], [0, 256])
        hist_test = cv2.calcHist([test_hsv], [2], None, [256], [0, 256])
        cv2.normalize(hist_base, hist_base, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        cv2.normalize(hist_test, hist_test, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        hist_corr = float(cv2.compareHist(hist_base, hist_test, cv2.HISTCMP_CORREL))
        
        return p, s, mean_pixel_diff, hist_corr
    except Exception as e:
        print(f"   [WARN] Error calculando métricas de imagen {test_path.name}: {e}")
        return None, None, None, None

@_cronometrada
def generate_diff_heatmap(base_path, test_path, out_path):
    try:
        img_base = cv2.imread(str(base_path))
        img_test = cv2.imread(str(test_path))
        if img_base is None or img_test is None:
            return False
            
        if img_base.shape != img_test.shape:
            img_test = cv2.resize(img_test, (img_base.shape[1], img_base.shape[0]))
            
        diff = cv2.absdiff(img_base, img_test)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        cv2.normalize(diff_gray, diff_gray, 0, 255, cv2.NORM_MINMAX)
        heatmap = cv2.applyColorMap(diff_gray, cv2.COLORMAP_JET)
        cv2.imwrite(str(out_path), heatmap)
        return True
    except Exception as e:
        print(f"   [WARN] Falló la creación del mapa de calor forense: {e}")
        return False

@_cronometrada
def generate_histogram_heatmap(base_path, test_path, out_path):
    try:
        img_base = cv2.imread(str(base_path))
        img_test = cv2.imread(str(test_path))
        if img_base is None or img_test is None:
            return False
            
        if img_base.shape != img_test.shape:
            img_test = cv2.resize(img_test, (img_base.shape[1], img_base.shape[0]))
            
        # 1. Espacio de color HSV (recomendado)
        base_hsv = cv2.cvtColor(img_base, cv2.COLOR_BGR2HSV)
        test_hsv = cv2.cvtColor(img_test, cv2.COLOR_BGR2HSV)
        
        # 2. Histogramas 2D (Hue, Saturation) normalizados
        hist_base = cv2.calcHist([base_hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        hist_test = cv2.calcHist([test_hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(hist_base, hist_base, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(hist_test, hist_test, 0, 1, cv2.NORM_MINMAX)
        
        # 3. Diferencia absoluta entre contenedores (bins)
        hist_diff = cv2.absdiff(hist_base, hist_test)
        
        # 4. Retroproyección (Backprojection) Pixel-wise
        backproj = cv2.calcBackProject([test_hsv], [0, 1], hist_diff, [0, 180, 0, 256], 1)
        
        # Integrar también diferencia absoluta de LAB (para cambios locales precisos de color/luminancia)
        base_lab = cv2.cvtColor(img_base, cv2.COLOR_BGR2LAB).astype(np.float32)
        test_lab = cv2.cvtColor(img_test, cv2.COLOR_BGR2LAB).astype(np.float32)
        diff_lab = np.sqrt(np.sum((base_lab - test_lab) ** 2, axis=2))
        cv2.normalize(diff_lab, diff_lab, 0, 255, cv2.NORM_MINMAX)
        diff_lab = diff_lab.astype(np.uint8)
        
        # Combinar retroproyección global con diferencia local
        combined_mask = cv2.addWeighted(backproj, 0.6, diff_lab, 0.4, 0)
        
        # 5. Suavizado (Gaussian Blur)
        smoothed = cv2.GaussianBlur(combined_mask, (7, 7), 0)
        
        # 6. Normalización y Mapa de Calor (JET)
        cv2.normalize(smoothed, smoothed, 0, 255, cv2.NORM_MINMAX)
        heatmap = cv2.applyColorMap(smoothed, cv2.COLORMAP_JET)
        
        # Superponer sutilmente sobre la imagen original (escala de grises)
        img_gray = cv2.cvtColor(img_test, cv2.COLOR_BGR2GRAY)
        img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
        final_heatmap = cv2.addWeighted(heatmap, 0.75, img_color, 0.25, 0)
        
        cv2.imwrite(str(out_path), final_heatmap)
        return True
    except Exception as e:
        print(f"   [WARN] Falló la creación del mapa de calor de histograma: {e}")
        return False

def load_cache(cache_path):
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                data.setdefault("forensics", {})
                return data
        except Exception:
            pass
    return {"traces": {}, "latents": {}, "forensics": {}}

def save_cache(cache_path, cache_data):
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"  [WARN] No se pudo guardar la caché: {e}")

def parse_trace_file_cached(trace_path, cache_data):
    if not trace_path.exists():
        return None
    
    try:
        parent_dir = trace_path.parent.name
        file_key = f"{parent_dir}/{trace_path.name}"
    except Exception:
        file_key = trace_path.name
        
    stat = trace_path.stat()
    file_mtime = stat.st_mtime
    file_size = stat.st_size
    
    cached_entry = cache_data["traces"].get(file_key)
    if cached_entry and cached_entry.get("mtime") == file_mtime and cached_entry.get("size") == file_size:
        return cached_entry["metrics"]
    
    print(f"   [+] Parseando traza: {trace_path.name} ({file_size/(1024*1024):.1f} MB)...")
    try:
        if trace_path.suffix == ".gz":
            import gzip
            with gzip.open(trace_path, "rt", encoding="utf-8") as f:
                data = json.load(f)
        else:
            with open(trace_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        
        if isinstance(data, list):
            events = data
        else:
            events = data.get("traceEvents", [])
        
        gpu_kernel_time = 0.0
        launch_overhead = 0.0
        attn_kernel_time = 0.0
        quant_kernel_time = 0.0
        cpu_op_count = 0
        
        for ev in events:
            ph = ev.get("ph")
            cat = ev.get("cat", "")
            name = ev.get("name", "")
            dur = ev.get("dur", 0.0) # en microsegundos
            
            if cat == "cpu_op":
                cpu_op_count += 1
                
            if ph == "X":
                if cat == "kernel":
                    gpu_kernel_time += dur
                    name_lower = name.lower()
                    if "attention" in name_lower or "fmha" in name_lower or "cutlass" in name_lower:
                        attn_kernel_time += dur
                    if "mqeca" in name_lower or "gemm" in name_lower or "quant" in name_lower:
                        quant_kernel_time += dur
                
                if name == "cudaLaunchKernel":
                    launch_overhead += dur
                    
        metrics = {
            "gpu_kernel_time_ms": gpu_kernel_time / 1000.0,
            "launch_overhead_ms": launch_overhead / 1000.0,
            "attn_kernel_time_ms": attn_kernel_time / 1000.0,
            "quant_kernel_time_ms": quant_kernel_time / 1000.0,
            "cpu_op_count": cpu_op_count
        }
        
        cache_data["traces"][file_key] = {
            "mtime": file_mtime,
            "size": file_size,
            "metrics": metrics
        }
        
        # Liberar memoria explícitamente
        del data
        gc.collect()
        
        return metrics
    except Exception as e:
        print(f"   [WARN] Error procesando traza {trace_path.name}: {e}")
        return None

def compute_latent_entropy(latent_tensor, bins=100):
    flat = latent_tensor.flatten().numpy()
    hist, _ = np.histogram(flat, bins=bins, density=True)
    return float(scipy_entropy(hist + 1e-10))

def compare_latents_cached(base_lat_path, test_lat_path, cache_data):
    if not base_lat_path.exists() or not test_lat_path.exists():
        return None
        
    try:
        parent_dir = test_lat_path.parent.name
        file_key = f"{parent_dir}/{test_lat_path.name}"
    except Exception:
        file_key = test_lat_path.name
        
    stat = test_lat_path.stat()
    file_mtime = stat.st_mtime
    file_size = stat.st_size
    
    cached_entry = cache_data["latents"].get(file_key)
    if cached_entry and cached_entry.get("mtime") == file_mtime and cached_entry.get("size") == file_size:
        return cached_entry["metrics"]
        
    try:
        base_lat = torch.load(base_lat_path, map_location="cpu", weights_only=True).float()
        test_lat = torch.load(test_lat_path, map_location="cpu", weights_only=True).float()
        
        b_flat = base_lat.flatten()
        t_flat = test_lat.flatten()
        
        mse = torch.mean((b_flat - t_flat) ** 2).item()
        mae = torch.mean(torch.abs(b_flat - t_flat)).item()
        
        cos_sim = torch.nn.functional.cosine_similarity(b_flat, t_flat, dim=0).item()
        
        signal_power = torch.mean(b_flat ** 2).item()
        if mse > 0:
            sqnr = 10 * math.log10(signal_power / mse)
        else:
            sqnr = 99.99  # Infinito
            
        entropy = compute_latent_entropy(test_lat)
        
        metrics = {
            "latent_mse": mse,
            "latent_mae": mae,
            "latent_cosine": cos_sim,
            "latent_sqnr": sqnr,
            "latent_entropy": entropy
        }
        
        cache_data["latents"][file_key] = {
            "mtime": file_mtime,
            "size": file_size,
            "metrics": metrics
        }
        
        # Liberar memoria
        del base_lat
        del test_lat
        gc.collect()
        
        return metrics
    except Exception as e:
        print(f"   [WARN] Error comparando latentes {test_lat_path.name}: {e}")
        return None

def generate_execution_profile_plot(model_trace_stats, output_path):
    models = list(model_trace_stats.keys())
    if not models:
        return
        
    launch_overheads = []
    quant_kernels = []
    attn_kernels = []
    other_kernels = []
    
    for m in models:
        stats = model_trace_stats[m]
        total_gpu = stats.get("gpu_kernel_time_ms", 0.0)
        attn = stats.get("attn_kernel_time_ms", 0.0)
        quant = stats.get("quant_kernel_time_ms", 0.0)
        other = max(0.0, total_gpu - attn - quant)
        launch = stats.get("launch_overhead_ms", 0.0)
        
        # Convertir a segundos
        launch_overheads.append(launch / 1000.0)
        quant_kernels.append(quant / 1000.0)
        attn_kernels.append(attn / 1000.0)
        other_kernels.append(other / 1000.0)
        
    y_pos = np.arange(len(models))
    
    # Rediseñar figsize y fuentes
    fig, ax = plt.subplots(figsize=(8.5, max(3.5, len(models) * 0.65)), facecolor='#0b0f19')
    ax.set_facecolor('#111625')
    
    c_attn = '#00f2fe'   # azul neón
    c_quant = '#39ff14'  # verde neón
    c_other = '#818cf8'  # violeta
    c_launch = '#ff007f' # rosa neón
    
    b1 = ax.barh(y_pos, attn_kernels, color=c_attn, label='Atención GPU')
    b2 = ax.barh(y_pos, quant_kernels, left=attn_kernels, color=c_quant, label='Cuantización/GEMM GPU')
    
    left_3 = np.array(attn_kernels) + np.array(quant_kernels)
    b3 = ax.barh(y_pos, other_kernels, left=left_3, color=c_other, label='Otros GPU Kernels')
    
    left_4 = left_3 + np.array(other_kernels)
    b4 = ax.barh(y_pos, launch_overheads, left=left_4, color=c_launch, label='Sobrecarga Launch CUDA')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels([etq(m) for m in models], color='#f3f4f6', fontweight='bold', fontsize=10)
    ax.set_xlabel('Tiempo de Ejecución Promedio (segundos)', color='#9ca3af', fontsize=11, fontweight='bold', labelpad=8)
    ax.set_title('Perfil de Inferencia GPU (Trazas del Sistema)', color='#f3f4f6', fontsize=14, fontweight='bold', pad=12)
    
    ax.grid(True, axis='x', linestyle='--', alpha=0.08, color='#ffffff')
    ax.set_axisbelow(True)
    
    for spine in ax.spines.values():
        spine.set_color((1.0, 1.0, 1.0, 0.05))
        
    ax.tick_params(colors='#9ca3af', labelsize=10)
    
    ax.legend(loc='lower right', facecolor='#111625', edgecolor=(1.0, 1.0, 1.0, 0.05), labelcolor='#f3f4f6', fontsize=9)
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()


def get_model_color(m):
    m_lower = m.lower()
    if m_lower == 'baseline':
        return '#00f2fe'
    elif m_lower == 'mqeca_int4':
        return '#39ff14'
    elif 'gguf' in m_lower:
        if 'q2' in m_lower: return '#60a5fa'
        elif 'q4' in m_lower: return '#3b82f6'
        elif 'q5' in m_lower: return '#2563eb'
        elif 'q6' in m_lower: return '#1d4ed8'
        elif 'q8' in m_lower: return '#1e3a8a'
        return '#3b82f6'
    elif 'z_image_turbo' in m_lower or 'xeiron' in m_lower or 'krea' in m_lower or not 'gguf' in m_lower:
        m_a = re.search(r'-a(\d)-([sl])\b', m_lower)
        if m_a:
            return {'4': '#fb923c', '5': '#f97316', '6': '#ea580c', '7': '#c2410c', '8': '#9a3412'}.get(m_a.group(1), '#f97316')
        if '2b' in m_lower: return '#fdba74'
        elif '4b' in m_lower: return '#fb923c'
        elif '6b' in m_lower: return '#f97316'
        elif '8b' in m_lower: return '#ea580c'
        return '#f97316'
    return '#818cf8'

def generate_forensic_plots(target_dir, models, prompts_list, model_stats):
    plots_dir = target_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # El original solo es referencia valida si corrio residente; con offload sus cifras
    # (VRAM minima, tiempo inflado) engañan, asi que se dibuja rayado y anotado.
    base_invalido = any(
        model_stats.get(m, {}).get("vram_saved_percent") is None
        and not model_stats.get(m, {}).get("no_ejecutado")
        and not m.lower().startswith("baseline")
        for m in models
    )

    def _marcar_original(ax, bars):
        if not base_invalido:
            return
        for m, bar in zip(models, bars):
            if m.lower().startswith("baseline"):
                bar.set_hatch('//'); bar.set_alpha(0.45)
                ax.annotate('con offload\n(no comparable)', xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 22), textcoords="offset points", ha='center', va='bottom',
                            color='#fbbf24', fontsize=8, fontweight='bold')

    # 1. Curva de Pareto
    try:
        fig, ax = plt.subplots(figsize=(15, 9.5), facecolor='#0b0f19')
        ax.set_facecolor('#111625')
        # El baseline BF16 no tiene SQNR de cuantizacion real (compararlo
        # consigo mismo es indefinido/infinito) -- se excluye del Pareto en
        # vez de inventarle una cota superior arbitraria. Su coste de VRAM ya
        # se ve en "Huella de VRAM Peak por Modelo".
        points = []
        for m in models:
            if m.lower().startswith("baseline"):
                continue
            stats = model_stats.get(m, {})
            metric_x = stats.get("avg_vram_gb", 0.0)
            sqnr = stats.get("avg_latent_sqnr_db", 0.0)

            color = get_model_color(m)
            ax.scatter(metric_x, sqnr, color=color, s=120, zorder=5, edgecolors='white', linewidths=1.2)
            points.append((metric_x, sqnr, etq_graf(m)))

        ax.set_xlabel('Peak VRAM Promedio (GB)', color='#9ca3af', fontsize=11, fontweight='bold', labelpad=8)
        ax.set_ylabel('SQNR Latente Promedio (dB)', color='#9ca3af', fontsize=11, fontweight='bold', labelpad=8)
        ax.set_title('Frontera de Pareto: Fidelidad Latente vs Consumo VRAM', color='#f3f4f6', fontsize=14, fontweight='bold', pad=12)
        ax.grid(True, linestyle='--', alpha=0.08, color='#ffffff')
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color((1.0, 1.0, 1.0, 0.05))
        ax.tick_params(colors='#9ca3af', labelsize=10)
        plt.tight_layout()
        import plots_estilo as _pe
        _pe.etiquetar(fig, ax, [(px_, py_, lb_, '#f3f4f6') for px_, py_, lb_ in points])
        plt.savefig(plots_dir / "pareto_spectral.png", dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close()
    except Exception as e:
        print(f"[ERROR] Pareto plot: {e}")

    # 2. Latencia Promedio
    try:
        bar_width_in = max(12, len(models) * 0.75)
        fig, ax = plt.subplots(figsize=(max(11, len(models) * 1.1), 5.6), facecolor='#0b0f19')
        ax.set_facecolor('#111625')
        latencies = [model_stats[m].get("avg_time_s", 0.0) for m in models]
        x_pos = np.arange(len(models))
        colors = [get_model_color(m) for m in models]
        bars = ax.bar(x_pos, latencies, color=colors, width=0.5, zorder=3)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}s', xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', color='#f3f4f6', fontsize=9, fontweight='bold')
        _marcar_original(ax, bars)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([etq_graf(m) for m in models], color='#f3f4f6', fontweight='bold', fontsize=9,
                            rotation=45, ha='right')
        ax.set_ylabel('Segundos por imagen', color='#9ca3af', fontsize=11, fontweight='bold', labelpad=8)
        ax.set_title('Latencia Media de Inferencia por Modelo', color='#f3f4f6', fontsize=14, fontweight='bold', pad=12)
        ax.grid(True, axis='y', linestyle='--', alpha=0.08, color='#ffffff')
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color((1.0, 1.0, 1.0, 0.05))
        ax.tick_params(colors='#9ca3af', labelsize=10)
        plt.tight_layout()
        plt.savefig(plots_dir / "latency_bar.png", dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close()
    except Exception as e:
        print(f"[ERROR] Latency plot: {e}")

    # 3. Peak VRAM
    try:
        bar_width_in = max(12, len(models) * 0.75)
        fig, ax = plt.subplots(figsize=(max(11, len(models) * 1.1), 5.6), facecolor='#0b0f19')
        ax.set_facecolor('#111625')
        vrams = [model_stats[m].get("avg_vram_gb", 0.0) for m in models]
        x_pos = np.arange(len(models))
        colors = [get_model_color(m) for m in models]
        bars = ax.bar(x_pos, vrams, color=colors, width=0.5, zorder=3)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f} GB', xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', color='#f3f4f6', fontsize=9, fontweight='bold')
        _marcar_original(ax, bars)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([etq_graf(m) for m in models], color='#f3f4f6', fontweight='bold', fontsize=9,
                            rotation=45, ha='right')
        ax.set_ylabel('Peak VRAM (GB)', color='#9ca3af', fontsize=11, fontweight='bold', labelpad=8)
        ax.set_title('Huella de VRAM Peak por Modelo', color='#f3f4f6', fontsize=14, fontweight='bold', pad=12)
        ax.grid(True, axis='y', linestyle='--', alpha=0.08, color='#ffffff')
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color((1.0, 1.0, 1.0, 0.05))
        ax.tick_params(colors='#9ca3af', labelsize=10)
        plt.tight_layout()
        plt.savefig(plots_dir / "vram_bar.png", dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close()
    except Exception as e:
        print(f"[ERROR] VRAM plot: {e}")

    # 3b. Tasa-distorsion: SQNR del PESO vs bits por peso, con la referencia gaussiana
    # R(D): SQNR = 6.02 dB por bit. Los pesos reales no son gaussianos, asi que la recta es
    # una referencia y no un limite estricto.
    try:
        pts = []
        for m in models:
            if m.lower().startswith("baseline"):
                continue
            st = model_stats.get(m, {})
            bpw = st.get("bits_per_weight", 0.0)
            sq = st.get("sqnr_peso_grafica", 0.0)
            if bpw > 0 and sq > 0 and not st.get("no_ejecutado"):
                pts.append((m, bpw, sq))
        if len(pts) >= 2:
            fig, ax = plt.subplots(figsize=(15, 9.5), facecolor='#0b0f19')
            ax.set_facecolor('#111625')
            xs = [p_[1] for p_ in pts]
            x0, x1 = max(0.0, min(xs) - 0.6), max(xs) + 0.8
            xx = np.linspace(x0, x1, 50)
            ax.plot(xx, 6.02 * xx, linestyle='--', color='#fbbf24', linewidth=1.6, zorder=2,
                    label='Referencia gaussiana (6,02 dB por bit)')
            for m, bpw, sq in pts:
                ax.scatter(bpw, sq, color=get_model_color(m), s=130, zorder=5, edgecolors='white', linewidths=1.2)
            ax.set_xlim(x0, x1)
            ax.set_xlabel('Bits por peso', color='#9ca3af', fontsize=11, fontweight='bold', labelpad=8)
            ax.set_ylabel('SQNR del peso (dB)', color='#9ca3af', fontsize=11, fontweight='bold', labelpad=8)
            ax.set_title('Tasa-distorsión: calidad del peso por bit invertido', color='#f3f4f6', fontsize=14, fontweight='bold', pad=12)
            leg = ax.legend(facecolor='#111625', edgecolor=(1, 1, 1, 0.1), labelcolor='#fbbf24', loc='lower right')
            ax.grid(True, linestyle='--', alpha=0.08, color='#ffffff')
            ax.set_axisbelow(True)
            for sp in ax.spines.values():
                sp.set_color((1.0, 1.0, 1.0, 0.05))
            ax.tick_params(colors='#9ca3af', labelsize=10)
            plt.tight_layout()
            import plots_estilo as _pe
            _pe.etiquetar(fig, ax, [(b_, s_, f"{etq_graf(m_)}  ({s_ - 6.02 * b_:+.1f} dB vs ref.)", '#f3f4f6') for m_, b_, s_ in pts])
            plt.savefig(plots_dir / "rate_distortion.png", dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
            plt.close()
    except Exception as e:
        print(f"[ERROR] Rate-distortion plot: {e}")

    # 4. Decaimiento SVD
    try:
        fig, ax = plt.subplots(figsize=(10, 5), facecolor='#0b0f19')
        ax.set_facecolor('#111625')
        has_data = False
        for m in models:
            if m == "baseline": continue
            blocks = model_stats[m].get("blocks", {})
            if not blocks: continue
            has_data = True
            sorted_block_names = sorted(list(blocks.keys()), key=lambda x: [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', x)])
            sqnrs = [blocks[b].get("sqnr", 0.0) for b in sorted_block_names]
            color = get_model_color(m)
            ax.plot(sorted_block_names, sqnrs, label=etq(m), color=color, marker='o', markersize=4, alpha=0.85, linewidth=1.5)
        
        if has_data:
            ax.set_ylabel('SQNR de Pesos del Bloque (dB)', color='#9ca3af', fontsize=11, fontweight='bold', labelpad=8)
            ax.set_title('Decaimiento de Calidad Espectral SVD por Bloque', color='#f3f4f6', fontsize=14, fontweight='bold', pad=12)
            plt.xticks(rotation=45, ha='right', color='#9ca3af', fontsize=9)
            ax.tick_params(colors='#9ca3af', labelsize=9)
            ax.grid(True, linestyle='--', alpha=0.08, color='#ffffff')
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_color((1.0, 1.0, 1.0, 0.05))
            ax.legend(facecolor='#111625', edgecolor=(1.0, 1.0, 1.0, 0.05), labelcolor='#f3f4f6', fontsize=10)
            plt.tight_layout()
            plt.savefig(plots_dir / "spectral_decay.png", dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close()
    except Exception as e:
        print(f"[ERROR] Spectral decay plot: {e}")

    # 5. Estabilidad Latencia
    try:
        fig, ax = plt.subplots(figsize=(10, 5), facecolor='#0b0f19')
        ax.set_facecolor('#111625')
        p_ids = [p["id"] for p in prompts_list]
        for m in models:
            times = []
            for p in prompts_list:
                metrics = p["metrics"].get(m, {})
                times.append(metrics.get("time_s", 0.0))
            color = get_model_color(m)
            ax.plot(p_ids, times, label=etq(m), color=color, marker='x', markersize=5, alpha=0.8, linewidth=1.5)
        
        ax.set_xlabel('ID del Prompt', color='#9ca3af', fontsize=11, fontweight='bold', labelpad=8)
        ax.set_ylabel('Tiempo de Inferencia (segundos)', color='#9ca3af', fontsize=11, fontweight='bold', labelpad=8)
        ax.set_title('Estabilidad de Latencia a lo Largo del Lote de Evaluación', color='#f3f4f6', fontsize=14, fontweight='bold', pad=12)
        ax.set_xticks(p_ids)
        ax.tick_params(colors='#9ca3af', labelsize=10)
        ax.grid(True, linestyle='--', alpha=0.08, color='#ffffff')
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color((1.0, 1.0, 1.0, 0.05))
        ax.legend(facecolor='#111625', edgecolor=(1.0, 1.0, 1.0, 0.05), labelcolor='#f3f4f6', fontsize=10)
        plt.tight_layout()
        plt.savefig(plots_dir / "latency_stability.png", dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close()
    except Exception as e:
        print(f"[ERROR] Latency stability plot: {e}")

    # 6. Estabilidad VRAM
    try:
        fig, ax = plt.subplots(figsize=(10, 5), facecolor='#0b0f19')
        ax.set_facecolor('#111625')
        p_ids = [p["id"] for p in prompts_list]
        for m in models:
            vrams = []
            vram_suelos = []
            for p in prompts_list:
                metrics = p["metrics"].get(m, {})
                vrams.append(metrics.get("vram_peak_gb", 0.0))
            color = get_model_color(m)
            ax.plot(p_ids, vrams, label=etq(m), color=color, marker='o', markersize=5, alpha=0.8, linewidth=1.5)
        
        ax.set_xlabel('ID del Prompt', color='#9ca3af', fontsize=11, fontweight='bold', labelpad=8)
        ax.set_ylabel('Peak VRAM (GB)', color='#9ca3af', fontsize=11, fontweight='bold', labelpad=8)
        ax.set_title('Huella Dinámica de VRAM a lo Largo del Lote de Evaluación', color='#f3f4f6', fontsize=14, fontweight='bold', pad=12)
        ax.set_xticks(p_ids)
        ax.tick_params(colors='#9ca3af', labelsize=10)
        ax.grid(True, linestyle='--', alpha=0.08, color='#ffffff')
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color((1.0, 1.0, 1.0, 0.05))
        ax.legend(facecolor='#111625', edgecolor=(1.0, 1.0, 1.0, 0.05), labelcolor='#f3f4f6', fontsize=10)
        plt.tight_layout()
        plt.savefig(plots_dir / "vram_stability.png", dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close()
    except Exception as e:
        print(f"[ERROR] VRAM stability plot: {e}")

def safe_float(val, default=0.0):
    """Convierte un valor a float de forma segura, manejando strings y Nones."""
    if val is None or isinstance(val, str):
        try:
            return float(val)
        except (ValueError, TypeError):
            return default
    return float(val)

def load_custom_prompts(prompts_file_path):
    prompts_to_run = []
    p_path = Path(prompts_file_path)
    if p_path.exists():
        if p_path.suffix.lower() == '.json':
            try:
                with open(p_path, 'r', encoding='utf-8') as f:
                    prompts_to_run = json.load(f)
            except Exception as e:
                print(f"[WARN] Error cargando JSON de prompts: {e}")
        else:
            try:
                with open(p_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and not line.startswith("//"):
                            prompts_to_run.append({"id": len(prompts_to_run) + 1, "dimension": "Custom", "prompt": line})
            except Exception as e:
                print(f"[WARN] Error cargando TXT de prompts: {e}")
    else:
        print(f"[WARN] Archivo de prompts no encontrado: {prompts_file_path}")
    return prompts_to_run

def _worker_forense(job):
    """Genera en un proceso aparte los mapas forenses que falten de una imagen (diffmap,
    histograma, Sobel, FFT). Devuelve (clave, fft_loss|None). Solo escribe ficheros nuevos
    con rutas distintas por trabajo, asi que es seguro en paralelo."""
    base, test, diffmap, histmap, sobel, fft, clave = job
    base, test = Path(base), Path(test)
    try:
        for p in (diffmap, histmap, sobel, fft):
            Path(p).parent.mkdir(parents=True, exist_ok=True)
        if not Path(diffmap).exists():
            generate_diff_heatmap(base, test, Path(diffmap))
        if not Path(histmap).exists():
            generate_histogram_heatmap(base, test, Path(histmap))
        if not Path(sobel).exists():
            generate_sobel_diff(base, test, Path(sobel))
        loss = None
        if not Path(fft).exists():
            loss = generate_fft_diff(base, test, Path(fft))
        return clave, loss
    except Exception as e:
        return clave, None


def _forense_paralelo(target_dir, models, runs, prompt_ids, cache_data, workers):
    """Pre-pasada paralela: rellena en disco los mapas forenses de todas las parejas
    (modelo, prompt) para que el bucle principal los encuentre ya hechos."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = []
    for model in models:
        if model == "baseline":
            continue
        base_folder = "baseline"
        if "mdl" in model.lower():
            for cand in ("baseline-MDL", "baseline-mdl"):
                if (target_dir / cand).exists() and any((target_dir / cand).glob("*.png")):
                    base_folder = cand
                    break
        for pid in prompt_ids:
            p_run = runs[model].get(str(pid))
            if not p_run or p_run.get("status") != "ok":
                continue
            b = next(iter(target_dir.glob(f"{base_folder}/prompt_{pid:03d}_*{base_folder}.png")), None)
            t = next(iter(target_dir.glob(f"{model}/prompt_{pid:03d}_*{model}.png")), None)
            if not b or not t:
                continue
            stem = t.stem
            d = target_dir / model
            rutas = [d / "diffmap" / (stem + "_diffmap.png"), d / "histmap" / (stem + "_histmap.png"),
                     d / "sobel" / (stem + "_sobel.png"), d / "fft" / (stem + "_fft.png")]
            if all(r.exists() for r in rutas):
                continue
            jobs.append((str(b), str(t), *map(str, rutas), f"{model}/{pid}"))
    if not jobs:
        return
    print(f"[INFO] Mapas forenses pendientes: {len(jobs)} imagenes, {workers} procesos en paralelo...")
    hechos = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for clave, loss in ex.map(_worker_forense, jobs, chunksize=1):
            hechos += 1
            if loss is not None:
                cache_data["forensics"].setdefault(clave, {})["fft_loss"] = loss
            if hechos % 10 == 0 or hechos == len(jobs):
                print(f"       ~> forenses {hechos}/{len(jobs)}")


def generate_report(target_dir_str, skip_quality=False, skip_trace=False, prompts_file=None, workers=None):
    _FASES.clear(); _ACUM.clear()
    _fase("Carga de modelos forenses (LPIPS, Inception)")
    if not skip_quality:
        init_forensic_models()
    _fase("Lectura de telemetria y caches")
    target_dir = Path(target_dir_str)
    model_prompt_forensics = {}
    telemetry_file = target_dir / "telemetry_stats.json"
    
    if not telemetry_file.exists():
        print(f"[FALLO] No se encontró telemetry_stats.json en {target_dir}")
        sys.exit(1)
        
    print(f"[*] Procesando lote: {target_dir.name}")
    
    with open(telemetry_file, "r", encoding="utf-8") as f:
        telemetry_data = json.load(f)
        
    runs = telemetry_data.get("runs", {})
    # Candidatos descartados (v5 de Krea 6b): no entran en el informe.
    runs = {k: v for k, v in runs.items() if "_v5_" not in k.lower()}
    _MODELOS_LOTE.clear(); _MODELOS_LOTE.update(k.lower() for k in runs)
    if not runs:
        print("[FALLO] No hay datos de corridas en el JSON de telemetría.")
        sys.exit(1)
        
    def model_sort_key(m):
        m_low = m.lower()
        if m_low == "baseline": return (0, 0, 0, m_low)
        group = 2 if "gguf" in m_low else 1
        # Extraer número de parámetros (ej: 4b -> 4, 12b -> 12)
        import re
        if m_low.startswith("baseline"):
            return (0, 0, 1 if m_low.endswith("-fusion") else 0, m_low)   # baseline y baseline-fusion juntos arriba
        match = re.search(r'(\d+)b', m_low)
        m_a = re.search(r'-a(\d)-([sl])\b', m_low)   # nomenclatura nueva A<E>-<S|L>
        if m_a:
            num = int(m_a.group(1))
            is_mixto = 1 if m_a.group(2) == "l" else 0
        else:
            num = int(match.group(1)) if match else 999
            # Para que 4b-c8b vaya justo después de 4b
            is_mixto = 1 if "c8b" in m_low else 0
        return (group, num, is_mixto, m_low)
        
    models = sorted(list(runs.keys()), key=model_sort_key)
    
    if "baseline" in models:
        models.remove("baseline")
        models.insert(0, "baseline")
        
    # Cargar y fusionar cachés descentralizados
    cache_data = {"traces": {}, "latents": {}, "forensics": {}}
    for model in models:
        model_cache_path = target_dir / model / "reports" / "advanced_metrics_cache.json"
        m_cache = load_cache(model_cache_path)
        cache_data["traces"].update(m_cache.get("traces", {}))
        cache_data["latents"].update(m_cache.get("latents", {}))
        cache_data["forensics"].update(m_cache.get("forensics", {}))

    # Compatibilidad hacia atrás: cargar también el caché monolítico antiguo si existe
    legacy_cache_path = target_dir / "advanced_metrics_cache.json"
    if legacy_cache_path.exists():
        legacy_cache = load_cache(legacy_cache_path)
        cache_data["traces"].update(legacy_cache.get("traces", {}))
        cache_data["latents"].update(legacy_cache.get("latents", {}))
        cache_data["forensics"].update(legacy_cache.get("forensics", {}))
        
    prompt_ids = set()
    for model in models:
        for pid in runs[model].keys():
            prompt_ids.add(int(pid))
    prompt_ids = sorted(list(prompt_ids))
    
    model_stats = {}
    # Parametros totales del transformer (TOC del primer .xeiron/.gguf que se encuentre en el
    # lote): permite calcular "bits/peso reales" para CADA variante (incluida baseline, que
    # deberia dar ~16.0 como control) y compararlo directamente con Q4_K/Q6_K/Q8_0 de GGUF.
    total_params = get_total_params(models, family_hint=" ".join(m.lower() for m in models))
    if total_params > 0:
        print(f"[INFO] Parametros totales (TOC): {total_params / 1e9:.2f}B -- bits/peso = tamano_archivo_bits / params")
    else:
        print("[WARN] No se encontro ningun .xeiron/.gguf en el lote: no se calculara bits/peso")
    prompts_list = []
    prompts_map = {p["id"]: p for p in BENCHMARK_PROMPTS}
    if prompts_file:
        custom_prompts = load_custom_prompts(prompts_file)
        if custom_prompts:
            print(f"[INFO] Cargados {len(custom_prompts)} prompts personalizados para el reporte desde {prompts_file}")
            prompts_map = {p["id"]: p for p in custom_prompts}
    
    _fase("Mapas forenses en paralelo (diff, histograma, sobel, fft)")
    if not skip_quality:
        if workers is None:
            workers = max(1, min(6, (os.cpu_count() or 4) - 2))
        if workers > 1:
            try:
                _forense_paralelo(target_dir, models, runs, prompt_ids, cache_data, workers)
            except Exception as e:
                print(f"[WARN] Pre-pasada paralela fallida ({e}); se sigue en serie.")

    _fase("Metricas por imagen y modelo (PSNR, SSIM, LPIPS, FID, trazas, latentes)")
    # Calcular métricas globales por modelo
    for model in models:
        generate_drift_chart(target_dir / model)
        run_dict = runs[model]
        times = []
        times_calentamiento = []
        vrams = []
        vram_suelos = []
        tflops_list = []
        gpus = []
        cpus = []
        rams = []
        
        ssims_list = []
        psnrs_list = []
        pixel_diffs_list = []
        hist_corrs_list = []
        lpips_list = []
        fft_loss_list = []
        
        latent_mses = []
        latent_maes = []
        latent_cosines = []
        latent_sqnrs = []
        latent_entropies = []
        
        base_images = {}
        base_folder = "baseline"
        if "mdl" in model.lower():
            if (target_dir / "baseline-MDL").exists() and any((target_dir / "baseline-MDL").glob("*.png")):
                base_folder = "baseline-MDL"
            elif (target_dir / "baseline-mdl").exists() and any((target_dir / "baseline-mdl").glob("*.png")):
                base_folder = "baseline-mdl"
        for pid in prompt_ids:
            for file in target_dir.glob(f"{base_folder}/prompt_{pid:03d}_*{base_folder}.png"):
                base_images[pid] = file
                break
        
        valid_idx = 0
        for pid in prompt_ids:
            pid_str = str(pid)
            if pid_str not in run_dict:
                continue
                
            p_run = run_dict[pid_str]
            if p_run.get("skipped", False) and not p_run.get("status") == "ok":
                continue
                
            if p_run.get("status") == "ok":
                t_val = safe_float(p_run.get("time_s", 0.0))
                v_val = safe_float(p_run.get("vram_peak_gb", 0.0))
                v_suelo_val = safe_float(p_run.get("vram_suelo_gb", 0.0))
                tf_val = safe_float(p_run.get("tflops", 0.0))
                
                is_overhead = (valid_idx < 2) or p_run.get("skip_speed_stats", False)
                if not is_overhead:
                    times.append(t_val)
                else:
                    times_calentamiento.append(t_val)

                vrams.append(v_val)
                vram_suelos.append(v_suelo_val)
                tflops_list.append(tf_val)
                valid_idx += 1
                
                mem = p_run.get("mem_details", {})
                if mem:
                    gpus.append(mem.get("gpu_percent_avg", 0.0))
                    cpus.append(mem.get("cpu_percent_avg", 0.0))
                    rams.append(mem.get("ram_used_gb_avg", 0.0))
                
                # Obtener slug para latentes
                p_info = prompts_map.get(pid, {"prompt": ""})
                slug = generate_slug(p_info["prompt"])
                
                # Métricas de imagen
                img_file = None
                for file in target_dir.glob(f"{model}/prompt_{pid:03d}_*{model}.png"):
                    img_file = file
                    break
                    
                if model != "baseline" and pid in base_images:
                    if skip_quality:
                        ssims_list.append(1.0)
                        psnrs_list.append(99.99)
                        pixel_diffs_list.append(0.0)
                        hist_corrs_list.append(1.0)
                        lpips_list.append(0.0)
                        fft_loss_list.append(0.0)
                        model_prompt_forensics[(model, pid)] = {
                            "lpips": 0.0,
                            "fft_loss": 0.0,
                            "sobel_path": "",
                            "fft_path": "",
                            "histmap_path": ""
                        }
                    else:
                        if img_file and img_file.exists() and base_images[pid].exists():
                            p_val, s_val, m_diff, h_corr = compute_image_metrics(base_images[pid], img_file)
                            if s_val is not None:
                                ssims_list.append(s_val)
                                psnrs_list.append(p_val)
                                pixel_diffs_list.append(m_diff)
                                hist_corrs_list.append(h_corr)

                            forensics_key = f"{model}/{pid}"
                            forensics_cached = cache_data["forensics"].get(forensics_key)

                            # Mapa de calor diferencial fisico -- saltar si ya existe en disco
                            diffmap_name = img_file.stem + "_diffmap.png"
                            diffmap_dir = target_dir / model / "diffmap"
                            diffmap_dir.mkdir(exist_ok=True)
                            diffmap_path = diffmap_dir / diffmap_name
                            if not diffmap_path.exists():
                                print(f"       ~> [IMG {pid}] Generando DiffMap físico...")
                                generate_diff_heatmap(base_images[pid], img_file, diffmap_path)

                            # Mapa de calor diferencial por histograma -- idem
                            histmap_name = img_file.stem + "_histmap.png"
                            histmap_dir = target_dir / model / "histmap"
                            histmap_dir.mkdir(exist_ok=True)
                            histmap_path = histmap_dir / histmap_name
                            if not histmap_path.exists():
                                print(f"       ~> [IMG {pid}] Generando DiffMap de histograma...")
                                generate_histogram_heatmap(base_images[pid], img_file, histmap_path)

                            # LPIPS no genera fichero -- cachear el valor escalar
                            if forensics_cached and "lpips" in forensics_cached:
                                lpips_val = forensics_cached["lpips"]
                            else:
                                print(f"       ~> [IMG {pid}] Calculando métrica LPIPS (VGG)...")
                                lpips_val = compute_lpips(base_images[pid], img_file)
                            lpips_list.append(lpips_val)

                            # Sobel -- saltar si ya existe en disco
                            sobel_name = img_file.stem + "_sobel.png"
                            sobel_dir = target_dir / model / "sobel"
                            sobel_dir.mkdir(exist_ok=True)
                            sobel_path = sobel_dir / sobel_name
                            if not sobel_path.exists():
                                print(f"       ~> [IMG {pid}] Procesando filtros Sobel...")
                                generate_sobel_diff(base_images[pid], img_file, sobel_path)

                            # FFT -- el PNG se puede saltar, pero fft_loss (escalar) hace falta
                            # siempre para el agregado -- cachear el valor si el PNG ya existe.
                            fft_name = img_file.stem + "_fft.png"
                            fft_dir = target_dir / model / "fft"
                            fft_dir.mkdir(exist_ok=True)
                            fft_path = fft_dir / fft_name
                            if fft_path.exists() and forensics_cached and "fft_loss" in forensics_cached:
                                fft_loss = forensics_cached["fft_loss"]
                            else:
                                print(f"       ~> [IMG {pid}] Analizando frecuencias FFT...")
                                fft_loss = generate_fft_diff(base_images[pid], img_file, fft_path)
                            fft_loss_list.append(fft_loss)

                            # Guardar en cache para el segundo bucle y para persistir en disco
                            cache_data["forensics"][forensics_key] = {"lpips": lpips_val, "fft_loss": fft_loss}
                            model_prompt_forensics[(model, pid)] = {
                                "lpips": lpips_val,
                                "fft_loss": fft_loss,
                                "sobel_path": f"{model}/sobel/{sobel_name}",
                                "fft_path": f"{model}/fft/{fft_name}",
                                "histmap_path": f"{model}/histmap/{histmap_name}"
                            }
                else:
                    ssims_list.append(1.0)
                    psnrs_list.append(99.99)
                    pixel_diffs_list.append(0.0)
                    hist_corrs_list.append(1.0)
                
                # Métricas de latentes
                base_lat_file = None
                base_folder = "baseline"
                if "mdl" in model.lower():
                    if (target_dir / "baseline-MDL" / "latents_pt").exists() and any((target_dir / "baseline-MDL" / "latents_pt").glob("*.pt")):
                        base_folder = "baseline-MDL"
                    elif (target_dir / "baseline-mdl" / "latents_pt").exists() and any((target_dir / "baseline-mdl" / "latents_pt").glob("*.pt")):
                        base_folder = "baseline-mdl"
                for file in target_dir.glob(f"{base_folder}/latents_pt/prompt_{pid:03d}_*{base_folder}_latent.pt"):
                    base_lat_file = file
                    break
                    
                if model != "baseline":
                    test_lat_file = None
                    for file in target_dir.glob(f"{model}/latents_pt/prompt_{pid:03d}_*{model}_latent.pt"):
                        test_lat_file = file
                        break
                        
                    if base_lat_file and base_lat_file.exists() and test_lat_file and test_lat_file.exists():
                        lat_metrics = compare_latents_cached(base_lat_file, test_lat_file, cache_data)
                        if lat_metrics:
                            latent_mses.append(lat_metrics["latent_mse"])
                            latent_maes.append(lat_metrics["latent_mae"])
                            latent_cosines.append(lat_metrics["latent_cosine"])
                            latent_sqnrs.append(lat_metrics["latent_sqnr"])
                            latent_entropies.append(lat_metrics["latent_entropy"])
                else:
                    if base_lat_file and base_lat_file.exists():
                        try:
                            base_lat = torch.load(base_lat_file, map_location="cpu", weights_only=True)
                            latent_mses.append(0.0)
                            latent_maes.append(0.0)
                            latent_cosines.append(1.0)
                            latent_sqnrs.append(99.99)
                            latent_entropies.append(compute_latent_entropy(base_lat))
                        except Exception:
                            pass
                

                        
        # Cargar métricas de pesos MSE
        mse_log_path = target_dir / model / f"compare_mse_{model}.txt"
        mse_data = parse_mse_log(mse_log_path)
        
        # Los 2 primeros prompts se descartan como calentamiento; con <=2 prompts no quedaria
        # ninguno y el tiempo saldria 0.00. En ese caso se usan los de calentamiento (aviso en el reporte).
        if not times and times_calentamiento:
            times = times_calentamiento
        avg_time = np.mean(times) if times else 0.0
        avg_vram = np.mean(vrams) if vrams else 0.0
        avg_vram_suelo = np.mean(vram_suelos) if vram_suelos else 0.0
        avg_tflops = np.mean(tflops_list) if tflops_list else 0.0
        avg_gpu = np.mean(gpus) if gpus else 0.0
        avg_cpu = np.mean(cpus) if cpus else 0.0
        avg_ram = np.mean(rams) if rams else 0.0
        
        avg_ssim = np.mean(ssims_list) if ssims_list else 1.0
        avg_psnr = np.mean(psnrs_list) if psnrs_list else 99.99
        avg_pixel_diff = np.mean(pixel_diffs_list) if pixel_diffs_list else 0.0
        avg_hist_corr = np.mean(hist_corrs_list) if hist_corrs_list else 1.0
        avg_lpips = np.mean(lpips_list) if lpips_list else 0.0
        avg_fft_loss = np.mean(fft_loss_list) if fft_loss_list else 0.0
        
        avg_latent_mse = np.mean(latent_mses) if latent_mses else 0.0
        avg_latent_mae = np.mean(latent_maes) if latent_maes else 0.0
        avg_latent_cosine = np.mean(latent_cosines) if latent_cosines else (1.0 if model == "baseline" else 0.0)
        avg_latent_sqnr = np.mean(latent_sqnrs) if latent_sqnrs else (99.99 if model == "baseline" else 0.0)
        avg_latent_entropy = np.mean(latent_entropies) if latent_entropies else 0.0
        trace_files_all = [] if skip_trace else (list((target_dir / model / "reports").glob("trace_*.json")) + list((target_dir / model / "reports").glob("trace_*.json.gz")))
        t_gpu = 0.0
        t_launch = 0.0
        t_attn = 0.0
        t_quant = 0.0
        t_cpu = 0
        
        parsed_traces_count = 0
        for tf in trace_files_all:
            if "trace_profile_baseline_130726_2305" in tf.name:
                continue
            t_metrics = parse_trace_file_cached(tf, cache_data)
            if t_metrics:
                t_gpu += t_metrics["gpu_kernel_time_ms"]
                t_launch += t_metrics["launch_overhead_ms"]
                t_attn += t_metrics["attn_kernel_time_ms"]
                t_quant += t_metrics["quant_kernel_time_ms"]
                t_cpu += t_metrics["cpu_op_count"]
                parsed_traces_count += 1
                
        avg_gpu_kernel_time = (t_gpu / parsed_traces_count) if parsed_traces_count > 0 else 0.0
        avg_launch_overhead = (t_launch / parsed_traces_count) if parsed_traces_count > 0 else 0.0
        avg_attn_kernel_time = (t_attn / parsed_traces_count) if parsed_traces_count > 0 else 0.0
        avg_quant_kernel_time = (t_quant / parsed_traces_count) if parsed_traces_count > 0 else 0.0
        avg_cpu_op_count = (t_cpu / parsed_traces_count) if parsed_traces_count > 0 else 0.0

        model_size_gb = get_model_size_gb(model, target_dir=target_dir, runs_dict=runs.get(model, {}),
                                          family_hint=" ".join(m.lower() for m in runs.keys()))
        # [2026-10-28] Sin models/*_bf16 en disco (ya no existen tras reorganizar los discos), el
        # baseline caia a la telemetria del run, que mide el checkpoint de origen en fp32 + VAE +
        # text encoder (30,64 GB en Z-Image-Turbo -> "42,762 bits/peso"). El tamano desplegado
        # del baseline es el transformer en bf16: parametros x 2 bytes.
        if model.lower() in ("baseline", "baseline-mdl") and total_params > 0:
            bf16_gb = total_params * 2 / (1024 ** 3)
            if model_size_gb > bf16_gb * 1.1:
                print(f"[WARN] {model}: {model_size_gb:.2f} GB no es el transformer bf16 "
                      f"(checkpoint fp32 o con VAE/text encoder); se usa {bf16_gb:.2f} GB")
                model_size_gb = bf16_gb
        model_stats[model] = {
            "name": model,
            "size_gb": model_size_gb,
            "bits_per_weight": get_bits_per_weight(model_size_gb, total_params),
            "bpw_real": _bpw_real_xeiron(model),
            "avg_time_s": avg_time,
            "avg_vram_gb": avg_vram,
            "avg_vram_suelo": avg_vram_suelo,
            "avg_tflops": avg_tflops,
            "avg_gpu_percent": avg_gpu,
            "avg_cpu_percent": avg_cpu,
            "avg_ram_gb": avg_ram,
            
            # Píxeles promedio
            "avg_ssim": avg_ssim,
            "avg_psnr_db": avg_psnr,
            "avg_pixel_diff": avg_pixel_diff,
            "avg_hist_corr": avg_hist_corr,
            "avg_lpips": avg_lpips,
            "avg_fft_loss": avg_fft_loss,
            "fid_score": compute_fid_for_model(model, target_dir) if model != "baseline" else 0.0,
            
            # Latentes promedio
            "avg_latent_mse": avg_latent_mse,
            "avg_latent_mae": avg_latent_mae,
            "avg_latent_cosine": avg_latent_cosine,
            "avg_latent_sqnr_db": avg_latent_sqnr,
            "avg_latent_entropy": avg_latent_entropy,
            
            # Trazas promedio
            "gpu_kernel_time_ms": avg_gpu_kernel_time,
            "launch_overhead_ms": avg_launch_overhead,
            "attn_kernel_time_ms": avg_attn_kernel_time,
            "quant_kernel_time_ms": avg_quant_kernel_time,
            "cpu_op_count": avg_cpu_op_count,
            
            "mse_ok": mse_data["ok"],
            "sqnr_medio_db": mse_data["sqnr_medio"] if mse_data["ok"] else (99.99 if model == "baseline" else 0.0),
            "sqnr_peso_grafica": (mse_data["sqnr_medio"] if mse_data["ok"] else
                                  (0.0 if model.lower().startswith("baseline") else _sqnr_peso_fallback(model))),
            "cos_medio": mse_data["cos_medio"] if mse_data["ok"] else (1.0 if model == "baseline" else 0.0),
            "ortho_medio": mse_data["ortho_medio"] if mse_data["ok"] else 0.0,
            "cond_medio": mse_data["cond_medio"] if mse_data["ok"] else 1.0,
            "blocks": mse_data["blocks"],
            "criticas": mse_data["criticas"],
            "capas": mse_data["capas_list"] # Lista completa de capas
        }
        
    # Calcular overheads y ahorros en base a baseline correspondiente
    base_std_data = model_stats.get("baseline", {})
    base_mdl_cand = model_stats.get("baseline-MDL", model_stats.get("baseline-mdl", {}))
    if base_mdl_cand and base_mdl_cand.get("avg_time_s", 0.0) > 0.0:
        base_mdl_data = base_mdl_cand
    else:
        base_mdl_data = base_std_data
    
    # [FIX 2026-09-14] Validez del baseline como referencia de VRAM/latencia.
    # Un baseline BF16 denso SIEMPRE debe consumir mas VRAM que sus variantes
    # cuantizadas. Si mide MENOS, es que no corrio residente (p.ej. con offload
    # secuencial a CPU/disco) y no es comparable: en Tribunal_Batch_X2_01 el baseline
    # marco 2.32 GB de pico frente a los 8.10-13.60 GB de las variantes, y el reporte
    # publicaba "66.1% de ahorro de VRAM" para un modelo que usa 3.5x MAS que su
    # referencia. En ese caso se marca el ahorro como no disponible (None -> "N/A")
    # en vez de imprimir un numero imposible. La heuristica previa (suelo < 0.5 GB)
    # no lo detectaba porque el suelo quedaba por encima de ese umbral.
    picos_cuantizados = [
        model_stats[m].get("avg_vram_gb", 0.0) for m in models
        if m not in ("baseline", "baseline-MDL", "baseline-mdl")
        and model_stats[m].get("avg_vram_gb", 0.0) > 0.0
    ]
    base_pico = base_std_data.get("avg_vram_gb", 0.0)
    baseline_vram_valido = True
    sin_baseline = not base_std_data or base_pico <= 0.0
    if sin_baseline:
        # Lote sin ronda baseline (p.ej. --skip-baseline): no hay referencia para ningun
        # "ahorro" ni para PSNR/SSIM/LPIPS/FID. Antes se calculaba el ahorro contra un
        # tamano fijo de 22.93 GB (el de Z-Image) y salian cifras como "54.6% de ahorro".
        baseline_vram_valido = False
        print("   [WARN] El lote no tiene ronda baseline: las columnas de ahorro y de fidelidad "
              "contra baseline se marcaran como N/A.")
    elif picos_cuantizados and base_pico > 0.0:
        picos_ordenados = sorted(picos_cuantizados)
        mediana_cuant = picos_ordenados[len(picos_ordenados) // 2]
        if base_pico < mediana_cuant:
            baseline_vram_valido = False
            print(f"   [WARN] El baseline consume MENOS VRAM ({base_pico:.2f} GB) que la mediana "
                  f"de las variantes cuantizadas ({mediana_cuant:.2f} GB): no corrio residente "
                  f"(offload). Las columnas de ahorro vs baseline se marcaran como N/A.")

    for model in models:
        m_data = model_stats[model]
        is_mdl = "mdl" in model.lower()
        base_data = base_mdl_data if is_mdl else base_std_data
        # Las filas -FUSION se comparan con BASELINE-FUSION (si existe): el ahorro mide solo la cuantizacion,
        # no la ventaja de los kernels fusionados. Sin esa referencia se usa el baseline sin fusion.
        if (model.lower().endswith("-fusion") and not model.lower().startswith("baseline")
                and model_stats.get("baseline-fusion", {}).get("avg_time_s", 0.0) > 0.0):
            base_data = model_stats["baseline-fusion"]
        base_time = base_data.get("avg_time_s", 1.0)

        # Variante que nunca llego a ejecutarse (sin tiempo ni VRAM medidos): no se le
        # inventan ahorros. Se marca para que la tabla la muestre como fallida en vez de
        # publicar una fila de ceros con FID centinela (caso BASELINE-MDL en X2).
        # bool() explicito: avg_* vienen de np.mean -> la comparacion da np.bool_, que
        # json.dumps (export a report_data.json / dashboard) no sabe serializar.
        m_data["no_ejecutado"] = bool(
            m_data.get("avg_time_s", 0.0) <= 0.0 and m_data.get("avg_vram_gb", 0.0) <= 0.0
        )
        if m_data["no_ejecutado"]:
            m_data["time_saved_percent"] = None
            m_data["vram_saved_percent"] = None
            continue

        m_data["sin_baseline"] = bool(sin_baseline)
        if model in ["baseline", "baseline-MDL", "baseline-mdl"]:
            m_data["time_saved_percent"] = 0.0
            m_data["vram_saved_percent"] = 0.0
        elif not baseline_vram_valido:
            # El tiempo tampoco es comparable si el baseline corrio con offload (es
            # artificialmente lento), asi que se invalidan las dos columnas a la vez.
            m_data["time_saved_percent"] = None
            m_data["vram_saved_percent"] = None
        else:
            m_data["time_saved_percent"] = ((base_time - m_data["avg_time_s"]) / max(base_time, 0.01)) * 100
            
            b_vram_suelo = base_data.get("avg_vram_suelo", 0.0)
            b_vram_peak = base_data.get("avg_vram_gb", 0.0)
            m_vram_suelo = m_data.get("avg_vram_suelo", 0.0)
            m_vram_peak = m_data.get("avg_vram_gb", 0.0)
            
            # Si el suelo/peak de la base es anomalamente bajo (< 0.5 GB p.ej. por --cpu-offload),
            # usaremos su tamaño real del modelo en disco (size_gb, ~22.93 GB) como referencia base
            if b_vram_suelo < 0.5:
                b_vram = base_data.get("size_gb", 22.93)
                m_vram = m_vram_peak if m_vram_peak > 0.0 else m_data.get("size_gb", 0.0)
            else:
                # Mismo dato que la columna "VRAM Peak" de la tabla: el ahorro se puede comprobar a ojo.
                b_vram = b_vram_peak if b_vram_peak > 0.0 else b_vram_suelo
                m_vram = m_vram_peak if m_vram_peak > 0.0 else m_vram_suelo
                
            m_data["vram_saved_percent"] = ((b_vram - m_vram) / max(b_vram, 0.01)) * 100

    # Generar gráfico estático
    model_trace_stats = {}
    for m in models:
        stats = model_stats[m]
        if stats.get("gpu_kernel_time_ms", 0) > 0:
            model_trace_stats[m] = {
                "gpu_kernel_time_ms": stats["gpu_kernel_time_ms"],
                "attn_kernel_time_ms": stats["attn_kernel_time_ms"],
                "quant_kernel_time_ms": stats["quant_kernel_time_ms"],
                "launch_overhead_ms": stats["launch_overhead_ms"]
            }
    if model_trace_stats:
        plot_path = target_dir / "plots" / "execution_profile.png"
        print(f"[*] Generando gráfico de perfil de ejecución en: {plot_path}")
        generate_execution_profile_plot(model_trace_stats, plot_path)

    # 2. Procesar Prompts e imágenes para visualización masiva continua
    for pid in prompt_ids:
        p_info = prompts_map.get(pid, {"prompt": f"Prompt ID {pid}", "dimension": "Unknown"})
        slug = generate_slug(p_info["prompt"])
        
        p_entry = {
                        "id": pid,
            "dimension": p_info["dimension"],
            "prompt": p_info["prompt"],
            "slug": slug,
            "images": {},
            "images_diff": {},
            "metrics": {}
        }
        
        base_img_path = None
        for file in target_dir.glob(f"baseline/prompt_{pid:03d}_*baseline.png"):
            base_img_path = file
            p_entry["images"]["baseline"] = f"baseline/{file.name}"
            p_entry["images_diff"]["baseline"] = f"baseline/{file.name}"
            break
            
        mdl_base_img_path = None
        for file in target_dir.glob(f"baseline-MDL/prompt_{pid:03d}_*baseline-MDL.png"):
            mdl_base_img_path = file
            p_entry["images"]["baseline-MDL"] = f"baseline-MDL/{file.name}"
            p_entry["images_diff"]["baseline-MDL"] = f"baseline-MDL/{file.name}"
            break
        if not mdl_base_img_path:
            for file in target_dir.glob(f"baseline-mdl/prompt_{pid:03d}_*baseline-mdl.png"):
                mdl_base_img_path = file
                p_entry["images"]["baseline-mdl"] = f"baseline-mdl/{file.name}"
                p_entry["images_diff"]["baseline-mdl"] = f"baseline-mdl/{file.name}"
                break
                
        for model in models:
            if str(pid) not in runs[model]:
                continue
                
            run_p = runs[model][str(pid)]
            if run_p.get("status") != "ok":
                continue
                
            img_file = None
            for file in target_dir.glob(f"{model}/prompt_{pid:03d}_*{model}.png"):
                img_file = file
                p_entry["images"][model] = f"{model}/{file.name}"
                diffmap_name = file.stem + "_diffmap.png"
                p_entry["images_diff"][model] = f"{model}/diffmap/{diffmap_name}"
                break
                
            if not img_file:
                continue
                
            t_val = safe_float(run_p.get("time_s", 0.0))
            vr_val = safe_float(run_p.get("vram_peak_gb", 0.0))
            tf_val = safe_float(run_p.get("tflops", 0.0))
            
            # Cargar métricas avanzadas individuales
            trace_metrics = None
            latent_metrics = None
            
            is_mdl = "mdl" in model.lower()
            curr_base_img = mdl_base_img_path if (is_mdl and mdl_base_img_path) else base_img_path
            
            # Resolver latente base
            base_lat_file = None
            if is_mdl:
                for file in target_dir.glob(f"baseline-MDL/latents_pt/prompt_{pid:03d}_*baseline-MDL_latent.pt"):
                    base_lat_file = file
                    break
                if not base_lat_file:
                    for file in target_dir.glob(f"baseline-mdl/latents_pt/prompt_{pid:03d}_*baseline-mdl_latent.pt"):
                        base_lat_file = file
                        break
            if not base_lat_file:
                # Fallback al baseline normal. Imprescindible para las variantes -MDL cuando
                # el baseline-MDL no llego a ejecutarse: sin esto, `base_lat_file` se queda a
                # None, el guard de mas abajo no pasa y TODAS las filas -MDL salen con
                # "SQNR Latente"/"Entropia Latente" a N/A -- exactamente lo ocurrido en
                # Tribunal_Batch_X2_01 (baseline-MDL/latents_pt vacia, 0 ficheros) frente a
                # Tribunal_Batch_01 (10 ficheros, metricas correctas). El bloque agregado de
                # mas arriba SI tenia este fallback; este no, y las dos rutas discrepaban ante
                # la misma situacion de datos faltantes.
                for file in target_dir.glob(f"baseline/latents_pt/prompt_{pid:03d}_*baseline_latent.pt"):
                    base_lat_file = file
                    break
                    
            is_curr_base = (model == "baseline" or model == "baseline-MDL" or model == "baseline-mdl")
            
            if is_curr_base:
                latent_metrics = {
                    "latent_mse": 0.0,
                    "latent_mae": 0.0,
                    "latent_cosine": 1.0,
                    "latent_sqnr": 99.99,
                    "latent_entropy": 0.0
                }
                if base_lat_file and base_lat_file.exists():
                    try:
                        base_lat = torch.load(base_lat_file, map_location="cpu", weights_only=True)
                        latent_metrics["latent_entropy"] = compute_latent_entropy(base_lat)
                    except Exception:
                        pass
            else:
                test_lat_file = None
                for file in target_dir.glob(f"{model}/latents_pt/prompt_{pid:03d}_*{model}_latent.pt"):
                    test_lat_file = file
                    break
                if base_lat_file and base_lat_file.exists() and test_lat_file and test_lat_file.exists():
                    latent_metrics = compare_latents_cached(base_lat_file, test_lat_file, cache_data)

            p_val, s_val, mean_pixel_diff, hist_corr = 99.99, 1.0, 0.0, 1.0
            lpips_val, fft_loss = 0.0, 0.0
            
            if is_curr_base:
                p_val, s_val, mean_pixel_diff, hist_corr = 99.99, 1.0, 0.0, 1.0
            elif curr_base_img and curr_base_img.exists() and img_file.exists():
                p_val, s_val, mean_pixel_diff, hist_corr = compute_image_metrics(curr_base_img, img_file)
                
                # Cargar de cache forense
                forensics = model_prompt_forensics.get((model, pid), {})
                lpips_val = forensics.get("lpips", 0.0)
                fft_loss = forensics.get("fft_loss", 0.0)
                
                p_entry["images_diff"][f"{model}_sobel"] = forensics.get("sobel_path", "")
                p_entry["images_diff"][f"{model}_fft"] = forensics.get("fft_path", "")
                p_entry["images_diff"][f"{model}_histmap"] = forensics.get("histmap_path", "")

            p_entry["metrics"][model] = {
                "time_s": t_val,
                "vram_peak_gb": vr_val,
                "tflops": tf_val,
                "psnr_db": p_val,
                "ssim": s_val,
                
                # Nuevas métricas avanzadas de imagen
                "mean_pixel_diff": mean_pixel_diff,
                "hist_corr": hist_corr,
                "lpips": lpips_val,
                "fft_loss": fft_loss,
                
                # Latentes
                "latent_mse": latent_metrics.get("latent_mse") if latent_metrics else None,
                "latent_mae": latent_metrics.get("latent_mae") if latent_metrics else None,
                "latent_cosine": latent_metrics.get("latent_cosine") if latent_metrics else None,
                "latent_sqnr": latent_metrics.get("latent_sqnr") if latent_metrics else None,
                "latent_entropy": latent_metrics.get("latent_entropy") if latent_metrics else None,
                
                # Trazas
                "gpu_kernel_time_ms": trace_metrics.get("gpu_kernel_time_ms") if trace_metrics else None,
                "launch_overhead_ms": trace_metrics.get("launch_overhead_ms") if trace_metrics else None,
                "attn_kernel_time_ms": trace_metrics.get("attn_kernel_time_ms") if trace_metrics else None,
                "quant_kernel_time_ms": trace_metrics.get("quant_kernel_time_ms") if trace_metrics else None,
                "cpu_op_count": trace_metrics.get("cpu_op_count") if trace_metrics else None,
            }
        prompts_list.append(p_entry)
        
    # Guardar cachés actualizados (descentralizados)
    decentralized_caches = {m: {"traces": {}, "latents": {}, "forensics": {}} for m in models}

    for key, val in cache_data.get("traces", {}).items():
        m = key.split('/')[0] if '/' in key else None
        if m in decentralized_caches:
            decentralized_caches[m]["traces"][key] = val

    for key, val in cache_data.get("latents", {}).items():
        m = key.split('/')[0] if '/' in key else None
        if m in decentralized_caches:
            decentralized_caches[m]["latents"][key] = val

    for key, val in cache_data.get("forensics", {}).items():
        m = key.split('/')[0] if '/' in key else None
        if m in decentralized_caches:
            decentralized_caches[m]["forensics"][key] = val

    for model in models:
        model_cache_path = target_dir / model / "reports" / "advanced_metrics_cache.json"
        save_cache(model_cache_path, decentralized_caches[model])
        
    # Borrar caché monolítico antiguo si existe
    legacy_cache_path = target_dir / "advanced_metrics_cache.json"
    if legacy_cache_path.exists():
        try:
            legacy_cache_path.unlink()
        except Exception:
            pass
    
    # Generar gráficos forenses
    _fase("Graficos forenses y de estilo (matplotlib)")
    print("[*] Generando lote de gráficos forenses...")
    generate_forensic_plots(target_dir, models, prompts_list, model_stats)
    try:
        import plots_estilo
        plots_estilo.generar(target_dir, models, model_stats, etq_graf, prompts_list)
    except Exception as _e:
        print(f"[WARN] graficas de estilo tribunal no generadas: {_e}")

    print(f"   -> [OK] Procesados {len(prompts_list)} prompts y {len(models)} modelos.")
    
    # 3. Ensamblar HTML/JS (SIN gráficas, con visor masivo, heatmaps y visor de tarjetas por capa)
    std_models = [m for m in models if "mdl" not in m.lower()]
    mdl_models = [m for m in models if "mdl" in m.lower()]

    def make_table_rows(model_list):
        rows_html = ""
        for m in model_list:
            stats = model_stats[m]
            is_base = m in ["baseline", "baseline-MDL", "baseline-mdl"]
            if is_base:
                badge = f'<span class="model-badge badge-baseline" data-m="{m}">{nombre_visible(m)}</span>'
            elif "mqeca" in m or "xeiron" in m or "z_image_turbo" in m or "krea" in m or not "gguf" in m.lower():
                badge = f'<span class="model-badge badge-mqeca" data-m="{m}">{nombre_visible(m)}</span>'
            else:
                badge = f'<span class="model-badge badge-gguf" data-m="{m}">{nombre_visible(m)}</span>'
                
            # None = ahorro no calculable (baseline no residente, o variante no ejecutada);
            # ver el bloque de validacion del baseline mas abajo.
            time_saved = stats.get("time_saved_percent", 0.0)
            vram_saved = stats.get("vram_saved_percent", 0.0)

            if time_saved is None:
                time_saved_str = "N/A"
            else:
                time_saved_str = f"+{time_saved:.1f}%" if time_saved > 0 else f"{time_saved:.1f}%"
            if is_base:
                time_saved_str = "0.0%"

            if vram_saved is None:
                vram_saved_str = "N/A"
            else:
                vram_saved_str = f"+{vram_saved:.1f}%" if vram_saved > 0 else f"{vram_saved:.1f}%"
            if is_base:
                vram_saved_str = "0.0%"
                
            ssim_val = f"{stats.get('avg_ssim', 1.0):.4f}"
            if is_base:
                ssim_val = "1.0000 (Base)"
                
            lat_sqnr = stats.get("avg_latent_sqnr_db", 99.99)
            lat_sqnr_str = f"{lat_sqnr:.2f} dB" if not is_base else "Infinito (Base)"
            
            lat_cos = stats.get("avg_latent_cosine", 1.0)
            lat_cos_str = f"{lat_cos:.6f}" if not is_base else "1.000000"
            
            pix_diff = stats.get("avg_pixel_diff", 0.0)
            pix_diff_str = f"{pix_diff:.2f}" if not is_base else "0.00 (Base)"
            
            hist_corr = stats.get("avg_hist_corr", 1.0)
            hist_corr_str = f"{hist_corr:.4f}" if not is_base else "1.0000 (Base)"
            
            gpu_time = stats.get("gpu_kernel_time_ms", 0.0)
            gpu_time_str = f"{gpu_time/1000.0:.2f} s" if gpu_time > 0 else "N/A"
            
            launch_time = stats.get("launch_overhead_ms", 0.0)
            launch_time_str = f"{launch_time/1000.0:.2f} s" if launch_time > 0 else "N/A"
            
            rows_html += f"""
                        <tr>
                            <td>{badge}</td>
                            <td style="font-family: monospace; font-weight: bold;">{stats['size_gb']:.2f} GB</td>
                            <td style="font-family: monospace;" title="bits por peso medidos por el codificador (cuantizacion.bpw_medio del .xeiron); si no hay, tamaño del fichero / parámetros">{(f"{stats['bpw_real']:.2f}" if stats.get('bpw_real') else f"{stats.get('bits_per_weight', 0.0):.2f}")}</td>
                            <td style="font-family: monospace;">{stats['avg_vram_suelo']:.2f} GB</td>
                            <td class="{'good-text' if (vram_saved or 0) > 0 else ''}">{vram_saved_str}</td>
                            <td style="font-family: monospace;">{stats['avg_time_s']:.2f} s</td>
                            <td class="{'good-text' if (time_saved or 0) > 0 else ''}">{time_saved_str}</td>
                            <td style="font-family: monospace; font-weight: bold;" class="{'good-text' if stats.get('avg_ssim', 0.0) > 0.90 else ''}">{ssim_val}</td>
                            <td style="font-family: monospace;">{lat_sqnr_str}</td>
                            <td style="font-family: monospace;">{lat_cos_str}</td>
                            <td style="font-family: monospace;">{pix_diff_str}</td>
                            <td style="font-family: monospace;">{hist_corr_str}</td>
                            <td style="font-family: monospace; font-weight: bold;">{f"{stats.get('avg_lpips', 0.0):.4f}" if not is_base else "0.0000 (Base)"}</td>
                            <td style="font-family: monospace; font-weight: bold;">{f"{stats.get('fid_score', 99.99):.2f}" if not is_base else "0.00 (Base)"}</td>
                            <td style="font-family: monospace;">{f"{stats.get('avg_fft_loss', 0.0):.2f}" if not is_base else "0.00 (Base)"}</td>
                            <td style="font-family: monospace;">{gpu_time_str}</td>
                            <td style="font-family: monospace;">{launch_time_str}</td>
                        </tr>
            """
        return rows_html

    std_section = ""
    if std_models:
        std_section = f"""
    <!-- Tabla comparativa general (modelos estándar) -->
    <div class="glass-panel">
        <h2 style="font-family: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif; margin-bottom: 0.5rem; font-size: 1.25rem;">📊 Todos los datos, modelo a modelo</h2>
        <p style="color: var(--text-muted); font-size: 0.85rem; margin-bottom: 1.25rem;">Comparativa de rendimiento y fidelidad de cada modelo frente al original.</p>
        <div style="overflow-x: auto;">
            <table>
                <thead>
                    <tr>
                        <th>Modelo</th>
                        <th>Peso (Disco) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>Bits/peso reales <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>Huella VRAM (Estática) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>Ahorro VRAM <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↑)</span></th>
                        <th>Tiempo Inferencia (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>Aceleración <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↑)</span></th>
                        <th>SSIM Inferencia (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↑)</span></th>
                        <th>Latente SQNR (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↑)</span></th>
                        <th>Latente Coseno (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↑)</span></th>
                        <th>Diferencia Píxel (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>Corr Histograma (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↑)</span></th>
                        <th style="color:var(--neon-green)">LPIPS (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th style="color:var(--neon-green)">FID Score <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th style="color:var(--neon-orange)">Pérdida FFT (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>GPU Kernels (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>CUDA Launch (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                    </tr>
                </thead>
                <tbody>
                    {make_table_rows(std_models)}
                </tbody>
            </table>
        </div>
    </div>
"""

    mdl_section = ""
    if mdl_models:
        mdl_section = f"""
    <!-- Tabla comparativa general (variantes experimentales) -->
    <div class="glass-panel">
        <h2 style="font-family: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif; margin-bottom: 0.5rem; font-size: 1.25rem;">💧 Resumen de variantes experimentales</h2>
        <p style="color: var(--text-muted); font-size: 0.85rem; margin-bottom: 1.25rem;">Comparativa de rendimiento y fidelidad de las variantes experimentales frente al original.</p>
        <div style="overflow-x: auto;">
            <table>
                <thead>
                    <tr>
                        <th>Modelo</th>
                        <th>Peso (Disco) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>Bits/peso reales <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>Huella VRAM (Estática) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>Ahorro VRAM <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↑)</span></th>
                        <th>Tiempo Inferencia (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>Aceleración <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↑)</span></th>
                        <th>SSIM Inferencia (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↑)</span></th>
                        <th>Latente SQNR (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↑)</span></th>
                        <th>Latente Coseno (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↑)</span></th>
                        <th>Diferencia Píxel (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>Corr Histograma (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↑)</span></th>
                        <th style="color:var(--neon-green)">LPIPS (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th style="color:var(--neon-green)">FID Score <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th style="color:var(--neon-orange)">Pérdida FFT (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>GPU Kernels (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                        <th>CUDA Launch (Avg) <span style="font-size:0.75rem;font-weight:normal;opacity:0.7;">(↓)</span></th>
                    </tr>
                </thead>
                <tbody>
                    {make_table_rows(mdl_models)}
                </tbody>
            </table>
        </div>
    </div>
"""

    # Galería de gráficas forenses estáticas (generate_forensic_plots ya las
    # guardó en target_dir/plots/*.png). execution_profile.png se excluye
    # porque ese panel ya se renderiza en vivo con canvas propio (ver
    # executionProfileChart más abajo) -- incluir además el PNG sería
    # duplicado. Solo se referencian los ficheros que realmente existen.
    forensic_plot_specs = [
        ("Frontera de Pareto: Fidelidad vs VRAM", "pareto_spectral.png"),
        ("Latencia Promedio de Inferencia", "latency_bar.png"),
        ("Huella de VRAM Peak por Modelo", "vram_bar.png"),
        ("Tasa-distorsión: SQNR del peso vs bits por peso", "rate_distortion.png"),
        ("Decaimiento Espectral SVD por Bloque", "spectral_decay.png"),
    ]
    forensic_plot_cards = ""
    # Graficas de estilo tribunal (plots_estilo.py): una version por idioma, el selector de
    # idioma intercambia el src segun data-es / data-en.
    estilo_specs = [
        ("Tiempo de render por imagen", "Render time per image", "segundos_por_imagen"),
        ("Cuántas veces más rápido que el original", "How many times faster than the original", "aceleracion_vs_original"),
        ("Cuántas veces más rápido que el GGUF", "How many times faster than GGUF", "aceleracion_vs_gguf"),
        ("Velocidad frente al tamaño del modelo", "Speed versus model size", "velocidad_vs_bits"),
        ("La daga: calidad frente a VRAM", "The dagger: quality vs VRAM", "daga_psnr_vram"),
        ("Eficiencia: PSNR por GB de VRAM", "Efficiency: PSNR per GB of VRAM", "eficiencia_psnr_vram"),
        ("Escenarios de VRAM", "VRAM scenarios", "escenarios_vram"),
        ("Compromiso calidad–velocidad", "Quality–speed trade-off", "compromiso_calidad_velocidad"),
        ("Consistencia entre prompts", "Consistency across prompts", "distribucion_psnr"),
        ("Con y sin fusión de kernels", "With and without kernel fusion", "variantes_fusion"),
    ]
    for t_es, t_en, base in estilo_specs:
        if (target_dir / "plots" / f"{base}_es.png").exists():
            forensic_plot_cards += f"""
        <div class="glass-panel" style="text-align: center; padding: 1rem;">
            <h3 style="font-family: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif; font-size: 1rem; color: var(--text-muted); margin-bottom: 0.75rem;" data-es="{t_es}" data-en="{t_en}">{t_es}</h3>
            <img class="i18n-img" src="plots/{base}_es.png" data-es="plots/{base}_es.png" data-en="plots/{base}_en.png" style="width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--border);" />
        </div>"""
    for title, fname in forensic_plot_specs:
        if (target_dir / "plots" / fname).exists():
            forensic_plot_cards += f"""
        <div class="glass-panel" style="text-align: center; padding: 1rem;">
            <h3 style="font-family: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif; font-size: 1rem; color: var(--text-muted); margin-bottom: 0.75rem;">{title}</h3>
            <img src="plots/{fname}" style="width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--border);" />
        </div>"""
    forensic_plots_section = ""
    if forensic_plot_cards:
        forensic_plots_section = f"""
    <div class="rejilla-graficas" style="display: grid; grid-template-columns: 1fr; gap: 1.5rem; margin: 1.5rem 0 0;">
        {forensic_plot_cards}
    </div>"""

    xeiron_m = next((m for m in models if not m.lower().startswith("baseline") and "gguf" not in m.lower()), "baseline")
    # Precalculado porque estas dos cifras se interpolan dentro del f-string grande de
    # HTML, donde no cabe un if/else: pueden ser None si el baseline del lote no es una
    # referencia valida (no corrio residente) o si la variante no llego a ejecutarse.
    _ap_vram_saved = model_stats.get(xeiron_m, {}).get("vram_saved_percent", 0.0)
    _ap_time_saved = model_stats.get(xeiron_m, {}).get("time_saved_percent", 0.0)
    ap_vram_saved_str = "No medible" if _ap_vram_saved is None else f"{_ap_vram_saved:.1f} %".replace(".", ",")
    ap_time_saved_str = "No medible" if _ap_time_saved is None else f"{_ap_time_saved:.1f} %".replace(".", ",")
    _ap, _bs = model_stats.get(xeiron_m, {}), model_stats.get("baseline", {})
    ap_nombre = nombre_visible(xeiron_m)
    ap_vram_sub = (f"VRAM pico: {_ap.get('avg_vram_gb', 0.0):.2f} GB frente a {_bs.get('avg_vram_gb', 0.0):.2f} GB del original").replace(".", ",")
    ap_time_sub = (f"{_ap.get('avg_time_s', 0.0):.2f} s por imagen frente a {_bs.get('avg_time_s', 0.0):.2f} s del original").replace(".", ",")
    if _ap_vram_saved is None and _ap_time_saved is None and not _ap.get("no_ejecutado"):
        # Baseline con offload: sus cifras (VRAM minima, tiempo inflado) no son comparables.
        ap_vram_sub = (f"El original no cabe en 16 GB y corrió con offload, así que su VRAM no es comparable. "
                       f"VRAM pico de {ap_nombre}: {_ap.get('avg_vram_gb', 0.0):.2f} GB").replace(".", ",")
        ap_time_sub = (f"El original corrió con offload (artificialmente lento), así que su tiempo no es comparable. "
                       f"{ap_nombre}: {_ap.get('avg_time_s', 0.0):.2f} s por imagen").replace(".", ",")
    # Fuentes de los GGUF de comparacion: models/gguf*/gguf_fuente.json
    # {"<fichero>.gguf": {"url": "...", "origen": "..."}}. Se muestra con enlace para que quede
    # constancia de de donde sale cada referencia; los que no estan registrados se avisan.
    import html as _html
    _fuentes = {}
    for _f in (PROJECT_ROOT / "models").glob("gguf*/gguf_fuente.json"):
        try:
            for _k, _v in json.load(open(_f, encoding="utf-8")).items():
                _fuentes[Path(_k).stem.lower()] = _v
        except Exception as _e:
            print(f"[WARN] {_f}: {_e}")
    _filas = ""
    for _m in models:
        if not _m.lower().startswith("gguf_"):
            continue
        # Las variantes -fusion usan el mismo GGUF original: no llevan fuente propia.
        if _m.lower().endswith("-fusion"):
            continue
        _base = _m.lower()[5:]
        # Coincidencia exacta o por sufijo (Z-Image: modelo "gguf_q4_k_m" <-> fichero "z-image-turbo-Q4_K_M").
        _bn = _base.replace("-", "_")
        _cands = [(k, v) for k, v in _fuentes.items()
                  if k.replace("-", "_") == _bn or k.replace("-", "_").endswith("_" + _bn)]
        # Si varios modelos comparten cuantizacion (Q6_K de Krea y de Z-Image), preferir el del modelo del lote.
        _mod = target_dir.parent.name.lower().replace("-", "_")
        _cands.sort(key=lambda kv: _mod not in kv[0].replace("-", "_"))
        _v = _cands[0][1] if _cands else None
        if _v and _v.get("url"):
            _u = _html.escape(_v["url"], quote=True)
            _celda = f'{_html.escape(str(_v.get("origen", "")))} · <a href="{_u}" target="_blank" rel="noopener" style="color: var(--neon-blue);">{_u}</a>'
        else:
            _celda = '<span style="color: var(--neon-orange);">origen no registrado</span>'
        _filas += f'<div style="margin: 0.25rem 0;"><strong>{_html.escape(nombre_visible(_m))}</strong>: {_celda}</div>'
    gguf_fuentes_html = ""
    if _filas:
        gguf_fuentes_html = ('<div class="glass-panel" style="padding: 1rem 1.5rem; margin-top: 1rem; font-size: 0.85rem; '
                             'color: var(--text-muted);"><strong style="color: var(--text-main);">Fuente de los GGUF de comparación</strong>'
                             + _filas + '</div>')
    # Etiqueta neutra del lote para mostrar (el nombre de carpeta es interno).
    lote_txt = target_dir.name.replace("Tribunal_Batch_", "Lote ")
    import i18n_informe as _i18n
    import marca as _marca
    marca_favicon, marca_icono = _marca.favicon_link(), _marca.icono_barra()
    i18n_boton, i18n_css = _i18n.BOTON_HTML, _i18n.ESTILO_CSS
    import xeiron_pagina as _ap_pag
    import veredicto as _vd
    try:
        veredicto_html = _vd.generar(models, model_stats, etq_graf)
    except Exception as _e:
        veredicto_html = ""
        print(f"[WARN] veredicto no generado: {_e}")
    import metodologia as _met
    _meta = telemetry_data.get("metadata", {}) or {}
    _rf = _meta.get("render_flags", {}) or {}
    hardware_txt = os.environ.get("TRIBUNAL_HARDWARE_TXT") or "Nvidia 5070ti 16g & i7-5820K CPU - 3.30GHz - 32gb"
    nombre_modelo_txt = target_dir.parent.name
    hdr_steps = _rf.get("steps", "—")
    hdr_size = f"{_rf.get('width')}x{_rf.get('height')}" if _rf.get("width") else "—"
    try:
        _base_ok = not any(model_stats.get(m, {}).get("vram_saved_percent") is None and not model_stats.get(m, {}).get("no_ejecutado")
                           and not m.lower().startswith("baseline") for m in models)
        metodologia_html = _met.generar(_meta, hardware_txt, nombre_modelo_txt, models, model_stats, etq_graf,
                                        len(prompt_ids), gguf_fuentes_html, _base_ok)
    except Exception as _e:
        metodologia_html = ""
        print(f"[WARN] metodologia no generada: {_e}")
    xeiron_nav, xeiron_pagina_html = _ap_pag.BOTON, _ap_pag.html(len(prompt_ids), metodologia_html, models, model_stats, etq_graf)
    try:
        import xeiron_figuras as _ap_fig
        _ap_fig.generar(target_dir)
    except Exception as _e:
        print(f"[WARN] figuras de XEIRON no generadas: {_e}")
    html = f"""<!DOCTYPE html>
<html lang="es" data-tema="claro">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Informe de evaluación - {lote_txt}</title>
    {marca_favicon}
    <!-- Informe autocontenido: sin fuentes ni librerias externas (funciona sin conexion). -->
    <style>
        :root {{
            --bg: #0b0f19;
            --surface: rgba(21, 27, 45, 0.7);
            --surface-hover: rgba(30, 39, 64, 0.85);
            --border: rgba(255, 255, 255, 0.06);
            --border-glow: rgba(0, 242, 254, 0.3);
            --text-main: #f3f4f6;
            --text-muted: #9ca3af;
            --neon-blue: #00f2fe;
            --neon-green: #39ff14;
            --neon-pink: #ff007f;
            --neon-orange: #ff9f00;
        }}
        
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        
        body {{
            font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
            background-color: var(--bg);
            color: var(--text-main);
            padding: 2rem;
            min-height: 100vh;
            background-image: radial-gradient(circle at 50% -20%, #1e2640, #0b0f19 80%);
            overflow-x: hidden;
        }}
        
        .glass-panel {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 20px;
            backdrop-filter: blur(16px);
            padding: 2rem;
            margin-bottom: 2rem;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            transition: all 0.3s ease;
        }}
        
        .glass-panel:hover {{
            border-color: rgba(255, 255, 255, 0.1);
            box-shadow: 0 8px 32px 0 rgba(0, 242, 254, 0.05);
        }}
        
        header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border);
            padding-bottom: 1.5rem;
            margin-bottom: 2.5rem;
        }}
        
        h1 {{
            font-family: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif;
            font-weight: 800;
            font-size: 2.5rem;
            background: linear-gradient(135deg, var(--neon-blue), #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: -0.5px;
        }}
        
        .header-tag {{
            font-family: monospace;
            background: rgba(0, 242, 254, 0.1);
            border: 1px solid var(--neon-blue);
            color: var(--neon-blue);
            padding: 0.5rem 1rem;
            border-radius: 9999px;
            font-size: 0.85rem;
            font-weight: 600;
            letter-spacing: 1px;
        }}
        
        /* Stats Grid */
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2rem;
        }}
        
        .stat-card {{
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1.5rem;
            display: flex;
            flex-direction: column;
            position: relative;
            overflow: hidden;
        }}
        
        .stat-card::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 4px;
            height: 100%;
            background: var(--neon-blue);
        }}
        
        .stat-card.mqeca::before {{
            background: var(--neon-green);
        }}
        
        .stat-val {{
            font-size: 1.75rem;
            font-weight: 700;
            font-family: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif;
            margin-top: 0.5rem;
        }}
        
        .stat-label {{
            font-size: 0.75rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        
        .stat-sub {{
            font-size: 0.8rem;
            margin-top: 0.25rem;
        }}
        
        .good-text {{ color: var(--neon-green); }}
        .bad-text {{ color: var(--neon-pink); }}
        
        /* Model Table */
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 1rem;
            font-size: 0.9rem;
        }}
        
        th {{
            text-align: left;
            padding: 1rem;
            color: var(--text-muted);
            border-bottom: 1px solid var(--border);
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.75rem;
            letter-spacing: 0.5px;
        }}
        
        td {{
            padding: 1rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.02);
        }}
        
        tr:hover td {{
            background: rgba(255, 255, 255, 0.01);
        }}
        
        .model-badge {{
            display: inline-block;
            padding: 0.25rem 0.5rem;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.8rem;
            text-transform: uppercase;
        }}
        
        .badge-baseline {{ background: rgba(255, 159, 0, 0.1); color: var(--neon-orange); border: 1px solid var(--neon-orange); }}
        .badge-mqeca {{ background: rgba(57, 255, 20, 0.1); color: var(--neon-green); border: 1px solid var(--neon-green); }}
        .badge-gguf {{ background: rgba(0, 242, 254, 0.1); color: var(--neon-blue); border: 1px solid var(--neon-blue); }}
        
        /* Visor Continuo de Comparación Masiva */
        .visor-header-panel {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: rgba(0,0,0,0.25);
            padding: 1.25rem;
            border-radius: 12px;
            border: 1px solid var(--border);
            margin-bottom: 2rem;
            flex-wrap: wrap;
            gap: 1.5rem;
        }}
        
        .filter-group {{
            display: flex;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
        }}
        
        .filter-label {{
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            color: var(--text-muted);
            letter-spacing: 0.5px;
        }}
        
        .checkbox-container {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.85rem;
            cursor: pointer;
            user-select: none;
            background: rgba(255,255,255,0.02);
            padding: 0.4rem 0.8rem;
            border-radius: 6px;
            border: 1px solid var(--border);
            transition: all 0.2s ease;
        }}
        
        .checkbox-container:hover {{
            background: rgba(255,255,255,0.05);
            border-color: var(--neon-blue);
        }}
        
        .checkbox-container input {{
            cursor: pointer;
        }}
        
        .mode-toggle-panel {{
            display: flex;
            background: rgba(0,0,0,0.4);
            padding: 0.3rem;
            border-radius: 9999px;
            border: 1px solid var(--border);
        }}
        
        .mode-btn {{
            background: transparent;
            border: none;
            color: var(--text-muted);
            padding: 0.5rem 1.25rem;
            border-radius: 9999px;
            font-size: 0.8rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        
        .mode-btn.active {{
            background: linear-gradient(135deg, var(--neon-blue), #818cf8);
            color: #fff;
            box-shadow: 0 2px 10px rgba(0, 242, 254, 0.2);
        }}
        
        .prompt-block {{
            border-top: 1px solid var(--border);
            padding-top: 2rem;
            margin-top: 2rem;
        }}
        
        .prompt-block:first-of-type {{
            border-top: none;
            padding-top: 0;
            margin-top: 0;
        }}
        
        .prompt-header-inner {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: 1.25rem;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}
        
        .prompt-title {{
            font-family: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif;
            font-size: 1.15rem;
            font-weight: 600;
            color: var(--neon-blue);
        }}
        
        .prompt-text {{
            font-size: 0.9rem;
            color: var(--text-muted);
            margin-top: 0.25rem;
            line-height: 1.4;
        }}
        
        .prompt-dim {{
            font-size: 0.7rem;
            background: rgba(255, 255, 255, 0.05);
            padding: 0.2rem 0.5rem;
            border-radius: 4px;
            text-transform: uppercase;
            font-weight: 600;
            color: var(--text-muted);
            border: 1px solid var(--border);
        }}
        
        .comparison-cards-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
            gap: 1.25rem;
        }}
        
        .image-card {{
            background: rgba(0, 0, 0, 0.15);
            border: 1px solid var(--border);
            border-radius: 16px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            transition: transform 0.2s, border-color 0.2s;
        }}
        
        .image-card:hover {{
            transform: translateY(-2px);
            border-color: rgba(255, 255, 255, 0.15);
        }}
        
        .image-card.card-baseline {{
            border-color: var(--neon-orange);
            box-shadow: 0 0 10px rgba(255, 159, 0, 0.05);
        }}
        
        .image-card.card-mqeca {{
            border-color: var(--neon-green);
            box-shadow: 0 0 10px rgba(57, 255, 20, 0.05);
        }}
        
        .card-header-inner {{
            padding: 0.6rem 0.8rem;
            background: rgba(255, 255, 255, 0.02);
            border-bottom: 1px solid var(--border);
            font-weight: 600;
            font-size: 0.75rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        
        .image-viewport {{
            position: relative;
            background: #000;
            width: 100%;
            padding-top: 100%;
            overflow: hidden;
            cursor: zoom-in;
            border-radius: 8px;
        }}
        
        .image-viewport img {{
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            object-fit: contain;
            transition: transform 0.1s ease-out;
        }}
        
        /* Estilos del Visor Continuo */
        .visor-grid {{
            display: flex;
            gap: 1.5rem;
            flex-wrap: nowrap;
            overflow-x: auto;
            padding-bottom: 0.75rem;
        }}
        .visor-card {{
            flex: 0 0 240px;
            width: 240px;
            background: rgba(0, 0, 0, 0.2);
            border: 1px solid var(--border);
            border-top: 3px solid #4B5563;
            border-radius: 12px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            padding: 0.75rem;
            transition: transform 0.2s, border-color 0.2s;
        }}
        .visor-card:hover {{
            transform: translateY(-2px);
            border-color: rgba(255, 255, 255, 0.15);
        }}
        .visor-card-header {{
            font-size: 0.75rem;
            font-weight: 700;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 0.5rem;
            text-align: center;
        }}
        .visor-img {{
            width: 100%;
            height: 220px;
            object-fit: cover;
            border-radius: 8px;
            cursor: zoom-in;
            transition: transform 0.2s;
        }}
        .visor-img:hover {{
            transform: scale(1.02);
        }}
        
        .image-viewport:hover img {{
            transform: scale(5.0);
        }}
        
        .card-stats-inner {{
            padding: 0.8rem;
            display: grid;
            grid-template-columns: 1fr;
            gap: 0.4rem;
            font-size: 0.75rem;
            background: rgba(0,0,0,0.1);
            flex-grow: 1;
        }}
        
        }}
        
        .stat-line {{
            display: flex;
            justify-content: space-between;
            padding: 0.25rem 0.4rem;
            background: rgba(255,255,255,0.01);
            border-radius: 4px;
        }}
        
        .stat-label-inner {{ color: var(--text-muted); }}
        .stat-val-inner {{ font-family: monospace; font-weight: bold; }}
        
        /* Slider Modal Styles */
        .slider-modal {{
            position: fixed;
            top: 0; left: 0; width: 100%; height: 100%;
            background: rgba(11, 15, 25, 0.95);
            z-index: 10000;
            display: none;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            backdrop-filter: blur(10px);
        }}
        .slider-shortcuts {{
            display: flex;
            gap: 1.5rem;
            margin-top: 15px;
            color: var(--text-muted);
            font-size: 0.9rem;
            background: rgba(0,0,0,0.4);
            padding: 8px 20px;
            border-radius: 20px;
            border: 1px solid rgba(255,255,255,0.05);
            flex-wrap: wrap;
            justify-content: center;
        }}
        .slider-shortcuts span {{
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }}
        .slider-modal-header {{
            width: 90%;
            max-width: 1200px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
        }}
        .slider-close {{
            color: #fff; font-size: 40px; font-weight: bold; cursor: pointer;
            transition: color 0.2s;
            line-height: 1;
        }}
        .slider-close:hover {{
            color: var(--neon-pink);
        }}
        .slider-title {{
            color: var(--neon-blue);
            font-size: 1.5rem;
            font-family: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .slider-container {{
            position: relative;
            width: 90%;
            max-width: 1200px;
            height: 75vh;
            overflow: hidden;
            border: 2px solid var(--border);
            border-radius: 8px;
            background: #000;
            box-shadow: 0 10px 30px rgba(0,0,0,0.8);
        }}
        .slider-img {{
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 100%;
            object-fit: contain;
        }}
        .slider-overlay {{
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 100%;
        }}
        .slider-input {{
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 100%;
            opacity: 0;
            cursor: ew-resize;
            z-index: 10;
        }}
        .slider-handle {{
            position: absolute;
            top: 0; left: 50%;
            width: 2px; height: 100%;
            background: var(--neon-blue);
            pointer-events: none;
            transform: translateX(-50%);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 0 10px var(--neon-blue);
        }}
        .slider-handle-btn {{
            width: 36px; height: 36px;
            background: var(--neon-blue);
            color: #000;
            border-radius: 50%;
            display: flex; align-items: center; justify-content: center;
            font-weight: 800; font-family: monospace;
            box-shadow: 0 0 10px var(--neon-blue);
        }}
        
        /* Estilos del Visor de Capas por Tarjetas (Unificación Web Antigua) */
        .layers-cards-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
            gap: 1.5rem;
            margin-top: 1rem;
        }}
        
        .layer-card-wrapper {{
            background: rgba(15, 22, 38, 0.5);
            border: 1px solid var(--border);
            border-radius: 16px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            backdrop-filter: blur(8px);
            transition: all 0.2s ease;
        }}
        
        .layer-card-wrapper:hover {{
            transform: translateY(-3px);
            border-color: rgba(255, 255, 255, 0.15);
            box-shadow: 0 8px 24px rgba(0,0,0,0.4);
        }}
        
        .layer-card-header {{
            padding: 1rem;
            background: rgba(0,0,0,0.25);
            border-bottom: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
        }}
        
        .layer-card-title {{
            font-family: monospace;
            font-size: 0.85rem;
            font-weight: 700;
            word-break: break-all;
            color: var(--text-main);
        }}
        
        .layer-badge {{
            display: inline-block;
            padding: 0.2rem 0.5rem;
            border-radius: 4px;
            font-size: 0.65rem;
            font-weight: 700;
            text-transform: uppercase;
            align-self: flex-start;
        }}
        
        .badge-stable {{ background: rgba(57, 255, 20, 0.1); color: var(--neon-green); border: 1px solid var(--neon-green); }}
        .badge-intermediate {{ background: rgba(255, 159, 0, 0.1); color: var(--neon-orange); border: 1px solid var(--neon-orange); }}
        .badge-critical {{ background: rgba(255, 0, 127, 0.1); color: var(--neon-pink); border: 1px solid var(--neon-pink); }}
        
        .layer-card-body {{
            padding: 1rem;
            display: flex;
            flex-direction: column;
            gap: 1rem;
            flex-grow: 1;
        }}
        
        .layer-plot-img {{
            width: 100%;
            border-radius: 8px;
            background: #fff;
            object-fit: contain;
            display: block;
        }}
        
        .layer-metrics-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.5rem;
            font-size: 0.75rem;
        }}
        
        .layer-metric-item {{
            display: flex;
            justify-content: space-between;
            background: rgba(0,0,0,0.15);
            padding: 0.4rem 0.6rem;
            border-radius: 6px;
        }}
        
        /* Herramientas de Auditoría Capas */
        .layer-tools-bar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: rgba(0,0,0,0.2);
            padding: 0.8rem 1.2rem;
            border-radius: 12px;
            border: 1px solid var(--border);
            margin-bottom: 1.5rem;
            flex-wrap: wrap;
            gap: 1rem;
        }}
        
        .layer-search-input {{
            background: #111625;
            border: 1px solid var(--border);
            color: var(--text-main);
            padding: 0.6rem 1rem;
            border-radius: 8px;
            font-family: inherit;
            font-size: 0.85rem;
            width: 100%;
            max-width: 320px;
            outline: none;
            transition: all 0.2s ease;
        }}
        
        .layer-search-input:focus {{
            border-color: var(--neon-blue);
            box-shadow: 0 0 8px rgba(0, 242, 254, 0.15);
        }}
        
        .layer-filter-tabs {{
            display: flex;
            gap: 0.5rem;
        }}
        
        .tab-btn {{
            background: rgba(255,255,255,0.02);
            border: 1px solid var(--border);
            color: var(--text-muted);
            padding: 0.4rem 0.8rem;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
            text-transform: uppercase;
        }}
        
        .tab-btn.active {{
            background: var(--neon-blue);
            color: #000;
            border-color: var(--neon-blue);
            font-weight: 700;
        }}
        
        /* Panel de resultados */
        .collapsible-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            cursor: pointer;
            user-select: none;
        }}
        
        .collapsible-content {{
            max-height: 0;
            overflow: hidden;
            transition: max-height 0.5s cubic-bezier(0, 1, 0, 1);
        }}
        
        .collapsible-content.expanded {{
            max-height: 4000px; /* Expandido para alojar las tarjetas y buscador */
            transition: max-height 0.8s ease-in-out;
            overflow-y: auto;
        }}
        
        .arrow-indicator {{
            transition: transform 0.3s ease;
        }}
        .arrow-indicator.rotated {{
            transform: rotate(180deg);
        }}
    
        .nav-btn {{
            width: auto; text-align: center; white-space: nowrap; background: transparent; border: 1px solid transparent; 
            color: var(--text-muted); padding: 0.8rem 1rem; border-radius: 8px; font-size: 0.9rem; 
            cursor: pointer; transition: all 0.2s; font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
        }}
        .nav-btn:hover {{ background: rgba(255,255,255,0.05); color: #fff; }}
        .nav-btn.active {{ background: rgba(0, 242, 254, 0.1); color: var(--neon-blue); border: 1px solid rgba(0, 242, 254, 0.2); }}
        .page-section {{ display: none; }}
        .page-section.active {{ display: block; animation: fadeIn 0.3s ease; }}
        @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: translateY(0); }} }}
        {i18n_css}

        /* Tema claro: invierte la paleta oscura (los canvas y los colores quedan coherentes) y devuelve las imagenes a su color. */
        html[data-tema="claro"] {{ filter: invert(1) hue-rotate(180deg); background: #fff; }}
        /* Logo: tinta clara en el tema oscuro, tinta oscura en el claro (la pagina clara es la oscura invertida; el <img> recupera su color). */
        html:not([data-tema="claro"]) .logo-oscura {{ display: none !important; }}
        html[data-tema="claro"] .logo-clara {{ display: none !important; }}
        /* Negritas mas suaves en el tema claro: la inversion deja el texto casi negro y choca con los colores pastel. */
        html[data-tema="claro"] b, html[data-tema="claro"] strong, html[data-tema="claro"] th,
        html[data-tema="claro"] h1, html[data-tema="claro"] h2, html[data-tema="claro"] h3, html[data-tema="claro"] h4 {{ font-weight: 600; }}
        html[data-tema="claro"] b, html[data-tema="claro"] strong {{ opacity: .86; }}
        /* Banderas del selector de idioma (SVG en linea): recuperan sus colores en el tema claro. */
        html[data-tema="claro"] .lang-btn svg {{ filter: invert(1) hue-rotate(180deg); }}
        /* Las fotos (imagenes generadas, mapas de calor) recuperan su color; las graficas plots/*.png NO: se invierten con la pagina (fondo claro). */
        html[data-tema="claro"] img:not([src^="plots/"]), html[data-tema="claro"] video {{ filter: invert(1) hue-rotate(180deg); }}
        html[data-tema="claro"] .glass-panel {{ backdrop-filter: none; box-shadow: none; }}

        /* Impresion: siempre en claro, solo los datos de la pagina principal (sin el visor de imagenes ni controles) */
        @page {{ size: A4; margin: 12mm; }}
        @media print {{
            html {{ filter: invert(1) hue-rotate(180deg); background: #fff; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
            html img:not([src^="plots/"]), html video {{ filter: invert(1) hue-rotate(180deg); }}
            body {{ padding: 0 !important; background-image: none !important; overflow: visible !important; min-height: 0 !important; }}
            .topbar, #btnTema, #fusionTabsBar, .mode-toggle-panel, .tv-i, button, #visorPromptsContainer {{ display: none !important; }}
            .page-section {{ display: none !important; }}
            #page-metrics {{ display: block !important; animation: none !important; }}
            #page-images {{ display: none !important; }}
            .glass-panel {{ backdrop-filter: none !important; box-shadow: none !important; break-inside: avoid-page; margin-bottom: 1rem !important; }}
            .main-content {{ padding: 0 !important; }}
            canvas, svg, img {{ max-width: 100% !important; break-inside: avoid; }}
            * {{ transition: none !important; animation: none !important; }}
        }}

    </style>
</head>
<body>

    <!-- SIDEBAR DE NAVEGACION -->
    <div class="topbar" style="position: sticky; top: 0; z-index: 100; background: #0b0f19; border-bottom: 1px solid var(--border); margin: -2rem -2rem 0; padding: 0.7rem 2rem; display: flex; align-items: center; gap: 1.5rem; flex-wrap: wrap;">
        {marca_icono}
        <h2 style="font-family: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif; font-size: 1.1rem; color: var(--neon-blue); margin: 0; white-space: nowrap;">
            Informe de evaluación
        </h2>
        <ul style="list-style: none; padding: 0; margin: 0; display: flex; flex-direction: row; flex-wrap: wrap; gap: 0.5rem;">
            <li><button class="nav-btn active" onclick="switchPage('page-metrics', this)">📊 Resumen y Métricas</button></li>
            <li><button class="nav-btn" onclick="switchPage('page-images', this)">🖼️ Imágenes</button></li>
            {xeiron_nav}
        </ul>
        <button class="nav-btn" id="btnTema" onclick="alternarTema()" title="Cambiar entre tema oscuro y claro (para imprimir)">🌙 Tema oscuro</button>
        {i18n_boton}
        <script>
        function alternarTema() {{
            var r = document.documentElement, claro = r.getAttribute('data-tema') !== 'claro';
            if (claro) r.setAttribute('data-tema', 'claro'); else r.removeAttribute('data-tema');
            document.getElementById('btnTema').textContent = claro ? '🌙 Tema oscuro' : '☀️ Tema claro';
            try {{ localStorage.setItem('tema_informe', claro ? 'claro' : 'oscuro'); }} catch (e) {{}}
        }}
        // Claro por defecto (el <html> ya lleva data-tema="claro"); solo se pasa a oscuro si el usuario lo eligio antes.
        try {{ if (localStorage.getItem('tema_informe') === 'oscuro') alternarTema(); }} catch (e) {{}}
        </script>
    </div>
    
    <!-- CONTENIDO PRINCIPAL -->
    <div class="main-content" style="padding: 2rem; width: 100%; box-sizing: border-box;">


    <div id="page-metrics" class="page-section active">
    <header class="glass-panel" style="margin-bottom: 1.5rem; padding: 1.5rem 2rem; display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 1rem;">
        <div style="flex: 1; min-width: 300px;">
            <h1 style="font-size: 1.35rem; line-height: 1.35;">⚖️ Evaluación de modelos de generación de imagen comprimidos frente al original</h1>
            <p style="color: var(--text-muted); font-size: 0.9rem; margin-top: 0.25rem;">Lote de evaluación: {lote_txt} | {len(prompt_ids)} prompts | {len(models)} modelos</p>
            
            <!-- Metadata del Sistema y Ejecución -->
            <div style="margin-top: 1rem; display: flex; gap: 1.5rem; flex-wrap: wrap; font-size: 0.8rem; color: var(--text-muted); background: rgba(255,255,255,0.02); padding: 0.5rem 1rem; border-radius: 8px; border: 1px solid var(--border);">
                <div><strong>Ordenador:</strong> {hardware_txt}</div>
                <div><strong>Modelo:</strong> {nombre_modelo_txt}</div>
                <div><strong>Steps:</strong> {hdr_steps}</div>
                <div><strong>Size:</strong> {hdr_size}</div>
            </div>
        </div>
        <span class="header-tag" style="align-self: flex-start;">BLACKWELL PIPELINE</span>
    </header>

    <!-- Resumen Global de Tarjetas -->
    <div class="stats-grid">
        <div class="stat-card">
            <span class="stat-label">Modelos Evaluados</span>
            <span class="stat-val">{len(models)}</span>
            <span class="stat-sub" style="color: var(--neon-blue)">Original + {len(models)-1} versiones comprimidas</span>
        </div>
        <div class="stat-card mqeca">
            <span class="stat-label">Ahorro de VRAM · {ap_nombre}</span>
            <span class="stat-val" style="color: var(--neon-green)">
                {ap_vram_saved_str}
            </span>
            <span class="stat-sub">{ap_vram_sub}</span>
        </div>
        <div class="stat-card mqeca">
            <span class="stat-label">Tiempo ahorrado · {ap_nombre}</span>
            <span class="stat-val" style="color: var(--neon-green)">
                {ap_time_saved_str}
            </span>
            <span class="stat-sub">{ap_time_sub}</span>
        </div>
        <div class="stat-card">
            <span class="stat-label">Prompts</span>
            <span class="stat-val">{len(prompt_ids)}</span>
            <span class="stat-sub" style="color: var(--neon-orange)">Los mismos para todos los modelos</span>
        </div>
    </div>
    {gguf_fuentes_html}
    {veredicto_html}
    <!-- TV-ANCLA -->

    <!-- Perfil de ejecucion en la GPU -->
    <div class="glass-panel" style="text-align: left; padding: 1.5rem;">
        <h2 style="font-family: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif; margin-bottom: 0.4rem; font-size: 1.25rem;">⏱️ En qué gasta el tiempo la tarjeta gráfica</h2>
        <p style="color: var(--text-muted); font-size: 0.85rem; margin-bottom: 1rem; line-height: 1.6;">Tiempo de la tarjeta gráfica por imagen, separado por tipo de operación y obtenido de las trazas de ejecución de cada modelo.
        <b style="color: var(--text-main);">Atención</b>: la parte del modelo que relaciona unas zonas de la imagen con otras.
        <b style="color: var(--text-main);">Cuantización/GEMM</b>: multiplicaciones de matrices y descompresión de los pesos.
        <b style="color: var(--text-main);">Otros kernels</b>: el resto de operaciones.
        <b style="color: var(--text-main);">Sobrecarga de lanzamiento</b>: tiempo perdido en ordenar a la tarjeta cada operación.
        Más corto es mejor. Pasa el ratón por una barra para ver el desglose.</p>
        <div style="position: relative; height:380px; width:100%; background: rgba(0,0,0,0.25); border: 1px solid var(--border); border-radius: 12px; padding: 1.5rem;">
            <canvas id="executionProfileChart"></canvas>
        </div>
    </div>
    {forensic_plots_section}


    {std_section}
    {mdl_section}
"""

    html += """
    </div>
    {xeiron_pagina_html}
    <div id="page-images" class="page-section">
    <!-- Visor Continuo de Comparación Masiva -->
    <div class="glass-panel">
        <h2 style="font-family: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif; margin-bottom: 0.5rem; font-size: 1.25rem;">🖼️ Imágenes generadas, prompt a prompt</h2>
        <p style="color: var(--text-muted); font-size: 0.85rem; margin-bottom: 1.5rem;">Pasa el cursor sobre una imagen para ampliarla (×1,4). Pulsa en una imagen comprimida para compararla con la del original deslizando. Pulsa en el texto de un prompt para verlo completo. Los modos de visualización muestran dónde difiere cada imagen de la del original.</p>
        
        <!-- Pestañas con / sin fusión (solo si el lote trae parejas -fusion) -->
        <div id="fusionTabsBar" class="visor-header-panel" style="display:none; margin-bottom:1rem;">
            <div class="filter-group" style="flex-direction:column; align-items:flex-start; width:100%;">
                <div style="display:flex; align-items:center; gap:1rem; flex-wrap:wrap;">
                    <span class="filter-label">Vista:</span>
                    <div class="mode-toggle-panel">
                        <button class="mode-btn active" id="tabFusSin" onclick="setFusionTab('sin')">Sin fusión</button>
                        <button class="mode-btn" id="tabFusCon" onclick="setFusionTab('con')">Con fusión</button>
                        <button class="mode-btn" id="tabFusCmp" onclick="setFusionTab('cmp')">Comparación sin / con fusión</button>
                    </div>
                </div>
                <div id="fusionTabNota" style="font-size:0.82rem; color:var(--text-muted); margin-top:0.5rem; line-height:1.5;"></div>
            </div>
        </div>

        <!-- Barra de Herramientas del Visor -->
        <div class="visor-header-panel">
            <!-- Selector de Modelos Activos -->
            <div class="filter-group">
                <span class="filter-label">Modelos Comparados:</span>
                <div id="filterCheckboxes" style="display:flex; gap:0.75rem; flex-wrap:wrap;"></div>
            </div>
            
            <!-- Selector de Modo de Visualización -->
            <div class="filter-group" style="flex-direction:column; align-items:flex-start; width:100%;">
                <div style="display:flex; align-items:center; gap:1rem;">
                    <span class="filter-label">Modo Visualización:</span>
                    <div class="mode-toggle-panel">
                        <button class="mode-btn active" id="btnModeRender" onclick="setViewMode('render')">Render Original</button>
                        <button class="mode-btn" id="btnModeDiff" onclick="setViewMode('diff')">Diferencia Píxeles (Heatmap)</button>
                        <button class="mode-btn" id="btnModeHist" onclick="setViewMode('hist')">Diferencia Histograma (Color)</button>
                        <button class="mode-btn" id="btnModeSobel" onclick="setViewMode('sobel')" style="color:var(--neon-green)">Bordes (Sobel)</button>
                        <button class="mode-btn" id="btnModeFFT" onclick="setViewMode('fft')" style="color:var(--neon-orange)">Frecuencia (FFT)</button>
                    </div>
                </div>
                <!-- Div de explicación del modo seleccionado -->
                <div id="modeExplanation" style="margin-top:0.75rem; font-size:0.8rem; color:var(--text-muted); background:rgba(255,255,255,0.02); padding:0.6rem 1rem; border-radius:6px; border:1px solid var(--border); width:100%; line-height:1.4;">
                    🖼️ <strong>Render Original:</strong> Muestra la imagen generada por el modelo de forma directa. Sirve para evaluar estéticamente la composición general, colores y detalles que percibe el ojo humano.
                </div>
            </div>
        </div>

        <div id="visorPromptsContainer">
            <!-- Rellenado dinámicamente por JS -->
        </div>
    </div>

    </div>
    </div>
    <!-- Scripts de Datos e Inicialización -->
    <script>
        
        function switchPage(pageId, btn) {
            document.querySelectorAll('.page-section').forEach(el => el.classList.remove('active'));
            document.getElementById(pageId).classList.add('active');
            
            document.querySelectorAll('.nav-btn').forEach(el => el.classList.remove('active'));
            if(btn) btn.classList.add('active');
            
            // Re-trigger layout for canvas if metrics page is opened
            if(pageId === 'page-metrics' && window.myExecutionChart) {
                setTimeout(() => window.myExecutionChart.update(), 100);
            }
        }

        function nombreVisible(m){var s=String(m);if(/^baseline$/i.test(s))return 'Original';if(/^gguf_/i.test(s))return 'GGUF '+s.slice(5).toUpperCase();var z=s.match(/^z_image_turbo_(.+)$/i);if(z)return 'XEIRON '+z[1].toUpperCase();return s.replace(/_/g,' ').toUpperCase();}
        const reportData = {
            models: """
    html += json.dumps(model_stats, indent=4, ensure_ascii=False)
    html += """,
            prompts: """
    html += json.dumps(prompts_list, indent=4, ensure_ascii=False)
    html += """
        };
        
        let viewMode = 'render';
        const activeModels = new Set(Object.keys(reportData.models));
        let fusionTab = 'sin', cmpSel = null, cmpOrden = 'prompt', cmpSoloDist = false;
        const isFus = m => /-fusion$/i.test(m);
        const hasFus = Object.keys(reportData.models).some(isFus);
        const NOTAS_TAB = {
            sin: 'Todos los modelos medidos sin la fusión de kernels (forward original de diffusers). Es la referencia de calidad.',
            con: 'Los mismos modelos con la fusión de kernels propia de XEIRON (el original y los GGUF también la usan). Cambia el orden de redondeo, así que la imagen no es idéntica byte a byte.',
            cmp: 'Cada modelo contra sí mismo con y sin fusión: la imagen sin fusión, la imagen con fusión y un mapa de calor de la diferencia (negro = idéntico, más claro = más diferencia). Elige la pareja, empezando por Original contra Original con fusión.'
        };
        function setFusionTab(tab) {
            fusionTab = tab;
            [['sin','tabFusSin'],['con','tabFusCon'],['cmp','tabFusCmp']].forEach(([k, id]) => document.getElementById(id).classList.toggle('active', k === tab));
            document.getElementById('fusionTabNota').textContent = NOTAS_TAB[tab];
            renderVisor();
        }
        function setCmpSel(v) { cmpSel = v; renderVisor(); }
        function setCmpOrden(o) { cmpOrden = o; renderVisor(); }
        function setCmpSoloDist(b) { cmpSoloDist = b; renderVisor(); }

        // Rellenar checkboxes de filtro
        const filterCheckboxes = document.getElementById("filterCheckboxes");
        Object.keys(reportData.models).forEach(m => {
            const label = document.createElement("label");
            label.className = "checkbox-container";

            const isBase = m.toLowerCase().startsWith("baseline");
            const isMqeca = !m.toLowerCase().includes("gguf") && !isBase;

            label.innerHTML = `
                <input type="checkbox" value="${m}" checked onchange="toggleModelFilter('${m}', this.checked)">
                <span style="font-weight:600; color: ${isBase ? 'var(--neon-orange)' : (isMqeca ? 'var(--neon-green)' : 'var(--neon-blue)')}">${nombreVisible(m)}</span>
            `;
            filterCheckboxes.appendChild(label);
        });

        function toggleModelFilter(model, checked) {
            if (checked) {
                activeModels.add(model);
            } else {
                activeModels.delete(model);
            }
    

        renderVisor();
        }

        function setViewMode(mode) {
            viewMode = mode;
            document.getElementById("btnModeRender").classList.toggle("active", mode === 'render');
            document.getElementById("btnModeDiff").classList.toggle("active", mode === 'diff');
            document.getElementById("btnModeHist").classList.toggle("active", mode === 'hist');
            document.getElementById("btnModeSobel").classList.toggle("active", mode === 'sobel');
            document.getElementById("btnModeFFT").classList.toggle("active", mode === 'fft');
            
            const expDiv = document.getElementById("modeExplanation");
            if (mode === 'render') {
                expDiv.innerHTML = `🖼️ <strong>Render Original:</strong> Muestra la imagen generada por el modelo de forma directa. Sirve para evaluar estéticamente la composición general, colores y detalles que percibe el ojo humano.`;
            } else if (mode === 'diff') {
                expDiv.innerHTML = `🔥 <strong>Diferencia Píxeles (Heatmap):</strong> Mapa de calor diferencial f&iacute;sico que resalta las diferencias exactas de p&iacute;xeles respecto a la base. Los tonos amarillos y rojos indican las mayores desviaciones.`;
            } else if (mode === 'hist') {
                expDiv.innerHTML = `🎨 <strong>Diferencia Histograma (Color):</strong> Mapa de calor avanzado que emplea retroproyección (Backprojection) de histogramas HSV 2D para evidenciar las discrepancias de distribución de color.`;
            } else if (mode === 'sobel') {
                expDiv.innerHTML = `📐 <strong>Bordes (Sobel):</strong> Aplica un gradiente diferencial de contornos para aislar la geometr&iacute;a de la imagen. Muestra en tonos fucsia/verde si la cuantizaci&oacute;n ha deformado l&iacute;neas f&iacute;sicas, arrugas o detalles geom&eacute;tricos finos.`;
            } else if (mode === 'fft') {
                expDiv.innerHTML = `📊 <strong>Frecuencia (FFT):</strong> Diferencia entre el espectro de la imagen cuantizada y el del original (en dB, con la misma escala para todos los modelos). El centro son las frecuencias bajas (formas grandes) y los bordes las altas (textura fina). <strong style="color:#ff6a6a">Rojo</strong>: el cuantizado tiene m&aacute;s energ&iacute;a que el original (ruido a&ntilde;adido). <strong style="color:#4aa8ff">Azul</strong>: tiene menos (detalle fino perdido). Oscuro: sin diferencia.`;
            }
            
            renderVisor();
        }

        // Renderizador del visor masivo continuo

        function renderVisor() {
            const container = document.getElementById("visorPromptsContainer");
            container.innerHTML = "";
            const _barra = document.getElementById("fusionTabsBar");
            if (_barra) { _barra.style.display = hasFus ? "flex" : "none"; if (hasFus && !document.getElementById("fusionTabNota").textContent) document.getElementById("fusionTabNota").textContent = NOTAS_TAB[fusionTab]; }
            if (hasFus && fusionTab === 'cmp') { renderCmp(container); return; }
            const baseName = (hasFus && fusionTab === 'con' && reportData.models["baseline-fusion"]) ? "baseline-fusion" : "baseline";
            
            const modelsList = Object.keys(reportData.models).filter(m => !hasFus || (fusionTab === 'con' ? isFus(m) : !isFus(m)));
            
            const isXeironModel = (name) => {
                const n = name.toLowerCase();
                return !n.includes("gguf") && !n.startsWith("baseline");
            };

            // Separar modelos estándar de modelos MDL
            const stdXeiron = modelsList.filter(m => !m.toLowerCase().includes("mdl") && activeModels.has(m) && isXeironModel(m));
            const stdGguf = modelsList.filter(m => !m.toLowerCase().includes("mdl") && activeModels.has(m) && m.toLowerCase().includes("gguf"));
            
            const mdlXeiron = modelsList.filter(m => m.toLowerCase().includes("mdl") && activeModels.has(m) && isXeironModel(m));
            const mdlGguf = modelsList.filter(m => m.toLowerCase().includes("mdl") && activeModels.has(m) && m.toLowerCase().includes("gguf"));
            
            // Helper function to extract parameter size (e.g., 4 from 4b or q4)
            const getParamSize = (name) => {
                const _a = name.toLowerCase().replace(/-fusion$/, '').match(/-a(\\d+)-([sl])$/);
                if (_a) return parseInt(_a[1]) + (_a[2] === 'l' ? 0.5 : 0);
                const match = name.match(/(\\d+)b/i) || name.match(/q(\\d+)/i) || name.match(/(?:q|_|b)(\\d+)/i);
                if (!match) return 99;
                let size = parseInt(match[1]);
                if (name.toLowerCase().includes("c8b")) {
                    size += 0.1;
                }
                return size;
            };
            
            stdXeiron.sort((a,b) => getParamSize(a) - getParamSize(b));
            stdGguf.sort((a,b) => getParamSize(a) - getParamSize(b));
            mdlXeiron.sort((a,b) => getParamSize(a) - getParamSize(b));
            mdlGguf.sort((a,b) => getParamSize(a) - getParamSize(b));
            
            const alignModels = (arr1, arr2) => {
                const sizes1 = arr1.map(getParamSize);
                const sizes2 = arr2.map(getParamSize);
                const allSizes = [...new Set([...sizes1, ...sizes2])].sort((a,b) => a - b);
                
                const aligned1 = [];
                const aligned2 = [];
                
                allSizes.forEach(size => {
                    const m1 = arr1.find(m => getParamSize(m) === size);
                    const m2 = arr2.find(m => getParamSize(m) === size);
                    if(m1 || m2) {
                        aligned1.push(m1 || null);
                        aligned2.push(m2 || null);
                    }
                });
                return { aligned1, aligned2 };
            };
            
            // Sin alineacion vertical forzada: A4-S y Q4_K_M no son la misma liga (bits reales distintos),
            // asi que cada familia va en su fila, de menor a mayor, con la referencia a la izquierda.
            const stdRow1 = stdXeiron, stdRow2 = stdGguf;
            const mdlRow1 = mdlXeiron, mdlRow2 = mdlGguf;

            reportData.prompts.forEach((p, promptIndex) => {
                const section = document.createElement("div");
                section.className = "prompt-section";
                
                let promptHeaderHtml = `
                    <div style="margin-bottom:1rem;">
                        <h3 style="font-family: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif; font-size:1.1rem; color:var(--text-bright); margin-bottom:0.5rem; text-transform:uppercase; letter-spacing:1px; display:flex; align-items:center; gap:0.5rem;">
                            Prompt ${p.id}
                        </h3>
                        <div class="tv-prompt" title="Pulsa para ver el prompt completo" onclick="this.classList.toggle('abierto')" style="font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif; font-size:0.9rem; color:var(--text-muted); background:rgba(255,255,255,0.03); padding:0.75rem; border-radius:6px; border-left:3px solid var(--brand-accent);">
                            ${p.prompt}
                        </div>
                    </div>
                `;
                
                const renderCard = (m) => {
                    if (m === null) return `<div class="visor-card" style="visibility:hidden"></div>`;
                    
                    const mData = reportData.models[m] || {};
                    const isBase = m === "baseline" || m === "baseline-fusion" || m === "baseline-MDL" || m === "baseline-mdl";
                    const borderColor = mData ? mData.color : "#4B5563";
                    
                    let imgSrc = "";
                    if (isBase) {
                        imgSrc = p.images[m] || p.images.baseline || "";
                    } else {
                        if (viewMode === 'diff') imgSrc = p.images_diff[m] || p.images[m];
                        else if (viewMode === 'hist') imgSrc = p.images_diff[m + "_histmap"] || p.images[m];
                        else if (viewMode === 'sobel') imgSrc = p.images_diff[m + "_sobel"] || p.images[m];
                        else if (viewMode === 'fft') imgSrc = p.images_diff[m + "_fft"] || p.images[m];
                        else imgSrc = p.images[m] || "";
                    }
                    
                    let detailsHtml = "";
                    if (isBase) {
                        detailsHtml = `<div style="font-size: 0.85rem; color: var(--text-muted); font-style: italic; margin-top: 0.5rem;">Referencia (modelo original)</div>`;
                    } else {
                        const stats = p.metrics[m] || {};
                        const lpips = stats.lpips !== undefined ? stats.lpips.toFixed(4).replace(".", ",") : "N/A";
                        const ssim = stats.ssim !== undefined ? stats.ssim.toFixed(4).replace(".", ",") : "N/A";
                        const fft_loss = stats.fft_loss !== undefined ? stats.fft_loss.toFixed(2).replace(".", ",") : "N/A";
                        
                        detailsHtml = `
                            <div style="margin-top:0.75rem; padding-top:0.5rem; border-top:1px solid rgba(255,255,255,0.1); font-size:0.8rem;">
                                <div style="display:flex; justify-content:space-between; margin-bottom:0.25rem;">
                                    <span style="color:var(--text-muted)">SSIM <span class="tv-i" data-k="ssim" tabindex="0">i</span> <span class="tv-fl">↑</span></span>
                                    <strong style="color:var(--neon-blue)">${ssim}</strong>
                                </div>
                                <div style="display:flex; justify-content:space-between; margin-bottom:0.25rem;">
                                    <span style="color:var(--text-muted)">LPIPS <span class="tv-i" data-k="lpips" tabindex="0">i</span> <span class="tv-fl">↓</span></span>
                                    <strong style="color:var(--neon-green)">${lpips}</strong>
                                </div>
                                <div style="display:flex; justify-content:space-between;">
                                    <span style="color:var(--text-muted)">Pérdida FFT <span class="tv-i" data-k="fft" tabindex="0">i</span> <span class="tv-fl">↓</span></span>
                                    <strong style="color:var(--neon-orange)">${fft_loss}</strong>
                                </div>
                            </div>
                        `;
                    }
                    
                    const clickAction = isBase ? `window.open('${imgSrc}', '_blank')` : `openSliderModal('${m}', ${promptIndex})`;
                    
                    return `
                        <div class="visor-card" style="border-top-color: ${borderColor}">
                            <div class="visor-card-header">${nombreVisible(m)}</div>
                            ${imgSrc ? `<div class="image-viewport" onclick="${clickAction}"><img src="${imgSrc}"></div>` : `<div style="padding:2rem; text-align:center; color:var(--text-muted)">No Image</div>`}
                            ${detailsHtml}
                        </div>
                    `;
                };
                
                let gridHtml = `<div style="display:flex; flex-direction:column; gap:1.5rem;">`;
                
                // --- MOTOR ESTÁNDAR TRITON ---
                if (stdRow1.length > 0 || stdRow2.length > 0) {
                    gridHtml += `<div style="font-size:0.85rem; font-weight:700; color:var(--neon-blue); text-transform:uppercase; letter-spacing:1px; margin-bottom:0.25rem;">⚡ Modelos estándar</div>`;
                    
                    if (stdRow1.length > 0) {
                        gridHtml += `<div class="visor-grid" style="display:flex; gap:1.5rem; flex-wrap:nowrap; overflow-x:auto; margin-bottom:1rem;">`;
                        gridHtml += renderCard(baseName);
                        stdRow1.forEach(m => { gridHtml += renderCard(m); });
                        gridHtml += `</div>`;
                    }
                    
                    if (stdRow2.length > 0) {
                        gridHtml += `<div class="visor-grid" style="display:flex; gap:1.5rem; flex-wrap:nowrap; overflow-x:auto; margin-bottom:1.5rem;">`;
                        gridHtml += renderCard(baseName);
                        stdRow2.forEach(m => { gridHtml += renderCard(m); });
                        gridHtml += `</div>`;
                    }
                }
                
                // --- VARIANTES EXPERIMENTALES ---
                if (mdlRow1.length > 0 || mdlRow2.length > 0) {
                    gridHtml += `<div style="font-size:0.85rem; font-weight:700; color:var(--neon-green); text-transform:uppercase; letter-spacing:1px; margin-top:0.5rem; margin-bottom:0.25rem;">💧 Variantes experimentales</div>`;
                    
                    let mdlBaseline = "baseline";
                    if (reportData.models["baseline-MDL"] && reportData.models["baseline-MDL"].avg_time_s > 0) mdlBaseline = "baseline-MDL";
                    else if (reportData.models["baseline-mdl"] && reportData.models["baseline-mdl"].avg_time_s > 0) mdlBaseline = "baseline-mdl";
                    
                    if (mdlRow1.length > 0) {
                        gridHtml += `<div class="visor-grid" style="display:flex; gap:1.5rem; flex-wrap:nowrap; overflow-x:auto; margin-bottom:1rem;">`;
                        gridHtml += renderCard(mdlBaseline);
                        mdlRow1.forEach(m => { gridHtml += renderCard(m); });
                        gridHtml += `</div>`;
                    }
                    
                    if (mdlRow2.length > 0) {
                        gridHtml += `<div class="visor-grid" style="display:flex; gap:1.5rem; flex-wrap:nowrap; overflow-x:auto;">`;
                        gridHtml += renderCard(mdlBaseline);
                        mdlRow2.forEach(m => { gridHtml += renderCard(m); });
                        gridHtml += `</div>`;
                    }
                }
                
                gridHtml += `</div>`;
                section.innerHTML = promptHeaderHtml + gridHtml;
                container.appendChild(section);
            });
        }


        // Comparacion sin fusion / con fusion: imagen, imagen y mapa de calor de la diferencia (generado en Python)
        function renderCmp(container) {
            const FD = window.FUSION_DIFF;
            if (!FD || !FD.pares || !FD.pares.length) {
                container.innerHTML = '<div class="glass-panel" style="padding:1.2rem; color:var(--text-muted)">Esta vista necesita los mapas de calor con/sin fusión. Regenera el informe (generate_html_report) con este lote para crearlos.</div>';
                return;
            }
            if (!cmpSel || FD.pares.indexOf(cmpSel) < 0) cmpSel = FD.pares[0];
            const met = (FD.met && FD.met[cmpSel]) || {}, mapa = (FD.mapa && FD.mapa[cmpSel]) || {}, umbral = FD.umbral || 20;
            let filas = reportData.prompts.map((p, i) => {
                const k = String(parseInt(p.id)), m = met[k];
                return { p: p, i: i, psnr: m ? m[0] : null, ssim: m ? m[1] : null, map: mapa[k] || "" };
            });
            const vals = filas.filter(f => f.psnr !== null).map(f => f.psnr).sort((a, b) => a - b);
            const fx = (v, d) => (v === null || v === undefined) ? "—" : v.toFixed(d).replace(".", ",");
            const media = vals.length ? vals.reduce((s, v) => s + v, 0) / vals.length : null;
            const mediana = vals.length ? vals[Math.floor(vals.length / 2)] : null;
            const distintas = vals.filter(v => v < umbral).length;
            const idem = vals.filter(v => v >= 99).length;
            if (cmpSoloDist) filas = filas.filter(f => f.psnr !== null && f.psnr < umbral);
            if (cmpOrden === 'psnr') filas.sort((a, b) => (a.psnr === null ? 999 : a.psnr) - (b.psnr === null ? 999 : b.psnr));
            const nom = nombreVisible(cmpSel), nomF = nombreVisible(cmpSel + "-fusion");
            const opciones = FD.pares.map(a => `<option value="${a}" ${a === cmpSel ? "selected" : ""}>${nombreVisible(a)}  ↔  con fusión</option>`).join("");
            const btn = (txt, on, js) => `<button class="mode-btn ${on ? "active" : ""}" onclick="${js}">${txt}</button>`;
            let h = `<div class="glass-panel" style="padding:1.2rem; margin-bottom:1.2rem;">
                <div style="display:flex; flex-wrap:wrap; gap:1.2rem; align-items:center;">
                    <span class="filter-label">Pareja:</span>
                    <select onchange="setCmpSel(this.value)" style="background:rgba(255,255,255,.05); color:var(--text-main); border:1px solid var(--border); border-radius:6px; padding:5px 10px; font:inherit; max-width:100%;">${opciones}</select>
                    <span class="filter-label">Orden:</span>
                    <div class="mode-toggle-panel">${btn("Por prompt", cmpOrden === 'prompt', "setCmpOrden('prompt')")}${btn("Más distintas primero", cmpOrden === 'psnr', "setCmpOrden('psnr')")}</div>
                    <label style="display:flex; gap:.4rem; align-items:center; cursor:pointer; font-size:.85rem; color:var(--text-muted)"><input type="checkbox" ${cmpSoloDist ? "checked" : ""} onchange="setCmpSoloDist(this.checked)"> Solo las que divergen (PSNR &lt; ${umbral} dB)</label>
                </div>
                <div style="display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:.8rem; margin-top:1rem;">
                    <div class="stat-card"><span class="stat-label">PSNR medio entre las dos</span><span class="stat-val">${fx(media, 2)} dB</span><span class="stat-sub">mediana ${fx(mediana, 2)} dB</span></div>
                    <div class="stat-card"><span class="stat-label">Imágenes idénticas</span><span class="stat-val">${idem}</span><span class="stat-sub">de ${vals.length} comparadas</span></div>
                    <div class="stat-card"><span class="stat-label">Divergen (&lt; ${umbral} dB)</span><span class="stat-val" style="color:${distintas ? "var(--neon-orange)" : "var(--neon-green)"}">${distintas}</span><span class="stat-sub">la fusión llevó a otra imagen</span></div>
                </div>
                <p style="font-size:.82rem; color:var(--text-muted); margin-top:.9rem; line-height:1.55;">El mapa de calor muestra la diferencia absoluta entre las dos imágenes: negro es idéntico y, cuanto más claro (violeta → naranja → amarillo), mayor la diferencia; la escala satura en 32 sobre 255. Una diferencia dispersa y débil es solo ruido de redondeo; una mancha concentrada o una imagen distinta indica que la fusión cambió la trayectoria del muestreo en ese prompt.</p>
            </div>`;
            const tarjeta = (titulo, src, color) => `<div class="visor-card" style="flex:none; width:auto; min-width:0; border-top-color:${color}">
                <div class="visor-card-header">${titulo}</div>
                ${src ? `<div class="image-viewport" onclick="window.open('${src}', '_blank')"><img loading="lazy" src="${src}"></div>` : `<div style="padding:2rem; text-align:center; color:var(--text-muted)">Sin imagen</div>`}
            </div>`;
            filas.forEach(f => {
                const col = f.psnr === null ? "var(--text-muted)" : (f.psnr < umbral ? "var(--neon-orange)" : (f.psnr < 35 ? "#fbbf24" : "var(--neon-green)"));
                const chip = f.psnr === null ? "sin dato" : `PSNR ${fx(f.psnr, 2)} dB · SSIM ${fx(f.ssim, 4)}${f.psnr < umbral ? " · imagen distinta" : (f.psnr >= 99 ? " · idéntica" : "")}`;
                h += `<div class="prompt-section">
                    <h3 style="font-family:'Outfit','Segoe UI',system-ui,sans-serif; font-size:1.05rem; text-transform:uppercase; letter-spacing:1px; display:flex; gap:1rem; align-items:baseline; flex-wrap:wrap;">Prompt ${f.p.id} <span style="font-size:.8rem; letter-spacing:0; text-transform:none; color:${col}">${chip}</span></h3>
                    <div class="tv-prompt" title="Pulsa para ver el prompt completo" onclick="this.classList.toggle('abierto')" style="font-size:.85rem; color:var(--text-muted); margin-bottom:.8rem; cursor:pointer;">${f.p.prompt}</div>
                    <div style="display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:1rem;">
                        ${tarjeta(nom + " · sin fusión", f.p.images[cmpSel], "var(--neon-blue)")}
                        ${tarjeta(nom + " · con fusión", f.p.images[cmpSel + "-fusion"], "var(--neon-green)")}
                        ${tarjeta("Diferencia (mapa de calor)", f.map, "var(--neon-orange)")}
                    </div>
                </div>`;
            });
            if (!filas.length) h += '<div class="glass-panel" style="padding:1.2rem; color:var(--text-muted)">Ningún prompt cumple el filtro.</div>';
            container.innerHTML = h;
        }

        // Inicializar visor continuo

        // Grafico interactivo del Perfil de Ejecucion GPU (canvas propio, sin librerias externas)
        function renderExecutionProfileChart() {
            const cv = document.getElementById('executionProfileChart');
            const box = cv.parentNode;
            let tip = document.getElementById('execProfileTip');
            if (!tip) {
                tip = document.createElement('div');
                tip.id = 'execProfileTip';
                tip.style.cssText = 'position:absolute;pointer-events:none;display:none;background:#0e1622;border:1px solid rgba(0,242,254,.3);border-radius:6px;padding:6px 9px;font:12px monospace;color:#f3f4f6;white-space:nowrap;z-index:5;text-align:left';
                box.appendChild(tip);
            }
            const models = Object.keys(reportData.models).filter(m => m !== 'baseline');
            const SERIES = [
                { key: 'attn',   label: 'Atención GPU (s)',            color: '#00f2fe' },
                { key: 'quant',  label: 'Cuantización/GEMM GPU (s)',   color: '#39ff14' },
                { key: 'other',  label: 'Otros Kernels GPU (s)',       color: '#818cf8' },
                { key: 'launch', label: 'Sobrecarga Launch CUDA (s)',  color: '#ff007f' }
            ];
            const rows = models.map(m => {
                const x = reportData.models[m];
                const total = x.gpu_kernel_time_ms || 0, attn = x.attn_kernel_time_ms || 0, quant = x.quant_kernel_time_ms || 0;
                return { name: nombreVisible(m), attn: attn / 1000, quant: quant / 1000,
                         other: Math.max(0, total - attn - quant) / 1000, launch: (x.launch_overhead_ms || 0) / 1000 };
            });
            let hit = [];
            function draw() {
                const cs = getComputedStyle(box);
                const W = box.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
                const H = 34 + 40 + rows.length * 30;          // alto proporcional al numero de modelos
                box.style.height = 'auto'; cv.style.display = 'block';
                if (W < 50) return;               // pagina oculta: se redibuja al mostrarse
                const dpr = Math.min(2, window.devicePixelRatio || 1);
                cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + 'px'; cv.style.height = H + 'px';
                const c = cv.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
                c.font = 'bold 12px Inter, "Segoe UI", system-ui, sans-serif'; const L = Math.min(W * 0.5, Math.ceil(Math.max(...rows.map(r => c.measureText(r.name).width))) + 26), R = 16, T = 34, B = 40, rh = (H - T - B) / Math.max(1, rows.length);
                const maxT = Math.max(0.001, ...rows.map(r => r.attn + r.quant + r.other + r.launch));
                const paso = [0.5, 1, 2, 5, 10, 20, 50, 100].find(p => maxT / p <= 8) || 100;
                const xmax = Math.ceil(maxT / paso) * paso, X = v => L + v / xmax * (W - L - R);
                c.font = '12px Inter, "Segoe UI", system-ui, sans-serif'; c.textBaseline = 'middle';
                c.strokeStyle = 'rgba(255,255,255,0.05)'; c.fillStyle = '#9ca3af'; c.textAlign = 'center';
                for (let v = 0; v <= xmax + 1e-9; v += paso) {
                    c.beginPath(); c.moveTo(X(v), T); c.lineTo(X(v), H - B); c.stroke(); c.fillText(v.toFixed(paso < 1 ? 1 : 0), X(v), H - B + 14);
                }
                c.fillText('Tiempo (segundos)', L + (W - L - R) / 2, H - 10);
                hit = [];
                rows.forEach((r, i) => {
                    const y = T + i * rh, bh = rh * 0.62; let acc = 0;
                    c.textAlign = 'right'; c.fillStyle = '#f3f4f6'; c.font = 'bold 12px Inter, "Segoe UI", system-ui, sans-serif';
                    c.fillText(r.name, L - 10, y + rh / 2);
                    SERIES.forEach(s => {
                        const w = r[s.key] / xmax * (W - L - R);
                        c.fillStyle = s.color; c.fillRect(X(acc), y + (rh - bh) / 2, Math.max(0, w), bh); acc += r[s.key];
                    });
                    hit.push({ y0: y, y1: y + rh, r: r, tot: acc });
                });
                c.font = '12px Inter, "Segoe UI", system-ui, sans-serif'; c.textAlign = 'left'; let lx = L;
                SERIES.forEach(s => { c.fillStyle = s.color; c.fillRect(lx, 10, 12, 12); c.fillStyle = '#f3f4f6'; c.fillText(s.label, lx + 17, 17); lx += c.measureText(s.label).width + 40; });
            }
            cv.onpointermove = e => {
                const rc = cv.getBoundingClientRect(), my = e.clientY - rc.top;
                const h = hit.find(k => my >= k.y0 && my < k.y1);
                if (!h) { tip.style.display = 'none'; return; }
                const f = v => v.toFixed(3) + ' s';
                tip.innerHTML = '<b>' + h.r.name + '</b><br>' + SERIES.map(s => '<span style="color:' + s.color + '">■</span> ' + s.label.replace(' (s)', '') + ': ' + f(h.r[s.key])).join('<br>') + '<br>Total GPU: ' + f(h.tot);
                tip.style.display = 'block';
                const bx = box.getBoundingClientRect();
                tip.style.left = Math.min(box.clientWidth - 260, e.clientX - bx.left + 14) + 'px'; tip.style.top = (e.clientY - bx.top + 12) + 'px';
            };
            cv.onpointerleave = () => { tip.style.display = 'none'; };
            window.myExecutionChart = { update: draw, destroy: function () {} };
            if (window.ResizeObserver) new ResizeObserver(draw).observe(box);
            draw();
        }

        // Iniciar grafico tras cargar todo
        window.addEventListener('DOMContentLoaded', () => {
            renderExecutionProfileChart();
        });

        renderVisor();

        // Zoom interactivo que sigue la posicion del puntero del raton
        document.addEventListener('mousemove', e => {
            const viewport = e.target.closest('.image-viewport');
            if (!viewport) return;
            const img = viewport.querySelector('img');
            if (!img) return;
            
            const rect = viewport.getBoundingClientRect();
            const x = ((e.clientX - rect.left) / rect.width) * 100;
            const y = ((e.clientY - rect.top) / rect.height) * 100;
            img.style.transformOrigin = `${x}% ${y}%`;
        });
    </script>

    <!-- Modal Slider Side-by-Side -->
    <div id="sliderModal" class="slider-modal">
        <div class="slider-modal-header">
            <div id="sliderTitle" class="slider-title">Comparativa</div>
            <div class="mode-toggle-panel">
                <button class="mode-btn active" id="modalBtnRender" onclick="setModalViewMode('render')">Render</button>
                <button class="mode-btn" id="modalBtnDiff" onclick="setModalViewMode('diff')">Heatmap</button>
                <button class="mode-btn" id="modalBtnHist" onclick="setModalViewMode('hist')">Histograma</button>
                <button class="mode-btn" id="modalBtnSobel" onclick="setModalViewMode('sobel')" style="color:var(--neon-green)">Sobel</button>
                <button class="mode-btn" id="modalBtnFFT" onclick="setModalViewMode('fft')" style="color:var(--neon-orange)">FFT</button>
            </div>
            <span class="slider-close" onclick="closeSliderModal()">&times;</span>
        </div>
        <div class="slider-container" id="sliderContainer">
            <img id="sliderImgBase" class="slider-img slider-img-base" src="">
            <div class="slider-overlay" id="sliderOverlay">
                <img id="sliderImgTarget" class="slider-img slider-img-target" src="">
            </div>
            <div class="slider-handle" id="sliderHandle">
                <div class="slider-handle-btn">&lt;&gt;</div>
            </div>
            <input type="range" min="0" max="100" value="50" class="slider-input" id="sliderInput" oninput="updateSlider(this.value)">
        </div>
        <div class="slider-shortcuts">
            <span>🖱️ Rueda: Zoom (12x)</span>
            <span>🖱️ Doble Clic: Reset Zoom</span>
            <span>↔️ Flechas: Anterior/Siguiente</span>
            <span>⌨️ 1-5: Cambiar Modo</span>
            <span>⌨️ Esc: Cerrar</span>
        </div>
    </div>
    
    <script>
        let currentModalBaseImg = "";
        let currentModalModel = "";
        let currentModalPromptObj = null;
        let currentModalPromptIndex = 0;
        let modalZoomScale = 1.0;

        function openSliderModal(model, promptIndex) {
            const p = reportData.prompts[promptIndex];
            currentModalPromptObj = p;
            currentModalPromptIndex = promptIndex;
            currentModalModel = model;
            
            let baseKey = "baseline";
            if (model.toLowerCase().includes("mdl")) {
                if (p.images["baseline-MDL"]) baseKey = "baseline-MDL";
                else if (p.images["baseline-mdl"]) baseKey = "baseline-mdl";
            }
            currentModalBaseImg = p.images[baseKey] || p.images.baseline || "";
            
            document.getElementById("sliderTitle").innerText = `${nombreVisible(baseKey)} vs ${nombreVisible(model)}`;
            
            // Reset zoom scale and styling
            modalZoomScale = 1.0;
            const imgBase = document.getElementById("sliderImgBase");
            const imgTarget = document.getElementById("sliderImgTarget");
            imgBase.src = currentModalBaseImg;
            imgBase.style.transform = "scale(1)";
            imgBase.style.transformOrigin = "center center";
            imgTarget.style.transform = "scale(1)";
            imgTarget.style.transformOrigin = "center center";
            
            setModalViewMode('render');
            
            document.getElementById("sliderModal").style.display = "flex";
            updateSlider(50);
            document.getElementById("sliderInput").value = 50;
        }

        function closeSliderModal() {
            document.getElementById("sliderModal").style.display = "none";
        }

        function updateSlider(val) {
            document.getElementById("sliderOverlay").style.clipPath = `polygon(0 0, ${val}% 0, ${val}% 100%, 0 100%)`;
            document.getElementById("sliderHandle").style.left = `${val}%`;
        }

        function setModalViewMode(mode) {
            const p = currentModalPromptObj;
            const m = currentModalModel;
            
            document.getElementById("modalBtnRender").classList.toggle("active", mode === 'render');
            document.getElementById("modalBtnDiff").classList.toggle("active", mode === 'diff');
            document.getElementById("modalBtnHist").classList.toggle("active", mode === 'hist');
            document.getElementById("modalBtnSobel").classList.toggle("active", mode === 'sobel');
            document.getElementById("modalBtnFFT").classList.toggle("active", mode === 'fft');
            
            let targetSrc = "";
            if (mode === 'diff') targetSrc = p.images_diff[m] || p.images[m];
            else if (mode === 'hist') targetSrc = p.images_diff[m + "_histmap"] || p.images[m];
            else if (mode === 'sobel') targetSrc = p.images_diff[m + "_sobel"] || p.images[m];
            else if (mode === 'fft') targetSrc = p.images_diff[m + "_fft"] || p.images[m];
            else targetSrc = p.images[m] || "";
            
            document.getElementById("sliderImgTarget").src = targetSrc;
        }

        // Eventos de Zoom mediante rueda del ratón y arrastre/posición dentro del Slider Modal
        window.addEventListener('DOMContentLoaded', () => {
            const sliderContainer = document.getElementById("sliderContainer");
            const imgBase = document.getElementById("sliderImgBase");
            const imgTarget = document.getElementById("sliderImgTarget");

            sliderContainer.addEventListener("wheel", e => {
                e.preventDefault();
                const delta = e.deltaY < 0 ? 0.25 : -0.25;
                modalZoomScale = Math.min(12.0, Math.max(1.0, modalZoomScale + delta));
                
                // Aplicar escala a ambas imágenes al mismo tiempo para mantener la coherencia
                imgBase.style.transform = `scale(${modalZoomScale})`;
                imgTarget.style.transform = `scale(${modalZoomScale})`;
                
                if (modalZoomScale === 1.0) {
                    imgBase.style.transformOrigin = "center center";
                    imgTarget.style.transformOrigin = "center center";
                }
            }, { passive: false });

            sliderContainer.addEventListener("mousemove", e => {
                if (modalZoomScale <= 1.0) return;
                
                const rect = sliderContainer.getBoundingClientRect();
                const x = ((e.clientX - rect.left) / rect.width) * 100;
                const y = ((e.clientY - rect.top) / rect.height) * 100;
                
                // Mover el punto de origen del zoom para explorar el área deseada
                imgBase.style.transformOrigin = `${x}% ${y}%`;
                imgTarget.style.transformOrigin = `${x}% ${y}%`;
            });
            
            // Doble clic para resetear zoom al instante
            sliderContainer.addEventListener("dblclick", () => {
                modalZoomScale = 1.0;
                imgBase.style.transform = "scale(1)";
                imgTarget.style.transform = "scale(1)";
                imgBase.style.transformOrigin = "center center";
                imgTarget.style.transformOrigin = "center center";
            });
        });

        // Atajos de Teclado Globales
        window.addEventListener('keydown', e => {
            const modal = document.getElementById("sliderModal");
            if (modal.style.display !== "flex") return;
            
            switch(e.key) {
                case "Escape":
                    closeSliderModal();
                    break;
                case "1": setModalViewMode('render'); break;
                case "2": setModalViewMode('diff'); break;
                case "3": setModalViewMode('hist'); break;
                case "4": setModalViewMode('sobel'); break;
                case "5": setModalViewMode('fft'); break;
                case "ArrowLeft":
                    if (currentModalPromptIndex > 0) {
                        openSliderModal(currentModalModel, currentModalPromptIndex - 1);
                    }
                    break;
                case "ArrowRight":
                    if (currentModalPromptIndex < reportData.prompts.length - 1) {
                        openSliderModal(currentModalModel, currentModalPromptIndex + 1);
                    }
                    break;
            }
        });
    </script>
</body>
</html>
"""
    
    # Vistas extra (tabla con barras/orden + grafico de compromiso tamano-calidad). Opcional: si falla, el informe
    # se escribe igual que antes.
    _fase("Vistas del tribunal")
    try:
        import importlib.util
        _spec = importlib.util.spec_from_file_location("tribunal_vistas", Path(__file__).with_name("tribunal_vistas.py"))
        _tv = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_tv)
        html = _tv.aplicar_vistas(html, {"models": model_stats, "prompts": prompts_list, "num_prompts": len(prompt_ids)})
    except Exception as _e:
        print(f"[AVISO] Vistas extra del tribunal omitidas: {_e}")
    # Graficos dinamicos adicionales (explorador de metricas, mapa de calor por prompt, peso por capa).
    _fase("Graficos dinamicos adicionales")
    try:
        import informe_extras as _ix
        html = _ix.aplicar(html, {"models": model_stats, "prompts": prompts_list}, PROJECT_ROOT, etq_graf)
    except Exception as _e:
        print(f"[AVISO] Graficos dinamicos adicionales omitidos: {_e}")
    # Comparativa con fusion / sin fusion (solo aparece si el lote trae parejas <modelo> y <modelo>-fusion).
    _fase("Comparativa con/sin fusion (mapas de calor)")
    try:
        import fusion_comparativa as _fc
        html = _fc.aplicar(html, {"models": model_stats, "prompts": prompts_list}, target_dir, etq_graf,
                           workers=workers or 4, calcular_pixeles=not skip_quality)
    except Exception as _e:
        print(f"[AVISO] Comparativa con/sin fusion omitida: {_e}")

    _fase("Idioma y escritura del HTML")
    # Esa parte del HTML es una cadena normal (no f-string): se sustituye aqui la pestaña de XEIRON.
    html = html.replace("{xeiron_pagina_html}", xeiron_pagina_html, 1)

    # Selector de idioma ES/EN (script al principio del bloque de scripts de datos).
    _marca = "function switchPage(pageId, btn) {"
    if _marca in html:
        html = html.replace(_marca, _i18n.script_completo() + chr(10) + _marca, 1)
    else:
        print("[AVISO] No se pudo insertar el selector de idioma (marca no encontrada).")

    output_html = target_dir / "index.html"
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html)
        
    # Phase 2: Export pure data for Vite Frontend consumption
    report_data = {
        "models": model_stats,
        "prompts": prompts_list,
        "batch_name": target_dir.name,
        "num_prompts": len(prompt_ids),
        "num_models": len(models)
    }
    
    output_json = target_dir / "report_data.json"
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=4, ensure_ascii=False)
        
    print(f"\n============================================================")
    print(f"[OK] Dashboard HTML interactivo generado en:")
    print(f"     -> {output_html}")
    print(f"[OK] Base de datos JSON exportada a:")
    print(f"     -> {output_json}")
    _fase("Informe markdown")
    generate_markdown_report(target_dir, models, prompts_list, model_stats)
    _fase(None)
    _resumen_tiempos()
    print(f"============================================================")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("target_dir", help="Directorio que contiene la telemetria Tribunal_Batch_Triton_XX")
    parser.add_argument("--skip-quality", action="store_true", help="Saltarse la generacion de mapas de diferencia, sobel, fft e histograma para acelerar el proceso")
    parser.add_argument("--skip-trace", action="store_true", help="Saltarse el procesamiento y analisis de las trazas de GPU para acelerar el proceso")
    parser.add_argument("--prompts-file", default=None, help="Ruta a un archivo .txt con prompts personalizados")
    parser.add_argument("--workers", type=int, default=None, help="Procesos en paralelo para los mapas forenses (por defecto min(6, CPUs-2); 1 = en serie)")
    args = parser.parse_args()

    generate_report(args.target_dir, skip_quality=args.skip_quality, skip_trace=args.skip_trace, prompts_file=args.prompts_file, workers=args.workers)
