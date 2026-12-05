# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Traducciones EN del panel de vistas extra (tribunal_vistas.py) para el selector de idioma."""
import json

# clave INFO -> (nombre, rango, que, ref_o_aviso)
INFO_EN = {
    "psnr": ("PSNR", "Higher = more similar. Infinite = identical.",
             "Similarity of the final image to the original model's, measured as signal against noise. Measured in decibels (dB).",
             "Rule of thumb: above 30 dB differences are hard to see; below 20 dB they are clear."),
    "ssim": ("SSIM", "Closer to 1 = more similar. 1 = identical.",
             "Similarity of structure (edges, textures and contrast) with the original's image.",
             "Rule of thumb: above 0.9 they are very similar; below 0.7 there are clear differences."),
    "lpips": ("LPIPS", "Lower = more similar. 0 = identical.",
              "Perceptual distance: a neural network compares the two images much as the eye perceives them.",
              "Rule of thumb: below 0.1 they are almost indistinguishable; above 0.3 the difference shows."),
    "fid": ("FID", "Lower = more similar. 0 = identical sets.",
            "Distance between this model's set of images and the original's, using a neural network's (Inception) statistics. It measures overall similarity, not image by image.",
            "With only 10 images FID is very noisy and comes out higher than normal: use it to rank models, not to read its absolute value."),
    "sqnr": ("Latent SQNR", "Higher = the computation deviates less from the original. Each +6 dB halves the error.",
             "Signal-to-noise ratio of the model's internal computation, before the image is drawn.", None),
    "coseno": ("Latent cosine", "1 = same direction (equal to the original).",
               "Whether the model's internal result points in the same direction as the original's.", None),
    "pixel": ("Pixel difference", "Lower = more similar. 0 = identical.",
              "Mean per-pixel difference with the original's image, on a 0 to 255 scale.", None),
    "hist": ("Histogram correlation", "1 = same colour distribution.",
             "Similarity of the colour and brightness distribution between the two images.",
             "It does not look at where each colour is, only how much of each there is."),
    "fft": ("FFT loss", "Lower = more similar. 0 = identical.",
            "Difference between the images in the frequency domain: detects whether fine detail is lost or noise appears that was not there.", None),
    "peso": ("Weight on disk", "Lower = smaller file.", "Size of the model file.", None),
    "vram": ("Static VRAM", "Lower = takes less of the graphics card.",
             "Graphics-card memory the loaded model occupies, before generating anything.", None),
    "vrampico": ("Peak VRAM", "Lower = less graphics card needed.",
                 "Maximum graphics-card memory during the generation of one image.", None),
    "ahorro": ("VRAM saved", "Higher = saves more against the original.",
               "How much graphics-card memory is saved compared with the original model.", None),
    "tiempo": ("Time per image", "Lower = generates faster.", "Mean seconds to generate one image.", None),
    "acel": ("Speed-up", "Above 1 = faster than the original; below 1 = slower.",
             "How many times faster it is than the original model.", None),
    "bits": ("Bits per weight", "Lower = more compressed.", "Bits used on average by each number (weight) of the model.", None),
    "gpu": ("GPU time", "Lower = the card computes for less time.",
            "Time the graphics card spends computing per image (sum of its operations).", None),
    "launch": ("CUDA launch", "Lower = less time lost ordering operations.",
               "Time lost telling the graphics card to run each operation.", None),
}

FIJOS = {
    "📋 Resumen": "📋 Summary", "🏆 Quién gana en cada métrica": "🏆 Who wins each metric",
    "📖 Qué mide cada dato": "📖 What each figure measures",
    "Dato": "Item", "Qué mide": "What it measures", "Cómo leerlo": "How to read it",
    "Un resumen de los modelos de la evaluación. Pasa el ratón por el icono": "A summary of the evaluated models. Hover the",
    "de cada dato para ver qué mide y si es mejor más alto (↑) o más bajo (↓).":
        "icon of each figure to see what it measures and whether higher (↑) or lower (↓) is better.",
    "El mejor de cada medida entre los modelos comprimidos (el original queda fuera). ↑ significa que más alto es mejor y ↓ que más bajo es mejor.":
        "The best of each measure among the compressed models (the original is left out). ↑ means higher is better and ↓ means lower is better.",
    "Todas las métricas de parecido (PSNR, SSIM, LPIPS, FID, histograma, píxel, FFT y las del cálculo interno) comparan con el modelo original: miden cuánto se desvían de él, no la calidad absoluta de la imagen.":
        "All similarity metrics (PSNR, SSIM, LPIPS, FID, histogram, pixel, FFT and the internal-computation ones) compare against the original model: they measure how far they deviate from it, not the image's absolute quality.",
    "🎯 Compromiso: tamaño y memoria frente a calidad": "🎯 Trade-off: size and memory vs quality",
    "🖼️ Calidad prompt a prompt": "🖼️ Quality prompt by prompt",
    "Cada punto es un modelo (el original queda fuera: es la referencia). Busca los puntos más a la izquierda (menos coste) y más arriba (más parecidos al original). La línea verde es la frontera de Pareto: un modelo está en ella si ningún otro tiene a la vez menos coste y mejor calidad.":
        "Each point is a model (the original is left out: it is the reference). Look for the points further left (lower cost) and higher up (closer to the original). The green line is the Pareto frontier: a model is on it if no other has both lower cost and better quality.",
    "Cada punto es una imagen (un prompt) y la marca blanca es la media del modelo. Si los puntos de un modelo están muy separados, su calidad depende del prompt; el punto con aro marca la imagen donde más se aleja del original.":
        "Each point is an image (a prompt) and the white mark is the model's mean. If a model's points are widely spread, its quality depends on the prompt; the ringed point marks the image where it strays furthest from the original.",
    "Más pequeño": "Smallest", "Más rápido": "Fastest", "Menos VRAM": "Least VRAM", "Más parecido (PSNR)": "Most similar (PSNR)",
    "Menos VRAM (pico)": "Least VRAM (peak)", "Más parecido · PSNR": "Most similar · PSNR", "Más parecido · SSIM": "Most similar · SSIM",
    "Más parecido al ojo · LPIPS": "Most similar to the eye · LPIPS", "Cálculo interno · SQNR": "Internal computation · SQNR",
    "Referencia:": "Reference:", "EJE X": "X AXIS", "EJE Y": "Y AXIS", "Peso en disco": "Weight on disk",
    "Bits por peso": "Bits per weight", "VRAM pico": "Peak VRAM", "Tiempo por imagen": "Time per image",
}


def diccionario():
    d = dict(FIJOS)
    try:
        import tribunal_vistas as tv
        for k, i in tv.INFO.items():
            en = INFO_EN.get(k)
            if not en:
                continue
            d[i["n"]] = en[0]
            d[i["rango"]] = en[1]
            d[i["que"]] = en[2]
            if en[3]:
                d[i.get("ref") or ""] = en[3]
                d[i.get("aviso") or ""] = en[3]
    except Exception as e:
        print(f"[AVISO] i18n de vistas extra incompleto: {e}")
    d.pop("", None)
    return {k: v for k, v in d.items() if k != v}


def js():
    return "Object.assign(DIC, " + json.dumps(diccionario(), ensure_ascii=False) + ");"
