# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Vistas extra para el informe HTML del tribunal (presentacion publica).

Todo se genera a partir de `report_data.json`: sin GPU, sin librerias ni fuentes externas.

  1. Resumen en palabras (tarjetas por modelo + frases de lectura) y "quien gana en cada metrica".
  2. Grafico de compromiso: eje X a elegir (bits por peso, tamano, VRAM, tiempo) frente a una metrica de calidad,
     con frontera de Pareto.
  3. Calidad por prompt: un punto por imagen, para ver si un modelo falla en alguna.
  4. Tabla grande reorganizada: una columna por modelo y los datos agrupados; las graficas de VRAM,
     latencia y Pareto pasan de imagen fija a interactivas; se quita "Estabilidad de VRAM por Lote".
  5. Cada dato lleva su explicacion: icono (i) con que mide, si es mejor mas alto o mas bajo, rango orientativo y
     avisos. Ademas, glosario al final. Una sola fuente de textos: INFO.

Uso:
    python tribunal_vistas.py <carpeta_del_tribunal>     # escribe index_vistas.html junto a index.html
    from tribunal_vistas import aplicar_vistas           # html = aplicar_vistas(html, report_data)
"""
import html as _h
import json
import sys
from pathlib import Path

MARCA = "tribunal-vistas"

# --------------------------------------------------------------------------------------------------------------
# Textos de cada dato. mejor: "↑" (mas alto es mejor) o "↓" (mas bajo es mejor).
# --------------------------------------------------------------------------------------------------------------
INFO = {
    "psnr": dict(n="PSNR", u="dB", mejor="↑", rango="Más alto = más parecida. Infinito = idéntica.",
                 que="Parecido de la imagen final con la del modelo original, medido como señal frente a ruido. Se mide en decibelios (dB).",
                 ref="Orientativo: por encima de 30 dB cuesta ver diferencias; por debajo de 20 dB son claras."),
    "ssim": dict(n="SSIM", u="0–1", mejor="↑", rango="Más cerca de 1 = más parecida. 1 = idéntica.",
                 que="Parecido de estructura (bordes, texturas y contraste) con la imagen del original.",
                 ref="Orientativo: por encima de 0,9 son muy parecidas; por debajo de 0,7 hay diferencias claras."),
    "lpips": dict(n="LPIPS", u="0–1", mejor="↓", rango="Más bajo = más parecida. 0 = idéntica.",
                  que="Distancia perceptual: una red neuronal compara las dos imágenes de forma parecida a como las percibe el ojo.",
                  ref="Orientativo: por debajo de 0,1 casi no se distinguen; por encima de 0,3 la diferencia se nota."),
    "fid": dict(n="FID", u="", mejor="↓", rango="Más bajo = más parecido. 0 = conjuntos iguales.",
                que="Distancia entre el conjunto de imágenes de este modelo y el del original, según las estadísticas de una red neuronal (Inception). Mide parecido global, no imagen a imagen."),
    "sqnr": dict(n="SQNR del latente", u="dB", mejor="↑", rango="Más alto = el cálculo se desvía menos del original. Cada +6 dB reduce el error a la mitad.",
                 que="Relación señal/ruido del cálculo interno del modelo, antes de dibujar la imagen."),
    "coseno": dict(n="Coseno del latente", u="−1 a 1", mejor="↑", rango="1 = misma dirección (igual al original).",
                   que="Si el resultado interno del modelo apunta en la misma dirección que el del original."),
    "pixel": dict(n="Diferencia de píxel", u="0–255", mejor="↓", rango="Más bajo = más parecida. 0 = idéntica.",
                  que="Diferencia media por píxel con la imagen del original, en una escala de 0 a 255."),
    "hist": dict(n="Correlación de histograma", u="0–1", mejor="↑", rango="1 = misma distribución de colores.",
                 que="Parecido de la distribución de colores y brillos entre las dos imágenes.",
                 aviso="No mira dónde está cada color, solo cuánto hay de cada uno."),
    "fft": dict(n="Pérdida FFT", u="", mejor="↓", rango="Más bajo = más parecida. 0 = idéntica.",
                que="Diferencia entre las imágenes en el dominio de las frecuencias: detecta si se pierde detalle fino o aparece ruido que no estaba."),
    "peso": dict(n="Peso en disco", u="GB", mejor="↓", rango="Más bajo = fichero más pequeño.", que="Tamaño del fichero del modelo."),
    "vram": dict(n="VRAM estática", u="GB", mejor="↓", rango="Más bajo = ocupa menos de la tarjeta gráfica.",
                 que="Memoria de la tarjeta gráfica que ocupa el modelo ya cargado, antes de generar nada."),
    "vrampico": dict(n="VRAM pico", u="GB", mejor="↓", rango="Más bajo = hace falta menos tarjeta gráfica.",
                     que="Memoria máxima de la tarjeta gráfica durante la generación de una imagen."),
    "ahorro": dict(n="Ahorro de VRAM", u="%", mejor="↑", rango="Más alto = ahorra más frente al original.",
                   que="Cuánta memoria de la tarjeta gráfica se ahorra frente al modelo original."),
    "tiempo": dict(n="Tiempo por imagen", u="s", mejor="↓", rango="Más bajo = genera más rápido.", que="Segundos medios para generar una imagen."),
    "acel": dict(n="Aceleración", u="×", mejor="↑", rango="Por encima de 1 = más rápido que el original; por debajo de 1 = más lento.",
                 que="Cuántas veces más rápido es que el modelo original."),
    "bits": dict(n="Bits por peso", u="b", mejor="↓", rango="Más bajo = más comprimido.",
                 que="Bits que usa de media cada número (peso) del modelo."),
    "gpu": dict(n="Tiempo de GPU", u="s", mejor="↓", rango="Más bajo = la tarjeta calcula menos tiempo.",
                que="Tiempo que la tarjeta gráfica pasa calculando por imagen (suma de sus operaciones)."),
    "launch": dict(n="Lanzamiento CUDA", u="s", mejor="↓", rango="Más bajo = se pierde menos tiempo en ordenar operaciones.",
                   que="Tiempo perdido en ordenar a la tarjeta gráfica que ejecute cada operación."),
}

# columna de la tabla (texto de cabecera) -> clave de INFO
_CABECERAS = [("Peso (Disco)", "peso"), ("Huella VRAM", "vram"), ("Ahorro VRAM", "ahorro"), ("Tiempo Inferencia", "tiempo"),
              ("Aceleración", "acel"), ("SSIM", "ssim"), ("Latente SQNR", "sqnr"), ("Latente Coseno", "coseno"),
              ("Diferencia Píxel", "pixel"), ("Corr Histograma", "hist"), ("LPIPS", "lpips"), ("FID", "fid"),
              ("Pérdida FFT", "fft"), ("GPU Kernels", "gpu"), ("CUDA Launch", "launch")]

_CAMPOS_MODELO = ["bits_per_weight", "bpw_real", "size_gb", "avg_vram_gb", "avg_vram_suelo", "avg_time_s", "avg_psnr_db", "avg_ssim",
                  "avg_lpips", "fid_score", "avg_latent_sqnr_db", "vram_saved_percent"]


# --------------------------------------------------------------------------------------------------------------
# utilidades
# --------------------------------------------------------------------------------------------------------------
def _fmt(v, dec=2):
    return f"{v:.{dec}f}".replace(".", ",")


def _bonito(nombre):
    if nombre == "baseline":
        return "Original"
    if nombre.startswith("gguf_"):
        return "GGUF " + nombre[5:].upper()
    if nombre.startswith("z_image_turbo_"):
        return "XEIRON " + nombre[len("z_image_turbo_"):].upper()
    return nombre.replace("_", " ").upper()


def _limpiar(m, nombre):
    """Campos usados, con los valores de relleno de --skip-quality convertidos en 'sin dato'."""
    d = {k: m.get(k) for k in _CAMPOS_MODELO}
    if nombre != "baseline":
        if d["avg_psnr_db"] is not None and d["avg_psnr_db"] >= 99.9:
            d["avg_psnr_db"] = None
        if d["avg_ssim"] is not None and d["avg_ssim"] >= 0.9999:
            d["avg_ssim"] = None
        if d["avg_lpips"] is not None and d["avg_lpips"] <= 0:
            d["avg_lpips"] = None
        if d["fid_score"] is not None and (d["fid_score"] <= 0 or d["fid_score"] >= 999):
            d["fid_score"] = None
    return d


def _datos_modelos(report_data):
    return {n: _limpiar(m, n) for n, m in report_data.get("models", {}).items()}


def _datos_prompts(report_data, modelos):
    out = []
    for p in report_data.get("prompts", []):
        ms = {}
        for n, x in (p.get("metrics") or {}).items():
            if n not in modelos:
                continue
            psnr, ssim, lp = x.get("psnr_db"), x.get("ssim"), x.get("lpips")
            tt, vv = x.get("time_s"), x.get("vram_peak_gb")
            ms[n] = {"psnr": None if (n == "baseline" or psnr is None or psnr >= 99.9) else psnr,
                     "ssim": None if (n == "baseline" or ssim is None or ssim >= 0.9999) else ssim,
                     "lpips": None if (n == "baseline" or lp is None or lp <= 0) else lp,
                     "t": tt if (tt is not None and tt > 0) else None,      # 0.0 = imagen no cronometrada
                     "v": vv if (vv is not None and vv > 0) else None}
        txt = " ".join(str(p.get("prompt", "")).split())
        out.append({"id": p.get("id"), "txt": txt[:120] + ("…" if len(txt) > 120 else ""), "m": ms})
    return out


def _icono(clave):
    return f'<span class="tv-i" data-k="{clave}" tabindex="0" role="button" aria-label="Qué es">i</span>'


# --------------------------------------------------------------------------------------------------------------
# HTML estatico: resumen, ganadores, glosario
# --------------------------------------------------------------------------------------------------------------
CAMPOS_PARECIDO = {"avg_psnr_db", "avg_ssim", "avg_lpips", "avg_latent_sqnr_db", "fid_score"}


def _resumen_html(datos):
    mods = {n: d for n, d in datos.items() if n != "baseline"}
    if not mods:
        return ""
    base = datos.get("baseline", {})

    def mejor(campo, minimo):
        # El original (con o sin fusion) es la referencia: no compite por ganar.
        v = {n: d[campo] for n, d in mods.items() if d.get(campo) is not None
             and not n.startswith("baseline")}
        if len(v) < 2:
            return None
        return (min if minimo else max)(v, key=v.get)

    gana = {"Más pequeño": mejor("size_gb", True), "Más rápido": mejor("avg_time_s", True),
            "Menos VRAM": mejor("avg_vram_gb", True), "Más parecido (PSNR)": mejor("avg_psnr_db", False)}
    tarjetas = []
    for n, d in mods.items():
        ins = "".join(f'<span class="tv-badge">{t}</span>' for t, w in gana.items() if w == n)
        filas = [("Peso en disco", "peso", d["size_gb"], 2, " GB"), ("Bits por peso", "bits", d["bits_per_weight"], 2, ""),
                 ("Bits/peso reales", "bits", d.get("bpw_real") or None, 2, ""),
                 ("VRAM pico", "vrampico", d["avg_vram_gb"], 2, " GB"), ("Tiempo por imagen", "tiempo", d["avg_time_s"], 2, " s"),
                 ("PSNR", "psnr", d["avg_psnr_db"], 1, " dB"), ("SSIM", "ssim", d["avg_ssim"], 3, ""),
                 ("LPIPS", "lpips", d["avg_lpips"], 3, "")]
        trs = "".join(
            f'<tr><td>{et} {_icono(k)}</td><td>{_fmt(v, dec)}{u}</td><td class="tv-fl">{INFO[k]["mejor"]}</td></tr>'
            for et, k, v, dec, u in filas if v is not None)
        tarjetas.append(f'<div class="tv-card"><div class="tv-card-h"><b>{_h.escape(_bonito(n))}</b>{ins}</div>'
                        f'<table>{trs}</table></div>')
    frases = []
    if base.get("size_gb"):
        frases.append(f"<b>Referencia:</b> el modelo original sin comprimir ocupa {_fmt(base['size_gb'], 2)} GB. "
                      f"Todas las métricas de parecido comparan cada imagen con la que genera ese original; miden cuánto se "
                      f"parecen a él, no si la imagen es bonita.")
    for t, w in gana.items():
        if w:
            frases.append(f"<b>{t}:</b> {_h.escape(_bonito(w))}.")
    gg = {n: d for n, d in mods.items() if n.startswith("gguf") and d["avg_psnr_db"] is not None and d["bits_per_weight"]}
    for n, d in mods.items():
        if n.startswith("gguf") or d["avg_psnr_db"] is None or not d["bits_per_weight"] or not gg:
            continue
        c = min(gg, key=lambda g: abs(gg[g]["bits_per_weight"] - d["bits_per_weight"]))
        dc = d["avg_psnr_db"] - gg[c]["avg_psnr_db"]
        db = d["bits_per_weight"] - gg[c]["bits_per_weight"]
        frases.append(f"<b>{_h.escape(_bonito(n))} frente a {_h.escape(_bonito(c))}</b> (el GGUF más cercano en bits): "
                      f"{_fmt(abs(db), 2)} bits {'menos' if db < 0 else 'más'} por peso y "
                      f"{_fmt(abs(dc), 2)} dB de PSNR {'más' if dc >= 0 else 'menos'}.")
    lectura = "<p>" + "</p><p>".join(frases) + "</p>"
    return ('<div class="glass-panel tv-panel"><h2>📋 Resumen</h2>'
            '<p class="tv-sub">Un resumen de los modelos de la evaluación. Pasa el ratón por el icono <span class="tv-i-demo">i</span> de cada dato '
            'para ver qué mide y si es mejor más alto (↑) o más bajo (↓).</p>'
            f'<div class="tv-cards">{"".join(tarjetas)}</div><div class="tv-lect">{lectura}</div></div>')


def _ganadores_html(datos):
    mods = {n: d for n, d in datos.items() if n != "baseline"}
    items = [("Más pequeño", "peso", "size_gb", True, 2, " GB"), ("Menos VRAM (pico)", "vrampico", "avg_vram_gb", True, 2, " GB"),
             ("Más rápido", "tiempo", "avg_time_s", True, 2, " s"), ("Más parecido · PSNR", "psnr", "avg_psnr_db", False, 2, " dB"),
             ("Más parecido · SSIM", "ssim", "avg_ssim", False, 3, ""), ("Más parecido al ojo · LPIPS", "lpips", "avg_lpips", True, 3, ""),
             ("Cálculo interno · SQNR", "sqnr", "avg_latent_sqnr_db", False, 1, " dB"), ("FID", "fid", "fid_score", True, 1, "")]
    tiles = []
    for tit, k, campo, minimo, dec, u in items:
        v = {n: d[campo] for n, d in mods.items() if d.get(campo) is not None
             and not n.startswith("baseline")}
        if len(v) < 2:
            continue
        orden = sorted(v, key=v.get, reverse=not minimo)
        w, s = orden[0], orden[1]
        aviso = f'<div class="tv-warn">⚠ {_h.escape(INFO[k]["aviso"])}</div>' if INFO[k].get("aviso") else ""
        tiles.append(f'<div class="tv-tile"><div class="tv-tile-t">{tit} {_icono(k)} <span class="tv-fl">{INFO[k]["mejor"]}</span></div>'
                     f'<div class="tv-tile-w">{_h.escape(_bonito(w))}</div><div class="tv-tile-v">{_fmt(v[w], dec)}{u}</div>'
                     f'<div class="tv-tile-s">2.º: {_h.escape(_bonito(s))} · {_fmt(v[s], dec)}{u}</div>{aviso}</div>')
    if not tiles:
        return ""
    return ('<div class="glass-panel tv-panel"><h2>🏆 Quién gana en cada métrica</h2>'
            '<p class="tv-sub">El mejor de cada medida entre los modelos comprimidos (el original queda fuera). '
            '↑ significa que más alto es mejor y ↓ que más bajo es mejor.</p>'
            f'<div class="tv-tiles">{"".join(tiles)}</div></div>')


def _glosario_html():
    filas = []
    orden = ["psnr", "ssim", "lpips", "fid", "sqnr", "coseno", "pixel", "hist", "fft", "peso", "bits", "vram", "vrampico", "ahorro",
             "tiempo", "acel", "gpu", "launch"]
    for k in orden:
        i = INFO[k]
        extra = f'<div class="tv-g-x">{_h.escape(i["ref"])}</div>' if i.get("ref") else ""
        if i.get("aviso"):
            extra += f'<div class="tv-warn">⚠ {_h.escape(i["aviso"])}</div>'
        filas.append(f'<tr><td><b>{_h.escape(i["n"])}</b><div class="tv-g-u">{_h.escape(i["u"])}</div></td><td>{_h.escape(i["que"])}{extra}</td>'
                     f'<td class="tv-g-m"><span class="tv-fl">{i["mejor"]}</span> {_h.escape(i["rango"])}</td></tr>')
    return ('<div class="glass-panel tv-panel"><details open><summary><h2 style="display:inline">📖 Qué mide cada dato</h2></summary>'
            '<p class="tv-sub" style="margin-top:.6rem">Todas las métricas de parecido (PSNR, SSIM, LPIPS, FID, histograma, píxel, FFT y las del '
            'cálculo interno) comparan con el modelo original: miden cuánto se desvían de él, no la calidad absoluta de la imagen.</p>'
            '<div style="overflow-x:auto"><table class="tv-glos"><thead><tr><th>Dato</th><th>Qué mide</th><th>Cómo leerlo</th></tr></thead><tbody>'
            f'{"".join(filas)}</tbody></table></div></details></div>')


# --------------------------------------------------------------------------------------------------------------
# CSS / paneles interactivos / JS
# --------------------------------------------------------------------------------------------------------------
_CSS = """
/* tribunal-vistas */
#tv-tabla td.tv-bar{background:linear-gradient(90deg,rgba(0,242,254,.6) var(--w,0%),rgba(255,255,255,.05) var(--w,0%)) left bottom/100% 3px no-repeat}
#tv-tabla td.tv-best{color:var(--neon-green);font-weight:700}
#tv-tabla th.tv-sort{cursor:pointer;user-select:none}
#tv-tabla th .tv-flecha{font-size:.7rem;margin-left:4px}
.tv-panel{margin-bottom:1.5rem}
.tv-panel h2{font-family:'Outfit','Segoe UI',system-ui,sans-serif;margin:0 0 .4rem;font-size:1.25rem}
.tv-panel p.tv-sub{color:var(--text-muted);font-size:.85rem;margin:0 0 1rem}
.tv-i{display:inline-flex;align-items:center;justify-content:center;width:15px;height:15px;border-radius:50%;border:1px solid var(--neon-blue);color:var(--neon-blue);font:italic 700 10px Georgia,serif;cursor:help;margin-left:4px;vertical-align:middle;background:transparent;text-transform:none}
.tv-i:hover,.tv-i:focus{background:var(--neon-blue);color:var(--bg);outline:none}
.tv-i-demo{display:inline-flex;align-items:center;justify-content:center;width:15px;height:15px;border-radius:50%;border:1px solid var(--neon-blue);color:var(--neon-blue);font:italic 700 10px Georgia,serif}
#tv-gtip{position:fixed;display:none;z-index:9999;max-width:340px;background:#0e1622;border:1px solid var(--border-glow);border-radius:8px;padding:10px 12px;font:12.5px/1.5 'Inter','Segoe UI',system-ui,sans-serif;color:var(--text-main);box-shadow:0 8px 30px rgba(0,0,0,.5);pointer-events:none}
#tv-gtip b{color:var(--neon-blue)}#tv-gtip .m{margin-top:6px;color:#f3f4f6}#tv-gtip .r{margin-top:6px;color:var(--text-muted)}#tv-gtip .w{margin-top:6px;color:var(--neon-orange)}
.tv-fl{font-weight:700;color:var(--neon-green)}
.tv-cards,.tv-tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}
.tv-card,.tv-tile{background:rgba(0,0,0,.22);border:1px solid var(--border);border-radius:12px;padding:12px 14px}
.tv-card-h{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:8px}
.tv-card-h b{font-size:1.02rem;margin-right:4px}
.tv-badge{font-size:.68rem;border:1px solid var(--neon-green);color:var(--neon-green);border-radius:10px;padding:1px 8px}
.tv-card table{width:100%;min-width:0;font-size:.84rem;border-collapse:collapse}
.tv-card td{padding:3px 0;border:0;color:var(--text-muted)}.tv-card td:nth-child(2){color:var(--text-main);font-family:monospace;text-align:right}.tv-card td.tv-fl{width:18px;text-align:right}
.tv-lect{margin-top:12px;color:var(--text-muted);font-size:.88rem;line-height:1.6}.tv-lect p{margin:.35rem 0}.tv-lect b{color:var(--text-main)}
.tv-tile-t{font-size:.78rem;color:var(--text-muted)}.tv-tile-w{font-size:1.05rem;font-weight:700;margin-top:4px}.tv-tile-v{font:700 1.25rem monospace;color:var(--neon-blue)}.tv-tile-s{font-size:.78rem;color:var(--text-muted);margin-top:4px}
.tv-warn{font-size:.76rem;color:var(--neon-orange);margin-top:6px;line-height:1.45}
.tv-ctl{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:.6rem}
.tv-ctl b{font:600 .7rem monospace;color:var(--text-muted);letter-spacing:.1em;margin:0 4px 0 8px}.tv-ctl b:first-child{margin-left:0}
.tv-ctl button{background:rgba(255,255,255,.05);color:var(--text-main);border:1px solid var(--border);border-radius:6px;padding:4px 11px;cursor:pointer;font:inherit;font-size:.85rem}
.tv-ctl button.on{background:var(--text-main);color:var(--bg)}
.tv-def{background:rgba(0,242,254,.06);border-left:3px solid var(--neon-blue);border-radius:4px;padding:8px 12px;font-size:.84rem;color:var(--text-main);margin-bottom:.8rem;line-height:1.55}
.tv-def .a{color:var(--text-muted)}.tv-def .w{color:var(--neon-orange)}
.tv-cvwrap{position:relative;background:rgba(0,0,0,.25);border:1px solid var(--border);border-radius:12px}
.tv-cvwrap canvas{display:block;width:100%}
.tv-ctip{position:absolute;pointer-events:none;display:none;background:#0e1622;border:1px solid var(--border-glow);border-radius:6px;padding:6px 9px;font:12px monospace;color:var(--text-main);z-index:5;max-width:330px;white-space:normal}
.tv-lectura{color:var(--text-muted);font-size:.85rem;margin-top:.8rem;line-height:1.6}.tv-lectura b{color:var(--text-main)}
.tv-glos{width:100%;min-width:640px;border-collapse:collapse;font-size:.85rem}
.tv-glos th,.tv-glos td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--border);vertical-align:top}
.tv-glos .tv-g-u{font:11px monospace;color:var(--text-muted)}.tv-glos .tv-g-x{color:var(--text-muted);margin-top:4px}.tv-glos .tv-g-m{width:34%}
details>summary{cursor:pointer;list-style:none}details>summary::-webkit-details-marker{display:none}
.tv-prompt{display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;cursor:pointer}
.tv-prompt.abierto{display:block;-webkit-line-clamp:unset}
.tv-home{margin-top:1.5rem}
.tv-pivot-wrap{overflow-x:auto;margin-bottom:1rem}
.tv-pivot{width:100%;min-width:760px;border-collapse:separate;border-spacing:0;font-size:.88rem}
.tv-pivot th,.tv-pivot td{padding:8px 12px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}
.tv-pivot thead th{position:sticky;top:0;background:#111625;z-index:2;font-size:.82rem;text-align:right}
.tv-pivot th.tv-sticky{position:sticky;left:0;background:#111625;text-align:left;z-index:1;font-weight:600;color:var(--text-main);min-width:190px}
.tv-pivot thead th.tv-sticky{z-index:3}
.tv-pivot tr.tv-grp td{background:rgba(0,242,254,.07);color:var(--neon-blue);font:600 .72rem monospace;letter-spacing:.1em;text-transform:uppercase;text-align:left;padding:6px 12px}
.tv-pivot td{font-family:monospace;color:var(--text-main)}
.tv-pivot td.tv-base,.tv-pivot th.tv-base{color:var(--text-muted);background:rgba(255,255,255,.025)}
.tv-pivot td.tv-bar{background-image:linear-gradient(90deg,rgba(0,242,254,.6) var(--w,0%),rgba(255,255,255,.05) var(--w,0%));background-size:100% 3px;background-position:left bottom;background-repeat:no-repeat}
.tv-pivot td.tv-best{color:var(--neon-green);font-weight:700}
.tv-pivot .tv-dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
details.tv-orig{margin-top:.8rem}details.tv-orig>summary{color:var(--text-muted);font-size:.82rem;cursor:pointer}
"""

_PANELES_INTERACTIVOS = """
<div class="glass-panel tv-panel" id="tv-seccion">
  <h2>🎯 Compromiso: tamaño y memoria frente a calidad</h2>
  <p class="tv-sub">Cada punto es un modelo (el original queda fuera: es la referencia). Busca los puntos más a la izquierda (menos coste) y más arriba (más parecidos al original).
  La línea verde es la frontera de Pareto: un modelo está en ella si ningún otro tiene a la vez menos coste y mejor calidad.</p>
  <div class="tv-ctl" id="tv-ctl"></div>
  <div class="tv-def" id="tv-def"></div>
  <div class="tv-cvwrap" id="tv-par-wrap"><canvas id="tv-par"></canvas><div class="tv-ctip" id="tv-tip"></div></div>
  <div class="tv-lectura" id="tv-lectura"></div>
</div>
<div class="glass-panel tv-panel" id="tv-seccion2">
  <h2>🖼️ Calidad prompt a prompt</h2>
  <p class="tv-sub">Cada punto es una imagen (un prompt) y la marca blanca es la media del modelo. Si los puntos de un modelo están muy separados, su calidad depende del prompt;
  el punto con aro marca la imagen donde más se aleja del original.</p>
  <div class="tv-ctl" id="tv-ctl2"></div>
  <div class="tv-def" id="tv-def2"></div>
  <div class="tv-cvwrap" id="tv-pp-wrap"><canvas id="tv-pp"></canvas><div class="tv-ctip" id="tv-tip2"></div></div>
  <div class="tv-lectura" id="tv-lectura2"></div>
</div>
"""

_JS = r"""
(function(){
  var DATA=__DATA__, PP=__PP__, INFO=__INFO__, CAB=__CAB__;
  var gt=document.createElement('div');gt.id='tv-gtip';document.body.appendChild(gt);
  function defHtml(k){var i=INFO[k];if(!i)return '';
    return '<b>'+i.n+(i.u?' ('+i.u+')':'')+'</b><div>'+i.que+'</div><div class="m">'+(i.mejor==='↑'?'↑ Más alto es mejor. ':'↓ Más bajo es mejor. ')+i.rango+'</div>'
      +(i.ref?'<div class="r">'+i.ref+'</div>':'')+(i.aviso?'<div class="w">⚠ '+i.aviso+'</div>':'');}
  function showTip(el){var k=el.getAttribute('data-k');if(!INFO[k])return;gt.innerHTML=defHtml(k);gt.style.display='block';
    var r=el.getBoundingClientRect(),w=gt.offsetWidth,h=gt.offsetHeight,x=Math.min(innerWidth-w-8,Math.max(8,r.left)),y=r.bottom+8;if(y+h>innerHeight)y=r.top-h-8;
    gt.style.left=x+'px';gt.style.top=Math.max(8,y)+'px';}
  document.addEventListener('mouseover',function(e){var t=e.target.closest&&e.target.closest('.tv-i');if(t)showTip(t);});
  document.addEventListener('mouseout',function(e){if(e.target.closest&&e.target.closest('.tv-i'))gt.style.display='none';});
  document.addEventListener('focusin',function(e){var t=e.target.closest&&e.target.closest('.tv-i');if(t)showTip(t);});
  document.addEventListener('focusout',function(){gt.style.display='none';});
  document.addEventListener('click',function(e){var t=e.target.closest&&e.target.closest('.tv-i');if(t){e.stopPropagation();showTip(t);}else gt.style.display='none';});

  /* ---------- utilidades de dibujo ---------- */
  var corto=function(n){return n==='baseline'?'Original':n.indexOf('gguf_')===0?'GGUF '+n.slice(5).toUpperCase():n.indexOf('z_image_turbo_')===0?'XEIRON '+n.slice(14).toUpperCase():n.replace(/_/g,' ').toUpperCase();};
  var fam=function(n){return n.indexOf('gguf')===0?'gguf':'xeiron';};
  var COL={xeiron:'#00f2fe',gguf:'#ff9f00'};
  var fx=function(v,d){return v.toFixed(d).replace('.',',');};
  function ticks(lo,hi,n){var span=hi-lo,raw=span/n,p=Math.pow(10,Math.floor(Math.log(raw)/Math.LN10)),f=raw/p,s=(f<1.5?1:f<3?2:f<7?5:10)*p,out=[],t=Math.ceil(lo/s)*s;
    for(;t<=hi+1e-9;t+=s)out.push(+t.toFixed(10));return out;}
  function dec(t){return Math.abs(t-Math.round(t))<1e-9?0:(Math.abs(t*10-Math.round(t*10))<1e-9?1:2);}
  function prep(cv,wrap,hf){var d=Math.min(2,devicePixelRatio||1),W=Math.max(320,wrap.clientWidth),H=hf.h?Math.round(hf.h):Math.round(Math.min(hf.max,Math.max(hf.min,W*hf.r)));
    cv.width=W*d;cv.height=H*d;cv.style.height=H+'px';var c=cv.getContext('2d');c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,W,H);return {c:c,W:W,H:H};}
  function anchoEt(a,f){var c=document.createElement('canvas').getContext('2d');c.font=f;return Math.ceil(a.reduce(function(m,s){return Math.max(m,c.measureText(s).width);},0))+20;}
  function etiquetar(c,items,W,H,L,R,T,B){
    c.save();c.font='11px monospace';c.textBaseline='middle';
    var pm=items.map(function(i){return {x0:i.x-9,y0:i.y-9,x1:i.x+9,y1:i.y+9};}),puestas=[];
    function ov(a,b){return a.x0<b.x1&&a.x1>b.x0&&a.y0<b.y1&&a.y1>b.y0;}
    items.map(function(it,i){return i;}).sort(function(a,b){return items[a].x-items[b].x||items[a].y-items[b].y;}).forEach(function(i){
      var it=items[i],w=c.measureText(it.t).width,h=13,mejor=null,rs=[10,20,32,46,62,82,106,136];
      for(var ri=0;ri<rs.length&&(!mejor||mejor.p>=1000);ri++){var r=rs[ri];
        for(var s=0;s<16;s++){var a=s*Math.PI/8,cx=it.x+r*Math.cos(a),cy=it.y+r*Math.sin(a),co=Math.cos(a),x0=co>.35?cx:co<-.35?cx-w:cx-w/2,y0=cy-h/2;
          var bb={x0:x0-3,y0:y0-1,x1:x0+w+3,y1:y0+h+1},p=r;
          if(bb.x0<L-4||bb.x1>W-2||bb.y0<T-6||bb.y1>H-B+4)p+=5000;
          puestas.forEach(function(o){if(ov(bb,o))p+=1000;});pm.forEach(function(o,j){if(j!==i&&ov(bb,o))p+=1000;});
          if(!mejor||p<mejor.p)mejor={p:p,bb:bb,x0:x0,cy:cy,r:r};}}
      puestas.push(mejor.bb);
      if(mejor.r>=32){c.strokeStyle='rgba(255,255,255,.3)';c.lineWidth=1;c.beginPath();c.moveTo(it.x,it.y);
        c.lineTo(Math.max(mejor.bb.x0,Math.min(mejor.bb.x1,it.x)),Math.max(mejor.bb.y0,Math.min(mejor.bb.y1,it.y)));c.stroke();}
      c.fillStyle=it.c;c.textAlign='left';c.fillText(it.t,mejor.x0,mejor.cy);});
    c.restore();}
  function botones(ctl,etq,items,cur,cb){var b=document.createElement('b');b.textContent=etq;ctl.appendChild(b);
    items.forEach(function(it,i){var x=document.createElement('button');x.textContent=it[1];if(i===cur)x.className='on';x.setAttribute('data-g',etq);
      x.onclick=function(){[].slice.call(ctl.querySelectorAll('button')).forEach(function(y){if(y.getAttribute('data-g')===etq)y.className='';});x.className='on';cb(it[0]);};ctl.appendChild(x);});}
  function defBox(box,k,pre){var ks=[].concat(k);box.innerHTML=ks.map(function(x,j){return defUna(x,pre?pre[j]:'');}).join('<br>');}
  function defUna(k,pre){var i=INFO[k];return (pre?'<span class="a">'+pre+'</span> ':'')+'<b>'+i.n+(i.u?' ('+i.u+')':'')+'.</b> '+i.que+' <b>'+(i.mejor==='↑'?'↑ Más alto es mejor.':'↓ Más bajo es mejor.')+'</b> <span class="a">'+i.rango+'</span>'
    +(i.ref?' <span class="a">'+i.ref+'</span>':'')+(i.aviso?'<br><span class="w">⚠ '+i.aviso+'</span>':'');}
  function sinDatos(c,W,H,m){c.fillStyle='#9ca3af';c.font='13px sans-serif';c.textAlign='center';
    c.fillText('Sin datos de '+m+'.',W/2,H/2-10);c.fillText('El informe se generó con --skip-quality: esas métricas no se calcularon.',W/2,H/2+12);}

  /* ---------- tabla grande: una columna por modelo, datos agrupados ---------- */
  (function(){
    var tabla=null;
    [].slice.call(document.querySelectorAll('table')).forEach(function(t){
      if(!tabla&&!t.closest('.tv-panel')&&t.querySelector('thead th')&&/Modelo/.test(t.querySelector('thead th').textContent))tabla=t;});
    if(!tabla)return;
    var GRP=[['Tamaño y memoria',['peso','vram','ahorro']],['Velocidad',['tiempo','acel','gpu','launch']],
             ['Parecido con la imagen del original',['ssim','pixel','hist','lpips','fid','fft']],['Cálculo interno del modelo',['sqnr','coseno']]];
    var ths=[].slice.call(tabla.querySelectorAll('thead th')), filas=[].slice.call(tabla.querySelectorAll('tbody tr'));
    var mods=filas.map(function(tr){var e=tr.cells[0].querySelector('[data-m]');return {n:(e?e.getAttribute('data-m'):tr.cells[0].textContent.trim()).toLowerCase(),tr:tr};});
    var cols=[];
    ths.forEach(function(th,i){if(i===0)return;var txt=th.textContent,k=null;CAB.forEach(function(c){if(k===null&&txt.indexOf(c[0])===0)k=c[1];});
      cols.push({i:i,k:k,dir:txt.indexOf('(↓)')>=0?-1:(txt.indexOf('(↑)')>=0?1:0),et:txt.replace(/\(↓\)|\(↑\)/g,'').trim()});});
    var num=function(t){var m=String(t).replace(/\s/g,'').match(/-?\d+(?:[.,]\d+)?/);return m?parseFloat(m[0].replace(',','.')):null;};
    var coma=function(s){return String(s).replace(/(\d)\.(\d)/g,'$1,$2');};
    var ncol=mods.length+1;
    function fila(c){
      var vals=mods.map(function(m){var cell=m.tr.cells[c.i];return cell?{t:coma(cell.textContent.trim()),v:num(cell.textContent)}:{t:'—',v:null};});
      var cand=[];vals.forEach(function(x,j){if(mods[j].n!=='baseline'&&x.v!==null)cand.push(x.v);});
      var best=cand.length&&c.dir?(c.dir>0?Math.max.apply(null,cand):Math.min.apply(null,cand)):null, dist=cand.some(function(v){return v!==cand[0];});
      var mx=Math.max.apply(null,vals.map(function(x){return x.v===null?0:Math.abs(x.v);}))||1;
      return '<tr><th class="tv-sticky">'+(INFO[c.k]?INFO[c.k].n:c.et)+(c.k?' <span class="tv-i" data-k="'+c.k+'" tabindex="0">i</span>':'')
        +(c.dir?' <span class="tv-fl">'+(c.dir>0?'↑':'↓')+'</span>':'')+'</th>'
        +vals.map(function(x,j){var b=mods[j].n==='baseline',cl=(b?'tv-base ':'')+(x.v!==null?'tv-bar ':'')+((dist&&best!==null&&!b&&x.v===best)?'tv-best':'');
          return '<td class="'+cl+'"'+(x.v!==null?' style="--w:'+(Math.abs(x.v)/mx*100).toFixed(1)+'%"':'')+'>'+x.t+'</td>';}).join('')+'</tr>';}
    var usados={},h='';
    GRP.forEach(function(g){var rs=[];g[1].forEach(function(k){cols.forEach(function(c){if(c.k===k&&!usados[c.i]){usados[c.i]=1;rs.push(fila(c));}});});
      if(rs.length)h+='<tr class="tv-grp"><td colspan="'+ncol+'">'+g[0]+'</td></tr>'+rs.join('');});
    var resto=cols.filter(function(c){return !usados[c.i];}); if(resto.length)h+='<tr class="tv-grp"><td colspan="'+ncol+'">Otros</td></tr>'+resto.map(fila).join('');
    var head='<thead><tr><th class="tv-sticky">Dato</th>'+mods.map(function(m){var b=m.n==='baseline';
      return '<th class="'+(b?'tv-base':'')+'"><span class="tv-dot" style="background:'+(b?'#9ca3af':COL[fam(m.n)])+'"></span>'+corto(m.n)+'</th>';}).join('')+'</tr></thead>';
    var wrap=document.createElement('div');wrap.className='tv-pivot-wrap';wrap.innerHTML='<table class="tv-pivot">'+head+'<tbody>'+h+'</tbody></table>';
    var det=document.createElement('details');det.className='tv-orig';det.innerHTML='<summary>Ver la tabla original (una fila por modelo, 15 columnas)</summary>';
    tabla.parentNode.insertBefore(wrap,tabla);tabla.parentNode.insertBefore(det,tabla);det.appendChild(tabla);
  })();

  /* ---------- compromiso ---------- */
  (function(){
    var cv=document.getElementById('tv-par'); if(!cv)return;
    var wrap=document.getElementById('tv-par-wrap'),tip=document.getElementById('tv-tip');
    var modelos=Object.keys(DATA).filter(function(k){return k!=='baseline';});
    var XS=[['bits_per_weight','Bits por peso','bits',2,' b'],['size_gb','Tamaño en disco','peso',2,' GB'],['avg_vram_gb','VRAM pico','vrampico',2,' GB']];
    var YS=[['avg_psnr_db','PSNR','psnr',2,true],['avg_ssim','SSIM','ssim',3,true],['avg_lpips','LPIPS','lpips',3,false],['fid_score','FID','fid',1,false]];
    var cx=0,cy=0,pts=[];
    var ctl=document.getElementById('tv-ctl');
    botones(ctl,'EJE X',XS.map(function(x,i){return [i,x[1]];}),0,function(i){cx=i;dib();});
    botones(ctl,'CALIDAD',YS.map(function(y,i){return [i,y[1]];}),0,function(i){cy=i;dib();});
    function v(n,k){var x=DATA[n][k];return (x===undefined||x===null||x<=0)?null:x;}
    function dib(){
      var X=XS[cx],Y=YS[cy],p=prep(cv,wrap,{min:560,max:860,r:.68}),c=p.c,W=p.W,H=p.H,L=66,R=24,T=30,B=48;
      defBox(document.getElementById('tv-def'),[X[2],Y[2]],['Eje horizontal (lo que cuesta):','Eje vertical (cuánto se parece al original):']);
      var ok=modelos.filter(function(n){return v(n,X[0])!==null&&v(n,Y[0])!==null;}); pts=[];
      if(ok.length<2){sinDatos(c,W,H,Y[1]);document.getElementById('tv-lectura').innerHTML='';return;}
      var xs=ok.map(function(n){return v(n,X[0]);}),ys=ok.map(function(n){return v(n,Y[0]);});
      var xl=Math.min.apply(null,xs),xh=Math.max.apply(null,xs),px=(xh-xl)*.12||1,yl=Math.min.apply(null,ys),yh=Math.max.apply(null,ys),py=(yh-yl)*.15||1;
      xl=Math.max(0,xl-px);xh+=px;yl-=py;yh+=py;
      var GX=function(a){return L+(a-xl)/(xh-xl)*(W-L-R);},GY=function(a){return T+(1-(a-yl)/(yh-yl))*(H-T-B);};
      c.font='11px monospace';c.strokeStyle='rgba(255,255,255,.07)';c.fillStyle='#9ca3af';c.lineWidth=1;c.textAlign='center';
      ticks(xl,xh,6).forEach(function(t){c.beginPath();c.moveTo(GX(t),T);c.lineTo(GX(t),H-B);c.stroke();c.fillText(fx(t,dec(t)),GX(t),H-B+16);});
      c.textAlign='right';ticks(yl,yh,5).forEach(function(t){c.beginPath();c.moveTo(L,GY(t));c.lineTo(W-R,GY(t));c.stroke();c.fillText(fx(t,Math.max(dec(t),Y[3]>2?2:Y[3]===3?1:0)),L-8,GY(t)+4);});
      c.textAlign='center';c.fillText('←  menos coste     '+X[1]+' ('+X[4].trim()+')     más coste  →',L+(W-L-R)/2,H-8);
      c.save();c.translate(14,T+(H-T-B)/2);c.rotate(-Math.PI/2);c.fillText(Y[1]+(Y[4]?'  ↑ mejor':'  ↓ mejor'),0,0);c.restore();
      var cal=function(n){var a=v(n,Y[0]);return Y[4]?a:-a;},dom={},fr=[];
      ok.forEach(function(a){dom[a]=ok.some(function(b){return b!==a&&v(b,X[0])<=v(a,X[0])&&cal(b)>=cal(a)&&(v(b,X[0])<v(a,X[0])||cal(b)>cal(a));});if(!dom[a])fr.push(a);});
      fr.sort(function(a,b){return v(a,X[0])-v(b,X[0]);});
      c.strokeStyle='#39ff14';c.lineWidth=1.6;c.setLineDash([6,5]);c.beginPath();
      fr.forEach(function(n,i){var x=GX(v(n,X[0])),y=GY(v(n,Y[0]));i?c.lineTo(x,y):c.moveTo(x,y);});c.stroke();c.setLineDash([]);c.lineWidth=1;
      var labs=[];ok.forEach(function(n){var x=GX(v(n,X[0])),y=GY(v(n,Y[0]));c.globalAlpha=dom[n]?.45:1;c.fillStyle=COL[fam(n)];c.beginPath();
        if(fam(n)==='gguf')c.rect(x-6,y-6,12,12);else c.arc(x,y,7,0,6.2832);c.fill();c.globalAlpha=1;
        labs.push({x:x,y:y,t:corto(n),c:dom[n]?'#9ca3af':'#f3f4f6'});pts.push({n:n,x:x,y:y});});etiquetar(c,labs,W,H,L,R,T,B);
      c.textAlign='left';c.fillStyle=COL.xeiron;c.beginPath();c.arc(L+10,T-12,5,0,6.2832);c.fill();c.fillStyle='#9ca3af';c.fillText('XEIRON',L+20,T-8);
      c.fillStyle=COL.gguf;c.fillRect(L+80,T-17,10,10);c.fillStyle='#9ca3af';c.fillText('GGUF',L+96,T-8);c.fillStyle='#39ff14';c.fillText('- - frontera de Pareto',L+150,T-8);
      var d=ok.filter(function(n){return dom[n];}),t='<b>En la frontera:</b> '+fr.map(corto).join(', ')+'.';
      if(d.length)t+=' <b>Dominados</b> (otro modelo cuesta igual o menos y se parece más al original): '+d.map(function(n){
        var q=ok.filter(function(b){return b!==n&&v(b,X[0])<=v(n,X[0])&&cal(b)>=cal(n);}).map(corto);return corto(n)+' (por '+q.join(', ')+')';}).join('; ')+'.';
      document.getElementById('tv-lectura').innerHTML=t+'<br><span style="opacity:.8">Una sola métrica sobre '+PP.length+' prompts: sirve para comparar, no sustituye a mirar las imágenes.</span>';
    }
    cv.addEventListener('pointermove',function(e){var r=cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top,best=null,bd=18;
      pts.forEach(function(q){var dd=Math.hypot(q.x-mx,q.y-my);if(dd<bd){bd=dd;best=q;}});if(!best){tip.style.display='none';return;}
      var D=DATA[best.n],X=XS[cx],Y=YS[cy];tip.innerHTML='<b>'+corto(best.n)+'</b><br>'+fx(D.bits_per_weight,2)+' bits/peso · '+fx(D.size_gb,2)+' GB<br>'+X[1]+': '+fx(v(best.n,X[0]),X[3])+X[4]+'<br>'+Y[1]+': '+fx(v(best.n,Y[0]),Y[3]);
      tip.style.display='block';tip.style.left=Math.min(wrap.clientWidth-200,best.x+14)+'px';tip.style.top=(best.y+10)+'px';});
    cv.addEventListener('pointerleave',function(){tip.style.display='none';});
    new ResizeObserver(dib).observe(wrap);dib();
    var pm=document.getElementById('page-metrics');if(pm)new MutationObserver(function(){if(pm.classList.contains('active'))setTimeout(dib,60);}).observe(pm,{attributes:true,attributeFilter:['class']});
  })();

  /* ---------- calidad por prompt ---------- */
  (function(){
    var cv=document.getElementById('tv-pp'); if(!cv)return;
    var wrap=document.getElementById('tv-pp-wrap'),tip=document.getElementById('tv-tip2');
    var modelos=Object.keys(DATA).filter(function(k){return k!=='baseline';});
    var MS=[['psnr','PSNR',2,true],['ssim','SSIM',3,true],['lpips','LPIPS',3,false]],cm=0,pts=[];
    botones(document.getElementById('tv-ctl2'),'CALIDAD',MS.map(function(m,i){return [i,m[1]];}),0,function(i){cm=i;dib();});
    function val(n,pi){var m=PP[pi].m[n];return m?m[MS[cm][0]]:null;}
    function dib(){
      var M=MS[cm],p=prep(cv,wrap,{min:300+0*modelos.length,max:2000,r:0,h:30+44+modelos.length*40}),c=p.c,W=p.W,H=p.H,L=Math.min(wrap.clientWidth*.4,anchoEt(modelos.map(corto),'12px monospace')),R=24,T=30,B=44;defBox(document.getElementById('tv-def2'),M[0]);pts=[];
      var todos=[];modelos.forEach(function(n){PP.forEach(function(q,i){var a=val(n,i);if(a!==null)todos.push(a);});});
      if(todos.length<2){sinDatos(c,W,H,M[1]);document.getElementById('tv-lectura2').innerHTML='';return;}
      var lo=Math.min.apply(null,todos),hi=Math.max.apply(null,todos),pd=(hi-lo)*.08||1;lo-=pd;hi+=pd;
      var GX=function(a){return L+(a-lo)/(hi-lo)*(W-L-R);},rh=(H-T-B)/modelos.length;
      c.font='11px monospace';c.strokeStyle='rgba(255,255,255,.07)';c.fillStyle='#9ca3af';c.textAlign='center';
      ticks(lo,hi,6).forEach(function(t){c.beginPath();c.moveTo(GX(t),T);c.lineTo(GX(t),H-B);c.stroke();c.fillText(fx(t,M[2]===3?2:dec(t)),GX(t),H-B+16);});
      c.fillText(M[1]+(M[3]?'  →  más parecido al original':'  ←  más parecido al original'),L+(W-L-R)/2,H-8);
      var lineas=[];
      modelos.forEach(function(n,r){var y=T+r*rh+rh/2,vs=[];c.strokeStyle='rgba(255,255,255,.05)';c.beginPath();c.moveTo(L,y);c.lineTo(W-R,y);c.stroke();
        c.fillStyle='#f3f4f6';c.textAlign='right';c.font='12px monospace';c.fillText(corto(n),L-10,y+4);
        PP.forEach(function(q,i){var a=val(n,i);if(a!==null)vs.push({a:a,i:i});});
        if(!vs.length)return;var mean=vs.reduce(function(s,o){return s+o.a;},0)/vs.length;
        var peor=vs.reduce(function(b,o){return (M[3]?o.a<b.a:o.a>b.a)?o:b;},vs[0]);
        vs.forEach(function(o){var x=GX(o.a),yy=y+((o.i%5)-2)*(rh*.11);c.globalAlpha=.85;c.fillStyle=COL[fam(n)];c.beginPath();c.arc(x,yy,4.5,0,6.2832);c.fill();pts.push({n:n,i:o.i,a:o.a,x:x,y:yy});
          if(o===peor){c.globalAlpha=1;c.strokeStyle='#ff5a52';c.lineWidth=1.5;c.beginPath();c.arc(x,yy,8,0,6.2832);c.stroke();c.lineWidth=1;}});
        c.globalAlpha=1;c.strokeStyle='#fff';c.lineWidth=2;c.beginPath();c.moveTo(GX(mean),y-rh*.34);c.lineTo(GX(mean),y+rh*.34);c.stroke();c.lineWidth=1;
        var mn=vs.reduce(function(a,o){return Math.min(a,o.a);},1e9),mx=vs.reduce(function(a,o){return Math.max(a,o.a);},-1e9);
        lineas.push('<b>'+corto(n)+':</b> media '+fx(mean,M[2])+', de '+fx(mn,M[2])+' a '+fx(mx,M[2])+' · más lejos del original: prompt '+PP[peor.i].id+' ('+fx(peor.a,M[2])+')');});
      c.globalAlpha=1;document.getElementById('tv-lectura2').innerHTML=lineas.join('<br>')+'<br><span style="opacity:.8">Marca blanca = media · aro rojo = la imagen que más se aleja del original. Con 10 prompts, la dispersión es orientativa.</span>';
    }
    cv.addEventListener('pointermove',function(e){var r=cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top,best=null,bd=12;
      pts.forEach(function(q){var dd=Math.hypot(q.x-mx,q.y-my);if(dd<bd){bd=dd;best=q;}});if(!best){tip.style.display='none';return;}
      var M=MS[cm],q=PP[best.i];tip.innerHTML='<b>'+corto(best.n)+' · prompt '+q.id+'</b><br>'+M[1]+': '+fx(best.a,M[2])+'<br><span style="opacity:.75">'+q.txt.replace(/</g,'&lt;')+'</span>';
      tip.style.display='block';tip.style.left=Math.max(4,Math.min(wrap.clientWidth-340,best.x+12))+'px';tip.style.top=(best.y+12)+'px';});
    cv.addEventListener('pointerleave',function(){tip.style.display='none';});
    new ResizeObserver(dib).observe(wrap);dib();
    var pm=document.getElementById('page-metrics');if(pm)new MutationObserver(function(){if(pm.classList.contains('active'))setTimeout(dib,60);}).observe(pm,{attributes:true,attributeFilter:['class']});
  })();
  /* ---------- memoria, velocidad y fidelidad (sustituyen a las imagenes fijas) ---------- */
  (function(){
    function tarjeta(titulo){var r=null;[].slice.call(document.querySelectorAll('h3')).forEach(function(h){if(!r&&h.textContent.trim()===titulo)r=h.parentNode;});return r;}
    ['Estabilidad de VRAM por Lote','Estabilidad de Latencia por Lote'].forEach(function(x){var f=tarjeta(x);if(f)f.remove();});
    function montar(card){
      if(!card)return null; var im=card.querySelector('img'); if(im)im.remove(); card.style.gridColumn='1 / -1'; card.style.textAlign='left';
      var h3=card.querySelector('h3'); if(h3){h3.style.fontSize='1.15rem';h3.style.color='var(--text-main)';}
      var def=document.createElement('div');def.className='tv-def';var w=document.createElement('div');w.className='tv-cvwrap';
      var cv=document.createElement('canvas'),tip=document.createElement('div');tip.className='tv-ctip';w.appendChild(cv);w.appendChild(tip);
      var lec=document.createElement('div');lec.className='tv-lectura';card.appendChild(def);card.appendChild(w);card.appendChild(lec);
      return {def:def,wrap:w,cv:cv,tip:tip,lec:lec};}
    function observar(o,f){new ResizeObserver(f).observe(o.wrap);f();var pm=document.getElementById('page-metrics');
      if(pm)new MutationObserver(function(){if(pm.classList.contains('active'))setTimeout(f,60);}).observe(pm,{attributes:true,attributeFilter:['class']});}
    var nombres=['baseline'].concat(Object.keys(DATA).filter(function(k){return k!=='baseline';}));
    function rango(n,campo){var a=[];PP.forEach(function(q){var m=q.m[n];if(m&&m[campo]!==null&&m[campo]!==undefined)a.push(m[campo]);});return a;}

    /* barras horizontales con referencia al original */
    function barras(o,cfg){
      var rows=[];
      function dib(){
        var orden=['baseline'].concat(nombres.slice(1).sort(function(a,b){return cfg.v(a)-cfg.v(b);})),n=orden.length,narrow=o.wrap.clientWidth<620,T=24,B=40,hh=T+B+n*46;
        var p=prep(o.cv,o.wrap,narrow?{h:hh}:{h:T+B+n*34}),c=p.c,W=p.W,H=p.H,L=narrow?10:Math.min(o.wrap.clientWidth*.4,anchoEt(orden.map(corto),'12px monospace')),R=narrow?16:210,rh=(H-T-B)/n,info=orden.map(cfg.info);
        var mx=Math.max.apply(null,info.map(function(x){return Math.max(x.v,x.hi||0);}))*1.04,GX=function(a){return L+a/mx*(W-L-R);};
        c.font='11px monospace';c.strokeStyle='rgba(255,255,255,.07)';c.fillStyle='#9ca3af';c.textAlign='center';c.lineWidth=1;
        ticks(0,mx,Math.max(3,Math.min(6,Math.floor((W-L-R)/80)))).forEach(function(t){c.beginPath();c.moveTo(GX(t),T);c.lineTo(GX(t),H-B);c.stroke();c.fillText(fx(t,dec(t)),GX(t),H-B+15);});
        c.fillText(cfg.xl,L+(W-L-R)/2,H-6);
        var bx=GX(info[0].v);c.strokeStyle='#9ca3af';c.setLineDash([5,4]);c.beginPath();c.moveTo(bx,T);c.lineTo(bx,H-B);c.stroke();c.setLineDash([]);
        rows=[];
        orden.forEach(function(nm,i){var x=info[i],y=T+i*rh,bh=narrow?14:rh*.58,yy=narrow?y+24:y+(rh-bh)/2,col=nm==='baseline'?'#6b7280':COL[fam(nm)];
          c.fillStyle=nm==='baseline'?'#9ca3af':'#f3f4f6';c.font='12px monospace';
          if(narrow){c.textAlign='left';c.fillText(corto(nm),L,y+16);c.textAlign='right';c.fillText(x.short,W-R,y+16);}else{c.textAlign='right';c.fillText(corto(nm),L-10,y+rh/2+4);}
          if(x.suelo){c.fillStyle=col;c.globalAlpha=1;c.fillRect(L,yy,GX(x.suelo)-L,bh);c.globalAlpha=.5;c.fillRect(GX(x.suelo),yy,GX(x.v)-GX(x.suelo),bh);}
          else{c.fillStyle=col;c.globalAlpha=.95;c.fillRect(L,yy,GX(x.v)-L,bh);}
          c.globalAlpha=1;
          if(x.lo!==undefined&&x.hi!==undefined&&x.hi>x.lo){c.strokeStyle='#fff';c.lineWidth=1.4;var ym=yy+bh/2;c.beginPath();c.moveTo(GX(x.lo),ym);c.lineTo(GX(x.hi),ym);
            c.moveTo(GX(x.lo),ym-5);c.lineTo(GX(x.lo),ym+5);c.moveTo(GX(x.hi),ym-5);c.lineTo(GX(x.hi),ym+5);c.stroke();c.lineWidth=1;}
          c.textAlign='left';c.font='11px monospace';c.fillStyle='#f3f4f6';var ex=Math.max(GX(x.v),x.hi!==undefined?GX(x.hi):0)+8;
          if(!narrow)c.fillText(x.txt,ex,y+rh/2+4);rows.push({y0:y,y1:y+rh,x:x,n:nm});});
      }
      o.cv.addEventListener('pointermove',function(e){var r=o.cv.getBoundingClientRect(),my=e.clientY-r.top,h=rows.find(function(k){return my>=k.y0&&my<k.y1;});
        if(!h){o.tip.style.display='none';return;}o.tip.innerHTML='<b>'+corto(h.n)+'</b><br>'+h.x.det;o.tip.style.display='block';
        o.tip.style.left=Math.min(o.wrap.clientWidth-260,e.clientX-r.left+14)+'px';o.tip.style.top=(e.clientY-r.top+12)+'px';});
      o.cv.addEventListener('pointerleave',function(){o.tip.style.display='none';});
      observar(o,dib);
    }

    /* --- Huella de VRAM --- */
    var cv1=montar(tarjeta('Huella de VRAM Peak por Modelo'));
    if(cv1){
      defBox(cv1.def,['vrampico','vram']);
      var bv=DATA.baseline.avg_vram_gb;
      barras(cv1,{xl:'VRAM (GB)',v:function(n){return DATA[n].avg_vram_gb;},info:function(n){var d=DATA[n],r=rango(n,'v'),pc=(1-d.avg_vram_gb/bv)*100;
        var txt=fx(d.avg_vram_gb,2)+' GB'+(n==='baseline'?' · referencia':' · '+(pc>=0?fx(pc,0)+' % menos':fx(-pc,0)+' % más')+' que el original');
        var sh=fx(d.avg_vram_gb,2)+' GB'+(n==='baseline'?' · referencia':' · '+(pc>=0?'−'+fx(pc,0):'+'+fx(-pc,0))+' %');
        return {short:sh,v:d.avg_vram_gb,suelo:d.avg_vram_suelo,lo:r.length?Math.min.apply(null,r):undefined,hi:r.length?Math.max.apply(null,r):undefined,txt:txt,
          det:'Pico medio: '+fx(d.avg_vram_gb,2)+' GB<br>Modelo cargado: '+fx(d.avg_vram_suelo,2)+' GB<br>Rango entre imágenes: '+(r.length?fx(Math.min.apply(null,r),2)+' – '+fx(Math.max.apply(null,r),2)+' GB':'—')};}});
      var oc=nombres.slice(1).sort(function(a,b){return DATA[a].avg_vram_gb-DATA[b].avg_vram_gb;});
      cv1.lec.innerHTML='<b>Cómo leerlo:</b> la parte sólida de cada barra es la memoria que ocupa el modelo ya cargado; la parte clara, lo que se añade al generar la imagen. La línea blanca marca el mínimo y el máximo entre las imágenes, y la línea discontinua, el modelo original. '
        +'<b>Menos VRAM:</b> '+corto(oc[0])+' ('+fx(DATA[oc[0]].avg_vram_gb,2)+' GB); <b>más:</b> '+corto(oc[oc.length-1])+' ('+fx(DATA[oc[oc.length-1]].avg_vram_gb,2)+' GB). Medido en el equipo indicado en Inicio.';
    }

    /* --- Latencia --- */
    var cv2=montar(tarjeta('Latencia Promedio de Inferencia'));
    if(cv2){
      defBox(cv2.def,'tiempo');
      var bt=DATA.baseline.avg_time_s, medidas=Math.max.apply(null,[0].concat(Object.keys(DATA).filter(function(k){return k!=='baseline';}).map(function(k){return rango(k,'t').length;})));
      barras(cv2,{xl:'Segundos por imagen',v:function(n){return DATA[n].avg_time_s;},info:function(n){var d=DATA[n],r=rango(n,'t'),q=bt/d.avg_time_s;
        var txt=fx(d.avg_time_s,2)+' s'+(n==='baseline'?' · referencia':' · '+(q>=1?fx(q,2)+'× más rápido':fx(1/q,2)+'× más lento')+' que el original');
        var sh=fx(d.avg_time_s,2)+' s'+(n==='baseline'?' · referencia':' · '+(q>=1?'×'+fx(q,2):'÷'+fx(1/q,2)));
        return {short:sh,v:d.avg_time_s,lo:r.length?Math.min.apply(null,r):undefined,hi:r.length?Math.max.apply(null,r):undefined,txt:txt,
          det:'Media: '+fx(d.avg_time_s,2)+' s<br>Rango entre imágenes: '+(r.length?fx(Math.min.apply(null,r),2)+' – '+fx(Math.max.apply(null,r),2)+' s':'—')+'<br>Imágenes cronometradas: '+r.length+' de '+PP.length};}});
      var ot=nombres.slice(1).sort(function(a,b){return DATA[a].avg_time_s-DATA[b].avg_time_s;});
      cv2.lec.innerHTML='<b>Más rápido:</b> '+corto(ot[0])+' ('+fx(DATA[ot[0]].avg_time_s,2)+' s); <b>más lento:</b> '+corto(ot[ot.length-1])+' ('+fx(DATA[ot[ot.length-1]].avg_time_s,2)+' s). La línea blanca marca el mínimo y el máximo entre imágenes.'
        +'<br><span style="opacity:.85">⚠ El promedio usa solo las '+medidas+' imágenes con tiempo medido de '+PP.length+' (las demás sirven de calentamiento). Mediciones hechas en el equipo indicado en Inicio. Todos los modelos se miden con el mismo procedimiento; los GGUF se cargan con el cargador propio del proyecto, no con llama.cpp, así que su velocidad aquí no es la que alcanzarían allí.</span>';
    }

    /* --- Frontera de Pareto: fidelidad latente frente a VRAM --- */
    var cv3=montar(tarjeta('Frontera de Pareto: Fidelidad vs VRAM'));
    if(cv3){
      defBox(cv3.def,['vrampico','sqnr'],['Eje horizontal (lo que cuesta):','Eje vertical (fidelidad del cálculo interno):']);
      var ms=nombres.slice(1).filter(function(n){return DATA[n].avg_vram_gb>0&&DATA[n].avg_latent_sqnr_db>0;}),pts=[];
      function dib3(){
        var p=prep(cv3.cv,cv3.wrap,{min:560,max:860,r:.68}),c=p.c,W=p.W,H=p.H,L=66,R=24,T=30,B=48;pts=[];
        if(ms.length<2){sinDatos(c,W,H,'SQNR del latente');return;}
        var xs=ms.map(function(n){return DATA[n].avg_vram_gb;}),ys=ms.map(function(n){return DATA[n].avg_latent_sqnr_db;});
        var xl=Math.min.apply(null,xs),xh=Math.max.apply(null,xs),px=(xh-xl)*.14||1,yl=Math.min.apply(null,ys),yh=Math.max.apply(null,ys),py=(yh-yl)*.16||1;xl=Math.max(0,xl-px);xh+=px;yl-=py;yh+=py;
        var GX=function(a){return L+(a-xl)/(xh-xl)*(W-L-R);},GY=function(a){return T+(1-(a-yl)/(yh-yl))*(H-T-B);};
        c.font='11px monospace';c.strokeStyle='rgba(255,255,255,.07)';c.fillStyle='#9ca3af';c.lineWidth=1;c.textAlign='center';
        ticks(xl,xh,6).forEach(function(t){c.beginPath();c.moveTo(GX(t),T);c.lineTo(GX(t),H-B);c.stroke();c.fillText(fx(t,dec(t)),GX(t),H-B+16);});
        c.textAlign='right';ticks(yl,yh,5).forEach(function(t){c.beginPath();c.moveTo(L,GY(t));c.lineTo(W-R,GY(t));c.stroke();c.fillText(fx(t,dec(t)),L-8,GY(t)+4);});
        c.textAlign='center';c.fillText('←  menos memoria     VRAM pico (GB)     más memoria  →',L+(W-L-R)/2,H-8);
        c.save();c.translate(14,T+(H-T-B)/2);c.rotate(-Math.PI/2);c.fillText('SQNR del latente (dB)  ↑ mejor',0,0);c.restore();
        var dom={},fr=[];
        ms.forEach(function(a){dom[a]=ms.some(function(b){return b!==a&&DATA[b].avg_vram_gb<=DATA[a].avg_vram_gb&&DATA[b].avg_latent_sqnr_db>=DATA[a].avg_latent_sqnr_db&&(DATA[b].avg_vram_gb<DATA[a].avg_vram_gb||DATA[b].avg_latent_sqnr_db>DATA[a].avg_latent_sqnr_db);});if(!dom[a])fr.push(a);});
        fr.sort(function(a,b){return DATA[a].avg_vram_gb-DATA[b].avg_vram_gb;});
        c.strokeStyle='#39ff14';c.lineWidth=1.6;c.setLineDash([6,5]);c.beginPath();fr.forEach(function(n,i){var x=GX(DATA[n].avg_vram_gb),y=GY(DATA[n].avg_latent_sqnr_db);i?c.lineTo(x,y):c.moveTo(x,y);});c.stroke();c.setLineDash([]);c.lineWidth=1;
        var labs=[];ms.forEach(function(n){var x=GX(DATA[n].avg_vram_gb),y=GY(DATA[n].avg_latent_sqnr_db);c.globalAlpha=dom[n]?.45:1;c.fillStyle=COL[fam(n)];c.beginPath();
          if(fam(n)==='gguf')c.rect(x-6,y-6,12,12);else c.arc(x,y,7,0,6.2832);c.fill();c.globalAlpha=1;
          labs.push({x:x,y:y,t:corto(n),c:dom[n]?'#9ca3af':'#f3f4f6'});pts.push({n:n,x:x,y:y});});etiquetar(c,labs,W,H,L,R,T,B);
        c.textAlign='left';c.fillStyle=COL.xeiron;c.beginPath();c.arc(L+10,T-12,5,0,6.2832);c.fill();c.fillStyle='#9ca3af';c.fillText('XEIRON',L+20,T-8);
        c.fillStyle=COL.gguf;c.fillRect(L+80,T-17,10,10);c.fillStyle='#9ca3af';c.fillText('GGUF',L+96,T-8);c.fillStyle='#39ff14';c.fillText('- - frontera de Pareto',L+150,T-8);
        var d=ms.filter(function(n){return dom[n];}),t='<b>En la frontera:</b> '+fr.map(corto).join(', ')+'.';
        if(d.length)t+=' <b>Dominados</b> (otro modelo usa igual o menos VRAM y tiene más fidelidad): '+d.map(function(n){var q=ms.filter(function(b){return b!==n&&DATA[b].avg_vram_gb<=DATA[n].avg_vram_gb&&DATA[b].avg_latent_sqnr_db>=DATA[n].avg_latent_sqnr_db;}).map(corto);return corto(n)+' (por '+q.join(', ')+')';}).join('; ')+'.';
        cv3.lec.innerHTML=t+'<br><span style="opacity:.8">La fidelidad es la del cálculo interno (SQNR del latente), no la de la imagen final. El original queda fuera: es la referencia y no tiene error contra sí mismo.</span>';
      }
      cv3.cv.addEventListener('pointermove',function(e){var r=cv3.cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top,best=null,bd=18;
        pts.forEach(function(q){var dd=Math.hypot(q.x-mx,q.y-my);if(dd<bd){bd=dd;best=q;}});if(!best){cv3.tip.style.display='none';return;}
        var D=DATA[best.n];cv3.tip.innerHTML='<b>'+corto(best.n)+'</b><br>VRAM pico: '+fx(D.avg_vram_gb,2)+' GB<br>SQNR del latente: '+fx(D.avg_latent_sqnr_db,1)+' dB';
        cv3.tip.style.display='block';cv3.tip.style.left=Math.min(cv3.wrap.clientWidth-200,best.x+14)+'px';cv3.tip.style.top=(best.y+10)+'px';});
      cv3.cv.addEventListener('pointerleave',function(){cv3.tip.style.display='none';});
      observar(cv3,dib3);
    }
  })();

  /* ---------- orden de la pagina de graficas ---------- */
  (function(){
    var pm=document.getElementById('page-metrics'); if(!pm)return;
    function hijo(el){while(el&&el.parentNode!==pm)el=el.parentNode;return el;}
    function porH3(t){var r=null;[].slice.call(pm.querySelectorAll('h3')).forEach(function(h){if(!r&&h.textContent.trim()===t)r=h.parentNode;});return r;}
    var rejilla=hijo(porH3('Huella de VRAM Peak por Modelo')||porH3('Latencia Promedio de Inferencia'));
    if(rejilla)['Huella de VRAM Peak por Modelo','Latencia Promedio de Inferencia','Frontera de Pareto: Fidelidad vs VRAM'].forEach(function(t){var c=porH3(t);if(c&&c.parentNode===rejilla)rejilla.appendChild(c);});
    [hijo(pm.querySelector('.tv-pivot')),hijo(pm.querySelector('.tv-home')),hijo(document.getElementById('tv-seccion')),rejilla,hijo(document.getElementById('executionProfileChart')),
     hijo(document.getElementById('tv-seccion2')),hijo(pm.querySelector('.tv-glos'))].forEach(function(el){if(el)pm.appendChild(el);});
  })();
})();
"""


def aplicar_vistas(html: str, report_data: dict) -> str:
    """Devuelve el HTML con las vistas nuevas y la ayuda de cada dato. Idempotente."""
    if MARCA in html:
        return html
    datos = _datos_modelos(report_data)
    pp = _datos_prompts(report_data, datos)
    js = (_JS.replace("__DATA__", json.dumps(datos, separators=(",", ":"), default=float))
             .replace("__PP__", json.dumps(pp, separators=(",", ":"), ensure_ascii=False, default=float))
             .replace("__INFO__", json.dumps(INFO, separators=(",", ":"), ensure_ascii=False))
             .replace("__CAB__", json.dumps(_CABECERAS, separators=(",", ":"), ensure_ascii=False)))
    i = html.find("</style>")
    if i < 0:
        raise ValueError("No se encontro </style> en el informe")
    html = html[:i] + _CSS + html[i:]
    import re as _re
    mm = _re.search(r'<div id="page-metrics" class="page-section[^"]*">', html)
    if not mm:
        raise ValueError("No se encontro la pagina de metricas")
    bloque = "\n" + _PANELES_INTERACTIVOS + _glosario_html() + "\n"
    inicio = '<div class="tv-home">' + _resumen_html(datos) + _ganadores_html(datos) + "</div>\n"
    if 'id="page-home"' in html:
        # Informe antiguo con pagina de inicio aparte: resumen y ganadores al final de esa pagina.
        j = mm.end()
        html = html[:j] + bloque + html[j:]
        m = html.index(mm.group(0))
        c = html.rindex("</div>", 0, m)
        html = html[:c] + inicio + html[c:]
    else:
        # Informe con inicio y metricas unidos: todo va en la marca TV-ANCLA (tras cabecera y tarjetas).
        j = html.find("<!-- TV-ANCLA -->")
        if j < 0:
            j = mm.end()
        html = html[:j] + inicio + bloque + html[j:]
    k = html.rfind("</body>")
    if k < 0:
        raise ValueError("No se encontro </body>")
    return html[:k] + "<script>\n" + js + "\n</script>\n" + html[k:]


def main(carpeta: str) -> Path:
    d = Path(carpeta)
    datos = json.loads((d / "report_data.json").read_text(encoding="utf-8"))
    html = (d / "index.html").read_text(encoding="utf-8")
    destino = d / "index_vistas.html"
    destino.write_text(aplicar_vistas(html, datos), encoding="utf-8")
    return destino


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("uso: python tribunal_vistas.py <carpeta_del_tribunal>")
    print(main(sys.argv[1]))
