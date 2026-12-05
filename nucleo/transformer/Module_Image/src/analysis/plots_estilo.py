# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Graficas de estilo "tribunal" (daga, eficiencia, escenarios, variantes, compromiso).

Todo sale de model_stats
del propio lote: VRAM real medida, PSNR real, latencia real. No hay frases de victoria
fijas: las anotaciones se calculan y solo aparecen si los datos las cumplen.
Cada grafica se escribe en dos idiomas: plots/<nombre>_es.png y plots/<nombre>_en.png.
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, PANEL, TXT, MUTED = "#0b0f19", "#111625", "#f3f4f6", "#9ca3af"
C_XEIRON, C_GGUF, C_GOLD = "#00e5ff", "#ff4569", "#ffd400"

T = {
    "es": {
        "vram": "VRAM pico (GB)  →  menor es mejor", "psnr": "PSNR medio (dB)  →  mayor es mejor",
        "daga_t": "La daga: calidad frente a VRAM", "daga_s": "Tamaño de burbuja ∝ eficiencia (dB por GB)  |  círculo XEIRON  |  cuadrado GGUF",
        "dom": "{a} supera a {b}\nmenos VRAM y más calidad", "eff_t": "Eficiencia: PSNR por GB de VRAM",
        "eff_x": "dB por GB  →  mayor es mejor", "eff_s": "Cuánta calidad da cada GB de VRAM consumido",
        "esc_t": "Escenarios de VRAM", "esc_s": "«Con X GB disponibles, ¿qué modelo da más calidad?»",
        "esc_x": "PSNR medio (dB) del mejor modelo que cabe", "esc_y": "Presupuesto de VRAM (GB)",
        "none": "ninguno cabe", "var_t": "Con y sin fusión de kernels", "var_s": "Misma cuantización; solo cambia la ruta de ejecución",
        "lat": "Segundos por imagen  →  menor es mejor", "con": "con fusión", "sin": "sin fusión",
        "cmp_t": "Compromiso calidad–velocidad", "cmp_s": "Cada punto es un modelo; arriba a la izquierda es lo ideal",
        "xeiron": "XEIRON", "gguf": "GGUF", "front": "Frontera de Pareto",
        "dist_t": "Consistencia entre prompts", "dist_s": "PSNR de cada prompt por modelo: la caja abarca el 50 % central, la línea es la mediana, el rombo la media y los bigotes el rango",
        "dist_y": "PSNR (dB)  →  mayor es mejor",
        "lb_t": "Velocidad frente al tamaño del modelo", "lb_s": "Segundos por imagen según los bits reales por peso; la línea discontinua es la ruta con fusión de kernels",
        "lb_x": "Bits por peso reales  →  menos bits, fichero más pequeño", "bf16": "original bf16", "bf16f": "original bf16 con fusión",
        "ac_t": "Cuántas veces más rápido que el GGUF más cercano en bits", "ac_s": "Misma imagen, misma tarjeta; por encima de 1 gana XEIRON, por debajo gana el GGUF",
        "ac_y": "Veces más rápido que el GGUF  →  mayor es mejor", "ac_vs": "frente a", "emp": "empate (±5 %)",
        "or_t": "Cuántas veces más rápido que el original (bf16)", "or_s": "Referencia: el modelo original sin comprimir corriendo residente en la misma tarjeta; por debajo de 1 es más lento que el original",
        "or_y": "Veces más rápido que el original  →  mayor es mejor", "mas_rap": "más rápido (≥ ×1,05)", "mas_len": "más lento que el original",
        "ip_t": "Tiempo de render por imagen", "ip_s": "Segundos por imagen de cada modelo en la misma tarjeta; con fusión de kernels la barra rayada",
        "ip_y": "Segundos por imagen  →  menor es mejor",
    },
    "en": {
        "vram": "Peak VRAM (GB)  →  lower is better", "psnr": "Mean PSNR (dB)  →  higher is better",
        "daga_t": "The dagger: quality vs VRAM", "daga_s": "Bubble size ∝ efficiency (dB per GB)  |  circle XEIRON  |  square GGUF",
        "dom": "{a} beats {b}\nless VRAM and higher quality", "eff_t": "Efficiency: PSNR per GB of VRAM",
        "eff_x": "dB per GB  →  higher is better", "eff_s": "How much quality each GB of VRAM buys",
        "esc_t": "VRAM scenarios", "esc_s": "“With X GB available, which model gives the best quality?”",
        "esc_x": "Mean PSNR (dB) of the best model that fits", "esc_y": "VRAM budget (GB)",
        "none": "none fits", "var_t": "With and without kernel fusion", "var_s": "Same quantization; only the execution path changes",
        "lat": "Seconds per image  →  lower is better", "con": "fused", "sin": "unfused",
        "cmp_t": "Quality–speed trade-off", "cmp_s": "Each dot is a model; top-left is ideal",
        "xeiron": "XEIRON", "gguf": "GGUF", "front": "Pareto frontier",
        "dist_t": "Consistency across prompts", "dist_s": "PSNR of every prompt per model: the box spans the middle 50%, the line is the median, the diamond the mean, the whiskers the range",
        "dist_y": "PSNR (dB)  →  higher is better",
        "lb_t": "Speed versus model size", "lb_s": "Seconds per image by real bits per weight; the dashed line is the fused-kernel path",
        "lb_x": "Real bits per weight  →  fewer bits, smaller file", "bf16": "original bf16", "bf16f": "original bf16, fused",
        "ac_t": "How many times faster than the closest GGUF in bits", "ac_s": "Same image, same card; above 1 XEIRON wins, below 1 the GGUF wins",
        "ac_y": "Times faster than the GGUF  →  higher is better", "ac_vs": "vs", "emp": "tie (±5 %)",
        "or_t": "How many times faster than the original (bf16)", "or_s": "Reference: the uncompressed original running resident on the same card; below 1 means slower than the original",
        "or_y": "Times faster than the original  →  higher is better", "mas_rap": "faster (≥ ×1.05)", "mas_len": "slower than the original",
        "ip_t": "Render time per image", "ip_s": "Seconds per image of each model on the same card; the hatched bar is the fused-kernel path",
        "ip_y": "Seconds per image  →  lower is better",
    },
}


def _estilo(ax):
    ax.set_facecolor(PANEL)
    ax.grid(True, linestyle="--", alpha=0.08, color="#ffffff")
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color((1, 1, 1, 0.06))
    ax.tick_params(colors=MUTED, labelsize=10)


def _titulo(fig, ax, t, s):
    ax.set_title(f"{t}\n{s}", color=TXT, fontsize=13, fontweight="bold", pad=12)


def _datos(models, ms):
    """[(modelo, vram, psnr, tiempo, es_gguf)] sin baseline ni modelos sin medir."""
    out = []
    for m in models:
        if m.lower().startswith("baseline"):
            continue
        s = ms.get(m, {})
        v, p, t = s.get("avg_vram_gb", 0.0), s.get("avg_psnr_db", 0.0), s.get("avg_time_s", 0.0)
        if s.get("no_ejecutado") or v <= 0 or p <= 0 or p >= 99:
            continue
        out.append((m, v, p, t, m.lower().startswith("gguf_")))
    return out


def etiquetar(fig, ax, items, fontsize=9):
    """Coloca etiquetas de texto junto a sus puntos SIN que se solapen entre si, con los puntos ni con los bordes.
    items: [(x, y, texto, color)] en coordenadas de datos. Prueba posiciones cada vez mas lejanas alrededor de
    cada punto (16 direcciones) y, si la etiqueta queda lejos, la une con una linea fina. Llamar con el
    layout ya fijado (despues de tight_layout)."""
    import math
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    axbb = ax.get_window_extent(rend)
    k = fig.dpi / 72.0
    pix = [ax.transData.transform((it[0], it[1])) for it in items]
    rad = [(it[4] if len(it) > 4 else 6) * k + 3 for it in items]          # radio del marcador en pixeles
    puntos = [Bbox.from_extents(px - r, py - r, px + r, py + r) for (px, py), r in zip(pix, rad)]
    puestas = [Bbox.from_extents(*[v for v in (b.x0, b.y0, b.x1, b.y1)]) for b in
               (tx.get_window_extent(rend) for tx in ax.texts)]            # textos ya puestos (anotaciones propias)
    for i in sorted(range(len(items)), key=lambda j: (pix[j][0], pix[j][1])):
        x, y, txt, col = items[i][:4]
        mejor = None
        for r in (rad[i] / k + 4, rad[i] / k + 14, 30, 44, 60, 80, 105, 135, 170, 215):
            for s in range(24):
                a = s * 2 * math.pi / 24
                dx, dy = r * math.cos(a), r * math.sin(a)
                ha = "left" if math.cos(a) > .35 else "right" if math.cos(a) < -.35 else "center"
                va = "bottom" if math.sin(a) > .35 else "top" if math.sin(a) < -.35 else "center"
                an = ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, color=col,
                                 fontsize=fontsize, fontweight="bold", zorder=7,
                                 arrowprops=dict(arrowstyle="-", color=(1, 1, 1, .32), lw=.8, shrinkA=0, shrinkB=rad[i] / k) if r >= 30 else None)
                an.update_positions(rend)
                bb = Text.get_window_extent(an, rend)
                bb = Bbox.from_extents(bb.x0 - 3, bb.y0 - 2, bb.x1 + 3, bb.y1 + 2)
                dentro = bb.x0 >= axbb.x0 + 2 and bb.x1 <= axbb.x1 - 2 and bb.y0 >= axbb.y0 + 2 and bb.y1 <= axbb.y1 - 2
                choques = sum(bb.overlaps(o) for o in puestas) + sum(bb.overlaps(o) for j, o in enumerate(puntos) if j != i)
                puntaje = choques * 1000 + (0 if dentro else 5000) + r
                if mejor is None or puntaje < mejor[0]:
                    if mejor is not None:
                        mejor[1].remove()
                    mejor = (puntaje, an, bb)
                else:
                    an.remove()
                if puntaje < 1000:
                    break
            if mejor[0] < 1000:
                break
        puestas.append(mejor[2])


def _guardar(fig, plots_dir, nombre, lang, ax=None, etiquetas=None):
    fig.tight_layout()
    if etiquetas:
        etiquetar(fig, ax, etiquetas)
    fig.savefig(plots_dir / f"{nombre}_{lang}.png", dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def _daga(d, lbl, plots_dir, lang):
    t = T[lang]
    fig, ax = plt.subplots(figsize=(15, 9.5), facecolor=BG)
    _estilo(ax)
    etiq = []
    for m, v, p, _, g in d:
        ax.scatter(v, p, s=140 + 520 * (p / v) / max(q[2] / q[1] for q in d), c=C_GGUF if g else C_XEIRON,
                   marker="s" if g else "o", edgecolors="white", linewidths=1.4, zorder=5, alpha=.92)
        etiq.append((v, p, lbl(m), C_GGUF if g else C_XEIRON, math.sqrt(140 + 520 * (p / v) / max(q[2] / q[1] for q in d)) / 1.77))
    # Anotacion de dominancia: solo si algun XEIRON tiene menos VRAM y mas PSNR que algun GGUF.
    mejor = None
    for k in (x for x in d if not x[4]):
        for g in (x for x in d if x[4]):
            if k[1] < g[1] and k[2] > g[2]:
                ganancia = (g[1] - k[1]) / g[1] + (k[2] - g[2]) / g[2]
                if mejor is None or ganancia > mejor[0]:
                    mejor = (ganancia, k, g)
    if mejor:
        _, k, g = mejor
        ax.annotate("", xy=(k[1], k[2]), xytext=(g[1], g[2]),
                    arrowprops=dict(arrowstyle="-|>", color=C_GOLD, lw=2.4, connectionstyle="arc3,rad=0.25"))
        ax.text(.015, .985, t["dom"].format(a=lbl(k[0]), b=lbl(g[0])), color=C_GOLD, fontsize=9, fontweight="bold",
                ha="left", va="top", transform=ax.transAxes, bbox=dict(boxstyle="round,pad=.4", fc=BG, ec=C_GOLD), zorder=8)
    ax.set_xlabel(t["vram"], color=MUTED, fontsize=11, fontweight="bold")
    ax.set_ylabel(t["psnr"], color=MUTED, fontsize=11, fontweight="bold")
    ax.margins(x=.12, y=.14)
    _titulo(fig, ax, t["daga_t"], t["daga_s"])
    _guardar(fig, plots_dir, "daga_psnr_vram", lang, ax, etiq)


def _eficiencia(d, lbl, plots_dir, lang):
    t = T[lang]
    d = sorted(d, key=lambda q: q[2] / q[1])
    fig, ax = plt.subplots(figsize=(12, max(4, .55 * len(d) + 1.6)), facecolor=BG)
    _estilo(ax)
    vals = [q[2] / q[1] for q in d]
    ax.barh(range(len(d)), vals, color=[C_GGUF if q[4] else C_XEIRON for q in d], height=.6, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * .01, i, f"{v:.2f}", va="center", color=TXT, fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([lbl(q[0]) for q in d], color=TXT, fontsize=9, fontweight="bold")
    ax.set_xlabel(t["eff_x"], color=MUTED, fontsize=11, fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.12)
    _titulo(fig, ax, t["eff_t"], t["eff_s"])
    _guardar(fig, plots_dir, "eficiencia_psnr_vram", lang)


def _escenarios(d, lbl, plots_dir, lang):
    t = T[lang]
    cortes = sorted({round(q[1], 1) for q in d})
    fig, ax = plt.subplots(figsize=(12, max(4, .6 * len(cortes) + 1.6)), facecolor=BG)
    _estilo(ax)
    for i, c in enumerate(cortes):
        caben = [q for q in d if q[1] <= c + 1e-9]
        if not caben:
            continue
        w = max(caben, key=lambda q: q[2])
        ax.barh(i, w[2], color=C_GGUF if w[4] else C_XEIRON, height=.6, zorder=3)
        ax.text(w[2] + .15, i, f"{lbl(w[0])}  |  {w[2]:.2f} dB  |  {w[1]:.2f} GB", va="center", color=TXT, fontsize=9)
    ax.set_yticks(range(len(cortes)))
    ax.set_yticklabels([f"≥ {c:.1f} GB" for c in cortes], color=TXT, fontsize=9, fontweight="bold")
    ax.set_xlabel(t["esc_x"], color=MUTED, fontsize=11, fontweight="bold")
    ax.set_ylabel(t["esc_y"], color=MUTED, fontsize=11, fontweight="bold")
    ax.set_xlim(0, max(q[2] for q in d) * 1.5)
    _titulo(fig, ax, t["esc_t"], t["esc_s"])
    _guardar(fig, plots_dir, "escenarios_vram", lang)


def _variantes(d, lbl, plots_dir, lang):
    t = T[lang]
    por = {q[0]: q for q in d}
    pares = [(m + "-fusion", m) for m in por if not m.lower().startswith(("baseline", "gguf_")) and m + "-fusion" in por]
    if not pares:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), facecolor=BG)
    x = np.arange(len(pares))
    for ax, idx, yl in ((axes[0], 2, t["psnr"]), (axes[1], 3, t["lat"])):
        _estilo(ax)
        ax.bar(x - .18, [por[a][idx] for a, _ in pares], .34, color=C_XEIRON, label=t["con"], zorder=3)
        ax.bar(x + .18, [por[b][idx] for _, b in pares], .34, color="#7c8aa5", label=t["sin"], zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl(a) for a, _ in pares], color=TXT, fontsize=9, fontweight="bold")
        ax.set_ylabel(yl, color=MUTED, fontsize=10, fontweight="bold")
        ax.legend(facecolor=BG, edgecolor="none", labelcolor=TXT)
        if idx == 2:
            lo = min(min(por[a][2], por[b][2]) for a, b in pares)
            ax.set_ylim(lo - 1, max(max(por[a][2], por[b][2]) for a, b in pares) + .6)
    fig.suptitle(f"{t['var_t']}\n{t['var_s']}", color=TXT, fontsize=13, fontweight="bold")
    _guardar(fig, plots_dir, "variantes_fusion", lang)


def _compromiso(d, lbl, plots_dir, lang):
    t = T[lang]
    fig, ax = plt.subplots(figsize=(15, 9.5), facecolor=BG)
    _estilo(ax)
    etiq = []
    for m, v, p, tm, g in d:
        ax.scatter(tm, p, s=170, c=C_GGUF if g else C_XEIRON, marker="s" if g else "o", edgecolors="white", zorder=5)
        etiq.append((tm, p, lbl(m), TXT))
    fr = sorted([(q[3], q[2]) for q in d if not any(o[3] <= q[3] and o[2] >= q[2] and o is not q for o in d)])
    if len(fr) > 1:
        ax.plot([a for a, _ in fr], [b for _, b in fr], color=C_GOLD, lw=1.6, ls="--", zorder=4, label=t["front"])
        ax.legend(facecolor=BG, edgecolor="none", labelcolor=TXT)
    ax.set_xlabel(t["lat"], color=MUTED, fontsize=11, fontweight="bold")
    ax.set_ylabel(t["psnr"], color=MUTED, fontsize=11, fontweight="bold")
    ax.margins(x=.12, y=.14)
    _titulo(fig, ax, t["cmp_t"], t["cmp_s"])
    _guardar(fig, plots_dir, "compromiso_calidad_velocidad", lang, ax, etiq)


def _corto_gguf(n):
    return n.replace("gguf_", "").replace("krea2_turbo-", "").replace("-fusion", "").upper()


def _velocidad(d, lbl, plots_dir, lang, ms):
    """Dos graficas centradas en la velocidad; todo sale de model_stats (nada escrito a mano)."""
    t = T[lang]
    es_f = lambda n: n.lower().endswith("-fusion")
    puntos = []     # (modelo, bits, tiempo, gguf?, fusion?)
    for m, _v, _p, tm, g in d:
        b = ms.get(m, {}).get("bits_per_weight") or 0
        if b > 0 and tm > 0:
            puntos.append((m, b, tm, g, es_f(m)))
    if len(puntos) < 2:
        return
    # El original solo es referencia valida si corrio residente (si no, su tiempo esta inflado por el offload).
    base_ok = any(ms.get(m, {}).get("time_saved_percent") is not None for m, *_ in puntos)

    # 1) latencia frente a bits por peso
    fig, ax = plt.subplots(figsize=(15, 9.5), facecolor=BG)
    _estilo(ax)
    for gguf, col, mk in ((False, C_XEIRON, "o"), (True, C_GGUF, "s")):
        for fus, ls in ((False, "-"), (True, "--")):
            ps = sorted([(b, tm) for m, b, tm, g, f in puntos if g == gguf and f == fus])
            if not ps:
                continue
            ax.plot([b for b, _ in ps], [tm for _, tm in ps], color=col, lw=2.2, ls=ls, marker=mk, ms=9,
                    markeredgecolor="white", alpha=.95 if not fus else .7, zorder=5,
                    label=f"{t['gguf'] if gguf else t['xeiron']} · {t['con'] if fus else t['sin']}")
    if base_ok:
        for nom, clave, ls in (("bf16", "baseline", "-"), ("bf16f", "baseline-fusion", "--")):
            tb = ms.get(clave, {}).get("avg_time_s", 0.0)
            if tb > 0:
                ax.axhline(tb, color="#ffffff", lw=1.3, ls=ls, alpha=.55, zorder=3)
                ax.text(ax.get_xlim()[1], tb, f" {t[nom]}", color=MUTED, fontsize=9, va="bottom", ha="right")
    etiq = [(b, tm, lbl(m), TXT) for m, b, tm, g, f in puntos if not f]
    ax.set_xlabel(t["lb_x"], color=MUTED, fontsize=11, fontweight="bold")
    ax.set_ylabel(t["lat"], color=MUTED, fontsize=11, fontweight="bold")
    ax.legend(facecolor=BG, edgecolor="none", labelcolor=TXT)
    ax.margins(x=.10, y=.14)
    _titulo(fig, ax, t["lb_t"], t["lb_s"])
    _guardar(fig, plots_dir, "velocidad_vs_bits", lang, ax, etiq)

    # 4) segundos de render por imagen (barras por modelo, con y sin fusion)
    sin_f = sorted([p for p in puntos if not p[4]], key=lambda p: (p[3], p[1]))
    if sin_f:
        fig, ax = plt.subplots(figsize=(max(14, 1.0 * len(sin_f) + 3), 8.6), facecolor=BG)
        _estilo(ax)
        x = np.arange(len(sin_f))
        w = .38
        fmt = lambda v, d=1: (f"{v:.{d}f}".replace(".", ",") if lang == "es" else f"{v:.{d}f}")
        for i, (m, b, tm, g, _f) in enumerate(sin_f):
            col = C_GGUF if g else C_XEIRON
            ax.bar(i - w / 2, tm, w, color=col, edgecolor="white", linewidth=.6, zorder=3)
            txt = fmt(tm, 2)
            ax.text(i - w / 2, tm, txt, color=TXT, fontsize=8.5, ha="center", va="bottom")
            pf = ms.get(m + "-fusion", {}).get("avg_time_s", 0.0)
            if pf > 0:
                ax.bar(i + w / 2, pf, w, color=col, edgecolor="white", linewidth=.6, alpha=.6, hatch="//", zorder=3)
                ftxt = fmt(pf, 2)
                ax.text(i + w / 2, pf, ftxt, color=TXT, fontsize=8.5, ha="center", va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl(p[0]) for p in sin_f], color=TXT, fontsize=8.5, rotation=40, ha="right")
        ax.set_ylabel(t["ip_y"], color=MUTED, fontsize=11, fontweight="bold")
        from matplotlib.patches import Patch
        es = lang == "es"
        ax.legend(handles=[Patch(color=C_XEIRON, label="XEIRON"), Patch(color=C_GGUF, label="GGUF"),
                           Patch(facecolor="none", edgecolor="white", hatch="//", label="barra rayada: con fusión" if es else "hatched bar: fused")],
                  facecolor=BG, edgecolor="none", labelcolor=TXT, loc="upper right")
        ax.margins(y=.18)
        _titulo(fig, ax, t["ip_t"], t["ip_s"])
        _guardar(fig, plots_dir, "segundos_por_imagen", lang)

    # 3) veces mas rapido que el original (solo si el original es referencia valida: corrio residente)
    if base_ok:
        tb, tbf = ms.get("baseline", {}).get("avg_time_s", 0.0), ms.get("baseline-fusion", {}).get("avg_time_s", 0.0)
        mods = sorted([p for p in puntos if not p[4]], key=lambda p: (p[3], p[1]))
        if tb > 0 and mods:
            fig, ax = plt.subplots(figsize=(max(14, 1.0 * len(mods) + 3), 8.6), facecolor=BG)
            _estilo(ax)
            x = np.arange(len(mods))
            w = .38
            colr = lambda r, g: (C_GGUF if g else C_XEIRON) if r >= 1.05 else ("#9ca3af" if r >= .95 else "#6b7280")
            fmt = lambda r: (f"×{r:.2f}".replace(".", ",") if lang == "es" else f"×{r:.2f}")
            for i, (m, b, tm, g, _f) in enumerate(mods):
                r = tb / tm
                ax.bar(i - w / 2, r, w, color=colr(r, g), edgecolor="white", linewidth=.6, zorder=3)
                ax.text(i - w / 2, r, fmt(r), color=TXT, fontsize=8.5, ha="center", va="bottom")
                pf = ms.get(m + "-fusion", {}).get("avg_time_s", 0.0)
                if pf > 0 and tbf > 0:
                    rf = tbf / pf
                    ax.bar(i + w / 2, rf, w, color=colr(rf, g), edgecolor="white", linewidth=.6, alpha=.6, hatch="//", zorder=3)
                    ax.text(i + w / 2, rf, fmt(rf), color=TXT, fontsize=8.5, ha="center", va="bottom")
            ax.axhline(1.0, color="#ffffff", lw=1.2, ls="--", alpha=.6, zorder=2)
            ax.set_xticks(x)
            ax.set_xticklabels([lbl(p[0]) for p in mods], color=TXT, fontsize=8.5, rotation=40, ha="right")
            ax.set_ylabel(t["or_y"], color=MUTED, fontsize=11, fontweight="bold")
            from matplotlib.patches import Patch
            es = lang == "es"
            ax.legend(handles=[Patch(color=C_XEIRON, label="XEIRON " + t["mas_rap"]), Patch(color=C_GGUF, label="GGUF " + t["mas_rap"]),
                               Patch(color="#9ca3af", label=t["emp"]), Patch(color="#6b7280", label=t["mas_len"]),
                               Patch(facecolor="none", edgecolor="white", hatch="//",
                                     label="barra rayada: con fusión (frente al original con fusión)" if es else "hatched bar: fused (vs the fused original)")],
                      facecolor=BG, edgecolor="none", labelcolor=TXT, loc="upper right")
            ax.margins(y=.14)
            _titulo(fig, ax, t["or_t"], t["or_s"])
            _guardar(fig, plots_dir, "aceleracion_vs_original", lang)

    # 2) veces mas rapido que el GGUF mas cercano en bits
    xeiron = sorted([p for p in puntos if not p[3] and not p[4]], key=lambda p: p[1])
    gg = {p[0]: p for p in puntos if p[3] and not p[4]}
    filas = []
    for m, b, tm, _g, _f in xeiron:
        if not gg:
            break
        gn = min(gg, key=lambda k: abs(gg[k][1] - b))
        fila = {"m": m, "g": gn, "db": gg[gn][1] - b, "sin": gg[gn][2] / tm, "con": None}
        pf, gf = ms.get(m + "-fusion", {}), ms.get(gn + "-fusion", {})
        if pf.get("avg_time_s", 0) > 0 and gf.get("avg_time_s", 0) > 0:
            fila["con"] = gf["avg_time_s"] / pf["avg_time_s"]
        filas.append(fila)
    if not filas:
        return
    fig, ax = plt.subplots(figsize=(max(14, 1.25 * len(filas) + 3), 8.6), facecolor=BG)
    _estilo(ax)
    x = np.arange(len(filas))
    w = .38
    colr = lambda r: C_XEIRON if r >= 1.05 else (C_GGUF if r < .95 else "#9ca3af")
    for i, f in enumerate(filas):
        ax.bar(i - w / 2, f["sin"], w, color=colr(f["sin"]), edgecolor="white", linewidth=.6, zorder=3)
        ax.text(i - w / 2, f["sin"], f" ×{f['sin']:.2f}".replace(".", ",") if lang == "es" else f" ×{f['sin']:.2f}",
                color=TXT, fontsize=9, ha="center", va="bottom", rotation=0)
        if f["con"] is not None:
            ax.bar(i + w / 2, f["con"], w, color=colr(f["con"]), edgecolor="white", linewidth=.6, alpha=.6, hatch="//", zorder=3)
            ax.text(i + w / 2, f["con"], f" ×{f['con']:.2f}".replace(".", ",") if lang == "es" else f" ×{f['con']:.2f}",
                    color=TXT, fontsize=9, ha="center", va="bottom")
    ax.axhline(1.0, color="#ffffff", lw=1.2, ls="--", alpha=.6, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl(f['m'])}\n{t['ac_vs']} {_corto_gguf(f['g'])}\n({f['db']:+.1f} bits GGUF)".replace(".", ",") if lang == "es"
                        else f"{lbl(f['m'])}\n{t['ac_vs']} {_corto_gguf(f['g'])}\n({f['db']:+.1f} GGUF bits)" for f in filas],
                       color=TXT, fontsize=8.5)
    ax.set_ylabel(t["ac_y"], color=MUTED, fontsize=11, fontweight="bold")
    from matplotlib.patches import Patch
    es = lang == "es"
    ax.legend(handles=[Patch(color=C_XEIRON, label="XEIRON más rápido (≥ ×1,05)" if es else "XEIRON faster (≥ ×1.05)"),
                       Patch(color="#9ca3af", label=t["emp"]),
                       Patch(color=C_GGUF, label="GGUF más rápido" if es else "GGUF faster"),
                       Patch(facecolor="none", edgecolor="white", hatch="//", label="barra rayada: ambos con fusión" if es else "hatched bar: both fused")],
              facecolor=BG, edgecolor="none", labelcolor=TXT, loc="upper right")
    ax.margins(y=.14)
    _titulo(fig, ax, t["ac_t"], t["ac_s"])
    _guardar(fig, plots_dir, "aceleracion_vs_gguf", lang)


def _distribucion(d, lbl, plots_dir, lang, prompts):
    t = T[lang]
    series = []
    for m, _, _, _, g in d:
        v = []
        for p in prompts or []:
            x = ((p.get("metrics") or {}).get(m) or {}).get("psnr_db")
            if x is not None and 0 < x < 99:
                v.append(float(x))
        if len(v) >= 3:
            series.append((m, v, g))
    if len(series) < 2:
        return
    fig, ax = plt.subplots(figsize=(max(14, .85 * len(series) + 2), 8.2), facecolor=BG)
    _estilo(ax)
    bp = ax.boxplot([s[1] for s in series], positions=range(len(series)), widths=.55, patch_artist=True, showmeans=True,
                    medianprops=dict(color="#ffffff", lw=2), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
                    flierprops=dict(marker="o", markersize=3, markerfacecolor=MUTED, markeredgecolor="none", alpha=.6),
                    meanprops=dict(marker="D", markerfacecolor=C_GOLD, markeredgecolor="none", markersize=6))
    for box, s in zip(bp["boxes"], series):
        box.set_facecolor(C_GGUF if s[2] else C_XEIRON)
        box.set_alpha(.75)
        box.set_edgecolor("white")
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels([lbl(s[0]) for s in series], color=TXT, fontsize=9, fontweight="bold", rotation=40, ha="right")
    ax.set_ylabel(t["dist_y"], color=MUTED, fontsize=11, fontweight="bold")
    _titulo(fig, ax, t["dist_t"], t["dist_s"])
    _guardar(fig, plots_dir, "distribucion_psnr", lang)


def generar(target_dir, models, model_stats, etq, prompts=None):
    plots_dir = target_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    d = _datos(models, model_stats)
    if len(d) < 2:
        return
    for lang in ("es", "en"):
        for f in (_daga, _eficiencia, _escenarios, _variantes, _compromiso):
            try:
                f(d, etq, plots_dir, lang)
            except Exception as e:
                print(f"[ERROR] grafica {f.__name__} ({lang}): {e}")
        try:
            _velocidad(d, etq, plots_dir, lang, model_stats)
        except Exception as e:
            print(f"[ERROR] grafica _velocidad ({lang}): {e}")
        try:
            _distribucion(d, etq, plots_dir, lang, prompts)
        except Exception as e:
            print(f"[ERROR] grafica _distribucion ({lang}): {e}")
