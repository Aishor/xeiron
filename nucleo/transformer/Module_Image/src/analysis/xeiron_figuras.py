# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Esquemas explicativos para la pestaña «Qué es XEIRON». Son dibujos ilustrativos, NO datos medidos."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BG, PANEL, TXT, MUTED = "#0b0f19", "#111625", "#f3f4f6", "#9ca3af"
CY, PK, GD = "#00e5ff", "#ff4569", "#ffd400"


def _toroide(d):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=BG, gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_aspect("equal")
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-2.4, 2.4)
    for r in (0.8, 1.6):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, ec=MUTED, lw=1, ls="--"))
    rng = np.random.default_rng(3)
    th = rng.uniform(0, 2 * np.pi, 60)
    rr = rng.uniform(0.35, 2.0, 60)
    ax.scatter(rr * np.cos(th), rr * np.sin(th), s=16, c=CY, alpha=.75, zorder=3)
    p = (1.5 * np.cos(0.9), 1.5 * np.sin(0.9))
    ax.scatter(*p, s=110, c=GD, zorder=5, edgecolors="white")
    ax.plot([0, p[0]], [0, p[1]], color=GD, lw=1.4)
    ax.annotate("", xy=(0.55, 0), xytext=(0.55 * np.cos(0.9), 0.55 * np.sin(0.9)),
                arrowprops=dict(arrowstyle="<->", color=PK, connectionstyle="arc3,rad=-0.4"))
    ax.text(0.78, 0.18, "ángulo", color=PK, fontsize=10, fontweight="bold")
    ax.text(p[0] + .1, p[1] + .12, "distancia", color=GD, fontsize=10, fontweight="bold")
    ax.set_title("Cada peso es un punto: ángulo + distancia", color=TXT, fontsize=12, fontweight="bold")
    ax = axes[1]
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color((1, 1, 1, .08))
    x = np.arange(0, 16)
    ax.bar(x - .2, [16] * 16, .4, color="#7c8aa5", label="número decimal completo (bf16: 16 bits)")
    ax.bar(x + .2, [4] * 16, .4, color=CY, label="ángulo + distancia (p. ej. 4 bits)")
    ax.set_xticks([])
    ax.set_ylabel("bits por peso (ilustrativo)", color=MUTED)
    ax.tick_params(colors=MUTED)
    ax.set_ylim(0, 19)
    ax.legend(facecolor=BG, edgecolor="none", labelcolor=TXT, fontsize=9, loc="upper right")
    ax.set_title("Mismo peso, menos bits", color=TXT, fontsize=12, fontweight="bold")
    for a in axes:
        a.title.set_color(TXT)
    fig.text(.5, .01, "Esquema ilustrativo, no son datos medidos.", ha="center", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(d / "xeiron_toroide.png", dpi=150, facecolor=BG)
    plt.close(fig)


def _zonas(d):
    fig, ax = plt.subplots(figsize=(12, 3.8), facecolor=BG)
    ax.set_facecolor(PANEL)
    zonas = ["capas de\nentrada", "atención", "capas\nmedias", "atención", "capas\nmedias", "salida"]
    sens = [.9, .55, .3, .6, .25, .95]
    bits = [8, 6, 4, 6, 3, 8]
    ax.bar(range(6), bits, color=[PK if b >= 6 else CY for b in bits], width=.6, zorder=3)
    for i, (b, s) in enumerate(zip(bits, sens)):
        ax.text(i, b + .25, f"{b} bits", ha="center", color=TXT, fontsize=10, fontweight="bold")
    ax.set_xticks(range(6))
    ax.set_xticklabels(zonas, color=TXT, fontsize=9)
    ax.set_ylim(0, 10.5)
    ax.set_ylabel("bits asignados", color=MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(True, axis="y", ls="--", alpha=.08)
    ax.set_title("Más bits donde duele: las zonas sensibles reciben más", color=TXT, fontsize=12, fontweight="bold")
    fig.text(.5, .01, "Esquema ilustrativo del principio; los repartos reales dependen de cada modelo y no se muestran aquí.",
             ha="center", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(d / "xeiron_zonas.png", dpi=150, facecolor=BG)
    plt.close(fig)


def _flujo(d):
    fig, ax = plt.subplots(figsize=(12, 3.4), facecolor=BG)
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.4)
    cajas = [("Prompts\n(los mismos)", MUTED), ("Original", "#7c8aa5"), ("XEIRON\n4 / 6 / 8 bits", CY), ("GGUF\nequivalentes", PK),
             ("Comparar con\nel original", GD)]
    xs = [.3, 2.7, 5.1, 7.5, 9.9]
    for (t, c), x in zip(cajas, xs):
        ax.add_patch(FancyBboxPatch((x, 1.0), 1.9, 1.3, boxstyle="round,pad=.05", fc=PANEL, ec=c, lw=2))
        ax.text(x + .95, 1.65, t, ha="center", va="center", color=TXT, fontsize=10, fontweight="bold")
    for a, b in zip(xs[:-1], xs[1:]):
        ax.add_patch(FancyArrowPatch((a + 1.95, 1.65), (b - .05, 1.65), arrowstyle="-|>", color=MUTED, mutation_scale=14))
    ax.text(6, .45, "PSNR · SSIM · LPIPS · FID  +  VRAM pico · tiempo · tamaño", ha="center", color=TXT, fontsize=10)
    ax.set_title("Cómo funciona el tribunal", color=TXT, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(d / "xeiron_flujo.png", dpi=150, facecolor=BG)
    plt.close(fig)


def generar(target_dir):
    d = target_dir / "plots"
    d.mkdir(parents=True, exist_ok=True)
    for f in (_flujo,):
        try:
            f(d)
        except Exception as e:
            print(f"[ERROR] figura {f.__name__}: {e}")
