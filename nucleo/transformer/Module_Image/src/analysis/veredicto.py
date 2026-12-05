# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Panel «Veredicto del lote»: cada variante XEIRON frente al GGUF más cercano en bits.

Se calcula solo con las cifras medidas del lote; no hay frases de victoria fijas. Dentro de 0,5 dB de PSNR
se declara empate técnico, porque con pocos prompts esa diferencia puede ser ruido. Cada frase lleva
data-es / data-en y la cambia el selector de idioma.
"""
import html as _h

UMBRAL_EMPATE_DB = 0.5


def _ok(s):
    return (not s.get("no_ejecutado")) and s.get("avg_vram_gb", 0) > 0 and 0 < s.get("avg_psnr_db", 0) < 99


def _pct(a, b):
    return (a - b) / b * 100.0 if b else 0.0


def _fmt(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def generar(models, ms, etq):
    kh = [m for m in models if not m.lower().startswith(("baseline", "gguf_")) and not m.lower().endswith("-fusion") and _ok(ms.get(m, {}))]
    gg = [m for m in models if m.lower().startswith("gguf_") and _ok(ms.get(m, {}))]
    if not kh or not gg:
        return ""
    filas = ""
    for k in kh:
        sk = ms[k]

        def dist(g):
            bk, bg = sk.get("bits_per_weight") or 0, ms[g].get("bits_per_weight") or 0
            return abs(bk - bg) if bk and bg else abs(sk["avg_vram_gb"] - ms[g]["avg_vram_gb"])
        g = min(gg, key=dist)
        sg = ms[g]
        dp = sk["avg_psnr_db"] - sg["avg_psnr_db"]
        dv = _pct(sk["avg_vram_gb"], sg["avg_vram_gb"])
        dt = _pct(sk.get("avg_time_s", 0), sg.get("avg_time_s", 0)) if sk.get("avg_time_s") and sg.get("avg_time_s") else None
        if abs(dp) < UMBRAL_EMPATE_DB:
            fid_es, fid_en, col = f"fidelidad en empate técnico ({'+' if dp >= 0 else '−'}{_fmt(abs(dp), 2)} dB)", \
                f"fidelity is a technical tie ({'+' if dp >= 0 else '−'}{_fmt(abs(dp), 2).replace(',', '.')} dB)", "#fbbf24"
        elif dp > 0:
            fid_es, fid_en, col = f"{_fmt(dp, 2)} dB más de fidelidad", f"{_fmt(dp, 2).replace(',', '.')} dB higher fidelity", "#34d399"
        else:
            fid_es, fid_en, col = f"{_fmt(-dp, 2)} dB menos de fidelidad", f"{_fmt(-dp, 2).replace(',', '.')} dB lower fidelity", "#f87171"
        vr_es = f"VRAM {_fmt(abs(dv))} % {'menos' if dv < 0 else 'más'}"
        vr_en = f"VRAM {_fmt(abs(dv)).replace(',', '.')}% {'lower' if dv < 0 else 'higher'}"
        if dt is None:
            tm_es = tm_en = ""
        else:
            tm_es = f", tiempo {_fmt(abs(dt))} % {'menos' if dt < 0 else 'más'}"
            tm_en = f", time {_fmt(abs(dt)).replace(',', '.')}% {'lower' if dt < 0 else 'higher'}"
        a, b = _h.escape(etq(k)), _h.escape(etq(g))
        es = f"<b>{a}</b> frente a <b>{b}</b> (el GGUF más cercano en bits): {fid_es}, {vr_es}{tm_es}."
        en = f"<b>{a}</b> vs <b>{b}</b> (closest GGUF in bits): {fid_en}, {vr_en}{tm_en}."
        filas += (f'<div class="vd-fila" style="border-left: 3px solid {col}; padding: 0.35rem 0.8rem; margin: 0.4rem 0;" '
                  f'data-html-es="{_h.escape(es, quote=True)}" data-html-en="{_h.escape(en, quote=True)}">{es}</div>')
    return (
        '<div class="glass-panel" style="padding: 1rem 1.5rem; margin-top: 1rem; font-size: 0.9rem; color: var(--text-muted);">'
        '<strong style="color: var(--text-main);" data-es="Veredicto del lote" data-en="Batch verdict">Veredicto del lote</strong>'
        f'<div style="font-size: 0.8rem; margin: 0.2rem 0 0.4rem;" data-es="Cada variante XEIRON frente al GGUF más cercano en bits. '
        f'Menos de {_fmt(UMBRAL_EMPATE_DB)} dB de diferencia se considera empate técnico: con pocos prompts puede ser ruido." '
        f'data-en="Each XEIRON variant against the closest GGUF in bits. A difference under {UMBRAL_EMPATE_DB} dB counts as a technical tie: with few prompts it may be noise.">'
        f'Cada variante XEIRON frente al GGUF más cercano en bits. Menos de {_fmt(UMBRAL_EMPATE_DB)} dB de diferencia se considera empate técnico: con pocos prompts puede ser ruido.</div>'
        f'{filas}</div>')
