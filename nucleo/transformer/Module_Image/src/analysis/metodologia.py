# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Sección «Metodología y reproducibilidad» del informe, con los datos reales del lote.

Los parámetros salen de telemetry_stats.json (metadata.render_flags): nada de esto se escribe a mano,
salvo el hardware, que es el de la máquina del autor y se recibe como argumento.
"""
import html as _h


def _v(x, vacio="—"):
    return vacio if x in (None, "") else _h.escape(str(x))


def _tipo(m):
    low = m.lower()
    fus = ", con fusión de kernels" if low.endswith("-fusion") else ""
    if low.startswith("baseline"):
        return "Original sin comprimir" + fus
    if low.startswith("gguf_"):
        return "GGUF (referencia de comparación)" + fus
    return "XEIRON" + fus


def generar(meta, hardware, nombre_modelo, models, ms, etq, n_prompts, fuentes_html, base_valido):
    rf = (meta or {}).get("render_flags", {}) or {}
    res = f"{rf.get('width')}×{rf.get('height')}" if rf.get("width") and rf.get("height") else "—"
    flags = []
    if rf.get("cpu_offload"):
        flags.append("offload a CPU")
    if rf.get("low_vram"):
        flags.append("modo poca VRAM")
    if rf.get("skip_vae"):
        flags.append("sin decodificar con VAE en la medición")
    filas_cfg = [
        ("Modelo", _v(nombre_modelo)), ("Resolución", res), ("Pasos de difusión", _v(rf.get("steps"))),
        ("Guía (CFG)", _v(rf.get("cfg"))), ("Semilla", _v(rf.get("seed"))), ("Prompts del lote", str(n_prompts)),
        ("Modelos comparados", str(len(models))), ("Motor", _v((meta or {}).get("engine_version"))),
        ("Fecha de la sesión", _v(str((meta or {}).get("session_time", ""))[:10])),
        ("Equipo", _v(hardware)), ("Opciones de ejecución", ", ".join(flags) if flags else "ninguna especial"),
    ]
    cfg = "".join(f'<tr><td style="padding:4px 14px 4px 0;color:var(--text-muted);">{k}</td><td style="padding:4px 0;">{v}</td></tr>'
                  for k, v in filas_cfg)
    filas_m = ""
    for m in models:
        s = ms.get(m, {})
        if s.get("no_ejecutado"):
            continue
        gb = s.get("size_gb")
        bpw = s.get("bits_per_weight")
        filas_m += (f'<tr><td style="padding:4px 14px 4px 0;">{_h.escape(etq(m))}</td><td style="padding:4px 14px 4px 0;color:var(--text-muted);">{_tipo(m)}</td>'
                    f'<td style="padding:4px 14px 4px 0;text-align:right;">{f"{gb:.2f}".replace(".", ",") if gb else "—"}</td>'
                    f'<td style="padding:4px 0;text-align:right;">{f"{bpw:.2f}".replace(".", ",") if bpw else "—"}</td></tr>')
    aviso_base = ("" if base_valido else
                  '<p style="color: var(--neon-orange);">El original de este lote corrió con offload a la memoria del sistema porque no cabe en la VRAM. '
                  'Su VRAM y su tiempo no son comparables y por eso no se calculan ahorros frente a él.</p>')
    return f"""
        <h2 style="font-family: 'Outfit', 'Segoe UI', system-ui, sans-serif; margin: 1.8rem 0 0.4rem;">🔬 Metodología y reproducibilidad</h2>
        <p style="color: var(--text-muted); font-size: 0.9rem;">Cómo se obtuvieron las cifras de este informe, con los parámetros reales de este lote.</p>
        <table style="font-size: 0.9rem; border-collapse: collapse; margin: 0.4rem 0 1rem;">{cfg}</table>
        <p><strong>Procedimiento.</strong> Cada modelo genera las mismas imágenes con la misma semilla y los mismos prompts. Cada imagen se compara con la del modelo original
        (PSNR, SSIM, LPIPS, histograma, diferencia de píxel, FFT y, sobre el conjunto, FID). Además se mide la VRAM pico, el tiempo por imagen y el tamaño del fichero.
        Los ahorros se calculan frente al original cuando este corrió residente en la tarjeta.</p>
        {aviso_base}
        <div style="overflow-x:auto;"><table style="font-size: 0.88rem; border-collapse: collapse; min-width: 520px;">
            <thead><tr style="color:var(--text-muted);text-align:left;"><th style="padding:4px 14px 4px 0;">Modelo</th><th style="padding:4px 14px 4px 0;">Tipo</th>
            <th style="padding:4px 14px 4px 0;text-align:right;">Peso en disco (GB)</th><th style="padding:4px 0;text-align:right;">Bits por peso</th></tr></thead>
            <tbody>{filas_m}</tbody></table></div>
        {fuentes_html}
        <p style="margin-top: 1rem;"><strong>Límites conocidos.</strong> Una sola semilla por prompt y una sola máquina. Las métricas de parecido miden cuánto se desvía cada imagen
        del original, no su calidad estética. El FID con pocas imágenes es ruidoso. Los GGUF proceden de terceros y sus fuentes están enlazadas arriba; no se han requantizado
        para este informe. Los tiempos dependen del estado del equipo durante la ejecución.</p>
"""
