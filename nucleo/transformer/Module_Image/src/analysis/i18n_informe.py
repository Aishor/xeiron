# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Selector de idioma ES/EN del informe HTML (cadenas planas, sin llaves de f-string).

Traduce en el navegador: recorre los nodos de texto, busca cada texto exacto en un
diccionario ES->EN y aplica reglas con regex para los textos con cifras. Los PNG de
plots_estilo se intercambian con data-es / data-en. La eleccion se recuerda en localStorage.
Lo que no esta en el diccionario se queda en espanol (no se rompe nada).
"""

BOTON_HTML = """
        <div id="langSwitch" style="margin-left: auto; display: flex; gap: 0.4rem; align-items: center;">
            <button type="button" class="lang-btn" data-lang="es" title="Español" aria-label="Español" onclick="setLang('es')">
                <svg width="26" height="18" viewBox="0 0 26 18"><rect width="26" height="18" rx="2" fill="#c60b1e"/><rect y="4.5" width="26" height="9" fill="#ffc400"/></svg>
                <span>ES</span></button>
            <button type="button" class="lang-btn" data-lang="en" title="English" aria-label="English" onclick="setLang('en')">
                <svg width="26" height="18" viewBox="0 0 26 18"><rect width="26" height="18" rx="2" fill="#012169"/>
                <path d="M0 0L26 18M26 0L0 18" stroke="#fff" stroke-width="3.6"/><path d="M0 0L26 18M26 0L0 18" stroke="#c8102e" stroke-width="1.6"/>
                <path d="M13 0V18M0 9H26" stroke="#fff" stroke-width="6"/><path d="M13 0V18M0 9H26" stroke="#c8102e" stroke-width="3.4"/></svg>
                <span>EN</span></button>
        </div>
"""

ESTILO_CSS = """
        .lang-btn { display: inline-flex; align-items: center; gap: 0.35rem; background: transparent; color: var(--text-muted);
            border: 1px solid var(--border); border-radius: 8px; padding: 0.3rem 0.55rem; cursor: pointer; font-size: 0.8rem; font-weight: 700; }
        .lang-btn:hover { background: rgba(255,255,255,0.06); color: #fff; }
        .lang-btn.active { border-color: var(--neon-blue); color: var(--neon-blue); background: rgba(0,242,254,0.1); }
"""

SCRIPT_JS = r"""
(function () {
  var DIC = {
    "Informe de evaluación": "Evaluation report",
    "📊 Resumen y Métricas": "📊 Summary & Metrics",
    "🖼️ Imágenes": "🖼️ Images", "ℹ️ Qué es XEIRON": "ℹ️ What is XEIRON",
    "⚖️ Evaluación de modelos de generación de imagen comprimidos frente al original": "⚖️ Evaluation of compressed image-generation models against the original",
    "Ordenador:": "Computer:", "Modelo:": "Model:", "Modelos Evaluados": "Models evaluated",
    "No medible": "Not measurable", "Prompts": "Prompts",
    "Los mismos para todos los modelos": "The same for every model",
    "Fuente de los GGUF de comparación": "Source of the comparison GGUFs",
    "origen no registrado": "source not recorded",
    "⏱️ En qué gasta el tiempo la tarjeta gráfica": "⏱️ Where the GPU spends its time",
    "Tiempo de la tarjeta gráfica por imagen, separado por tipo de operación y obtenido de las trazas de ejecución de cada modelo.":
      "GPU time per image, split by type of operation and taken from each model's execution traces.",
    "Atención": "Attention", ": la parte del modelo que relaciona unas zonas de la imagen con otras.": ": the part of the model that relates image regions to each other.",
    "Cuantización/GEMM": "Quantization/GEMM", ": multiplicaciones de matrices y descompresión de los pesos.": ": matrix multiplications and weight decompression.",
    "Otros kernels": "Other kernels", ": el resto de operaciones.": ": all other operations.",
    "Sobrecarga de lanzamiento": "Launch overhead",
    ": tiempo perdido en ordenar a la tarjeta cada operación. Más corto es mejor. Pasa el ratón por una barra para ver el desglose.":
      ": time lost telling the GPU to run each operation. Shorter is better. Hover a bar to see the breakdown.",
    "Frontera de Pareto: Fidelidad vs VRAM": "Pareto frontier: fidelity vs VRAM",
    "Latencia Promedio de Inferencia": "Mean inference latency",
    "Huella de VRAM Peak por Modelo": "Peak VRAM footprint per model",
    "Tasa-distorsión: SQNR del peso vs bits por peso": "Rate-distortion: weight SQNR vs bits per weight",
    "Decaimiento Espectral SVD por Bloque": "SVD spectral decay per block",
    "📊 Todos los datos, modelo a modelo": "📊 All the data, model by model",
    "Comparativa de rendimiento y fidelidad de cada modelo frente al original.": "Performance and fidelity of each model compared with the original.",
    "Modelo": "Model", "Peso (Disco)": "Weight (disk)", "Huella VRAM (Estática)": "VRAM footprint (static)",
    "Ahorro VRAM": "VRAM saved", "Tiempo Inferencia (Avg)": "Inference time (avg)", "Aceleración": "Speed-up",
    "SSIM Inferencia (Avg)": "SSIM (avg)", "Latente SQNR (Avg)": "Latent SQNR (avg)", "Latente Coseno (Avg)": "Latent cosine (avg)",
    "Diferencia Píxel (Avg)": "Pixel difference (avg)", "Corr Histograma (Avg)": "Histogram corr. (avg)",
    "Pérdida FFT (Avg)": "FFT loss (avg)", "Original": "Original", "Infinito (Base)": "Infinite (base)",
    "🖼️ Imágenes generadas, prompt a prompt": "🖼️ Generated images, prompt by prompt",
    "Pasa el cursor sobre una imagen para ampliarla (×1,4). Pulsa en una imagen comprimida para compararla con la del original deslizando. Pulsa en el texto de un prompt para verlo completo. Los modos de visualización muestran dónde difiere cada imagen de la del original.":
      "Hover an image to enlarge it (×1.4). Click a compressed image to compare it with the original by sliding. Click a prompt's text to read it in full. The view modes show where each image differs from the original.",
    "Modelos Comparados:": "Models compared:", "Modo Visualización:": "View mode:",
    "Render Original": "Original render", "Diferencia Píxeles (Heatmap)": "Pixel difference (heatmap)",
    "Diferencia Histograma (Color)": "Histogram difference (colour)", "Bordes (Sobel)": "Edges (Sobel)", "Frecuencia (FFT)": "Frequency (FFT)",
    "Render Original:": "Original render:",
    "Muestra la imagen generada por el modelo de forma directa. Sirve para evaluar estéticamente la composición general, colores y detalles que percibe el ojo humano.":
      "Shows the model's image as generated. Useful to judge composition, colours and details as the human eye sees them.",
    "Comparativa": "Comparison", "Render": "Render", "Histograma": "Histogram",
    "🖱️ Rueda: Zoom (12x)": "🖱️ Wheel: Zoom (12x)", "🖱️ Doble Clic: Reset Zoom": "🖱️ Double click: reset zoom",
    "↔️ Flechas: Anterior/Siguiente": "↔️ Arrows: previous/next", "⌨️ 1-5: Cambiar Modo": "⌨️ 1-5: switch mode", "⌨️ Esc: Cerrar": "⌨️ Esc: close"
  };
  /*EXTRA_DIC*/
  var RULES = [
    [/^ el modelo original sin comprimir ocupa ([\d,.]+) GB\. Todas las métricas de parecido comparan cada imagen con la que genera ese original; miden cuánto se parecen a él, no si la imagen es bonita\.$/,
      " the uncompressed original model takes $1 GB. All similarity metrics compare each image with the one that original generates; they measure how much they resemble it, not whether the image is pretty."],
    [/^(XEIRON|GGUF|Original)( \S+)? frente a (XEIRON|GGUF|Original)( \S+)?$/, "$1$2 vs $3$4"],
    [/^ \(el GGUF más cercano en bits\): ([\d,.]+) bits (menos|más) por peso y ([\d,.]+) dB de PSNR (más|menos)\.$/,
      function (m, a, b, c, d) { return " (the closest GGUF in bits): " + a + " bits " + (b === "menos" ? "fewer" : "more") + " per weight and " + c + " dB of PSNR " + (d === "más" ? "higher" : "lower") + "."; }],
    [/^2\.º: (.+)$/, "2nd: $1"],
    [/^Lote de evaluación: Lote (\S+) \| (\d+) prompts \| (\d+) modelos$/, "Evaluation batch: Batch $1 | $2 prompts | $3 models"],
    [/^Original \+ (\d+) versiones comprimidas$/, "Original + $1 compressed versions"],
    [/^Ahorro de VRAM · (.+)$/, "VRAM saved · $1"],
    [/^Tiempo ahorrado · (.+)$/, "Time saved · $1"],
    [/^El original no cabe en 16 GB y corrió con offload, así que su VRAM no es comparable[.,] VRAM pico de (.+): ([\d,.]+) GB$/,
      "The original does not fit in 16 GB and ran with offload, so its VRAM is not comparable. Peak VRAM of $1: $2 GB"],
    [/^El original corrió con offload \(artificialmente lento\), así que su tiempo no es comparable[.,] (.+): ([\d,.]+) s por imagen$/,
      "The original ran with offload (artificially slow), so its time is not comparable. $1: $2 s per image"]
  ];
  function tr(es) {
    var k = es.replace(/\s+/g, " ").trim();
    if (!k) return null;
    if (DIC.hasOwnProperty(k)) return DIC[k];
    for (var i = 0; i < RULES.length; i++) if (RULES[i][0].test(k)) return k.replace(RULES[i][0], RULES[i][1]);
    return null;
  }
  var langActual = "es";
  function nodoEn(n) {
    if (n.__es === undefined) n.__es = n.nodeValue;
    var t = tr(n.__es);
    if (t !== null) { var m = n.__es.match(/^(\s*)[\s\S]*?(\s*)$/); n.nodeValue = m[1] + t + m[2]; }
  }
  // Textos que el panel de vistas añade con JS (tooltips, botones): se traducen al aparecer.
  new MutationObserver(function (muts) {
    if (langActual !== "en") return;
    muts.forEach(function (mu) {
      mu.addedNodes.forEach(function (nd) {
        if (nd.nodeType === 3) nodoEn(nd);
        else if (nd.nodeType === 1) {
          var w = document.createTreeWalker(nd, NodeFilter.SHOW_TEXT), x;
          while ((x = w.nextNode())) if (x.parentNode.nodeName !== "SCRIPT" && x.parentNode.nodeName !== "STYLE") nodoEn(x);
        }
      });
    });
  }).observe(document.documentElement, { childList: true, subtree: true });
  function textNodes() {
    var w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) {
        var p = n.parentNode && n.parentNode.nodeName;
        return (p === "SCRIPT" || p === "STYLE") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT;
      } });
    var a = [], n; while ((n = w.nextNode())) a.push(n); return a;
  }
  window.setLang = function (lang) {
    langActual = lang;
    try { localStorage.setItem("informeLang", lang); } catch (e) {}
    document.documentElement.lang = lang;
    textNodes().forEach(function (n) {
      if (n.__es === undefined) n.__es = n.nodeValue;
      if (lang === "es") { n.nodeValue = n.__es; return; }
      var t = tr(n.__es);
      if (t !== null) { var m = n.__es.match(/^(\s*)[\s\S]*?(\s*)$/); n.nodeValue = m[1] + t + m[2]; }
    });
    document.querySelectorAll("[data-es][data-en]").forEach(function (el) {
      if (el.tagName === "IMG") el.src = el.getAttribute("data-" + lang);
      else el.textContent = el.getAttribute("data-" + lang);
    });
    document.querySelectorAll("[data-html-es]").forEach(function (el) { el.innerHTML = el.getAttribute("data-html-" + lang); });
    document.querySelectorAll(".lang-btn").forEach(function (b) { b.classList.toggle("active", b.dataset.lang === lang); });
  };
  var inicial = "es";
  try { inicial = localStorage.getItem("informeLang") || (/^en/i.test(navigator.language) ? "en" : "es"); } catch (e) {}
  window.addEventListener("DOMContentLoaded", function () { window.setLang(inicial); });
})();
"""


def script_completo():
    import i18n_vistas
    return SCRIPT_JS.replace("/*EXTRA_DIC*/", i18n_vistas.js())
