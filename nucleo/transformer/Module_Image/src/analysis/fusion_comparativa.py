# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Comparativa CON fusion / SIN fusion del informe (post-proceso del HTML, como informe_extras).

La fusion es una optimizacion de kernel PROPIA de XEIRON (nucleo/transformer/fusion_z_image.py): agrupa en
kernels Triton las operaciones pequenas de cada bloque del transformer. Acelera a TODO el transformer, sea cual
sea el tipo de peso, y cambia el orden de redondeo (no es bit-identica). Por eso el tribunal mide cada modelo dos
veces: la carpeta sin sufijo es SIN fusion y la carpeta `<modelo>-fusion` es CON fusion.

Que anade al informe (solo si el lote trae parejas <modelo> / <modelo>-fusion; si no, no toca nada):
  - un panel que EXPLICA la fusion (que es, que agrupa, por que cambia el redondeo, por que se mide dos veces);
  - tabla de parejas: tiempo, aceleracion, VRAM, calidad contra el baseline original y ruido de la fusion;
  - graficos: tiempo, aceleracion, VRAM, calidad con/sin fusion, ruido de la fusion frente al error del codec y
    distribucion por prompt de la diferencia de PSNR.

Todo sale de las medidas del lote. La unica medida nueva es la comparacion pixel a pixel de cada imagen con su
pareja (PSNR/SSIM entre <modelo> y <modelo>-fusion), calculada con cv2/skimage y guardada en
fusion_pares_cache.json dentro del lote.
"""
import json
import re
import sys
from pathlib import Path

MARCA = "fusion-comparativa"
SUF = "-fusion"
# PSNR entre una imagen y su pareja por debajo del cual se considera que la fusion llevo a OTRA imagen (orientativo)
UMBRAL_DISTINTA_DB = 20.0


# ----------------------------------------------------------------------------------------------------------
# datos
# ----------------------------------------------------------------------------------------------------------
def _num(v):
    try:
        v = float(v)
    except Exception:
        return None
    return None if v != v else v


def encontrar_pares(modelos):
    """[(sin_fusion, con_fusion)] para los modelos que existen en las dos versiones."""
    nombres = set(modelos)
    def orden(n):   # baseline arriba, luego XEIRON, luego GGUF
        return (0 if n.startswith("baseline") else (2 if n.startswith("gguf") else 1), n.lower())
    return [(n, n + SUF) for n in sorted(nombres, key=orden) if not n.endswith(SUF) and (n + SUF) in nombres]


def _imagen(target_dir, modelo, pid):
    return next(iter(sorted((target_dir / modelo).glob(f"prompt_{pid:03d}_*{modelo}.png"))), None)


def _metricas_imagen(a, b):
    import cv2
    import numpy as np
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    ia, ib = cv2.imread(str(a)), cv2.imread(str(b))
    if ia is None or ib is None:
        return None
    if ia.shape != ib.shape:
        ib = cv2.resize(ib, (ia.shape[1], ia.shape[0]))
    p = float(psnr(ia, ib))
    if not np.isfinite(p):
        p = 99.99
    s = float(ssim(cv2.resize(ia, (256, 256)), cv2.resize(ib, (256, 256)), channel_axis=2))
    return round(p, 3), round(s, 5)


def metricas_pareja(target_dir, pares, ids, workers=4):
    """PSNR/SSIM entre cada imagen y su pareja con fusion. Cache en el lote; solo calcula lo que falta."""
    from concurrent.futures import ThreadPoolExecutor
    cache_path = target_dir / "fusion_pares_cache.json"
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        cache = {}
    trabajos = []
    for a, b in pares:
        for pid in ids:
            clave = f"{a}|{pid}"
            if clave in cache:
                continue
            ia, ib = _imagen(target_dir, a, pid), _imagen(target_dir, b, pid)
            if ia and ib:
                trabajos.append((clave, ia, ib))
    if trabajos:
        print(f"[INFO] Fusion: comparando {len(trabajos)} parejas de imagenes (con/sin fusion)...")
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for (clave, _, _), r in zip(trabajos, ex.map(lambda t: _metricas_imagen(t[1], t[2]), trabajos)):
                if r:
                    cache[clave] = list(r)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return cache


def _mapa_calor(a, b, destino, ancho=384, escala=32.0):
    """Mapa de calor de |A-B| (media de canales sobre 255, satura en `escala`), JPEG pequeno. Idempotente."""
    import cv2
    import numpy as np
    if destino.exists():
        return True
    ia, ib = cv2.imread(str(a)), cv2.imread(str(b))
    if ia is None or ib is None:
        return False
    if ia.shape != ib.shape:
        ib = cv2.resize(ib, (ia.shape[1], ia.shape[0]))
    d = np.abs(ia.astype(np.float32) - ib.astype(np.float32)).mean(axis=2)
    g = np.clip(d / escala * 255.0, 0, 255).astype(np.uint8)
    h = max(1, round(g.shape[0] * ancho / g.shape[1]))
    g = cv2.resize(g, (ancho, h), interpolation=cv2.INTER_AREA)
    c = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
    destino.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(destino), c, [cv2.IMWRITE_JPEG_QUALITY, 75]))


def mapas_pareja(target_dir, pares, ids, workers=4):
    """Escribe diff_fusion/<modelo>/<id>.jpg para cada pareja (solo lo que falta) y devuelve {modelo: {id: ruta}}."""
    from concurrent.futures import ThreadPoolExecutor
    trabajos = []
    for a, b in pares:
        for pid in ids:
            ia, ib = _imagen(target_dir, a, pid), _imagen(target_dir, b, pid)
            if ia and ib:
                trabajos.append((a, pid, ia, ib, target_dir / "diff_fusion" / a / f"{pid:03d}.jpg"))
    nuevos = sum(1 for t in trabajos if not t[4].exists())
    if nuevos:
        print(f"[INFO] Fusion: generando {nuevos} mapas de calor (con/sin fusion)...")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        ok = list(ex.map(lambda t: _mapa_calor(t[2], t[3], t[4]), trabajos))
    out = {}
    for t, good in zip(trabajos, ok):
        if good:
            out.setdefault(t[0], {})[str(t[1])] = f"diff_fusion/{t[0]}/{t[1]:03d}.jpg"
    return out


def _stats(m):
    s = {
        "t": _num(m.get("avg_time_s")), "v": _num(m.get("avg_vram_gb")), "vs": _num(m.get("avg_vram_suelo")),
        "p": _num(m.get("avg_psnr_db")), "s": _num(m.get("avg_ssim")), "l": _num(m.get("avg_lpips")),
        "f": _num(m.get("fid_score")),
    }
    for k in ("t", "v", "vs"):
        if s[k] is not None and s[k] <= 0:
            s[k] = None
    if s["p"] is not None and s["p"] >= 99.9:
        s["p"] = s["s"] = s["l"] = s["f"] = None          # relleno de la fila baseline (contra si mismo)
    if s["f"] is not None and (s["f"] <= 0 or s["f"] >= 999):
        s["f"] = None
    return s


def construir_datos(report_data, target_dir, etq, calcular_pixeles=True, workers=4):
    modelos = {n: m for n, m in report_data.get("models", {}).items() if not m.get("no_ejecutado")}
    pares = encontrar_pares(modelos)
    if not pares:
        return None
    prompts = report_data.get("prompts", [])
    ids = [int(p["id"]) for p in prompts if p.get("id") is not None]
    cache = metricas_pareja(target_dir, pares, ids, workers) if (calcular_pixeles and target_dir) else {}
    filas = []
    for a, b in pares:
        pp_pareja = [cache[f"{a}|{pid}"] for pid in ids if f"{a}|{pid}" in cache]
        dif = []                    # por prompt: PSNR contra el baseline CON fusion menos SIN fusion
        for p in prompts:
            ma, mb = (p.get("metrics") or {}).get(a), (p.get("metrics") or {}).get(b)
            if not ma or not mb or a == "baseline":
                continue
            pa, pb = _num(ma.get("psnr_db")), _num(mb.get("psnr_db"))
            if pa is not None and pb is not None and pa < 99.9 and pb < 99.9:
                dif.append(round(pb - pa, 3))
        filas.append({
            "n": a, "l": etq(a), "sin": _stats(modelos[a]), "con": _stats(modelos[b]),
            "pp": [x[0] for x in pp_pareja], "ss": [x[1] for x in pp_pareja], "dif": dif,
            "fam": "base" if a.startswith("baseline") else ("gguf" if a.startswith("gguf") else "xeiron"),
        })
    visor = {"pares": [a for a, _ in pares], "umbral": UMBRAL_DISTINTA_DB, "mapa": {}, "met": {}}
    if calcular_pixeles and target_dir:
        visor["mapa"] = mapas_pareja(target_dir, pares, ids, workers)
        for a, _ in pares:
            visor["met"][a] = {str(pid): cache[f"{a}|{pid}"] for pid in ids if f"{a}|{pid}" in cache}
    return {"pares": filas, "umbral": UMBRAL_DISTINTA_DB, "n_prompts": len(ids), "visor": visor}


# ----------------------------------------------------------------------------------------------------------
# presentacion
# ----------------------------------------------------------------------------------------------------------
_CSS = """
/* fusion-comparativa */
.fc-panel{margin-bottom:1.5rem}
.fc-panel h2{font-family:'Outfit','Segoe UI',system-ui,sans-serif;margin:0 0 .4rem;font-size:1.25rem}
.fc-panel h3{font-size:1rem;margin:1.1rem 0 .4rem}
.fc-sub{color:var(--text-muted);font-size:.85rem;margin:0 0 .8rem;line-height:1.6}
.fc-sub b{color:var(--text-main)}
.fc-dos{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1.2rem}
@media(max-width:1000px){.fc-dos{grid-template-columns:1fr}}
.fc-caja{background:rgba(0,0,0,.25);border:1px solid var(--border);border-radius:12px;padding:.8rem}
.fc-caja h3{margin-top:0}
.fc-caja canvas{display:block;width:100%}
.fc-ley{display:flex;flex-wrap:wrap;gap:12px;font-size:.8rem;color:var(--text-muted);margin:.2rem 0 .4rem}
.fc-ley i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:middle}
.fc-nota{color:var(--text-muted);font-size:.82rem;margin-top:.5rem;line-height:1.55}
.fc-lectura{background:rgba(56,189,248,.07);border:1px solid rgba(56,189,248,.25);border-radius:10px;padding:.7rem .9rem;font-size:.88rem;line-height:1.6;margin:.8rem 0}
.fc-tabla{overflow-x:auto}
.fc-tabla table{width:100%;border-collapse:collapse;font-size:.82rem}
.fc-tabla th,.fc-tabla td{padding:5px 8px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}
.fc-tabla th:first-child,.fc-tabla td:first-child{text-align:left}
.fc-tabla td.bueno{color:#34d399}.fc-tabla td.malo{color:#fb7185}
.fc-kern{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:.7rem;margin:.6rem 0}
.fc-kern div{border:1px solid var(--border);border-radius:10px;padding:.55rem .7rem;font-size:.82rem;line-height:1.5;color:var(--text-muted)}
.fc-kern b{display:block;font:600 .82rem monospace;color:var(--text-main);margin-bottom:.2rem}
.fc-svg{width:100%;max-width:760px;display:block;margin:.6rem auto}
"""

_EXPLICACION = """
<div class="glass-panel fc-panel" id="fusion-explicacion">
  <h2>⚡ Qué es la fusión (optimización de kernels propia de XEIRON)</h2>
  <p class="fc-sub">Un transformer de difusión no es solo multiplicaciones de matrices. Alrededor de cada una hay muchas operaciones
  pequeñas (normas, modulación, activaciones, rotación de posiciones, puertas y sumas residuales). En la ruta normal de
  <i>diffusers</i> cada una es un kernel de GPU distinto: lee sus datos de la memoria, calcula una cosa y los vuelve a escribir.
  Eso son muchos lanzamientos y mucho tráfico de memoria para trabajo muy ligero.</p>
  <p class="fc-sub"><b>La fusión agrupa esas operaciones en kernels Triton propios</b> de XEIRON (<code>fusion_z_image.py</code>), de modo que el dato
  se lee una vez, se transforma entero en registros y se escribe una vez. Cada bloque del transformer pasa a usar cuatro kernels fusionados:</p>
  <div class="fc-kern">
    <div><b>rms_mod</b>norma RMS + modulación adaLN (escala) en un solo kernel.</div>
    <div><b>qk_norm_rope</b>norma de q y de k + rotación de posiciones (RoPE), escribiendo directamente en su destino.</div>
    <div><b>rms_gate_res</b>norma + puerta (tanh) + suma residual.</div>
    <div><b>silu_mul</b>SiLU(a)·b del feed-forward.</div>
  </div>
  <svg class="fc-svg" viewBox="0 0 760 150" role="img" aria-label="Sin fusión, varias operaciones sueltas que van y vuelven a memoria; con fusión, un solo kernel">
    <g font-family="monospace" font-size="12" fill="currentColor">
      <text x="10" y="18" font-weight="700">Sin fusión (diffusers)</text>
      <g stroke="currentColor" stroke-opacity=".5" fill="none">
        <rect x="10" y="28" width="104" height="34" rx="6"/><rect x="132" y="28" width="104" height="34" rx="6"/>
        <rect x="254" y="28" width="104" height="34" rx="6"/><rect x="376" y="28" width="104" height="34" rx="6"/>
        <rect x="498" y="28" width="104" height="34" rx="6"/><rect x="620" y="28" width="104" height="34" rx="6"/>
      </g>
      <text x="62" y="49" text-anchor="middle">norma</text><text x="184" y="49" text-anchor="middle">modulación</text>
      <text x="306" y="49" text-anchor="middle">norma q/k</text><text x="428" y="49" text-anchor="middle">RoPE</text>
      <text x="550" y="49" text-anchor="middle">puerta</text><text x="672" y="49" text-anchor="middle">residual</text>
      <text x="10" y="82" fill-opacity=".7">cada operación = un lanzamiento y una lectura/escritura de memoria, con redondeo a bf16 entre medias</text>
      <text x="10" y="108" font-weight="700">Con fusión (XEIRON)</text>
      <g stroke="#fb923c" fill="none" stroke-width="1.6">
        <rect x="10" y="118" width="226" height="28" rx="6"/><rect x="254" y="118" width="226" height="28" rx="6"/>
        <rect x="498" y="118" width="226" height="28" rx="6"/>
      </g>
      <text x="123" y="137" text-anchor="middle">rms_mod</text><text x="367" y="137" text-anchor="middle">qk_norm_rope</text>
      <text x="611" y="137" text-anchor="middle">rms_gate_res (+ silu_mul)</text>
    </g>
  </svg>
  <h3>Qué cambia y qué no</h3>
  <p class="fc-sub"><b>Mismas matemáticas, distinto redondeo.</b> Dentro de un kernel fusionado el cálculo se hace en fp32 y se redondea a bf16 <b>una sola vez</b> al final;
  <i>diffusers</i> redondea a bf16 tras cada operación intermedia. La diferencia es ruido de redondeo, pero hace que la imagen <b>no sea idéntica bit a bit</b>
  a la de la ruta original. Es como cambiar de planificador (<i>scheduler</i>): el modelo y los pesos son los mismos y la trayectoria numérica es otra.
  En un modelo de pocos pasos como Z-Image-Turbo (8 pasos) ese ruido puede acabar en una imagen distinta en algunos prompts.</p>
  <p class="fc-sub"><b>No es parte del códec.</b> La fusión no toca los pesos ni los bits por peso: actúa sobre el cálculo del bloque, así que sirve igual con el original bf16,
  con los <code>.xeiron</code> y con los GGUF. Por eso el tribunal mide <b>los tres tipos de modelo dos veces</b>: la carpeta sin sufijo es <b>sin fusión</b> y la carpeta
  <code>&lt;modelo&gt;-fusion</code> es <b>con fusión</b>. Así se separa el efecto de la cuantización del efecto de la optimización de kernels.
  Se apaga con <code>XEIRON_FUSION=0</code> y solo cubre la ruta normal de texto a imagen.</p>
</div>
"""

_TABLAS = """
<div class="glass-panel fc-panel" id="fusion-datos">
  <h2>⚖️ Con fusión frente a sin fusión: modelo a modelo</h2>
  <p class="fc-sub">Cada fila es el mismo modelo medido dos veces. La calidad se mide siempre contra el <b>baseline original sin fusión</b>; la columna
  «ruido de la fusión» compara directamente cada imagen con su pareja (la misma semilla y el mismo prompt, con y sin fusión).</p>
  <div class="fc-lectura" id="fc-lectura"></div>
  <div class="fc-tabla"><table id="fc-tabla"></table></div>
  <div class="fc-dos" style="margin-top:1.2rem">
    <div class="fc-caja"><h3>Tiempo por imagen</h3><div class="fc-ley"><span><i style="background:#38bdf8"></i>sin fusión</span><span><i style="background:#fb923c"></i>con fusión</span></div><canvas id="fc-g-tiempo"></canvas></div>
    <div class="fc-caja"><h3>Aceleración de la fusión (× más rápido)</h3><canvas id="fc-g-acel"></canvas></div>
    <div class="fc-caja"><h3>VRAM pico</h3><div class="fc-ley"><span><i style="background:#38bdf8"></i>sin fusión</span><span><i style="background:#fb923c"></i>con fusión</span></div><canvas id="fc-g-vram"></canvas></div>
    <div class="fc-caja"><h3>Calidad contra el original (PSNR)</h3><div class="fc-ley"><span><i style="background:#38bdf8"></i>sin fusión</span><span><i style="background:#fb923c"></i>con fusión</span></div><canvas id="fc-g-psnr"></canvas></div>
    <div class="fc-caja"><h3>Ruido de la fusión frente al error del códec</h3><div class="fc-ley"><span><i style="background:#a78bfa"></i>PSNR modelo ↔ modelo con fusión</span><span><i style="background:#38bdf8"></i>PSNR modelo ↔ original</span></div><canvas id="fc-g-ruido"></canvas>
      <p class="fc-nota">Si la barra morada (lo que cambia la fusión) está muy por encima de la azul (lo que cambia la cuantización), la fusión es un ruido pequeño al lado del error del códec.</p></div>
    <div class="fc-caja"><h3>Cambio de PSNR por prompt (con − sin fusión)</h3><canvas id="fc-g-hist"></canvas>
      <p class="fc-nota">Histograma de todos los prompts y modelos (sin contar el baseline). Centrado en 0 = la fusión no mueve la calidad; las colas son prompts que cambian de trayectoria.</p></div>
  </div>
</div>
"""

_JS = r"""
(function(){
  var D=__D__, pm=document.getElementById('page-metrics'); if(!pm||!D.pares.length) return;
  var P=D.pares;
  /* 1) crear el panel (explicacion + tablas + lienzos) antes de rellenarlo */
  var cont=document.createElement('div'); cont.id='fusion-comparativa'; cont.innerHTML=__HTML__;
  var g0=pm.querySelector('.tv-glos'); while(g0&&g0.parentNode!==pm) g0=g0.parentNode;
  if(g0) pm.insertBefore(cont,g0); else pm.appendChild(cont);
  function fx(v,d){return (v===null||v===undefined||isNaN(v))?'—':v.toFixed(d).replace('.',',');}
  function med(a){a=a.filter(function(x){return x!==null&&x!==undefined&&!isNaN(x);}).sort(function(x,y){return x-y;});if(!a.length)return null;var m=a.length>>1;return a.length%2?a[m]:(a[m-1]+a[m])/2;}
  function media(a){a=a.filter(function(x){return x!==null&&x!==undefined&&!isNaN(x);});return a.length?a.reduce(function(x,y){return x+y;},0)/a.length:null;}
  var CS=getComputedStyle(document.body);
  function cv(n,d){var v=CS.getPropertyValue(n).trim();return v||d;}
  var TXT=cv('--text-main','#e6edf6'), MUT=cv('--text-muted','#8a99ad'), BRD='rgba(128,140,160,.25)';
  var C1='#38bdf8', C2='#fb923c', C3='#a78bfa';

  /* ---- derivados por pareja ---- */
  P.forEach(function(r){
    r.acel=(r.sin.t&&r.con.t)?r.sin.t/r.con.t:null;
    r.pm=r.pp.length?media(r.pp):null;                       /* PSNR medio modelo <-> modelo con fusion */
    r.sm=r.ss.length?media(r.ss):null;
    r.dist=r.pp.filter(function(x){return x<D.umbral;}).length;
    r.dp=(r.sin.p!==null&&r.con.p!==null)?r.con.p-r.sin.p:null;
  });

  /* ---- tabla ---- */
  var T=['Modelo','Tiempo sin','Tiempo con','Aceleración','VRAM sin','VRAM con','PSNR sin','PSNR con','Δ PSNR','SSIM sin','SSIM con','Ruido fusión (PSNR)','Imágenes distintas'];
  var h='<thead><tr>'+T.map(function(x){return '<th>'+x+'</th>';}).join('')+'</tr></thead><tbody>';
  P.forEach(function(r){
    var ac=r.acel===null?'—':'×'+fx(r.acel,2), cl=r.acel>1.02?'bueno':(r.acel!==null&&r.acel<0.98?'malo':'');
    h+='<tr><td>'+r.l+'</td><td>'+fx(r.sin.t,2)+' s</td><td>'+fx(r.con.t,2)+' s</td><td class="'+cl+'">'+ac+'</td>'
      +'<td>'+fx(r.sin.v,2)+' GB</td><td>'+fx(r.con.v,2)+' GB</td>'
      +'<td>'+fx(r.sin.p,2)+'</td><td>'+fx(r.con.p,2)+'</td><td>'+(r.dp===null?'—':(r.dp>0?'+':'')+fx(r.dp,2))+'</td>'
      +'<td>'+fx(r.sin.s,3)+'</td><td>'+fx(r.con.s,3)+'</td>'
      +'<td>'+(r.pm===null?'—':fx(r.pm,1)+' dB')+'</td><td>'+(r.pp.length?r.dist+' de '+r.pp.length:'—')+'</td></tr>';
  });
  document.getElementById('fc-tabla').innerHTML=h+'</tbody>';

  /* ---- lectura automatica (solo con datos medidos) ---- */
  function fam(f){return P.filter(function(r){return r.fam===f&&r.acel!==null;}).map(function(r){return r.acel;});}
  var nb=fam('base'), nk=fam('xeiron'), ng=fam('gguf'), L=[];
  if(nb.length)L.push('baseline ×'+fx(media(nb),2));
  if(nk.length)L.push('XEIRON ×'+fx(media(nk),2)+' de media ('+fx(Math.min.apply(null,nk),2)+' a '+fx(Math.max.apply(null,nk),2)+')');
  if(ng.length)L.push('GGUF ×'+fx(media(ng),2));
  var base=P.filter(function(r){return r.fam==='base';})[0];
  var txt='<b>Aceleración medida de la fusión:</b> '+(L.length?L.join(' · '):'sin tiempos comparables')+'. ';
  if(base&&base.pm!==null)txt+='<b>Efecto de la fusión sola</b> (original con fusión frente a original sin fusión): PSNR medio '+fx(base.pm,1)+' dB, '+base.dist+' de '+base.pp.length+' imágenes por debajo de '+D.umbral+' dB (umbral orientativo para «imagen distinta»). ';
  var tot=0,dis=0;P.forEach(function(r){if(r.fam!=='base'){tot+=r.pp.length;dis+=r.dist;}});
  if(tot)txt+='En los modelos cuantizados, '+dis+' de '+tot+' parejas ('+fx(100*dis/tot,1)+' %) quedan por debajo de ese umbral.';
  document.getElementById('fc-lectura').innerHTML=txt;

  /* ---- graficos ---- */
  function lienzo(id){var c=document.getElementById(id);return c;}
  function barras(id,filas,o){
    var c=lienzo(id); if(!c) return; var W=c.parentNode.clientWidth-16; if(W<260) return;
    var dpr=window.devicePixelRatio||1, nS=filas[0].v.length, rh=nS*13+10, H=filas.length*rh+24, ml=Math.min(190,W*0.42), mr=64;
    c.width=W*dpr; c.height=H*dpr; c.style.height=H+'px';
    var g=c.getContext('2d'); g.setTransform(dpr,0,0,dpr,0,0); g.clearRect(0,0,W,H);
    var mx=0; filas.forEach(function(f){f.v.forEach(function(x){if(x!==null&&x>mx)mx=x;});}); if(o.max)mx=Math.max(mx,o.max); mx*=1.05; if(!mx)return;
    var cols=o.cols||[C1,C2,C3];
    g.font='11px monospace'; g.textBaseline='middle';
    if(o.ref!==undefined){var xr=ml+(W-ml-mr)*o.ref/mx; g.strokeStyle=MUT; g.setLineDash([4,3]); g.beginPath(); g.moveTo(xr,6); g.lineTo(xr,H-18); g.stroke(); g.setLineDash([]);}
    filas.forEach(function(f,i){
      var y0=8+i*rh; g.fillStyle=TXT; g.textAlign='right'; g.fillText(f.l.length>26?f.l.slice(0,25)+'…':f.l, ml-8, y0+nS*6.5);
      f.v.forEach(function(x,k){
        if(x===null) return; var w=(W-ml-mr)*x/mx, y=y0+k*13;
        g.fillStyle=cols[k]; g.fillRect(ml,y,Math.max(w,1),11);
        g.fillStyle=MUT; g.textAlign='left'; g.fillText((o.pre||'')+fx(x,o.d)+(o.u||''), ml+w+5, y+5.5);
      });
    });
    g.strokeStyle=BRD; g.beginPath(); g.moveTo(ml,6); g.lineTo(ml,H-18); g.stroke();
    g.fillStyle=MUT; g.textAlign='left'; g.fillText(o.eje||'', ml, H-8);
  }
  function histograma(id){
    var c=lienzo(id); if(!c) return; var W=c.parentNode.clientWidth-16; if(W<260) return;
    var all=[]; P.forEach(function(r){if(r.fam!=='base')all=all.concat(r.dif);}); if(!all.length){c.parentNode.style.display='none';return;}
    var lo=-10, hi=10, nb=20, bins=new Array(nb).fill(0);
    all.forEach(function(x){var i=Math.floor((Math.max(lo,Math.min(hi-1e-9,x))-lo)/(hi-lo)*nb); bins[i]++;});
    var dpr=window.devicePixelRatio||1, H=230; c.width=W*dpr; c.height=H*dpr; c.style.height=H+'px';
    var g=c.getContext('2d'); g.setTransform(dpr,0,0,dpr,0,0); g.clearRect(0,0,W,H);
    var mx=Math.max.apply(null,bins), ml=36, mb=34, bw=(W-ml-10)/nb; g.font='11px monospace';
    bins.forEach(function(n,i){var h=(H-mb-14)*n/mx, x=ml+i*bw, centro=(i===nb/2-1||i===nb/2);
      g.fillStyle=centro?C1:C3; g.fillRect(x+1,H-mb-h,bw-2,h);
      if(n){g.fillStyle=MUT;g.textAlign='center';g.fillText(n,x+bw/2,H-mb-h-7);}
      if(i%2===0){g.fillStyle=TXT;g.textAlign='center';g.fillText((lo+i*(hi-lo)/nb),x,H-mb+13);} });
    g.fillStyle=MUT; g.textAlign='center'; g.fillText('Δ PSNR por prompt (dB), con − sin fusión (los extremos agrupan ≤ −10 y ≥ +10)', ml+(W-ml)/2, H-6);
  }
  function dibujar(){
    var f=function(fn){return P.map(fn);};
    barras('fc-g-tiempo',f(function(r){return {l:r.l,v:[r.sin.t,r.con.t]};}),{d:2,u:' s',eje:'segundos por imagen (menos es mejor)'});
    barras('fc-g-acel',f(function(r){return {l:r.l,v:[r.acel]};}),{d:2,pre:'×',ref:1,cols:[C2],eje:'1 = igual de rápido; más es más rápido'});
    barras('fc-g-vram',f(function(r){return {l:r.l,v:[r.sin.v,r.con.v]};}),{d:2,u:' GB',eje:'GB de VRAM pico (menos es mejor)'});
    barras('fc-g-psnr',P.filter(function(r){return r.fam!=='base';}).map(function(r){return {l:r.l,v:[r.sin.p,r.con.p]};}),{d:2,u:' dB',eje:'PSNR contra el original sin fusión (más es mejor)'});
    barras('fc-g-ruido',P.map(function(r){return {l:r.l,v:[r.pm,r.sin.p]};}),{d:1,u:' dB',cols:[C3,C1],eje:'PSNR en dB (más es más parecido)'});
    histograma('fc-g-hist');
  }
  /* los canvas solo tienen ancho cuando su pestaña esta visible: se redibuja al cambiar de tamaño */
  if(window.ResizeObserver){new ResizeObserver(function(){dibujar();}).observe(cont);} window.addEventListener('resize',dibujar); dibujar();
})();
"""


def aplicar(html, report_data, target_dir=None, etq=None, workers=4, calcular_pixeles=True):
    """Devuelve el HTML con la comparativa con/sin fusion. Idempotente; sin parejas devuelve el HTML igual."""
    if MARCA in html:
        return html
    datos = construir_datos(report_data, Path(target_dir) if target_dir else None, etq or (lambda n: n),
                            calcular_pixeles=calcular_pixeles, workers=workers)
    if not datos:
        return html

    def j(x):
        return json.dumps(x, separators=(",", ":"), ensure_ascii=False, default=float).replace("</", "<\\/")

    aviso = ""
    if not any(str(m).lower() == "baseline-fusion" for m in (report_data.get("models") or {})):
        aviso = ('<div class="glass-panel fc-panel"><p class="fc-sub">⚠ <b>BASELINE-FUSION</b> no se ejecutó en este lote: el modelo '
                 'original no cabe en la VRAM de la tarjeta con los kernels fusionados. No hay medida de cuánto mueve la fusión al '
                 'original; el resto de modelos se mide contra el <b>baseline original sin fusión</b>.</p></div>')
    js = ("window.FUSION_DIFF=" + j(datos.pop("visor")) + ";\n"
          + _JS.replace("__D__", j(datos)).replace("__HTML__", j(_EXPLICACION + aviso + _TABLAS)))
    i = html.find("</style>")
    k = html.rfind("</body>")
    if i < 0 or k < 0:
        raise ValueError("HTML del informe sin </style> o </body>")
    html = html[:i] + _CSS + "\n/* " + MARCA + " */\n" + html[i:]
    k = html.rfind("</body>")
    return html[:k] + "<script>\n" + js + "\n</script>\n" + html[k:]


if __name__ == "__main__":
    d = Path(sys.argv[1])
    datos = json.loads((d / "report_data.json").read_text(encoding="utf-8"))
    out = d / "index_fusion.html"
    out.write_text(aplicar((d / "index.html").read_text(encoding="utf-8"), datos, d), encoding="utf-8")
    print(out)
