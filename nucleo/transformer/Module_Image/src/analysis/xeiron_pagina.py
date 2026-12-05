# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Pestaña «Qué es XEIRON» del informe del tribunal.

Contenido: paper (_Docs/papers/XEIRON_Paper_Publicacion.md), atlas público (_Docs/atlas/xeiron_publico.html) y
el código real de la forja (nucleo/transformer/tools/compiler.py). Solo en español: el autor no puede validar una
traducción al inglés, así que no se ofrece (en modo EN se avisa).

Lo interactivo usa datos reales: xeiron_demo_datos.json son pesos de una capa de Z-Image-Turbo (lo genera
scripts-transformer/_herramientas/generar_demo_xeiron.py) y la demo reproduce en JavaScript el redondeo polar de
transmutar_capa_clifford_polar. Las tarjetas «En este lote» salen de las medidas del propio informe.
"""
import html as _h
import json
from pathlib import Path

BOTON = ('<li><button class="nav-btn" onclick="switchPage(\'page-xeiron\', this)">'
         'ℹ️ Qué es XEIRON</button></li>')

_DEMO = Path(__file__).with_name("xeiron_demo_datos.json")

_IR = ("document.querySelectorAll('.nav-btn')[0].click(); setTimeout(function(){var h=[].slice.call(document.querySelectorAll('h2'))"
       ".filter(function(x){return x.textContent.indexOf('__T__')>=0;})[0]; if(h) h.scrollIntoView({behavior:'smooth'});}, 150);")


def _ir(texto_h2, etiqueta):
    return (f'<button type="button" class="nav-btn" style="border:1px solid var(--border); margin: 0.2rem 0.4rem 0.2rem 0;" '
            f'onclick="{_IR.replace("__T__", texto_h2)}">{etiqueta}</button>')


def _tarjetas_lote(models, ms, etq):
    """Tarjetas con lo que XEIRON hizo en ESTE lote: tamaño frente al original y bits por peso."""
    base = (ms.get("baseline") or {}).get("size_gb") or 0
    cards = ""
    for m in models:
        low = m.lower()
        if low.startswith(("baseline", "gguf_")) or low.endswith("-fusion"):
            continue
        s = ms.get(m, {})
        gb, bpw = s.get("size_gb"), s.get("bits_per_weight")
        if not gb:
            continue
        red = f"{(1 - gb / base) * 100:.0f} %".replace(".", ",") if base else "—"
        cards += (f'<div class="glass-panel" style="margin:0; padding:1rem 1.2rem;"><div style="color:var(--text-muted); font-size:0.8rem;">{_h.escape(etq(m))}</div>'
                  f'<div style="font-size:1.6rem; font-weight:700; color:var(--neon-blue);">{red}</div>'
                  f'<div style="font-size:0.82rem; color:var(--text-muted);">menos que el original en disco<br>{f"{gb:.2f}".replace(".", ",")} GB · {f"{bpw:.2f}".replace(".", ",") if bpw else "—"} bits por peso</div></div>')
    if not cards:
        return ""
    ref = ("El original ocupa " + f"{base:.2f}".replace(".", ",") + " GB.") if base else ""
    return ('<div style="display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:1rem; margin:1rem 0;">' + cards + '</div>'
            f'<p style="color:var(--text-muted); font-size:0.85rem;">{ref} Es el tamaño del fichero, que no depende de cómo corrió el original en la tarjeta.</p>')


_PLANTILLA = r"""
    <div id="page-xeiron" class="page-section">
    <style>
        #page-xeiron .ap { max-width: 1180px; margin: 0 auto; text-align: left; line-height: 1.7; }
        #page-xeiron .ap h2 { font-family: 'Outfit','Segoe UI',system-ui,sans-serif; margin: 0 0 .5rem; font-size: 1.35rem; }
        #page-xeiron .ap h3 { font-family: 'Outfit','Segoe UI',system-ui,sans-serif; margin: 1rem 0 .3rem; font-size: 1.05rem; }
        #page-xeiron .ap-sec { padding: 1.6rem 2rem; }
        #page-xeiron .ap-dos { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1.2rem; }
        #page-xeiron .ap-caja { background: rgba(0,0,0,.22); border: 1px solid var(--border); border-radius: 12px; padding: 1rem 1.2rem; }
        #page-xeiron .ap-etq { font: 600 .7rem monospace; letter-spacing: .1em; text-transform: uppercase; color: var(--neon-blue); }
        #page-xeiron .ap-ok { border-left: 3px solid #34d399; } #page-xeiron .ap-exp { border-left: 3px solid #fbbf24; }
        #page-xeiron code, #page-xeiron .ap-f { font-family: monospace; background: rgba(255,255,255,.06); padding: 1px 6px; border-radius: 4px; }
        #page-xeiron .ap-f { display: block; padding: .6rem 1rem; margin: .6rem 0; font-size: .95rem; }
        #page-xeiron table.ap-t { border-collapse: collapse; font-size: .88rem; width: 100%; }
        #page-xeiron table.ap-t th, #page-xeiron table.ap-t td { text-align: left; padding: 5px 12px 5px 0; border-bottom: 1px solid var(--border); vertical-align: top; }
        #page-xeiron .ap-muted { color: var(--text-muted); font-size: .9rem; }
        #page-xeiron canvas.ap-cv { width: 100%; height: auto; background: rgba(0,0,0,.25); border: 1px solid var(--border); border-radius: 10px; }
        #page-xeiron .ap-ctl { display: flex; align-items: center; gap: 1rem; flex-wrap: wrap; margin: .6rem 0; }
    </style>
    <div class="ap">
    <div class="glass-panel ap-sec">
        __ROTULO__
        <h1 style="font-family: 'Outfit','Segoe UI',system-ui,sans-serif; margin: 0 0 .3rem;">Qué es XEIRON</h1>
        <p class="xeiron-solo-es" data-es="" data-en="This page is only available in Spanish." style="color: var(--neon-orange); font-size: .85rem; margin: 0 0 .8rem; min-height: 1.2em;"></p>
        <p style="font-size: 1.05rem;"><strong>XEIRON</strong> parte de una idea: <strong>un peso de una red neuronal no tiene por qué guardarse, puede calcularse</strong>.
        En lugar de apuntar cada número de las matrices del modelo, se guarda una descripción corta de cada grupo de pesos y cada valor se
        reconstruye en el momento de usarlo, dentro de la tarjeta gráfica. El resultado es el mismo modelo en bastante menos memoria.</p>
        <p class="ap-muted">Esta página resume el paper y el atlas del proyecto, y añade una demostración con pesos reales. Los datos de ESTE lote están en las otras dos pestañas.</p>
        <div id="ap-ind" style="margin-top: .6rem;">__IND__</div>
    </div>

    <div class="glass-panel ap-sec" id="ap-s1">
        <h2>1 · El problema: el peso como tabla</h2>
        <p>Una capa lineal guarda, en su matriz de pesos, un número libre por cada posición. Una sola proyección de un modelo de imagen actual puede tener matrices
        de 16 384 × 6 144 números: casi cien millones de valores independientes en una sola capa. Esa independencia es en gran parte artificial: los pesos de un
        modelo entrenado no son ruido, tienen estructura estadística. Décadas de poda, cuantización y factorización lo confirman.</p>
        <p>Dos cosas hacen que esto importe. El tamaño del modelo manda sobre la memoria de la tarjeta gráfica, y un modelo que no cabe tiene que correr con
        <em>offload</em> (parte en la memoria del sistema), lo que lo hace mucho más lento. En este informe, por ejemplo, el original no siempre cabe en 16 GB.</p>
    </div>

    <div class="glass-panel ap-sec" id="ap-s2">
        <h2>2 · La idea: guardar la receta, no la tarta</h2>
        <p>Si los números vecinos se parecen, no hace falta apuntar cada uno tal cual. Se apunta una descripción corta del grupo y cada número se recalcula cuando
        hace falta. XEIRON agrupa los pesos en bloques y describe cada uno con pocas magnitudes:</p>
        <span class="ap-f">peso = Center + Gravity × V(x) × mod</span>
        <table class="ap-t">
            <tr><th>Center (centro)</th><td>Dónde está el medio del bloque: su media. Mueve la regla para que su cero caiga en medio de los números del bloque.</td></tr>
            <tr><th>Gravity (gravedad)</th><td>Lo grande que es la regla: el radio máximo real que alcanza algún par de números del bloque. Si el bloque tiene números pequeños, la regla se encoge y no desperdicia niveles.</td></tr>
            <tr><th>Carga y fase</th><td>En la vía de entrenamiento: una magnitud que diferencia un grupo de sus vecinos y una coordenada que, expandida en armónicos, produce la variación fina.</td></tr>
            <tr><th>Energía latente (E<sub>L</sub>)</th><td>La norma media de la señal que entra a una capa. Un peso por el que pasa mucha energía pesa más en el resultado, así que un error ahí duele más.</td></tr>
        </table>
        <p style="margin-top:.8rem;">Los armónicos son polinomios de Chebyshev, la misma familia que los cosenos, con una recurrencia barata: <code>T₂ₙ(x) = 2·Tₙ(x)² − 1</code>. Cada octava
        más se obtiene con una multiplicación y una resta, sin evaluar ninguna función trigonométrica. Importa porque la síntesis ocurre en cada pasada del modelo.</p>
        <p><strong>Por qué un campo y no una tabla:</strong> una tabla asigna un valor libre a cada índice; un campo asigna un valor a cada punto mediante una función continua de pocos
        parámetros, de modo que pesos próximos tienen valores relacionados. Esa correlación es la que un compresor intenta descubrir después en datos ya fijos; XEIRON la impone desde el principio.</p>
    </div>

    <div class="glass-panel ap-sec" id="ap-s3">
        <h2>3 · Dos vías para el mismo principio</h2>
        <p class="ap-muted">Dependen de la información disponible: si hay gradiente (se puede entrenar) o no (el modelo ya viene hecho por otro).</p>
        <div class="ap-dos">
            <div class="ap-caja ap-ok"><div class="ap-etq">Forge · describir · en producción</div>
                <h3>Comprimir un modelo que ya existe</h3>
                <p>Se toma un modelo entrenado por un tercero, congelado, sin sus datos de entrenamiento. No hay gradiente con el que calibrar nada: el problema es de
                <strong>aproximación estadística</strong>. Center y Gravity se calibran sobre los datos y la variación fina se codifica geométricamente, con un ángulo y un radio por pareja de pesos.
                <strong>Es la vía de los modelos de este informe.</strong></p></div>
            <div class="ap-caja ap-exp"><div class="ap-etq">Trainer · generar · experimental</div>
                <h3>Entrenar la receta directamente</h3>
                <p>El modelo se entrena ya como una fórmula con pocos parámetros por grupo y los pesos nunca existen como tabla. Es la vía más ambiciosa y, de momento, <strong>solo iguala a la cuantización normal</strong>:
                lo que funciona es entrenar una matriz normal con la rejilla polar de XEIRON (≈3 % peor en pérdida que con 32 bits); la receta de campo completa aprendió peor. Resultados medidos con modelos pequeños.</p></div>
        </div>
        <p style="margin-top:.8rem;">Las dos acaban en el mismo fichero (<strong>XEIRON</strong>) y comparten una regla: <strong>la copia densa completa no debe existir nunca en memoria</strong>.</p>
    </div>

    <div class="glass-panel ap-sec" id="ap-s4">
        <h2>4 · Cómo se comprime: ángulo y radio, con pesos reales</h2>
        <p>La forja toma los pesos de dos en dos y trata cada pareja como un punto de un plano. Hay otra forma de dar el mismo lugar: hacia dónde miras (el <strong>ángulo</strong>) y cuánto avanzas (el <strong>radio</strong>).
        XEIRON guarda esos dos valores redondeados a una rejilla; la reconstrucción es una fórmula (coseno y seno), sin tablas de códigos. Cuatro pesos forman dos planos polares, y los dos juntos viven en un toro plano (de Clifford).</p>
        <p><strong>Pruébalo.</strong> Los puntos son <strong>pesos reales</strong> de una capa de <span id="apCapa"></span>, normalizados por su bloque. Mueve los bits: a la izquierda, la rejilla polar de XEIRON; a la derecha, la cartesiana
        habitual (cada coordenada con los mismos bits en total). Los círculos azules son los pesos originales, los amarillos lo que queda tras redondear, y las rayas unen cada pareja.</p>
        <div class="ap-ctl">
            <label for="apBits" style="font-weight:600;">Bits por peso: <span id="apBitsVal">4</span></label>
            <input id="apBits" type="range" min="3" max="8" value="4" style="flex:1; min-width:180px;" />
            <label><input id="apAsim" type="checkbox" checked /> reparto asimétrico del ángulo y el radio (el de producción)</label>
        </div>
        <div class="ap-dos">
            <div><div class="ap-etq">Polar (XEIRON)</div><canvas id="apPol" class="ap-cv" width="520" height="520"></canvas></div>
            <div><div class="ap-etq">Cartesiano (referencia)</div><canvas id="apCar" class="ap-cv" width="520" height="520"></canvas></div>
        </div>
        <div id="apRes" class="ap-caja" style="margin-top:.8rem; font-size:.92rem;"></div>
        <p class="ap-muted" style="margin-top:.6rem;">Cómo leerlo: con el mismo total de bits por pareja, el reparto <em>simétrico</em> (mismos bits para ángulo y radio) no gana al cartesiano; lo que sí lo supera es el reparto
        <em>asimétrico</em> de producción, que da dos bits más al ángulo que al radio, porque equivocarse en el ángulo cuesta más. La demo reproduce el redondeo de la forja; los valores sobre la matriz entera se midieron una vez al generar la demo y coinciden con el código de producción.</p>
        <h3>Qué más hace la forja para ganar fidelidad</h3>
        <table class="ap-t">
            <tr><th>Radio máximo real</th><td>La gravedad es el radio máximo realmente alcanzado, no el máximo de un componente: así se usa todo el rango del radio. Medido en 40 tensores reales: +0,6 dB a 4 bits, +4,7 dB a 6 y +14,9 dB a 8.</td></tr>
            <tr><th>Más bits al ángulo</th><td>El reparto r = θ − 2 gana +1,5 dB de SQNR de peso a 4 bits sin gastar un bit más.</td></tr>
            <tr><th>Anillos anidados</th><td>Cada sub-bloque lleva su propia escala (4 bits): +1,3 a +2,0 dB por +0,125 bits por peso, unas 2,3 veces lo que daría gastar esos bits en profundidad uniforme.</td></tr>
            <tr><th>Redondeo según la energía</th><td>Al redondear, se prueban los puntos vecinos de la rejilla y se elige el que menos daña la salida, ponderando por la energía de cada canal de entrada. Medido: +1,8 dB de SQNR de salida a coste cero de formato.</td></tr>
            <tr><th>Más bits donde duele</th><td>El presupuesto de bits no se reparte igual: se mide cuánto daña perturbar cada tensor y se reparte en proporción. El reparto real de este lote está en la página de métricas.</td></tr>
        </table>
        <p class="ap-muted">Cifras medidas por el autor sobre modelos concretos (Z-Image-Turbo, Krea 2, MiniMax-H3); pueden cambiar en otros modelos.</p>
        <p>__BTN_REPARTO__ __BTN_CAPAS__ __BTN_GLOSARIO__</p>
    </div>

    <div class="glass-panel ap-sec" id="ap-s5">
        <h2>5 · El fichero XEIRON y la tarjeta gráfica</h2>
        <div class="ap-dos">
            <div class="ap-caja"><h3 style="margin-top:0;">XEIRON</h3>
                <p><code>.xeiron</code> es el contenedor donde acaba el modelo comprimido: una cabecera con la huella de verificación, un índice que describe cada capa (forma, formato y calidad medida al comprimirla) y los bloques de datos
                alineados. No hay ninguna tabla de códigos: <strong>el tamaño del fichero es lo que ocupa el modelo</strong>. Se creó porque safetensors no está pensado para pesos cuantizados con esta estructura.</p></div>
            <div class="ap-caja"><h3 style="margin-top:0;">En la tarjeta</h3>
                <p>La descompresión ocurre dentro del propio kernel del producto matricial: cada bloque se calcula en registros en el instante en que se necesita y deja de existir al terminar. Sobre una capa real de 10 240 × 6 144,
                el camino fusionado tardó 2,61 ms frente a 7,30 ms de sintetizar primero y multiplicar después (2,8 ×), con unos 4 GB estables en lugar de 12 (cifras del paper, una tarjeta de consumo).</p></div>
        </div>
    </div>

    <div class="glass-panel ap-sec" id="ap-s6">
        <h2>6 · Qué hizo XEIRON en este lote</h2>
        <p>Frente al modelo original sin comprimir, medido sobre los ficheros de este informe:</p>
        __LOTE__
        <p class="ap-muted">En el paper, sobre tres arquitecturas de difusión de 6 000 a 20 000 millones de parámetros, la memoria de pesos baja entre un 59 % y un 71 % frente al modelo sin comprimir, y frente a GGUF a bits
        reales iguales usa entre un 1 % y un 11 % menos de memoria de vídeo.</p>
    </div>

    <div class="glass-panel ap-sec" id="ap-s7">
        <h2>7 · Qué no se afirma, y lo que todavía no hace bien</h2>
        <ul style="margin:.2rem 0 .8rem 1.2rem;">
            <li><strong>Pocos prompts.</strong> Con un número reducido de prompts (aquí __N_PROMPTS__) las diferencias pequeñas entre modelos pueden ser ruido, y no se declaran ganadores por ellas.</li>
            <li><strong>Un modelo, una tarjeta.</strong> Los resultados valen para este modelo, esta tarjeta y este conjunto de prompts; no son una garantía general.</li>
            <li><strong>Texto a pocos bits.</strong> Con el modelo de lenguaje de 27 000 millones, un GGUF calibrado conserva mejor la calidad (≈ 5 % en perplejidad) y llama.cpp es más rápido. El beneficio que se ha medido es sobre todo calidad a igual número de bits y menos memoria en difusión.</li>
            <li><strong>Muchos tokens a la vez.</strong> Al leer un texto largo de golpe, o en cada paso de una imagen, sí se reconstruye una capa entera cada vez: la regla de «no hay copia» vale sobre todo al escribir.</li>
            <li><strong>Caminos descartados.</strong> Otra geometría (fibración de Hopf), una rejilla hexagonal, guardar el signo gratis y varios atajos de velocidad. Se midió cada uno antes de abandonarlo.</li>
            <li>«Parecido al original» no es lo mismo que «mejor imagen»: una imagen distinta puede gustar igual o más.</li>
        </ul>
        <div class="ap-caja"><div class="ap-etq">Cómo se compara aquí</div>
            <p style="margin:.3rem 0 0;">Un mismo conjunto de prompts se genera con el original, las variantes XEIRON y los GGUF equivalentes. Cada imagen se compara con la del original y se anotan memoria, tiempo y tamaño,
            con el mismo código y las mismas semillas. Cómo leer cada dato está en el glosario de la página de métricas.</p>
            <div style="margin-top:.8rem;"><img src="plots/xeiron_flujo.png" alt="Esquema del tribunal" style="width:100%; height:auto; border-radius:8px; border:1px solid var(--border);" /></div></div>
    </div>

    <div class="glass-panel ap-sec" id="ap-s8">
        <h2>❓ Preguntas frecuentes</h2>
        <details style="margin: 0.4rem 0;"><summary style="cursor: pointer; font-weight: 600;">¿Es mejor que GGUF?</summary>
            <p class="ap-muted" style="margin: .4rem 0 .8rem 1rem;">Depende de qué midas y de qué modelo. El panel «Veredicto del lote» compara cada variante XEIRON con el GGUF más cercano en bits, con las cifras de este lote.</p></details>
        <details style="margin: 0.4rem 0;"><summary style="cursor: pointer; font-weight: 600;">¿Pierdo calidad al comprimir?</summary>
            <p class="ap-muted" style="margin: .4rem 0 .8rem 1rem;">Sí, siempre hay algo de pérdida; la pregunta es cuánta y a cambio de qué. Con más bits la pérdida es menor. El informe la cuantifica frente al original, no frente a «una imagen bonita».</p></details>
        <details style="margin: 0.4rem 0;"><summary style="cursor: pointer; font-weight: 600;">¿Por qué hay dos nombres, XEIRON y XEIRON?</summary>
            <p class="ap-muted" style="margin: .4rem 0 .8rem 1rem;">XEIRON es la arquitectura y el método de cuantización. XEIRON es el nombre del fichero <code>.xeiron</code> donde se guarda el modelo ya comprimido.</p></details>
        <details style="margin: 0.4rem 0;"><summary style="cursor: pointer; font-weight: 600;">¿Por qué algunas comparaciones salen «No medible»?</summary>
            <p class="ap-muted" style="margin: .4rem 0 .8rem 1rem;">Cuando el original no cabe en 16 GB de VRAM corre con offload. Su VRAM y su tiempo dejan de ser comparables y el informe prefiere decirlo antes que inventar un ahorro.</p></details>
        <details style="margin: 0.4rem 0;"><summary style="cursor: pointer; font-weight: 600;">¿Puedo fiarme de estas cifras?</summary>
            <p class="ap-muted" style="margin: .4rem 0 .8rem 1rem;">Son medidas reales de una máquina concreta, con el mismo código y las mismas semillas para todos los modelos. No son un estudio estadístico: con pocos prompts las diferencias pequeñas pueden ser ruido.</p></details>
    </div>
__METODOLOGIA__
    </div>
    <script>
    (function () {
        var D = __DEMO__;
        var cvP = document.getElementById("apPol"), cvC = document.getElementById("apCar"), sl = document.getElementById("apBits"), as = document.getElementById("apAsim");
        if (!cvP || !cvC || !sl || !D) return;
        document.getElementById("apCapa").textContent = D.modelo + " (" + D.capa + ", " + D.forma[0] + "×" + D.forma[1] + ")";
        var P = D.pares, NP = 160, PI = Math.PI;
        function polar(a, b, g, bits, asim) {
            var rb = asim ? bits - 1 : bits, tb = asim ? bits + 1 : bits, TN = Math.pow(2, tb), RN = Math.pow(2, rb);
            var ts = 2 * PI / TN, tbase = -PI + PI / TN, rs = 1 / RN, rbase = 0.5 / RN;
            var r = Math.min(1, Math.hypot(a, b) / g), th = Math.atan2(b, a);
            var it = Math.max(0, Math.min(TN - 1, Math.round((th - tbase) / ts))), ir = Math.max(0, Math.min(RN - 1, Math.round((r - rbase) / rs)));
            var rr = rbase + ir * rs, tt = tbase + it * ts;
            return [g * rr * Math.cos(tt), g * rr * Math.sin(tt)];
        }
        function cart(a, b, g, bits) {
            var N = Math.pow(2, bits), p = 2 * g / N;
            var q = function (x) { return Math.max(0, Math.min(N - 1, Math.floor((x + g) / p))) * p - g + p / 2; };
            return [q(a), q(b)];
        }
        function sq(fn) {
            var s = 0, e = 0;
            for (var i = 0; i < P.length; i++) { var p = P[i], q = fn(p[0], p[1], p[2]); s += p[0] * p[0] + p[1] * p[1]; e += Math.pow(p[0] - q[0], 2) + Math.pow(p[1] - q[1], 2); }
            return 10 * Math.log(s / e) / Math.LN10;
        }
        function fx(v) { return v.toFixed(2).replace(".", ","); }
        function dibuja(cv, bits, asim, esPolar) {
            var c = cv.getContext("2d"), W = cv.width, H = cv.height, R = W * 0.46, cx = W / 2, cy = H / 2;
            c.clearRect(0, 0, W, H);
            c.strokeStyle = "rgba(255,255,255,.07)"; c.lineWidth = 1;
            c.strokeRect(cx - R, cy - R, 2 * R, 2 * R);
            if (esPolar) {
                var rb = asim ? bits - 1 : bits, tb = asim ? bits + 1 : bits, RN = Math.pow(2, rb), TN = Math.pow(2, tb);
                c.strokeStyle = "rgba(255,212,0,.25)";
                if (RN <= 40) for (var i = 1; i <= RN; i++) { c.beginPath(); c.arc(cx, cy, R * i / RN, 0, 2 * PI); c.stroke(); }
                else { c.beginPath(); c.arc(cx, cy, R, 0, 2 * PI); c.stroke(); }
                if (TN <= 128) for (var j = 0; j < TN; j++) { var t = -PI + 2 * PI * j / TN; c.beginPath(); c.moveTo(cx, cy); c.lineTo(cx + R * Math.cos(t), cy + R * Math.sin(t)); c.stroke(); }
            } else {
                var N = Math.pow(2, bits); c.strokeStyle = "rgba(255,212,0,.25)";
                if (N <= 64) for (var k = 1; k < N; k++) { var u = -R + 2 * R * k / N; c.beginPath(); c.moveTo(cx + u, cy - R); c.lineTo(cx + u, cy + R); c.stroke(); c.beginPath(); c.moveTo(cx - R, cy + u); c.lineTo(cx + R, cy + u); c.stroke(); }
            }
            for (var n = 0; n < NP; n++) {
                var p = P[n], q = esPolar ? polar(p[0], p[1], p[2], bits, asim) : cart(p[0], p[1], p[2], bits);
                var x0 = cx + R * p[0] / p[2], y0 = cy - R * p[1] / p[2], x1 = cx + R * q[0] / p[2], y1 = cy - R * q[1] / p[2];
                c.strokeStyle = "rgba(248,113,113,.7)"; c.lineWidth = 1.3; c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke();
                c.fillStyle = "rgba(255,212,0,.95)"; c.beginPath(); c.arc(x1, y1, 3, 0, 2 * PI); c.fill();
                c.strokeStyle = "#38bdf8"; c.lineWidth = 1.5; c.beginPath(); c.arc(x0, y0, 3.6, 0, 2 * PI); c.stroke();
            }
        }
        function dib() {
            var b = +sl.value, asim = as.checked;
            document.getElementById("apBitsVal").textContent = b;
            dibuja(cvP, b, asim, true); dibuja(cvC, b, asim, false);
            var sp = sq(function (a, bb, g) { return polar(a, bb, g, b, asim); }), sc = sq(function (a, bb, g) { return cart(a, bb, g, b); }), d = sp - sc;
            var m = D.sqnr_matriz_entera_db[String(b)], rb = asim ? b - 1 : b, tb = asim ? b + 1 : b;
            var txt = "<b>" + (2 * b) + " bits por pareja</b>: el polar usa " + tb + " para el ángulo y " + rb + " para el radio; el cartesiano, " + b + " por coordenada.<br>" +
                "Relación señal/ruido en la muestra (" + P.length + " parejas): polar <b>" + fx(sp) + " dB</b> · cartesiano <b>" + fx(sc) + " dB</b> → " +
                (Math.abs(d) < 0.05 ? "empatan" : (d > 0 ? "el polar gana <b>" + fx(d) + " dB</b>" : "el cartesiano gana <b>" + fx(-d) + " dB</b>")) + ".";
            if (m) { var mp = asim ? m.asim : m.sim; txt += "<br><span style='color:var(--text-muted)'>Sobre la matriz entera (" + D.pares_totales.toLocaleString("es-ES") + " parejas): polar " + fx(mp) + " dB · cartesiano " + fx(m.cart) + " dB.</span>"; }
            document.getElementById("apRes").innerHTML = txt;
        }
        sl.addEventListener("input", dib); as.addEventListener("change", dib); dib();
    })();
    </script>
    </div>
"""


def _adaptar_llm(h):
    """Variante para el informe de un modelo de lenguaje: cambia lo que habla de imagenes y prompts."""
    cambios = [
        ("<p>Frente al modelo original sin comprimir, medido sobre los ficheros de este informe:</p>",
         "<p>El fichero XEIRON de producción de este informe, junto al GGUF de llama.cpp de tamaño más cercano:</p>"),
        ("<li><strong>Pocos prompts.</strong> Con un número reducido de prompts (aquí __N_PROMPTS__) las diferencias pequeñas entre modelos pueden ser ruido, y no se declaran ganadores por ellas.</li>",
         "<li><strong>Un solo texto.</strong> La perplejidad se mide sobre un único texto de unas 20 000 palabras. Diferencias de pocos puntos porcentuales pueden ser ruido (el error típico de llama-perplexity es ≈ 1,7 %), y no se declaran ganadores por ellas.</li>"),
        ("<li>«Parecido al original» no es lo mismo que «mejor imagen»: una imagen distinta puede gustar igual o más.</li>",
         "<li>Perplejidad baja no es lo mismo que «mejor modelo»: mide cuánto se sorprende el modelo con un texto, no si responde bien a una tarea.</li>"),
        ("Un mismo conjunto de prompts se genera con el original, las variantes XEIRON y los GGUF equivalentes. Cada imagen se compara con la del original y se anotan memoria, tiempo y tamaño,",
         "Todos los modelos leen el mismo texto y se compara su perplejidad (cuánto se sorprenden con él), la velocidad al generar, la memoria y el tamaño del fichero,"),
        ('<div style="margin-top:.8rem;"><img src="plots/xeiron_flujo.png" alt="Esquema del tribunal" style="width:100%; height:auto; border-radius:8px; border:1px solid var(--border);" /></div>', ""),
        ("con el mismo código y las mismas semillas. Cómo leer cada dato está en el glosario de la página de métricas.",
         "con el mismo protocolo que usa llama.cpp. Los datos y su procedencia están en la página de métricas."),
        ("<p class=\"ap-muted\">En el paper, sobre tres arquitecturas de difusión", "<p class=\"ap-muted\">Referencia del paper (modelos de imagen, no de lenguaje): sobre tres arquitecturas de difusión"),
    ]
    for a, b in cambios:
        h = h.replace(a, b)
    return h


def html(n_prompts, metodologia_html="", models=None, ms=None, etq=None, tipo="imagen", lote_html=None):
    try:
        demo = json.dumps(json.loads(_DEMO.read_text(encoding="utf-8")), separators=(",", ":"))
    except Exception as e:
        print(f"[AVISO] xeiron_demo_datos.json no disponible ({e}); la demo interactiva no se mostrará")
        demo = "null"
    lote = _tarjetas_lote(models or [], ms or {}, etq or (lambda m: m))
    ind = "".join(f'<button type="button" class="nav-btn" style="border:1px solid var(--border); margin:.15rem .3rem .15rem 0;" '
                  f'onclick="document.getElementById(\'{i}\').scrollIntoView({{behavior:\'smooth\'}})">{t}</button>'
                  for i, t in (("ap-s1", "1 · El problema"), ("ap-s2", "2 · La idea"), ("ap-s3", "3 · Dos vías"), ("ap-s4", "4 · Ángulo y radio"),
                               ("ap-s5", "5 · XEIRON y la tarjeta"), ("ap-s6", "6 · En este lote"), ("ap-s7", "7 · Límites"), ("ap-s8", "FAQ")))
    import marca
    plantilla = _adaptar_llm(_PLANTILLA) if tipo == "llm" else _PLANTILLA
    if tipo == "llm":
        lote = lote_html or ""
        btns = (_ir("Fidelidad del peso", "🔬 Fidelidad del peso, tensor a tensor"), _ir("Perplejidad frente a tamaño", "🎯 Perplejidad frente a tamaño"),
                _ir("Velocidad frente a contexto", "🚀 Velocidad frente a contexto"))
    else:
        btns = (_ir("Reparto real de bits", "🧬 Reparto real de bits de este lote"), _ir("Error del peso, capa a capa", "🔬 Error capa a capa"),
                _ir("Qué mide cada dato", "📖 Qué mide cada dato"))
    return (plantilla.replace("__IND__", ind).replace("__ROTULO__", marca.rotulo())
            .replace("__BTN_REPARTO__", btns[0]).replace("__BTN_CAPAS__", btns[1]).replace("__BTN_GLOSARIO__", btns[2])
            .replace("__LOTE__", lote).replace("__DEMO__", demo)
            .replace("__N_PROMPTS__", str(n_prompts)).replace("__METODOLOGIA__", metodologia_html))
