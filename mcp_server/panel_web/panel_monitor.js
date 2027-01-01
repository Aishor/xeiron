// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
// Licencia comercial: xeiron.forge@gmail.com

// Panel XEIRON — Monitor (equipo, modelo por dentro y atención; su primer bloque está en panel.html), estadísticas, orquestadores e imágenes.
// Se carga después de panel_ia.js, que deja en window.PANEL las utilidades compartidas.
"use strict";
(() => {
const { el, lee, escribe, seguro, vistaNueva } = window.PANEL;
const COLORES = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6"];
const gb = mb => !num(mb) ? "—" : mb < 1000 ? fmt(mb, mb < 10 ? 1 : 0) + " MiB" : fmt(mb / 1024, mb >= 10240 ? 1 : 2) + " GiB";
const mbs = v => num(v) ? fmt(v, v < 10 ? 1 : 0) + " MB/s" : "—";
const dura = s => !num(s) ? "—" : s >= 86400 ? fmt(s / 86400, 1) + " días" : s >= 3600 ? fmt(s / 3600, 1) + " h" : s >= 60 ? fmt(s / 60, 1) + " min" : fmt(s, 1) + " s";
const visible = id => $(id).offsetParent && !$(id).matches(":hover");       // no repintar lo que se está leyendo
const color = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const caja = (titulo, id, extra = "", nota = "") => `<section class="panel"><div class="panel-bar"><h2>${titulo}</h2>${extra}</div><div class="grafica" id="${id}"></div>${nota ? `<div class="nota small">${nota}</div>` : ""}</section>`;
const leyenda = pares => `<div class="leyenda">${pares.map(([n, c]) => `<span><i style="background:var(${c})"></i>${n}</span>`).join("")}</div>`;
const ficha = (etiqueta, id) => `<div class="card"><div class="label">${etiqueta}</div><div id="${id}" class="value">—</div><div id="${id}-sub" class="small">—</div></div>`;
function pon(id, valor, sub) { $(id).innerHTML = valor; if (sub !== undefined) $(id + "-sub").textContent = sub || "—"; }

// ── Barra única repartida en zonas, con leyenda que es a la vez la tabla de valores ──
function zonas(id, partes, total) {
  if (!visible(id)) return;
  partes = partes.filter(p => p.mb > 0.5);
  const suma = partes.reduce((a, p) => a + p.mb, 0), libre = total ? Math.max(total - suma, 0) : 0, ancho = total ? Math.max(total, suma) : suma;
  if (!ancho) { $(id).innerHTML = '<div class="empty">Sin datos.</div>'; return; }
  const trozo = (p, c) => `<i title="${esc(p.nombre)}: ${gb(p.mb)}" style="width:${100 * p.mb / ancho}%;background:${c}"></i>`;
  const colorDe = (p, i) => p.color || (i < COLORES.length ? `var(${COLORES[i]})` : "var(--muted)");
  $(id).innerHTML = `<div class="zonas">${partes.map((p, i) => trozo(p, colorDe(p, i))).join("")}</div><div class="zonas-ley">` +
    partes.map((p, i) => `<span><i style="background:${colorDe(p, i)}"></i>${esc(p.nombre)} <b>${gb(p.mb)}</b></span>`).join("") +
    (total ? `<span><i style="background:var(--surface2)"></i>Libre <b>${gb(libre)}</b></span>` : "") + "</div>";
}

// ── Mapa de calor en canvas: un solo tono, de fondo a color ──
function calor(id, filas, o = {}) {
  const cont = $(id); if (!visible(id)) return;
  if (!filas.length || !filas[0].length) { cont.innerHTML = `<div class="empty">${o.vacio || "Sin datos."}</div>`; return; }
  const nf = filas.length, nc = filas[0].length, alto = o.alto || Math.max(8, Math.min(20, 520 / nf)), izq = o.nombres ? 74 : 0;
  cont.innerHTML = `<div style="display:flex">${o.nombres ? `<div class="calor-ejes" style="width:${izq}px">${o.nombres.map(n => `<div style="height:${alto}px;line-height:${alto}px">${alto >= 9 ? esc(n) : ""}</div>`).join("")}</div>` : ""}<canvas style="flex:1;min-width:0;height:${nf * alto}px"></canvas></div>${o.eje ? `<div class="calor-pie" style="margin-left:${izq}px">${o.eje.map(e => `<span>${esc(e)}</span>`).join("")}</div>` : ""}<div class="tip"></div>`;
  const c = cont.querySelector("canvas"), tip = cont.lastChild, w = c.clientWidth, g = c.getContext("2d"), dpr = devicePixelRatio || 1;
  c.width = w * dpr; c.height = nf * alto * dpr; g.scale(dpr, dpr);
  const plano = filas.flat().filter(v => v > 0).sort((a, b) => a - b), max = o.max || plano[Math.min(plano.length - 1, Math.floor(plano.length * 0.99))] || 1;
  g.fillStyle = color("--surface2"); g.fillRect(0, 0, w, nf * alto); g.fillStyle = color("--s1");
  const hueco = o.hueco || 0, an = w / nc;
  filas.forEach((f, i) => f.forEach((v, j) => { if (v > 0) { g.globalAlpha = Math.max(0.06, Math.min(1, (v / max) ** (o.gamma || 0.5))); g.fillRect(j * an, i * alto, Math.max(an - hueco, 0.6), alto - Math.min(1, hueco || (alto > 9 ? 1 : 0))); } }));
  c.onmousemove = ev => {
    const r = c.getBoundingClientRect(), j = Math.min(nc - 1, Math.floor((ev.clientX - r.left) / r.width * nc)), i = Math.min(nf - 1, Math.floor((ev.clientY - r.top) / alto));
    tip.innerHTML = o.texto(Math.max(i, 0), Math.max(j, 0), filas[Math.max(i, 0)][Math.max(j, 0)]); tip.style.display = "block";
    tip.style.left = Math.min(izq + j * an + 24, cont.clientWidth - tip.offsetWidth - 6) + "px"; tip.style.top = Math.min(i * alto + 14, nf * alto) + "px";
  };
  c.onmouseleave = () => tip.style.display = "none";
}

// ── Matriz de dispersión: cada variable contra las demás; en la diagonal, su distribución ──
function dispersion(id, puntos, ejes, grupos) {
  const cont = $(id); if (!visible(id)) return;
  puntos = puntos.filter(p => ejes.every(e => num(e.v(p))));
  if (puntos.length < 3) { cont.innerHTML = '<div class="empty">Hacen falta al menos 3 puntos.</div>'; return; }
  const n = ejes.length, m = 6;
  cont.innerHTML = '<canvas style="width:100%;display:block"></canvas><div class="tip"></div>';
  const c = cont.firstChild, tip = cont.lastChild, w = c.clientWidth, lado = w / n, altoC = Math.min(lado, 170), h = altoC * n, dpr = devicePixelRatio || 1, g = c.getContext("2d");
  c.style.height = h + "px"; c.width = w * dpr; c.height = h * dpr; g.scale(dpr, dpr);
  const rango = ejes.map(e => { const v = puntos.map(e.v), a = Math.min(...v), b = Math.max(...v); return [a, b > a ? b : a + 1]; });
  const X = (k, v) => m + (v - rango[k][0]) / (rango[k][1] - rango[k][0]) * (lado - 2 * m), Y = (k, v) => altoC - m - (v - rango[k][0]) / (rango[k][1] - rango[k][0]) * (altoC - 2 * m);
  const tinta = color("--ink"), gris = color("--muted"), linea = color("--line"), pal = COLORES.map(color);
  g.font = "11px system-ui";
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    g.save(); g.translate(j * lado, i * altoC); g.strokeStyle = linea; g.strokeRect(0.5, 0.5, lado - 1, altoC - 1);
    if (i === j) {
      const cubos = Array(16).fill(0); puntos.forEach(p => cubos[Math.min(15, Math.floor((ejes[i].v(p) - rango[i][0]) / (rango[i][1] - rango[i][0]) * 16))]++);
      const max = Math.max(...cubos), an = (lado - 2 * m) / 16; g.fillStyle = gris; g.globalAlpha = 0.45;
      cubos.forEach((v, k) => { const a = v / max * (altoC - 44); g.fillRect(m + k * an, altoC - m - a, an - 1, a); });
      g.globalAlpha = 1; g.fillStyle = tinta; g.fillText(IDIOMA.T(ejes[i].nombre), m + 2, 16); g.fillStyle = gris; g.fillText(`${corto(+rango[i][0].toPrecision(3))} – ${corto(+rango[i][1].toPrecision(3))}`, m + 2, 30);
    } else {
      puntos.forEach((p, k) => { const nuevo = k === puntos.length - 1; g.globalAlpha = nuevo ? 1 : 0.5; g.fillStyle = pal[Math.min(grupos(p), 5)]; g.beginPath(); g.arc(X(j, ejes[j].v(p)), Y(i, ejes[i].v(p)), nuevo ? 4.5 : 2.2, 0, 7); g.fill(); if (nuevo) { g.strokeStyle = tinta; g.stroke(); } });
    }
    g.restore();
  }
  c.onmousemove = ev => {
    const r = c.getBoundingClientRect(), px = (ev.clientX - r.left), py = (ev.clientY - r.top), j = Math.floor(px / lado), i = Math.floor(py / altoC);
    let mejor = null, d = 144;
    if (i !== j && i < n && j < n) puntos.forEach(p => { const q = (X(j, ejes[j].v(p)) + j * lado - px) ** 2 + (Y(i, ejes[i].v(p)) + i * altoC - py) ** 2; if (q < d) { d = q; mejor = p; } });
    if (!mejor) { tip.style.display = "none"; return; }
    tip.innerHTML = `${esc(mejor.modelo ? mejor.modelo + marcaTexto(mejor.modelo) : "")}${mejor.t ? " · " + new Date(mejor.t * 1000).toLocaleString() : ""}` + ejes.map(e => `<br>${e.nombre}: <b>${fmt(e.v(mejor), e.d || 0)}</b>`).join(""); tip.style.display = "block";
    tip.style.left = Math.min(px + 24, cont.clientWidth - tip.offsetWidth - 6) + "px"; tip.style.top = Math.min(py + 10, h - 60) + "px";
  };
  c.onmouseleave = () => tip.style.display = "none";
}
const CAPAS = ["primera capa", "última capa"], TRAMOS = l => l.length ? [fmt(l[0].desde, 1), fmt(l[l.length - 1].hasta, 1)] : ["", ""];
const porNombre = (id, filas, series, vacio, pie) => filas.length ? barras(id, filas, series, pie) : visible(id) && ($(id).innerHTML = `<div class="empty">${vacio}</div>`);

// ═══ Bloques que se pliegan: cada uno recuerda si estaba abierto y, cerrado, no pide nada ═══
const plegados = (() => { try { return JSON.parse(localStorage.getItem("xeiron.bloques")) || {}; } catch { return {}; } })();
const bloque = (id, titulo, nota, html, abierto = true) => `<details class="bloque" id="${id}"${abierto ? " open" : ""}><summary><h2>${titulo}</h2><span class="small">${nota}</span></summary><div class="dentro">${html}</div></details>`;
function recordar(vistaId, alAbrir) {
  document.querySelectorAll(`#v-${vistaId} .bloque`).forEach(b => {
    const defecto = b.open;
    if (typeof plegados[b.id] === "boolean") b.open = plegados[b.id];
    b.ontoggle = () => { if ((plegados[b.id] ?? defecto) === b.open) return; plegados[b.id] = b.open; localStorage.setItem("xeiron.bloques", JSON.stringify(plegados)); if (b.open && vista === vistaId) alAbrir(); };
  });
}

// ═══ Monitor: el equipo ═══
$("mo-trozos-caja").innerHTML = `<div class="trozos" id="mo-trozos" style="margin-top:12px"></div><div class="small" id="mo-trozos-n" style="margin:8px 0"></div>${leyenda([["Reutilizado", "--s3"], ["Leído", "--s1"], ["Generado", "--s2"], ["Libre", "--surface2"]])}`;
$("v-monitor").insertAdjacentHTML("beforeend", bloque("mt-equipo", "Tarjeta gráfica y equipo", "memoria, uso, temperatura y consumo", `
<div class="cards">${ficha("GPU 0", "eq-g0")}${ficha("VRAM de la GPU 0", "eq-v0")}${ficha("GPU 1", "eq-g1")}${ficha("CPU", "eq-cpu")}${ficha("RAM", "eq-ram")}${ficha("PCIe GPU 0", "eq-pcie")}${ficha("Disco", "eq-disco")}${ficha("Red", "eq-red")}</div>
<div class="grid2">${caja("VRAM de la GPU 0: qué hay en cada zona", "eq-vram0")}${caja("RAM: qué hay en cada zona", "eq-zram")}
${caja("Uso (%)", "eq-h4", leyenda([["GPU 0", "--s1"], ["CPU", "--s2"], ["GPU 1", "--s3"]]))}${caja("Memoria (%)", "eq-h1", leyenda([["VRAM GPU 0", "--s1"], ["RAM", "--s2"]]))}
${caja("Temperaturas (°C)", "eq-h2", leyenda([["GPU 0", "--s1"], ["CPU", "--s2"], ["GPU 1", "--s3"]]))}${caja("Consumo de las GPU (W)", "eq-h3", leyenda([["GPU 0", "--s1"], ["GPU 1", "--s3"]]))}
${caja("Disco (MB/s)", "eq-h5", leyenda([["Lee", "--s1"], ["Escribe", "--s2"]]))}${caja("PCIe de la GPU 0 (MB/s)", "eq-h6", leyenda([["Recibe", "--s1"], ["Envía", "--s2"]]))}
${caja("Carga de cada núcleo (%)", "eq-nucleos")}${caja("VRAM de la GPU 1", "eq-vram1")}</div>
<div class="grid2"><section class="panel"><div class="panel-bar"><h2>Memoria por programa</h2></div><div class="tabla" id="eq-proc"></div></section>
<section class="panel"><div class="panel-bar"><h2>Discos</h2></div><div class="tabla" id="eq-discos"></div></section></div>`)
+ bloque("mt-motor", "El modelo por dentro", "capa por capa; al abrirlo mide tiempos mientras lee un prompt", `
<div id="mo-vacio" class="panel empty" hidden></div><div id="mo-cuerpo">
<div class="cards">${ficha("Pesos", "mo-pesos")}${ficha("KV-cache", "mo-kv")}${ficha("Última lectura", "mo-pre")}</div>
<div class="grid2">${caja("Memoria por sección", "mo-zonas")}${caja("KV-cache por capa (MiB)", "mo-kvc", leyenda([["Ocupado", "--s1"], ["Reservado y libre", "--s4"]]))}
${caja("Tiempo de cada trozo del prefill (ms)", "mo-tt", "", "El último trozo no se mide hasta que sale el primer token.")}${caja("Tiempo de cada capa en el prefill (ms)", "mo-tc", "", "Se mide con este bloque abierto mientras se lee un prompt.")}
${caja("Pesos de cada capa (MiB)", "mo-pc", leyenda([["Atención", "--s1"], ["MLP", "--s2"], ["Normas", "--s3"]]))}${caja("Bits por peso de cada capa", "mo-bc")}</div>
<section class="panel"><div class="panel-bar"><h2>Capas</h2></div><div class="tabla" id="mo-tabla"></div></section></div>`, false)
+ bloque("mt-atencion", "A qué mira el modelo", "atención en vivo; abierto frena la generación alrededor de un 10 %", `
<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><div class="fila">
 <label class="small">Ver <select id="at-capa"><option value="">todas las capas</option></select></label>
 <label class="small">Capturar <select id="at-cada"><option value="0">automático</option><option value="1">cada token</option><option value="4">cada 4 tokens</option><option value="16">cada 16 tokens</option></select></label>
 <button id="at-parar">Congelar</button><button id="at-png">Guardar imagen</button><button id="at-json">Guardar datos</button></div><span class="small" id="at-estado"></span></div>
 <div class="cuerpo"><input type="range" id="at-barra" min="0" max="0" value="0" style="width:100%" aria-label="Momento"><div id="at-titulo" class="small"></div></div>
 <div class="grafica" id="at-mapa"></div><div class="nota small">Cada columna es un tramo del contexto, del principio (izquierda) al token actual (derecha). Más intenso, más atención. En automático la captura frena la generación un 10 % aproximadamente; las demás opciones, bastante más.</div></section>
<div class="grid2"><section class="panel"><div class="panel-bar"><h2>A qué tokens mira más</h2></div><div class="tabla" id="at-top"></div></section>
${caja("Dispersión de la atención (bits de entropía)", "at-ent", "", "Baja: mira a pocos tokens. Alta: reparte la atención.")}
${caja("Entropía media a lo largo de la respuesta", "at-hist")}</div>`, false));

/** Todo el monitor con una sola consulta al motor; lo que cuesta medir solo se pide si su bloque está abierto. */
async function monitor() {
  const at = $("mt-atencion").open, mt = $("mt-motor").open; let m = null, fallo = "";
  if ($("mt-ahora").open || $("mt-equipo").open || mt || at) {
    try { m = (await interior(at ? `mirar=1&mapas=1&capa=${$("at-capa").value}&cada=${$("at-cada").value}&desde=${ultimoT}` : mt ? "mirar=1" : "")).modelos[0]; if (!m) fallo = "No hay ningún modelo cargado."; }
    catch (e) { fallo = e.message; }
  }
  const ya = m && m.trozos.activa && m.trozos.lista.filter(x => x.ms).pop(); leyendoA = ya ? 1000 * ya.n / ya.ms : null;
  $("mo-trozos-caja").hidden = !m; if (m && $("mt-ahora").open) pintarTrozos(m.kv, m.trozos);
  if ($("mt-equipo").open) await equipo(m);
  if (mt) motor(m, fallo);
  if (at) atencion(m, fallo);
}
let ultimoReparto = null, repartoT = 0;
async function equipo(m) {
  const e = ultimoEstado; if (!e) return;
  const p = e.equipo || {}, r = p.ram || {}, [g0 = {}, g1 = {}] = p.gpus || [], h = e.historial;
  const dos = !!g1.nombre; for (const id of ["eq-g1", "eq-vram1"]) $(id).parentElement.hidden = !dos;      // con una sola tarjeta no se enseña una segunda vacía
  const v0 = num(g0.usada_mb) ? g0.usada_mb : ((e.telemetria || {}).gpu || {}).vram_used_mb, t0 = g0.total_mb || ((e.telemetria || {}).gpu || {}).vram_total_mb;
  pon("eq-v0", num(v0) ? `${fmt(v0 / 1024, 1)} <small>de ${fmt(t0 / 1024, 1)} GiB</small>` : "—", num(v0) ? `${gb(t0 - v0)} libres` : "");
  pon("eq-cpu", num(p.cpu) ? `${fmt(p.cpu)} <small>%${num(p.cpu_temp) ? ` · ${fmt(p.cpu_temp)} °C` : ""}</small>` : "—", p.aviso || `${(p.nucleos || []).length} hilos · ${fmt(p.cpu_mhz)} MHz`);
  $("eq-cpu").title = p.cpu_temp_fuente ? "Temperatura leída de " + p.cpu_temp_fuente : "Abre MSI Afterburner para ver la temperatura";
  pon("eq-ram", num(r.pct) ? `${fmt(r.usada_mb / 1024, 1)} <small>de ${fmt(r.total_mb / 1024, 1)} GiB</small>` : "—", num(r.swap_usada_mb) ? `en disco: ${gb(r.swap_usada_mb)}` : "");
  for (const [g, id] of [[g0, "eq-g0"], [g1, "eq-g1"]])
    pon(id, num(g.uso) ? `${fmt(g.uso)} <small>% · ${fmt(g.temp)} °C</small>` : "—", g.nombre ? `${g.nombre.replace("NVIDIA GeForce ", "")} · ${fmt(g.vatios)} de ${fmt(g.limite_w)} W${num(g.mhz) ? ` · ${fmt(g.mhz)} MHz` : ""} · ventilador ${fmt(g.ventilador)} %` : "no hay");
  pon("eq-pcie", num(g0.pcie_rx_mb) ? `${corto(g0.pcie_rx_mb)} <small>MB/s recibe</small>` : "—", g0.pcie ? `envía ${mbs(g0.pcie_tx_mb)} · Gen${g0.pcie[0]} x${g0.pcie[1]}` : "");
  pon("eq-disco", mbs(p.disco_lee), `lee · escribe ${mbs(p.disco_escribe)}`); pon("eq-red", mbs(p.red_baja), `baja · sube ${mbs(p.red_sube)}`);
  const s = (k, c, nombre, u, d) => ({ k, color: c, nombre, u, d });
  lineas("eq-h1", h, [s("vram_pct", "--s1", "VRAM GPU 0", "%"), s("ram_pct", "--s2", "RAM", "%")], 100);
  lineas("eq-h2", h, [s("temp", "--s1", "GPU 0", "°C"), s("cpu_temp", "--s2", "CPU", "°C"), s("gpu2_temp", "--s3", "GPU 1", "°C")], 100);
  lineas("eq-h3", h, [s("power", "--s1", "GPU 0", "W"), s("vatios2", "--s3", "GPU 1", "W")]);
  lineas("eq-h4", h, [s("gpu_util", "--s1", "GPU 0", "%"), s("cpu", "--s2", "CPU", "%"), s("gpu2_uso", "--s3", "GPU 1", "%")], 100);
  lineas("eq-h5", h, [s("disco_lee", "--s1", "Lee", "MB/s", 1), s("disco_escribe", "--s2", "Escribe", "MB/s", 1)]);
  lineas("eq-h6", h, [s("pcie_rx", "--s1", "Recibe", "MB/s"), s("pcie_tx", "--s2", "Envía", "MB/s")]);
  if (visible("eq-nucleos")) $("eq-nucleos").innerHTML = `<div class="nucleos">${(p.nucleos || []).map((v, i) => `<div title="Hilo ${i}: ${fmt(v)} %"><i style="height:${Math.max(v, 1)}%"></i><span>${i}</span></div>`).join("")}</div>`;
  try {
    if (Date.now() - repartoT > 5000) { repartoT = Date.now(); ultimoReparto = await lee("equipo/reparto"); }
    const rep = ultimoReparto || {}, v = rep.vram || {};
    pintarVram(g0, v[0] || [], m, e); zonas("eq-vram1", (v[1] || []).map(x => ({ nombre: x.nombre, mb: x.mb })), g1.total_mb);
    pintarRam(r, rep.ram || [], m);
    const gpu = n => Object.entries(v).map(([i, l]) => { const x = l.find(y => y.nombre === n); return x ? `GPU ${i}: ${gb(x.mb)}` : ""; }).filter(Boolean).join(" · ");
    $("eq-proc").innerHTML = tabla(["Programa", "Procesos", "RAM", "VRAM"], (rep.ram || []).map(x => `<tr><td>${esc(x.nombre)}</td><td>${fmt(x.procesos)}</td><td>${gb(x.mb)}</td><td>${gpu(x.nombre) || "—"}</td></tr>`), rep.error ? esc(rep.error) : "Leyendo los procesos…");
    $("eq-discos").innerHTML = tabla(["Unidad", "Usado", "Libre", "Total"], (rep.discos || []).map(d => `<tr><td>${esc(d.unidad)}</td><td style="min-width:140px"><div class="bar"><i style="width:${d.pct}%"></i></div><span class="small">${fmt(d.pct)} %</span></td><td>${fmt(d.libre_gb)} GB</td><td>${fmt(d.total_gb)} GB</td></tr>`), "Sin datos.");
  } catch (err) { $("eq-proc").innerHTML = `<div class="empty">${esc(err.message)}</div>`; }
}
// Lo que ocupa el modelo lo dice el servidor; el resto del proceso y los demás programas, Windows
function pintarVram(g, procesos, m, e) {
  const nuestro = procesos.find(x => x.nombre === "Servidor XEIRON"), otros = procesos.filter(x => x !== nuestro).reduce((a, x) => a + x.mb, 0), partes = [];
  const mod = m;
  if (mod) {
    const pesos = mod.memoria.vram_mb, kv = mod.kv.reservado_mb, t = mod.memoria.torch_mb || {};
    partes.push({ nombre: "Pesos", mb: pesos }, { nombre: "KV-cache", mb: kv }, { nombre: "Grafos y cálculo", mb: t.trabajo }, { nombre: "Reserva de PyTorch", mb: t.cache });
    const resto = nuestro ? nuestro.mb - pesos - kv - (t.trabajo || 0) - (t.cache || 0) : 0;
    partes.push({ nombre: "Controlador CUDA", mb: resto });
  } else if (nuestro) partes.push({ nombre: "Servidor XEIRON", mb: nuestro.mb });
  if (procesos.length) partes.push(...(mod || nuestro ? [{ nombre: "Otros programas", mb: otros, color: "var(--muted)" }] : procesos.map(x => ({ nombre: x.nombre, mb: x.mb }))));
  zonas("eq-vram0", partes, g.total_mb);
}
function pintarRam(r, procesos, m) {
  if (!r.total_mb) return zonas("eq-zram", [], 0);
  const mios = procesos.filter(x => /XEIRON|Conector|Panel|Basalt|Hermes|OpenClaw|ComfyUI/.test(x.nombre)), otros = procesos.filter(x => !mios.includes(x)).reduce((a, x) => a + x.mb, 0), mod = m, partes = [];
  for (const x of mios.slice(0, 4)) {
    if (x.nombre === "Servidor XEIRON" && mod) {
      const enRam = mod.memoria.ram_mb, pre = mod.memoria.prefijo_ram_mb || 0;
      partes.push({ nombre: "Servidor: embeddings", mb: enRam }, { nombre: "Servidor: caché de prefijo", mb: pre }, { nombre: "Servidor: resto", mb: Math.max(x.mb - enRam - pre, 0) });
    } else partes.push({ nombre: x.nombre, mb: x.mb });
  }
  const contado = partes.reduce((a, x) => a + x.mb, 0);
  partes.push({ nombre: "Otros programas y sistema", mb: Math.max(r.usada_mb - contado, 0), color: "var(--muted)" });
  zonas("eq-zram", partes, r.total_mb);
}

// ═══ Monitor: el modelo por dentro (secciones, KV-cache y trozos) ═══
let cacheInterior = { t: 0, v: null };
async function interior(opciones = "") {
  if (ultimoEstado && !ultimoEstado.xeiron_ok) throw new Error("El servidor está apagado.");
  if (!opciones && Date.now() - cacheInterior.t < 1500) return cacheInterior.v;
  const v = await lee("motor?" + opciones); cacheInterior = { t: Date.now(), v };
  return v;
}
function motor(m, fallo) {
  $("mo-vacio").hidden = !!m; $("mo-cuerpo").hidden = !m;
  if (!m) { $("mo-vacio").textContent = fallo; return; }
  const mem = m.memoria, kv = m.kv, t = m.trozos, capas = mem.capas, tm = m.tiempos_capa_ms || [];
  pon("mo-pesos", gb(mem.vram_mb), `${capas.length} capas · ` + (mem.ram_mb ? `más ${gb(mem.ram_mb)} en RAM` : "todo en VRAM"));
  const det = (((ultimoEstado && ultimoEstado.telemetria) || {}).models || []).find(x => x.model_id === m.model_id) || {}, formato = (kv.capas.find(c => c.tipo === "global") || {}).formato;
  pon("mo-kv", gb(kv.reservado_mb), [`${gb(kv.usado_mb)} con datos`, formato, det.chats && det.chats.count && `${det.chats.count} chats en RAM`].filter(Boolean).join(" · "));
  const medidos = t.lista.filter(x => x.ms), nTok = medidos.reduce((a, x) => a + x.n, 0), nMs = medidos.reduce((a, x) => a + x.ms, 0);
  pon("mo-pre", nMs ? `${corto(1000 * nTok / nMs)} <small>tok/s</small>` : "—", t.lista.length ? `${t.lista.length} trozos de hasta ${fmt(t.tamano || t.lista[0].n)}` : "sin prompt todavía");
  zonas("mo-zonas", [...mem.grupos.map(g => ({ nombre: g.parte + (g.vram_mb ? "" : " (en RAM)"), mb: g.vram_mb })), { nombre: "KV-cache", mb: kv.reservado_mb, color: "var(--muted)" }].filter(x => x.mb), 0);
  const cap = x => ({ ...x, etiqueta: `Capa ${x.capa}${x.tipo ? " · " + x.tipo.replace("_attention", "").replace("full", "global").replace("sliding", "ventana").replace("linear", "lineal") : ""}` });
  porNombre("mo-kvc", kv.capas.map(cap), [{ nombre: "Ocupado", v: f => f.usado_mb, color: "--s1", d: 2 }, { nombre: "Libre", v: f => f.mb - f.usado_mb, color: "--s4", d: 2 }], "Sin KV-cache.", CAPAS);
  porNombre("mo-tt", medidos.map(x => ({ ...x, etiqueta: `Tokens ${fmt(x.desde)} a ${fmt(x.desde + x.n)}` })), [{ nombre: "ms", v: f => f.ms, color: "--s1" }], "Los prompts de un solo trozo no dan tiempos por trozo.", ["principio del prompt", "final"]);
  porNombre("mo-tc", tm.map((v, i) => cap({ capa: i, tipo: (capas[i] || {}).tipo, v })), [{ nombre: "ms", v: f => f.v, color: "--s1", d: 2 }], "Manda un prompt con este bloque abierto.", CAPAS);
  porNombre("mo-pc", capas.map(cap), [{ nombre: "Atención", v: f => f.atencion_mb, color: "--s1", d: 1 }, { nombre: "MLP", v: f => f.mlp_mb, color: "--s2", d: 1 }, { nombre: "Normas", v: f => f.normas_mb, color: "--s3", d: 2 }], "Sin datos.", CAPAS);
  porNombre("mo-bc", capas.map(cap), [{ nombre: "Bits", v: f => f.bits, color: "--s1", d: 2 }], "Sin datos.", CAPAS);
  $("mo-tabla").innerHTML = tabla(["Capa", "Tipo", "Bits", "Pesos", "KV formato", "KV reservado", "KV ocupado", "Prefill"], capas.map((c, i) => { const k = kv.capas[i] || {}; return `<tr><td>${c.capa}</td><td>${esc(k.tipo || c.tipo)}</td><td>${fmt(c.bits, 2)}</td><td>${fmt(c.mb, 1)} MiB</td><td>${esc(k.formato || "—")}</td><td>${fmt(k.mb, 1)} MiB</td><td>${k.capacidad ? fmt(100 * k.tokens / k.capacidad) + " %" : "fijo"}</td><td>${num(tm[i]) ? fmt(tm[i], 2) + " ms" : "—"}</td></tr>`; }), "Sin capas.");
}
function pintarTrozos(kv, t) {
  const tam = t.tamano || 2048, n = Math.ceil((kv.ctx || 0) / tam), leidos = t.lista.reduce((a, x) => a + x.n, t.reutilizados), actual = t.lista.find(x => x.en_curso);
  let s = "";
  for (let i = 0; i < n && i < 1200; i++) {
    const a = i * tam, b = Math.min(a + tam, kv.ctx), parte = (x0, x1) => Math.max(0, Math.min(b, x1) - Math.max(a, x0)) / (b - a) * 100;
    const r = parte(0, t.reutilizados), l = parte(t.reutilizados, leidos), g = parte(t.prompt, t.prompt + t.generados), vivo = actual && a <= actual.desde && b > actual.desde;
    s += `<i class="${vivo ? "vivo" : ""}" title="Tokens ${fmt(a)} a ${fmt(b)}: ${fmt(r + l + g)} % ocupado" style="background:linear-gradient(90deg,var(--s3) ${r}%,var(--s1) ${r}% ${r + l}%,var(--s2) ${r + l}% ${r + l + g}%,var(--surface2) ${r + l + g}%)"></i>`;
  }
  $("mo-trozos").innerHTML = s;
  $("mo-trozos-n").textContent = `Cada casilla son ${fmt(tam)} tokens.` + (t.activa ? "" : ` Prompt ${fmt(t.prompt)} (${fmt(t.reutilizados)} reutilizados) · generados ${fmt(t.generados)} · última petición.`);
}

// ═══ Monitor: atención en vivo ═══
let recibidos = [], momentos = [], elegido = -1, congelada = false, ultimoT = 0;   // cada momento llega una sola vez
function atencion(modelo, fallo) {
  if (!modelo) { $("at-estado").textContent = fallo; if (!momentos.length) $("at-mapa").innerHTML = `<div class="empty">${esc(fallo)}</div>`; return; }
  const a = modelo.atencion;
  if ($("at-capa").options.length !== a.capas.length + 1) $("at-capa").innerHTML = '<option value="">todas las capas</option>' + a.capas.map(i => `<option value="${i}">capa ${i}, por cabezas</option>`).join("");
  if (!a.activa) { $("at-estado").textContent = "apagada"; $("at-mapa").innerHTML = '<div class="empty">Para ver la atención, activa XEIRON_MONITOR_ATENCION en Ajustes y reinicia el servidor.</div>'; return; }
  const capa = $("at-capa").value === "" ? null : +$("at-capa").value, nuevos = a.momentos.filter(m => m.t > ultimoT);
  if (nuevos.length) ultimoT = nuevos[nuevos.length - 1].t;
  recibidos = [...recibidos, ...nuevos].filter(m => m.capa === capa).slice(-60);
  $("at-estado").textContent = a.error ? "Error: " + a.error : recibidos.length ? `${recibidos.length} momentos · ${fmt(recibidos[recibidos.length - 1].ms, 1)} ms por captura` : "esperando a que el modelo genere";
  if (congelada) return;
  momentos = recibidos; elegido = momentos.length - 1; pintarMomento();
}
function pintarMomento() {
  const m = momentos[elegido], b = $("at-barra"); b.max = Math.max(momentos.length - 1, 0); b.value = Math.max(elegido, 0);
  if (!m) { $("at-mapa").innerHTML = '<div class="empty">Deja este bloque abierto y pide algo al modelo desde el chat.</div>'; return; }
  const tramo = j => [Math.ceil(j * (m.posicion + 1) / m.columnas), Math.ceil((j + 1) * (m.posicion + 1) / m.columnas) - 1];
  $("at-titulo").innerHTML = `Token ${fmt(m.token)} de la respuesta: <b>${esc(JSON.stringify(m.texto))}</b> · posición ${fmt(m.posicion)} · ${m.capa === null ? "media de las cabezas de cada capa" : "capa " + m.capa} · ${hora(m.t)}`;
  calor("at-mapa", m.mapa, { nombres: m.filas, eje: ["inicio", m.prompt <= m.posicion ? `respuesta desde el ${fmt(100 * m.prompt / (m.posicion + 1))} %` : "", "ahora"], gamma: 0.45,
    texto: (i, j, v) => { const [x, y] = tramo(j); return `${esc(m.filas[i])}<br>Tokens ${fmt(x)}${y > x ? " a " + fmt(y) : ""}${x >= m.prompt ? " (respuesta)" : ""}<br>Atención: <b>${fmt(100 * v, 2)} %</b>`; } });
  $("at-top").innerHTML = tabla(["Posición", "Token", "Atención"], m.principales.map(p => `<tr><td>${fmt(p.pos)}${p.pos >= m.prompt ? " (respuesta)" : ""}</td><td class="mono">${esc(JSON.stringify(p.texto))}</td><td style="min-width:150px"><div class="bar"><i style="width:${100 * p.peso / m.principales[0].peso}%"></i></div><span class="small">${fmt(100 * p.peso, 2)} %</span></td></tr>`), "Sin datos.");
  barras("at-ent", m.entropia.map((v, i) => ({ v, etiqueta: esc(m.filas[i]) })), [{ nombre: "Bits", v: f => f.v, color: "--s1", d: 2 }], [m.filas[0], m.filas[m.filas.length - 1]]);
  lineas("at-hist", momentos.map(x => ({ t: x.t, e: x.entropia.reduce((p, q) => p + q, 0) / x.entropia.length })), [{ k: "e", color: "--s1", nombre: "Entropía", u: "bits", d: 2 }]);
}
$("at-barra").oninput = ev => { elegido = +ev.target.value; congelada = true; $("at-parar").textContent = "Seguir en vivo"; pintarMomento(); };
$("at-parar").onclick = () => { congelada = !congelada; $("at-parar").textContent = congelada ? "Seguir en vivo" : "Congelar"; if (!congelada) monitor(); };
$("at-capa").onchange = () => { recibidos = momentos = []; congelada = false; $("at-parar").textContent = "Congelar"; monitor(); };
const bajar = (nombre, blob) => { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = nombre; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); };
$("at-json").onclick = () => momentos[elegido] && bajar(`atencion_token${momentos[elegido].token}.json`, new Blob([JSON.stringify(momentos[elegido])], { type: "application/json" }));
$("at-png").onclick = () => { const c = $("at-mapa").querySelector("canvas"); if (c) c.toBlob(b => bajar(`atencion_token${momentos[elegido].token}.png`, b)); };

// ═══ Estadísticas ═══
const DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"], FIN = { stop: "completas", length: "cortadas por longitud", cancelado: "canceladas", error: "con error" };
vistaNueva("estadisticas", "Estadísticas", `
<div class="fila" style="margin-bottom:12px"><label class="small">Periodo <select id="es-dias"><option value="1">Último día</option><option value="7">7 días</option><option value="30" selected>30 días</option><option value="0">Todo</option></select></label>
 <label class="small">Modelo <select id="es-modelo"><option value="">todos</option></select></label><label class="small">Precio kWh <input type="number" id="es-kwh" step="0.01" min="0" style="width:80px"> €</label>
 <span class="small" style="margin-left:auto">CSV:</span><button data-csv="peticiones">Peticiones</button><button data-csv="usos">Usos</button><button data-csv="equipo">Equipo</button></div>
${bloque("es-totales", "Totales y día a día", "", `<div class="cards">${ficha("Peticiones", "es-n")}${ficha("Tokens generados", "es-g")}${ficha("Tokens de entrada", "es-p")}${ficha("Reutilizado de la caché", "es-r")}${ficha("Lectura ahorrada", "es-a")}${ficha("Tiempo de trabajo", "es-h")}${ficha("Velocidad", "es-v")}${ficha("Primer token", "es-t")}${ficha("Electricidad de las GPU", "es-w")}</div>
<div class="grid2">${caja("Tokens de entrada por día", "es-d1", leyenda([["Leídos", "--s1"], ["Reutilizados", "--s3"]]))}${caja("Tokens generados por día", "es-d2")}${caja("Peticiones por día", "es-d3")}${caja("Horas de trabajo por día", "es-d4")}</div>
<section class="panel"><div class="panel-bar"><h2>Modelos</h2><span class="small">velocidades: mediana</span></div><div class="tabla" id="es-modelos"></div></section>`)}
${bloque("es-peticiones", "Petición a petición", "desde que arrancó el servidor; no depende del periodo", `
 <div class="grid2">
  <section class="panel"><div class="panel-bar"><h2>Velocidad de prefill (tokens/s)</h2></div><div class="grafica" id="b-prefill"></div></section>
  <section class="panel"><div class="panel-bar"><h2>Velocidad de generación (tokens/s)</h2></div><div class="grafica" id="b-decode"></div></section>
  <section class="panel"><div class="panel-bar"><h2>Tiempo hasta el primer token (s)</h2></div><div class="grafica" id="b-ttft"></div></section>
  <section class="panel"><div class="panel-bar"><h2>Tokens del prompt</h2><div class="leyenda"><span><i style="background:var(--s1)"></i>Reutilizados</span><span><i style="background:var(--s2)"></i>Procesados</span></div></div><div class="grafica" id="b-prompt"></div></section>
  <section class="panel"><div class="panel-bar"><h2>Tokens generados</h2></div><div class="grafica" id="b-gen"></div></section>
  <section class="panel"><div class="panel-bar"><h2>VRAM pico al generar (GiB)</h2></div><div class="grafica" id="b-vram"></div></section>
 </div>
 <section class="panel"><div class="panel-bar"><h2>Peticiones</h2><span class="small">las más recientes primero</span><span style="margin-left:auto;display:flex;gap:8px;align-items:center;font-size:12px"><input type="text" id="pe-buscar" placeholder="Buscar modelo o fin" aria-label="Buscar modelo o fin"><select id="pe-fin"><option value="">Todas</option><option value="mal">Terminadas con fallo o cortadas</option></select></span></div><div class="tabla" id="sesiones"></div></section>`)}
${bloque("es-reparto", "Cómo se reparte", "a qué horas, a qué velocidad y cómo acaban", `<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>Matriz de dispersión</h2><div class="fila"><span id="es-ley"></span><label class="small">Datos <select id="es-dis"><option value="p">peticiones</option><option value="e">equipo en vivo</option></select></label></div></div><div class="grafica" id="es-matriz"></div><div class="nota small">Cada punto es una petición o una lectura; el punto grande con borde es el último. En la diagonal, cómo se reparte cada medida.</div></section>
<div class="grid2">${caja("Cuándo se usa (peticiones por hora)", "es-calor")}${caja("Velocidad de generación (peticiones por tramo de tok/s)", "es-hv")}${caja("Primer token (peticiones por tramo de segundos)", "es-ht")}
<section class="panel"><div class="panel-bar"><h2>Cómo acaban las peticiones</h2></div><div class="tabla" id="es-fin"></div></section></div>`)}
${bloque("es-agentes", "Trabajo de los agentes", "encargos, herramientas y órdenes", `
<div class="grid2">${caja("Pasos por encargo", "es-ap")}${caja("Tokens por encargo", "es-at", leyenda([["Entrada", "--s1"], ["Salida", "--s2"]]))}
<section class="panel"><div class="panel-bar"><h2>Herramientas del agente</h2><span class="small" id="es-ae"></span></div><div class="tabla" id="es-ah"></div></section>
<section class="panel"><div class="panel-bar"><h2>Herramientas MCP y órdenes del panel</h2></div><div class="tabla" id="es-acciones"></div></section></div>`)}
${bloque("es-equipo", "Equipo a lo largo del periodo", '<span id="es-eq-n"></span>', `
<div class="grid2">${caja("Temperaturas máximas (°C)", "es-e1", leyenda([["CPU", "--s1"], ["GPU 0", "--s2"], ["GPU 1", "--s3"]]))}${caja("Consumo de las GPU (W)", "es-e2", leyenda([["GPU 0", "--s1"], ["GPU 1", "--s2"]]))}${caja("Uso (%)", "es-e3", leyenda([["CPU", "--s1"], ["GPU 0", "--s2"], ["GPU 1", "--s3"]]))}${caja("Memoria (GiB)", "es-e4", leyenda([["RAM", "--s1"], ["VRAM GPU 0", "--s2"], ["VRAM GPU 1", "--s3"]]))}</div>`)}`, async ya => { await peticiones(); if (!ya || !datosEs || Date.now() - esT > 15000) await estadisticas(); });
$("pe-buscar").oninput = $("pe-fin").onchange = peticiones;
$("es-kwh").value = localStorage.getItem("xeiron.kwh") || "0.20";
let datosEs = null, esT = 0;      // las peticiones van al día; el resto, que cuesta más, cada 15 s
const cambio = (a, b) => a > 0 && b > 0 ? ` · ${b >= a ? "+" : "−"}${fmt(Math.abs(100 * (b - a) / a))} % que antes` : "";
async function estadisticas() {
  esT = Date.now();
  await seguro(async () => {
    const dias = $("es-dias").value, d = datosEs = await lee(`estadisticas?dias=${dias}&modelo=${encodeURIComponent($("es-modelo").value)}`), t = d.total, a = d.anterior || {}, v = d.velocidad;
    const sel = $("es-modelo").value; $("es-modelo").innerHTML = '<option value="">todos</option>' + d.modelos_vistos.map(m => `<option value="${esc(m)}" ${m === sel ? "selected" : ""}>${esc(m + marcaTexto(m))}</option>`).join("");
    pon("es-n", fmt(t.peticiones), "servidas" + cambio(a.peticiones, t.peticiones)); pon("es-g", corto(t.generados), (t.peticiones ? `${fmt(t.generados / t.peticiones)} por petición` : "") + cambio(a.generados, t.generados));
    pon("es-p", corto(t.prompt), (t.peticiones ? `${corto(Math.round(t.prompt / t.peticiones))} por petición` : "") + cambio(a.prompt, t.prompt)); pon("es-r", `${fmt(t.prompt ? 100 * t.reutilizados / t.prompt : 0)} <small>%</small>`, corto(t.reutilizados) + " tokens sin releer");
    pon("es-a", dura(t.ahorro_s), "estimado, por la caché de prefijo"); pon("es-h", dura(t.horas * 3600), "leyendo y generando" + cambio(a.horas, t.horas));
    pon("es-v", `${fmt(v.tok_s.p50, 1)} <small>tok/s</small>`, v.tok_s.n ? `mediana · del ${fmt(v.tok_s.p10)} al ${fmt(v.tok_s.p90)} en 8 de cada 10` : ""); pon("es-t", `${fmt(v.ttft_ms.p50 / 1000, 2)} <small>s</small>`, v.ttft_ms.n ? `mediana · 9 de cada 10 en menos de ${fmt(v.ttft_ms.p90 / 1000, 1)} s` : "");
    pon("es-w", `${fmt(d.kwh, 2)} <small>kWh</small>`, d.lecturas ? `${fmt(d.kwh * +$("es-kwh").value, 2)} € · medida con el panel abierto` : "se mide desde ahora, con el panel abierto");
    const pd = d.por_dia.slice(-60).map(x => ({ ...x, etiqueta: x.dia })), ejeDias = pd.length ? [pd[0].dia, pd[pd.length - 1].dia] : undefined, una = (n, k, dec) => [{ nombre: n, v: f => f[k], color: "--s1", d: dec }];
    barras("es-d1", pd, [{ nombre: "Leídos", v: f => f.leidos, color: "--s1" }, { nombre: "Reutilizados", v: f => f.reutilizados, color: "--s3" }], ejeDias);
    barras("es-d2", pd, una("Generados", "generados"), ejeDias); barras("es-d3", pd, una("Peticiones", "peticiones"), ejeDias); barras("es-d4", pd, una("Horas", "horas", 2), ejeDias);
    pintarMatriz();
    calor("es-calor", d.calor, { nombres: DIAS, eje: ["0 h", "6 h", "12 h", "18 h", "23 h"], alto: 22, hueco: 1, gamma: 0.6, max: Math.max(1, ...d.calor.flat()), texto: (i, j, x) => `${DIAS[i]}, ${j} h<br><b>${fmt(x)}</b> peticiones` });
    const hist = (id, l, u, dec) => barras(id, l.map(x => ({ ...x, etiqueta: `De ${fmt(x.desde, dec)} a ${fmt(x.hasta, dec)} ${u}` })), una("Peticiones", "n"), TRAMOS(l).map(x => `${x} ${u}`));
    hist("es-hv", d.histogramas.tok_s, "tok/s", 0); hist("es-ht", d.histogramas.ttft_s, "s", 1);
    $("es-fin").innerHTML = tabla(["Final", "Peticiones", "Parte"], d.finales.map(f => `<tr><td><span class="tag ${f.fin === "stop" ? "on" : f.fin === "error" ? "err" : "av"}">${esc(FIN[f.fin] || f.fin)}</span></td><td>${fmt(f.n)}</td><td style="min-width:150px"><div class="bar"><i style="width:${100 * f.n / t.peticiones}%"></i></div><span class="small">${fmt(100 * f.n / t.peticiones, 1)} %</span></td></tr>`), "Sin peticiones en este periodo.");
    $("es-modelos").innerHTML = tabla(["Modelo", "Peticiones", "Entrada", "Reutilizado", "Generados", "Tiempo", "Generación", "Lectura", "Primer token"], d.modelos.map(m => `<tr><td><span class="mono">${esc(m.modelo)}</span> ${marca(m.modelo)}</td><td>${fmt(m.peticiones)}</td><td>${corto(m.prompt)}</td><td>${fmt(m.prompt ? 100 * m.reutilizados / m.prompt : 0)} %</td><td>${corto(m.generados)}</td><td>${dura(m.horas * 3600)}</td><td>${fmt(m.tok_s, 1)} tok/s</td><td>${num(m.prefill_tok_s) ? fmt(m.prefill_tok_s) + " tok/s" : "—"}</td><td>${fmt(m.ttft_ms / 1000, 2)} s</td></tr>`), "Sin peticiones en este periodo.");
    $("es-acciones").innerHTML = tabla(["Qué", "Desde", "Veces", "Fallos", "Tiempo medio", "Último uso"], d.usos.map(u => `<tr><td class="mono">${esc(u.accion)}</td><td>${esc(u.origen)}</td><td>${fmt(u.veces)}</td><td>${u.errores ? `<span class="tag err">${fmt(u.errores)}</span>` : "0"}</td><td>${u.ms_medio ? dura(u.ms_medio / 1000) : "—"}</td><td>${new Date(u.ultima * 1000).toLocaleString()}</td></tr>`), "Nada registrado en este periodo.");
    const e = d.equipo.map(x => ({ ...x, ram: x.ram_mb / 1024, v0: x.vram_mb / 1024, v1: x.vram2_mb / 1024 })), s = (k, c, nombre, u, dec) => ({ k, color: c, nombre, u, d: dec });
    $("es-eq-n").textContent = d.lecturas ? `${fmt(d.lecturas)} minutos medidos` : "se guarda una lectura por minuto con el panel abierto";
    lineas("es-e1", e, [s("cpu_temp", "--s1", "CPU", "°C"), s("gpu_temp", "--s2", "GPU 0", "°C"), s("gpu2_temp", "--s3", "GPU 1", "°C")], 100); lineas("es-e2", e, [s("vatios", "--s1", "GPU 0", "W"), s("vatios2", "--s2", "GPU 1", "W")]);
    lineas("es-e3", e, [s("cpu", "--s1", "CPU", "%"), s("gpu_uso", "--s2", "GPU 0", "%"), s("gpu2_uso", "--s3", "GPU 1", "%")], 100); lineas("es-e4", e, [s("ram", "--s1", "RAM", "GiB", 1), s("v0", "--s2", "VRAM GPU 0", "GiB", 1), s("v1", "--s3", "VRAM GPU 1", "GiB", 1)]);
    const g = await lee("estadisticas/agentes?dias=" + dias), enc = g.encargos.slice(-60).map(x => ({ ...x, etiqueta: `${new Date(x.t * 1000).toLocaleString()} · ${esc(x.estado)} · ${dura(x.segundos)}<br><span data-notr>${esc(x.tarea.slice(0, 70))}</span>` }));
    porNombre("es-ap", enc, una("Pasos", "pasos"), "Sin encargos en este periodo."); porNombre("es-at", enc, [{ nombre: "Entrada", v: f => f.entrada, color: "--s1" }, { nombre: "Salida", v: f => f.salida, color: "--s2" }], "Sin encargos en este periodo.");
    $("es-ae").textContent = g.estados.map(x => `${fmt(x.n)} ${String(x.estado).replace("_", " ")}`).join(" · ");
    $("es-ah").innerHTML = tabla(["Herramienta", "Veces", "Fallos"], g.herramientas.map(h => `<tr><td class="mono">${esc(h.nombre)}</td><td>${fmt(h.veces)}</td><td>${h.fallos ? `${fmt(h.fallos)} (${fmt(100 * h.fallos / h.veces)} %)` : "0"}</td></tr>`), "Sin datos.");
  });
}
function pintarMatriz() {
  if ($("es-dis").value === "e") {
    $("es-ley").innerHTML = "";
    return dispersion("es-matriz", ultimoEstado.historial, [{ nombre: "CPU (%)", v: p => p.cpu }, { nombre: "Uso GPU 0 (%)", v: p => p.gpu_util }, { nombre: "Consumo (W)", v: p => p.power }, { nombre: "Temp. GPU (°C)", v: p => p.temp }, { nombre: "Generación (tok/s)", v: p => p.tok_s, d: 1 }], () => 0);
  }
  if (!datosEs) return;
  const orden = datosEs.modelos.map(m => m.modelo);
  $("es-ley").innerHTML = leyenda(orden.slice(0, 5).map((m, i) => [esc(m + marcaTexto(m)), COLORES[i]]).concat(orden.length > 5 ? [["otros", COLORES[5]]] : []));
  dispersion("es-matriz", datosEs.puntos.filter(p => p.tok_s > 0), [{ nombre: "Entrada (tokens)", v: p => p.prompt }, { nombre: "Generados", v: p => p.generados }, { nombre: "Generación (tok/s)", v: p => p.tok_s, d: 1 }, { nombre: "Primer token (s)", v: p => p.ttft_ms / 1000, d: 2 }, { nombre: "Total (s)", v: p => p.total_s, d: 1 }], p => orden.indexOf(p.modelo));
}
$("es-dis").onchange = pintarMatriz; $("es-dias").onchange = $("es-modelo").onchange = estadisticas;
$("es-kwh").onchange = () => { localStorage.setItem("xeiron.kwh", $("es-kwh").value); estadisticas(); };
document.querySelectorAll("[data-csv]").forEach(b => b.onclick = () => seguro(async () => bajar(`xeiron_${b.dataset.csv}.csv`, new Blob([(await lee("estadisticas.csv?tabla=" + b.dataset.csv)).csv], { type: "text/csv" })), b));

// ═══ Orquestadores ═══
const modeloActual = () => { const t = (ultimoEstado && ultimoEstado.telemetria) || {}; return { modelo: (t.loaded_models || [])[0] || "", ctx: ((t.models || [])[0] || {}).ctx || 0 }; };
let encargoVisto = null;
vistaNueva("orquestadores", "Orquestadores", `
<div class="grid2" id="or-lista"></div>
<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>Encargar una tarea</h2><span class="small">la hace el orquestador con sus herramientas y permisos, usando el modelo local</span></div><div class="cuerpo col">
 <textarea id="or-tarea" rows="3" placeholder="Qué debe hacer"></textarea><div class="fila"><select id="or-cual"><option value="hermes">Hermes</option><option value="openclaw">OpenClaw</option></select><input type="text" id="or-carpeta" style="flex:1" placeholder="Carpeta de trabajo absoluta (opcional)"><button id="or-enviar">Encargar</button></div></div>
 <div class="tabla" id="or-trabajos"></div><pre id="or-salida" hidden></pre></section>
<section class="panel"><div class="panel-bar"><h2>Conectar cualquier otro</h2><span class="small">copia y pega en su configuración</span></div><div class="cuerpo col" id="or-frag"></div></section>`, orquestadores);
async function orquestadores() {
  await seguro(async () => {
    const m = modeloActual(), d = await lee(`orquestadores?modelo=${encodeURIComponent(m.modelo)}&ctx=${m.ctx}`), si = (x, a, b) => `<span class="tag ${x ? "on" : ""}">${x ? a : b}</span>`;
    $("or-lista").innerHTML = d.orquestadores.map(o => `<section class="panel"><div class="panel-bar"><h2>${esc(o.nombre)} <span class="small">${esc(o.version || "")}</span></h2>${o.instalado ? si(o.pasarela === "en marcha", "en marcha", "parado") : '<span class="tag">no instalado</span>'}</div>` + (!o.instalado ? '<div class="cuerpo small">Cuando lo instales aparecerá aquí.</div>' : `<div class="cuerpo col">
      <div class="fila">${si(o.modelo_local, "usa el modelo local", "sin el modelo local")}${si(o.mcp, "herramientas XEIRON", "sin herramientas XEIRON")}</div>
      ${o.sesiones && o.sesiones[0] ? `<div class="small">${fmt(o.sesiones[0].n)} sesiones · ${fmt(o.sesiones[0].mensajes)} mensajes · ${fmt(o.agentes_activos)} agentes trabajando</div>` : ""}
      ${(o.uso || []).length ? tabla(["Modelo", "Llamadas", "Entrada", "Salida"], o.uso.map(u => `<tr><td><span class="mono">${esc(u.modelo)}</span> ${marca(u.modelo)}</td><td>${fmt(u.llamadas)}</td><td>${corto(u.entrada)}</td><td>${corto(u.salida)}</td></tr>`), "") : ""}
      ${(o.tareas || []).length ? tabla(["Tarea", "Estado", "Agente"], o.tareas.map(t => `<tr><td class="largo">${esc(t.titulo)}</td><td>${esc(t.estado)}</td><td>${esc(t.agente || "—")}</td></tr>`), "") : ""}
      <div class="fila"><label class="small"><input type="checkbox" data-pd="${o.id}"> Usarlo por defecto</label><button data-conectar="${o.id}">Conectar a XEIRON</button></div></div>`) + "</section>").join("");
    $("or-trabajos").innerHTML = d.trabajos.length ? tabla(["Empezó", "Con", "Estado", "Tarea", ""], d.trabajos.map(t => `<tr data-o="${esc(t.id)}" style="cursor:pointer"><td>${hora(t.inicio)}</td><td>${esc(t.orquestador)}</td><td><span class="tag ${t.estado === "terminado" ? "on" : t.estado.startsWith("error") ? "err" : "av"}">${esc(t.estado)}</span></td><td class="largo">${esc(t.tarea)}</td><td>${t.fin ? dura(t.fin - t.inicio) : `<button data-cancela="${esc(t.id)}">Cancelar</button>`}</td></tr>`), "") : "";
    if (!$("or-frag").childElementCount) $("or-frag").innerHTML = [["openai", "Modelo (cualquier cliente compatible con OpenAI)"], ["mcp", "Herramientas (cualquier cliente MCP)"], ["openclaw", "OpenClaw: openclaw config patch --file"]].map(([k, n]) => `<details><summary>${n}</summary><button data-copia="${k}">Copiar</button><pre data-frag="${k}"></pre></details>`).join("");
    for (const k in d.fragmentos) document.querySelector(`[data-frag=${k}]`).textContent = d.fragmentos[k];
    if (encargoVisto) { $("or-salida").hidden = false; $("or-salida").textContent = (await lee("orquestadores/salida?id=" + encodeURIComponent(encargoVisto))).texto || "Sin salida todavía."; }
  });
}
$("v-orquestadores").onclick = ev => {
  const b = ev.target.closest("[data-conectar],[data-cancela],[data-copia],[data-o]"); if (!b) return;
  if (b.dataset.copia) return navigator.clipboard.writeText(document.querySelector(`[data-frag=${b.dataset.copia}]`).textContent);
  if (b.dataset.o) { encargoVisto = b.dataset.o; return orquestadores(); }
  if (b.dataset.cancela) return seguro(async () => { await escribe("orquestadores/cancelar", { id: b.dataset.cancela }); await orquestadores(); }, b);
  const m = modeloActual(), pd = document.querySelector(`[data-pd=${b.dataset.conectar}]`).checked;
  if (!m.modelo) return aviso("Carga antes un modelo: se conecta con el que esté cargado.");
  if (!confirm(`Se añadirá ${m.modelo}${marcaTexto(m.modelo)} y las herramientas XEIRON a la configuración de ${b.dataset.conectar}${pd ? ", y será su modelo por defecto" : ""}. Se guarda una copia antes. ¿Seguir?`)) return;
  seguro(async () => { const r = await escribe("orquestadores/conectar", { cual: b.dataset.conectar, por_defecto: pd, ...m }); await orquestadores(); aviso(r.detalle + (r.copia ? " Copia: " + r.copia : "")); }, b);
};
$("or-enviar").onclick = ev => seguro(async () => { encargoVisto = (await escribe("orquestadores/encargar", { cual: $("or-cual").value, tarea: $("or-tarea").value, carpeta: $("or-carpeta").value, modelo: modeloActual().modelo })).id; $("or-tarea").value = ""; await orquestadores(); }, ev.target);

// ═══ Imágenes ═══
let imagenId = null, galeria = [];
vistaNueva("imagenes", "Imágenes", `
<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>Generar una imagen</h2><span class="small" id="im-estado"></span></div><div class="cuerpo col">
 <textarea id="im-prompt" rows="3" placeholder="Describe la imagen (mejor en inglés)"></textarea><input type="text" id="im-neg" placeholder="Qué evitar (solo en modelos con CFG)">
 <div class="fila"><select id="im-flujo"></select><label class="small">Ancho <input type="number" id="im-an" value="1024" step="16" min="256" max="2048"></label><label class="small">Alto <input type="number" id="im-al" value="1024" step="16" min="256" max="2048"></label>
 <label class="small">Pasos <input type="number" id="im-pa" min="1" max="100" placeholder="auto"></label><label class="small">Semilla <input type="number" id="im-se" placeholder="al azar"></label><button id="im-ir" style="margin-left:auto">Generar</button></div>
 <div class="small">ComfyUI y el servidor XEIRON comparten la GPU: descarga antes el modelo de texto.</div></div></section><div class="galeria" id="im-galeria"></div>`, imagenes);
async function imagenes() {
  await seguro(async () => {
    const e = await lee("imagen?id=" + (imagenId || ""));
    $("im-estado").textContent = !e.abierto ? e.detalle : imagenId ? "generando…" : `ComfyUI listo · ${e.en_espera} en espera`; $("im-ir").disabled = !e.abierto || !!imagenId;
    if ($("im-flujo").options.length !== e.flujos.length) $("im-flujo").innerHTML = e.flujos.map(f => `<option value="${esc(f)}">${esc(f.replace("Xeiron_", "").replace("_t2i", ""))}</option>`).join("");
    if (e.lista) { imagenId = null; if (e.error) aviso(e.error); galeria.unshift(...(e.imagenes || [])); $("im-galeria").innerHTML = galeria.map(i => { const u = "/api/ia/imagen/ver?" + new URLSearchParams({ filename: i.filename, subfolder: i.subfolder || "", type: i.type }); return `<a href="${esc(u)}" target="_blank"><img src="${esc(u)}" alt="${esc(i.filename)}"></a>`; }).join(""); }
  });
}
$("im-ir").onclick = ev => seguro(async () => { imagenId = (await escribe("imagen/generar", { flujo: $("im-flujo").value, prompt: $("im-prompt").value, negativo: $("im-neg").value, ancho: $("im-an").value, alto: $("im-al").value, pasos: $("im-pa").value, semilla: $("im-se").value })).id; await imagenes(); }, ev.target);

window.PANEL.ordenar();
recordar("monitor", monitor); recordar("estadisticas", () => { peticiones(); estadisticas(); });
CARGADORES.monitor = async ya => { if (!ya) await refrescar(); await monitor(); };
Object.assign(RITMO, { monitor: 1, estadisticas: 2, orquestadores: 3 });
abrir(pedidaAlAbrir in CARGADORES || pedidaAlAbrir in ANTES ? pedidaAlAbrir : "inicio");
window.PANEL.completo = true;
})();
