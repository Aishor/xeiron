// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
// Licencia comercial: xeiron.forge@gmail.com

// Panel XEIRON — bajar modelos publicados y benchmark.
// Se carga después de panel_ia.js y antes de panel_monitor.js, que ordena el menú.
"use strict";
(() => {
const { lee, escribe, seguro, vistaNueva } = window.PANEL;
const gigas = b => fmt(b / 1e9, b < 1e10 ? 2 : 1) + " GB";
const falta = s => s >= 5400 ? fmt(s / 3600, 1) + " h" : s >= 90 ? fmt(s / 60) + " min" : fmt(s) + " s";

// ═══ Bajar modelos ═══
vistaNueva("bajar", "Bajar modelos", `
<section class="panel" id="ba-marcha" style="margin-bottom:12px" hidden><div class="panel-bar"><h2 id="ba-titulo" data-notr></h2><div class="fila"><button id="ba-pausar">Pausar</button></div></div>
 <div class="cuerpo"><div id="ba-texto" role="status"></div><div class="bar" style="height:10px"><i id="ba-bar"></i></div></div></section>
<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>Modelos publicados de XEIRON</h2><div class="fila"><span class="small" id="ba-nota"></span><button id="ba-refrescar">Actualizar lista</button></div></div>
 <div class="cuerpo small">Se bajan de la cuenta oficial de XEIRON en Hugging Face y se comprueba su SHA-256 antes de darlos por buenos. «Cabe» se calcula con la tarjeta vacía. Más bits es más calidad y más memoria.</div></section>
<div id="ba-lista"></div>`, bajar);
const TIPO = { llm: "Para chatear y programar", imagen: "Para generar imágenes", codificador: "Codificadores de texto (acompañan a los de imagen)", otro: "Otros" };
let datosBajar = null, faseVista = "", idiomaVisto = "";

function etiquetaCabida(c) {
  if (c.estado === "nose") return `<span class="tag">No se sabe</span>`;
  const t = { si: ["on", "Cabe"], justo: ["av", "Cabe justo"], no: ["err", "No cabe"] }[c.estado];
  const mas = c.estado === "no" ? "" : c.medido ? `hasta ${fmt(c.ctx / 1024)}K de contexto${c.borrador ? "" : ", sin borrador"}${c.vision ? "" : ", sin visión"}` : "estimado por su tamaño";
  return `<span class="tag ${t[0]}">${t[1]}</span>${mas ? ` <span class="small">${mas}</span>` : ""}`;
}
function accionBajar(r, f, d) {
  const boton = (a, t, n = "") => `<button data-ba="${a}" data-r="${esc(r.repo)}" data-n="${esc(f.nombre)}" ${n}>${t}</button>`;
  if (f.local === "igual") return `<span class="tag on">Ya lo tienes</span>`;
  if (f.local) return `<span class="tag av" title="Hay un fichero con ese nombre y otro tamaño: no se sustituye">Tienes otra versión</span>`;
  if (d.en_curso && d.nombre === f.nombre) return `<span class="tag av">Bajando</span>`;
  const no = d.en_curso ? "disabled" : "";
  return f.a_medias ? `${boton("bajar", "Continuar", no)} ${boton("descartar", "Descartar", no)} <span class="small">${gigas(f.a_medias)} ya bajados</span>` : boton("bajar", "Bajar", no);
}
function pintarBajar() {
  const d = datosBajar; idiomaVisto = IDIOMA.actual;
  $("ba-nota").textContent = `${gigas(d.disco_libre)} libres en el disco` + (d.vram_mb ? ` · tarjeta de ${fmt(d.vram_mb / 1024)} GB` : "");
  $("ba-lista").innerHTML = d.repos.map(r => `<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>${esc(r.repo.replace(/-xeiron$/, ""))}</h2>
   <span class="small">${TIPO[r.tipo] || TIPO.otro} · <a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer" style="color:inherit">ficha y licencia</a>${r.licencia && r.licencia !== "other" ? ` (<span data-notr>${esc(r.licencia)}</span>)` : ""}</span></div><div class="tabla">` +
   tabla(["Modelo", "Tamaño", "En tu tarjeta", ""], r.ficheros.map(f => `<tr><td><span class="mono" data-notr title="SHA-256 ${esc(f.sha256)}">${esc(f.nombre.replace(/\.xeiron$/, ""))}</span><br>${f.firma ? botonFirma(f.firma, f.nombre) : '<span class="small">La firma se comprueba al bajarlo</span>'}</td><td>${gigas(f.bytes)}</td><td>${etiquetaCabida(f.cabida)}</td><td>${accionBajar(r, f, d.descarga)}</td></tr>`), "Sin modelos.") + "</div></section>").join("");
  document.querySelectorAll("[data-ba]").forEach(b => b.onclick = () => seguro(async () => {
    const f = d.repos.find(r => r.repo === b.dataset.r).ficheros.find(f => f.nombre === b.dataset.n);
    if (b.dataset.ba === "descartar" && !confirm(`¿Borrar lo bajado a medias de ${f.nombre}?`)) return;
    if (b.dataset.ba === "bajar" && f.cabida.estado === "no" && !confirm(`${f.nombre} no cabe en tu tarjeta.\n\n¿Bajarlo igualmente?`)) return;
    await escribe("descargas/" + b.dataset.ba, { repo: b.dataset.r, nombre: b.dataset.n });
    await listarBajar();
  }, b));
}
function pintarMarcha(e) {
  $("ba-marcha").hidden = !e.nombre;
  if (!e.nombre) return;
  const pct = 100 * e.hecho / e.total;
  $("ba-titulo").textContent = e.nombre; $("ba-pausar").hidden = !e.en_curso; $("ba-bar").style.width = pct + "%";
  $("ba-texto").textContent = e.fase === "bajando" ? `${gigas(e.hecho)} de ${gigas(e.total)}` + (e.bytes_s > 0 ? ` · ${fmt(e.bytes_s / 1e6, 1)} MB/s · quedan ${falta((e.total - e.hecho) / e.bytes_s)}` : "")
    : e.fase === "revisando" ? "Revisando lo que ya estaba bajado…" : e.fase === "comprobando" ? "Comprobando el SHA-256…"
    : e.fase === "lista" ? "Bajado y comprobado. Ya sale en Modelos." : e.fase === "pausada" ? "En pausa: pulsa «Continuar» para seguir por donde iba." : `Error: ${e.error}`;
}
async function listarBajar(refrescar) {
  if (!datosBajar) $("ba-lista").innerHTML = '<div class="empty">Leyendo la lista de Hugging Face…</div>';
  try { datosBajar = await lee("descargas" + (refrescar ? "?refrescar=1" : "")); }
  catch (e) { if (!datosBajar) $("ba-lista").innerHTML = '<div class="empty">No se ha podido leer la lista. Comprueba la conexión a internet.</div>'; throw e; }
  faseVista = datosBajar.descarga.en_curso ? datosBajar.descarga.nombre : ""; pintarBajar(); pintarMarcha(datosBajar.descarga);
}
async function bajar() {
  if (!datosBajar) return seguro(() => listarBajar());
  try {
    const e = await lee("descargas/estado"); pintarMarcha(e);
    if ((e.en_curso ? e.nombre : "") !== faseVista) await listarBajar();      // ha empezado o terminado una descarga
    else if (idiomaVisto !== IDIOMA.actual) pintarBajar();                    // los números cambian de formato
  } catch (x) { aviso(x.message); }
}
$("ba-refrescar").onclick = ev => seguro(() => listarBajar(true), ev.target);
$("ba-pausar").onclick = ev => seguro(() => escribe("descargas/pausar", {}), ev.target);

// ═══ Benchmark ═══
vistaNueva("benchmark", "Benchmark", `
<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>Benchmark</h2><div class="fila"><select id="be-modelo" aria-label="Modelo" data-notr multiple size="5"></select>
 <button data-be-ir="rapida">Prueba rápida</button><button data-be-ir="completa">Prueba completa</button><button id="be-vivo" hidden>Ver en directo</button><button id="be-parar" hidden>Cancelar</button></div></div>
 <div class="cuerpo"><div class="small">Mide el modelo siempre igual, con el contexto lleno, para poder comparar tarjetas. La rápida llena 32K una vez sin borrador y con borrador, sin imagen y con imagen, y comprueba con preguntas que el modelo contesta bien. La completa repite cada medida, añade 64K y tarda bastante más. Carga el modelo varias veces y al acabar deja lo que tuvieras. No uses la tarjeta mientras tanto.</div>
 <div class="small">Para medir varios seguidos, márcalos con Ctrl o Mayús.</div>
 <div id="be-lote" hidden style="margin-top:8px"><span class="small" id="be-lote-texto"></span> <button id="be-seguir">Reanudar lote</button> <button id="be-olvidar">Descartar lote</button></div>
 <div id="be-texto" role="status" style="margin-top:8px"></div><div class="bar" id="be-marco" style="height:10px" hidden><i id="be-bar"></i></div></div></section>
<section class="panel" style="margin-bottom:12px" id="be-detalle" hidden><div class="panel-bar"><div class="fila" style="align-items:center"><h2 id="be-titulo" data-notr></h2><span id="be-firma"></span></div><span class="small" id="be-equipo" data-notr></span></div>
 <div class="cuerpo small" id="be-avisos"></div><div class="tabla" id="be-pruebas"></div><div class="cuerpo" id="be-salud"></div><div class="cuerpo small"><span>Fichero JSON:</span> <span class="mono" id="be-fichero" data-notr></span></div></section>
<section class="panel"><div class="panel-bar"><h2>Resultados guardados</h2><span class="small">tokens por segundo · mediana de las repeticiones</span><button id="be-informe">Crear informe</button></div>
 <div class="cuerpo small" id="be-informe-hecho" hidden><a id="be-informe-ver" target="_blank" rel="noopener">Descargar el informe</a> · <span class="mono" id="be-informe-ruta" data-notr></span></div><div class="tabla" id="be-tabla"></div></section>
<dialog id="be-dialogo" style="max-width:720px;width:92vw;background:var(--surface);color:var(--ink);border:1px solid var(--line);border-radius:12px;padding:18px">
 <h2 style="margin-top:0">Enviar reporte</h2><p class="small">Esto es todo lo que se envía a XEIRON, a una hoja de cálculo de Google. No lleva conversaciones, rutas ni datos personales.</p>
 <pre id="be-json" class="mono" data-notr style="max-height:45vh;overflow:auto;font-size:12px;white-space:pre-wrap"></pre>
 <label class="small">Tu nombre o apodo (opcional) <input id="be-nombre" maxlength="40" autocomplete="off"></label>
 <div class="fila" style="margin-top:12px;justify-content:flex-end"><button id="be-no">Cancelar</button><button id="be-si">Enviar</button></div></dialog>`, benchmark);
const PRUEBA = { base_32k: "32K sin borrador", borrador_32k: "32K con borrador", base_64k: "64K sin borrador", borrador_64k: "64K con borrador",
  vision_32k: "32K con visión", borrador_vision_32k: "32K con borrador y visión" };
const COMPROBACION = { dato: "Encontrar un dato", cruce: "Unir dos datos lejanos", extraer: "Extraer datos a JSON", ordenar: "Ordenar y quitar repetidos", cuentas: "Cálculo en varios pasos",
  logica: "Lógica", python: "Función en Python", formato: "Seguir cuatro reglas", revisar: "Encontrar errores", herramienta: "Usar una herramienta", largo: "Textos largos sin bucles", imagen: "Entender una imagen" };
// [clase, explicación] según lo que haya fallado. Un fallo suelto no significa que el fichero esté mal
function salud(c) {
  const mal = c.filter(x => !x.ok);
  return !mal.length ? ["on", "Contesta bien a todo: no hay señales de que el fichero esté dañado."]
    : mal.length > 2 || mal.some(x => x.clave === "largo") ? ["err", "Fallan varias comprobaciones o escribe texto roto: el fichero puede estar dañado. Comprueba su firma o bájalo otra vez."]
    : ["av", "Algún fallo suelto: puede pasar en modelos pequeños o muy comprimidos y no significa que el fichero esté dañado."];
}
window.BENCH = { PRUEBA, COMPROBACION, salud };
const ESTADO = { ok: ["on", "medida"], no_cabe: ["av", "no cabe"], no_admite: ["", "no disponible"], error: ["err", "error"] };
const cifra = (r, u = "") => { const f = x => fmt(x, !u && x < 1000 ? 1 : 0); return r ? `${f(r.mediana)}${u}<br><span class="small">${f(r.min)}–${f(r.max)}</span>` : "—"; };
const viejo = r => r.esquema === "xeiron-benchmark/1";             // aquella prueba medía código en vez de JSON, con 256 tokens de salida
const notaDe = r => { const c = r.comprobaciones || []; return c.length ? `${c.filter(x => x.ok).length}/${c.length}` : "—"; };
let beVisto = null, beEnviar = null, beHecho = null;

function detalleBench(d) {
  $("be-detalle").hidden = !d; if (!d) return;
  const r = d.reporte, e = r.equipo;
  $("be-titulo").textContent = r.modelo.id; ponHTML($("be-firma"), marca(r.modelo.id, r.modelo.sha256)); $("be-equipo").textContent = [e.gpu, e.vram_gb ? fmt(e.vram_gb) + " GB" : "", e.cpu, e.ram_gb ? "RAM " + fmt(e.ram_gb) + " GB" : "", e.so].filter(Boolean).join(" · ");
  $("be-avisos").textContent = r.fiable ? r.tipo === "rapida" && !viejo(r) ? "Medido una sola vez. Para un resultado más seguro, haz la completa." : "Resultado fiable: las repeticiones se parecen." : r.avisos.join(" ");
  $("be-fichero").textContent = d.fichero;
  $("be-pruebas").innerHTML = tabla(["Prueba", "Estado", "Texto", viejo(r) ? "Código" : "JSON", "Leer", "Imagen", "VRAM pico"], r.pruebas.map(p => {
    const [c, t] = ESTADO[p.estado] || ESTADO.error;
    return `<tr><td>${PRUEBA[p.prueba] || esc(p.prueba)}</td><td><span class="tag ${c}" title="${esc(IDIOMA.T(d.detalles[p.prueba] || ""))}">${t}</span></td><td>${cifra(p.texto || p.con_imagen)}${p.tras_imagen ? `<br><span class="small">tras la imagen: ${fmt(p.tras_imagen.mediana, 1)}</span>` : ""}</td><td>${cifra(p.json || p.codigo)}</td><td>${cifra(p.lectura)}</td><td>${cifra(p.imagen_ms, " ms")}</td><td>${p.vram_mb ? fmt(p.vram_mb / 1024, 1) + " GiB" : "—"}</td></tr>`;
  }), "Sin datos.");
  const c = r.comprobaciones || [], [clase, texto] = salud(c); $("be-salud").hidden = !c.length;
  ponHTML($("be-salud"), `<div style="margin-bottom:8px"><span class="tag ${clase}" data-notr>${notaDe(r)}</span> <span>${texto}</span></div><div class="fila">${c.map(x => `<span class="tag ${x.ok ? "on" : "err"}">${COMPROBACION[x.clave] || esc(x.clave)}</span>`).join("")}</div>`);
}
const elegidos = () => [...$("be-modelo").selectedOptions].map(o => o.value);
async function modelosBench() {
  const s = $("be-modelo"), l = (await lee("benchmark/modelos")).modelos, marcados = elegidos();
  const antes = marcados.length ? marcados : [((ultimoEstado.telemetria || {}).loaded_models || [])[0]];
  s.innerHTML = l.map(m => `<option value="${esc(m)}">${esc(m + marcaTexto(m))}</option>`).join(""); [...s.options].forEach(o => { o.selected = antes.includes(o.value); });
  if (!s.selectedOptions.length && s.options.length) s.options[0].selected = true;
}
async function benchmark() {
  let e; try { e = await lee("benchmark"); } catch (x) { aviso(x.message); return; }
  const vivo = !!(ultimoEstado && ultimoEstado.xeiron_ok), s = $("be-modelo");
  if (vivo && !s.options.length && !e.en_curso) { try { await modelosBench(); } catch (x) { aviso(x.message); } }
  s.disabled = !!e.en_curso; s.hidden = !s.options.length;
  for (const o of s.options) { const t = o.value + marcaTexto(o.value); if (o.textContent !== t) o.textContent = t; }      // también al cambiar de idioma
  document.querySelectorAll("[data-be-ir]").forEach(b => { b.disabled = !!e.en_curso || !vivo || !s.value; b.hidden = !!e.en_curso; });
  $("be-parar").hidden = $("be-vivo").hidden = $("be-marco").hidden = !e.en_curso; $("be-parar").disabled = !!e.cancelando;
  $("be-bar").style.width = (e.total ? 100 * e.hechas / e.total : 0) + "%";
  const l = !e.en_curso && e.lote && e.lote.pendientes.length ? e.lote : null;
  $("be-lote").hidden = !l; $("be-seguir").disabled = !vivo;
  if (l) $("be-lote-texto").textContent = `${IDIOMA.T("Lote a medias: modelos sin medir")}: ${l.pendientes.length} / ${l.modelos.length}`;
  $("be-texto").textContent = e.en_curso ? (e.fase === "restaurando" ? "Dejando el modelo como estaba…" : e.cancelando ? "Cancelando: termina la petición en curso…"
      : `${e.modelos > 1 ? `${e.posicion}/${e.modelos} · ${e.modelo}${marcaTexto(e.modelo)} · ` : ""}${IDIOMA.T(PRUEBA[e.prueba])}: ${IDIOMA.T(e.fase === "cargando" ? "cargando el modelo" : e.fase === "comprobando" ? "comprobando que contesta bien" : "midiendo")}… ${Math.round(100 * e.hechas / e.total)} %`)
    : e.fase === "error" ? `Error: ${e.error}` : e.fase === "cancelada" ? "Prueba cancelada: no se guarda nada." : e.fase === "lista" ? "Prueba terminada y guardada."
    : vivo ? "Elige un modelo y una prueba." : "Arranca antes el servidor en Modelos.";
  if (e.resultado && e.resultado !== beHecho) beHecho = beVisto = e.resultado;            // el recién medido se enseña solo
  const visto = e.resultados.find(d => d.reporte.id === beVisto) || e.resultados[0]; detalleBench(visto);
  const de = (d, k, c) => { const p = d.reporte.pruebas.find(p => p.prueba === k); return p && p[c] ? fmt(p[c].mediana, p[c].mediana < 1000 ? 1 : 0) : "—"; };
  const html = tabla(["Fecha", "Modelo", "Prueba", "Sin borrador", "Con borrador", "Leer", "Correctas", ""], e.resultados.map(d => { const r = d.reporte;
    return `<tr><td>${new Date(r.fecha).toLocaleString(IDIOMA.region, { dateStyle: "short", timeStyle: "short" })}</td><td><span class="mono" data-notr>${esc(r.modelo.id)}</span> ${marca(r.modelo.id, r.modelo.sha256)}</td><td><span>${r.tipo === "completa" ? "completa" : "rápida"}</span>${r.fiable ? "" : ' <span class="tag av">dudoso</span>'}${viejo(r) ? ' <span class="tag">versión anterior</span>' : ""}</td><td>${de(d, "base_32k", "texto")}</td><td>${de(d, "borrador_32k", "texto")}</td><td>${de(d, "base_32k", "lectura")}</td><td data-notr>${notaDe(r)}</td>
     <td class="fila"><button data-be="ver" data-id="${r.id}">Ver</button> ${d.enviado ? '<span class="tag on">Enviado</span>' : `<button data-be="enviar" data-id="${r.id}" ${viejo(r) ? 'disabled title="Es de una versión anterior de la prueba: repítela para enviarla"' : e.envio ? "" : 'disabled title="El envío todavía no está configurado"'}>Enviar reporte</button>`} <button data-be="borrar" data-id="${r.id}">Borrar</button></td></tr>`; }), "Todavía no hay pruebas.");
  if ($("be-tabla").dataset.html === html + IDIOMA.actual) return;                        // sin cambios: no se rehacen los botones bajo el ratón
  $("be-tabla").dataset.html = html + IDIOMA.actual; $("be-tabla").innerHTML = html;
  document.querySelectorAll("[data-be]").forEach(b => b.onclick = () => seguro(async () => {
    const id = b.dataset.id, d = (await lee("benchmark")).resultados.find(d => d.reporte.id === id);
    if (b.dataset.be === "ver") { beVisto = id; detalleBench(d); $("be-detalle").scrollIntoView({ block: "nearest" }); return; }
    if (b.dataset.be === "borrar") { if (!confirm("¿Borrar este resultado?")) return; await escribe("benchmark/borrar", { id }); return benchmark(); }
    beEnviar = id; $("be-json").textContent = JSON.stringify(d.reporte, null, 2); $("be-dialogo").showModal();
  }, b));
}
document.querySelectorAll("[data-be-ir]").forEach(b => b.onclick = () => seguro(async () => { await escribe("benchmark/probar", { modelos: elegidos(), tipo: b.dataset.beIr }); abrir("vivo"); }));
$("be-parar").onclick = () => seguro(async () => { await escribe("benchmark/cancelar", {}); await benchmark(); });
$("be-seguir").onclick = () => seguro(async () => { await escribe("benchmark/probar", { reanudar: true }); abrir("vivo"); });
$("be-vivo").onclick = () => abrir("vivo");
$("be-olvidar").onclick = () => seguro(async () => { if (!confirm("¿Descartar el lote a medias? Lo ya medido se conserva.")) return; await escribe("benchmark/descartar-lote", {}); await benchmark(); });
$("be-informe").onclick = ev => seguro(async () => {
  const r = await escribe("benchmark/informe", {}), a = $("be-informe-ver");
  if (a.href) URL.revokeObjectURL(a.href);
  a.href = URL.createObjectURL(new Blob([r.html], { type: "text/html" })); a.download = r.nombre;
  $("be-informe-ruta").textContent = r.ruta; $("be-informe-hecho").hidden = false;
}, ev.target);
$("be-no").onclick = () => $("be-dialogo").close();
$("be-si").onclick = ev => seguro(async () => {
  try { await escribe("benchmark/enviar", { id: beEnviar, nombre: $("be-nombre").value }); } finally { $("be-dialogo").close(); }
  await benchmark();
}, ev.target);
Object.assign(RITMO, { bajar: 1, benchmark: 1 });
})();
