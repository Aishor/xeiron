// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
// Licencia comercial: xeiron.forge@gmail.com

// Panel XEIRON — funciones de IA. Se carga después del script de panel.html y reutiliza $, api, esc, fmt, tabla, aviso.
"use strict";
(() => {
const el = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstChild; };
const escribe = (ruta, cuerpo) => api("/api/ia/" + ruta, cuerpo);
const lee = (ruta) => api("/api/ia/" + ruta);
async function seguro(f, boton) {
  if (boton) boton.disabled = true;
  try { aviso(""); return await f(); } catch (e) { aviso(e.message); }
  finally { if (boton) boton.disabled = false; }
}

document.head.appendChild(el(`<style>
[data-theme=dark]{color-scheme:dark}
.fila{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.col{display:flex;flex-direction:column;gap:8px}
.cuerpo{padding:12px 16px}
input,select,textarea{font:inherit;color:inherit;background:var(--surface2);border:1px solid var(--line);border-radius:8px;padding:6px 10px}
textarea{width:100%;resize:vertical}input[type=text]{min-width:220px}input[type=number]{width:110px}
.chat{display:grid;grid-template-columns:230px minmax(0,1fr);gap:12px}
.chat aside [data-x]{width:auto;flex:none}.chat aside [data-c]{flex:1;min-width:0}
.chat aside{max-height:72vh;overflow:auto}.chat aside button{display:block;width:100%;text-align:left;margin-bottom:4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cola .txt{flex:1;white-space:pre-wrap;word-wrap:break-word}
.hilo{height:56vh;overflow:auto;padding:14px 16px}
.msg{margin:0 0 14px}.msg .quien{font-size:11px;color:var(--muted);text-transform:uppercase}
.msg .txt{white-space:pre-wrap;word-wrap:break-word}.msg.user .txt{background:var(--surface2);border-radius:10px;padding:8px 12px;display:inline-block}
.msg pre{background:var(--surface2);border-radius:8px;max-height:340px;margin:6px 0}.msg img{max-height:140px;border-radius:8px;margin-right:6px}
.msg .acciones{margin-top:4px;opacity:0}.msg:hover .acciones,.msg:focus-within .acciones{opacity:1}.msg .acciones button{padding:1px 8px;font-size:12px}
.msg details{color:var(--muted);font-size:12px;margin:4px 0}
iframe.vista-previa{width:100%;height:340px;border:1px solid var(--line);border-radius:8px;background:#fff}
.campo{display:grid;grid-template-columns:minmax(230px,340px) 1fr;gap:10px;align-items:center;padding:4px 0}
.campo code{font-family:var(--mono);font-size:11px;color:var(--muted)}
input[type=file]{background:none;border:0;padding:0;color:var(--muted);font-size:12px;max-width:100%}::file-selector-button{font:inherit;color:var(--ink);background:var(--surface2);border:1px solid var(--line);border-radius:8px;padding:6px 12px;margin-right:10px;cursor:pointer}
@media(min-width:901px){.chat>section{display:flex;flex-direction:column;height:calc(100vh - 92px);min-height:480px}.chat .hilo{flex:1;height:auto;min-height:0}.chat aside{max-height:calc(100vh - 92px)}#ch-pie .fila #ch-enviar{margin-left:auto}}
@media(max-width:760px){.chat{grid-template-columns:1fr}.chat aside{max-height:120px}.campo{grid-template-columns:1fr}}
</style>`));

// ── Pestañas y vistas ──
const nav = $("pestanas"), main = document.querySelector("main"), pie = main.querySelector("footer");
function vistaNueva(id, titulo, html, cargador, primero) {
  const boton = el(`<button data-v="${id}">${titulo}</button>`);
  primero ? nav.prepend(boton) : nav.appendChild(boton);
  main.insertBefore(el(`<div class="vista" id="v-${id}" hidden>${html}</div>`), pie);
  boton.onclick = () => abrir(id);
  CARGADORES[id] = cargador;
}

// ═══ Chat ═══
let chat = { id: null, messages: [] }, imagenes = [], documentos = [], corte = null, cola = [];
vistaNueva("chat", "Chat", `
<div class="chat">
 <aside class="panel cuerpo"><button id="ch-nuevo">＋ Chat nuevo</button><div id="ch-lista"></div></aside>
 <section class="panel">
  <div class="panel-bar"><div class="fila">
    <label class="small">Pensar antes de responder <select id="ch-razonar"><option value="">Según el modelo</option><option value="si">Sí</option><option value="no">No</option></select></label>
    <label class="small">Temperatura <input type="number" id="ch-temp" placeholder="auto" title="Vacío: la que tenga el modelo en su ficha, o 0,7" min="0" max="2" step="0.1"></label>
    <label class="small">Máx. tokens <input type="number" id="ch-max" placeholder="auto" title="Vacío: la que tenga el modelo en su ficha, o 2048" min="1" max="262144"></label>
    <select id="ch-plantilla" aria-label="Plantillas"></select><button id="ch-exportar">Exportar</button><button id="ch-compactar">Compactar</button>
  </div><span class="fila"><span id="ch-firma"></span><span class="small" id="ch-estado"></span></span></div>
  <div class="hilo" id="ch-hilo"></div>
  <div class="cuerpo col" id="ch-pie">
   <details><summary class="small">Instrucciones de sistema</summary><textarea id="ch-sistema" rows="2" placeholder="Opcional"></textarea></details>
   <textarea id="ch-texto" rows="3" placeholder="Escribe o arrastra aquí imágenes y ficheros de texto. Intro envía, Mayús+Intro salta de línea."></textarea>
   <div id="ch-cola" class="cola"></div>
   <div class="fila"><input type="file" id="ch-ficheros" multiple><span class="small" id="ch-adj"></span>
     <button id="ch-parar" hidden>Parar</button><button id="ch-enviar">Enviar</button></div>
  </div>
 </section>
</div>`, async () => { await listaChats(); await plantillas("chat"); if (!corte) pintarHilo(); }, true);

const textoDe = m => typeof m.content === "string" ? m.content : m.content.filter(p => p.type === "text").map(p => p.text).join("\n");
function rico(texto) {
  // Todo se escapa; solo se reconocen bloques ```lenguaje ... ```
  return texto.split("```").map((trozo, i) => {
    if (i % 2 === 0) return esc(trozo).replace(/`([^`\n]+)`/g, "<code>$1</code>").replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>");
    const corteL = trozo.indexOf("\n"), leng = corteL < 0 ? "" : trozo.slice(0, corteL).trim(), codigo = corteL < 0 ? trozo : trozo.slice(corteL + 1);
    const previa = ["html", "svg"].includes(leng.toLowerCase()) ? `<button data-previa>Vista previa</button>` : "";
    return `<div><div class="fila"><span class="small">${esc(leng)}</span><button data-copiar>Copiar</button>${previa}</div><pre>${esc(codigo)}</pre></div>`;
  }).join("");
}
function partir(salida, pensando) {
  // El cierre real del razonamiento va solo en su línea
  if (pensando === false) return ["", salida];
  const m = /^[ \t]*<\/think>[ \t]*$/m.exec(salida);
  if (!m && pensando === undefined) return ["", salida];
  return m ? [salida.slice(0, m.index).trim(), salida.slice(m.index + m[0].length).trim()] : [salida, ""];
}
function burbuja(m) {
  const imgs = Array.isArray(m.content) ? m.content.filter(p => p.type === "image_url").map(p => `<img src="${esc(p.image_url.url)}" alt="imagen adjunta">`).join("") : "";
  const pens = m.pensado ? `<details><summary>Razonamiento</summary><div class="txt">${esc(m.pensado)}</div></details>` : "";
  return el(`<div class="msg ${m.role === "user" ? "user" : "assistant"}"><div class="quien">${m.role === "user" ? "Tú" : "Modelo"}${m.info ? " · " + esc(m.info) : ""}</div>${pens}<div>${imgs}</div><div class="txt">${rico(textoDe(m))}</div><div class="fila acciones">${m.role === "user" ? "<button data-editar>Editar</button>" : "<button data-repetir>Repetir</button>"}<button data-copiar-todo>Copiar</button></div></div>`);
}
function pintarHilo() {
  const h = $("ch-hilo");
  h.innerHTML = chat.messages.length ? "" : '<div class="empty">Habla con el modelo cargado. Las conversaciones se guardan en esta máquina.</div>';
  chat.messages.forEach((m, i) => { const n = burbuja(m); n.dataset.i = i; h.appendChild(n); });
  h.scrollTop = h.scrollHeight;
}
$("ch-hilo").onclick = ev => {
  const b = ev.target.closest("button"); if (!b) return;
  const i = +(b.closest(".msg").dataset.i ?? -1), m = chat.messages[i];
  if (b.hasAttribute("data-copiar-todo")) return m && navigator.clipboard.writeText(textoDe(m));
  if (b.hasAttribute("data-editar") || b.hasAttribute("data-repetir")) {
    if (corte || !m) return;
    const ultimo = i >= chat.messages.length - 1 || (m.role === "user" && i === chat.messages.length - 2);
    if (!ultimo && !confirm("Se quitan los mensajes que vienen después. ¿Seguir?")) return;
    const desde = m.role === "user" ? i : i - 1, pregunta = chat.messages[desde];
    if (!pregunta || pregunta.role !== "user") return;
    if (m.role !== "user") { chat.messages = chat.messages.slice(0, i); pintarHilo(); return responder(); }
    chat.messages = chat.messages.slice(0, desde); $("ch-texto").value = textoDe(pregunta);
    imagenes = Array.isArray(pregunta.content) ? pregunta.content.filter(p => p.type === "image_url").map((p, k) => ({ nombre: `imagen ${k + 1}`, url: p.image_url.url })) : [];
    verAdjuntos(); pintarHilo(); return $("ch-texto").focus();
  }
  const caja = b.closest(".fila").parentNode, codigo = caja.querySelector("pre").textContent;
  if (b.hasAttribute("data-copiar")) return navigator.clipboard.writeText(codigo);
  const ya = caja.querySelector("iframe"); if (ya) return ya.remove();
  const f = el(`<iframe class="vista-previa" sandbox="allow-scripts" title="Vista previa"></iframe>`);
  // Aislado (origen nulo) y sin red: lo que genere el modelo no puede tocar el panel ni salir fuera
  f.srcdoc = `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">` + codigo;
  caja.appendChild(f);
};
async function listaChats() {
  const l = (await lee("chats")).chats;
  $("ch-lista").innerHTML = l.map(c => `<div class="fila" style="flex-wrap:nowrap"><button data-c="${esc(c.id)}" title="${esc(c.titulo)}">${esc(c.titulo)}</button><button data-x="${esc(c.id)}" title="Borrar" style="width:auto">×</button></div>`).join("") || '<div class="small">Sin conversaciones.</div>';
}
async function abrirChat(id) {
  const d = await lee("chat?id=" + encodeURIComponent(id)); chat = { id, messages: d.messages }; $("ch-sistema").value = d.sistema || ""; vaciarCola(); pintarHilo();
}
$("ch-lista").onclick = ev => seguro(async () => {
  const b = ev.target.closest("button"); if (!b || corte) return;
  if (b.dataset.c) return abrirChat(b.dataset.c);
  if (!confirm("¿Borrar esta conversación? No se puede deshacer.")) return;
  await escribe("chat/borrar", { id: b.dataset.x });
  if (chat.id === b.dataset.x) { chat = { id: null, messages: [] }; $("ch-sistema").value = ""; vaciarCola(); }
  pintarHilo(); await listaChats();
});
$("ch-nuevo").onclick = () => { if (corte) return; chat = { id: null, messages: [] }; $("ch-sistema").value = ""; vaciarCola(); pintarHilo(); };

const verAdjuntos = () => { $("ch-adj").textContent = [...imagenes, ...documentos].map(i => i.nombre).join(", "); };
function adjuntar(ficheros) {
  for (const f of ficheros) {
    if (!f.type.startsWith("image/")) {
      if (f.size > 1e6) { aviso(`${f.name}: más de 1 MB. Usa la vista Tareas con su ruta.`); continue; }
      f.text().then(t => t.includes("\0") ? aviso(`${f.name} no es un fichero de texto.`) : (documentos.push({ nombre: f.name, texto: t }), verAdjuntos())); continue;
    }
    if (!f.type.startsWith("image/") || f.size > 32 * 2 ** 20 || imagenes.length >= 32) { aviso(`No se puede adjuntar ${f.name} (solo imágenes de hasta 32 MB, máximo 32).`); continue; }
    const r = new FileReader();
    r.onload = () => { imagenes.push({ nombre: f.name, url: r.result }); verAdjuntos(); };
    r.readAsDataURL(f);
  }
}
$("ch-ficheros").onchange = ev => { adjuntar(ev.target.files); ev.target.value = ""; };
$("ch-pie").ondragover = ev => ev.preventDefault();
$("ch-pie").ondrop = ev => { ev.preventDefault(); adjuntar(ev.dataTransfer.files); };
$("ch-texto").onkeydown = ev => { if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); enviar(); } };
$("ch-enviar").onclick = () => enviar();
$("ch-parar").onclick = () => corte && corte.abort();

function pintarCola() {
  const c = $("ch-cola");
  c.innerHTML = cola.length ? `<div class="small">${IDIOMA.T("En cola")}</div>` + cola.map((t, i) => `<div class="fila"><span class="txt">${esc(t)}</span><button data-q="${i}">${IDIOMA.T("Quitar")}</button></div>`).join("") : "";
}
function vaciarCola() { cola = []; pintarCola(); }
$("ch-cola").onclick = ev => { const b = ev.target.closest("button[data-q]"); if (!b) return; cola.splice(+b.dataset.q, 1); pintarCola(); };
async function enviar() {
  let texto = $("ch-texto").value.trim();
  if (!texto && !imagenes.length && !documentos.length) return;
  if (corte) {
    if (imagenes.length || documentos.length) return aviso("Con adjuntos no se puede encolar: espera a que termine la respuesta.");
    cola.push(texto); $("ch-texto").value = ""; pintarCola(); return;
  }
  if (ultimoEstado && ultimoEstado.cargando) return aviso("El modelo se está cargando: espera a que termine.");
  if (!modeloCargado()) return aviso("No hay ningún modelo cargado: ve a Modelos y carga uno.");
  texto = documentos.map(d => `Fichero ${d.nombre}:\n\`\`\`\n${d.texto}\n\`\`\`\n\n`).join("") + texto;
  const contenido = imagenes.length ? [{ type: "text", text: texto }, ...imagenes.map(i => ({ type: "image_url", image_url: { url: i.url } }))] : texto;
  chat.messages.push({ role: "user", content: contenido });
  imagenes = []; documentos = []; verAdjuntos(); $("ch-texto").value = ""; pintarHilo();
  await responder();
}
const modeloCargado = () => (((ultimoEstado && ultimoEstado.telemetria) || {}).loaded_models || [])[0];
async function responder() {
  const t = (ultimoEstado && ultimoEstado.telemetria) || {}, modelo = (t.loaded_models || [])[0];
  if (!modelo) return aviso("No hay ningún modelo cargado: ve a Modelos y carga uno.");
  chat.id = chat.id || "c" + Date.now();
  const sistema = $("ch-sistema").value.trim(), pensar = { si: true, no: false }[$("ch-razonar").value];      // sin definir: lo que diga la ficha del modelo
  const messages = (sistema ? [{ role: "system", content: sistema }] : []).concat(chat.messages.map(m => ({ role: m.role, content: m.content })));
  const resp = { role: "assistant", content: "" }; let salida = "", aparte = "", medido = null, motivo = "";
  const separar = () => aparte ? [aparte.trim(), salida.trim()] : partir(salida, pensar);     // Cascade-3 manda el razonamiento aparte
  const nodo = burbuja(resp), h = $("ch-hilo"); h.appendChild(nodo);
  corte = new AbortController(); $("ch-parar").hidden = false; $("ch-enviar").disabled = false;
  const t0 = performance.now(); let primero = 0, pintado = 0, error = false;
  try {
    const r = await fetch("/api/ia/chat", { method: "POST", headers: { "Content-Type": "application/json" }, signal: corte.signal,
      body: JSON.stringify({ model: modelo, messages, razonar: pensar, temperature: $("ch-temp").value === "" ? null : +$("ch-temp").value, max_tokens: +$("ch-max").value || null }) });
    if (!r.ok) throw new Error((await r.json()).error);
    const lector = r.body.getReader(), dec = new TextDecoder(); let resto = "";
    for (;;) {
      const { value, done } = await lector.read(); if (done) break;
      resto += dec.decode(value, { stream: true });
      const lineas = resto.split("\n"); resto = lineas.pop();
      for (const l of lineas) {
        if (!l.startsWith("data:") || l.includes("[DONE]")) continue;
        const d = JSON.parse(l.slice(5));
        if (d.error) throw new Error(d.error.message || d.error);
        const c = d.choices && d.choices[0];
        if (c && c.delta && c.delta.reasoning_content) { if (!primero) primero = performance.now(); aparte += c.delta.reasoning_content; }
        if (c && c.delta && c.delta.content) { if (!primero) primero = performance.now(); salida += c.delta.content; }
        if (c && c.finish_reason) motivo = c.finish_reason;
        if (d.xeiron) medido = d.xeiron;
      }
      if (performance.now() - pintado > 80) {
        pintado = performance.now();
        const [p, a] = separar();
        nodo.querySelector(".txt").innerHTML = a ? rico(a) : esc(p ? IDIOMA.T("Pensando…") + " " + p.slice(-400) : "…");
        h.scrollTop = h.scrollHeight;
      }
    }
  } catch (e) { if (e.name !== "AbortError") { error = true; aviso(e.message); } }
  const abortado = corte.signal.aborted;
  [resp.pensado, resp.content] = separar();
  // La velocidad la da el servidor: aquí no se ven los tokens del razonamiento y dividir por lo que tarda el texto daba cifras imposibles
  resp.info = [primero && `empieza a los ${fmt((primero - t0) / 1000, 2)} s`, medido && medido.tok_per_sec > 0 && `${fmt(medido.tok_per_sec, 1)} tok/s`, motivo === "length" && "cortado por máx. tokens"].filter(Boolean).join(" · ");
  if (resp.content || resp.pensado) chat.messages.push(resp);
  corte = null; $("ch-parar").hidden = true; $("ch-enviar").disabled = false; pintarHilo();
  chat.sistema = $("ch-sistema").value;
  await seguro(async () => { await escribe("chat/guardar", chat); await listaChats(); });
  if (!abortado && !error && cola.length) { const siguiente = cola.shift(); pintarCola(); chat.messages.push({ role: "user", content: siguiente }); pintarHilo(); await responder(); }
}

$("ch-exportar").onclick = () => {
  if (!chat.messages.length) return;
  const md = chat.messages.map(m => `## ${IDIOMA.T(m.role === "user" ? "Pregunta" : "Respuesta")}\n\n${textoDe(m)}\n`).join("\n"), a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], { type: "text/markdown" })); a.download = `chat_${chat.id || "nuevo"}.md`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};

async function compactar() {
  if (corte) return;
  if (chat.messages.length < 6) return aviso("La conversación es demasiado corta para compactarla (menos de 6 mensajes).");
  const modelo = modeloCargado();
  if (!modelo) return aviso("No hay ningún modelo cargado: ve a Modelos y carga uno.");
  if (!confirm("Se resumirá la conversación y se abrirá un chat nuevo con el resumen. El original se conserva. ¿Seguir?")) return;
  const messages = chat.messages.slice(0, -2).map(m => ({ role: m.role, content: m.content }))
    .concat({ role: "user", content: "Resume la conversación anterior en puntos: objetivos, datos, decisiones y lo pendiente. Solo el resumen." });
  let salida = "", aparte = "", error = false;
  const separar = () => aparte ? [aparte.trim(), salida.trim()] : partir(salida, false);
  corte = new AbortController(); $("ch-parar").hidden = false;
  try {
    const r = await fetch("/api/ia/chat", { method: "POST", headers: { "Content-Type": "application/json" }, signal: corte.signal,
      body: JSON.stringify({ model: modelo, messages, razonar: false, temperature: $("ch-temp").value === "" ? null : +$("ch-temp").value, max_tokens: 1500 }) });
    if (!r.ok) throw new Error((await r.json()).error);
    const lector = r.body.getReader(), dec = new TextDecoder(); let resto = "";
    for (;;) {
      const { value, done } = await lector.read(); if (done) break;
      resto += dec.decode(value, { stream: true });
      const lineas = resto.split("\n"); resto = lineas.pop();
      for (const l of lineas) {
        if (!l.startsWith("data:") || l.includes("[DONE]")) continue;
        const d = JSON.parse(l.slice(5));
        if (d.error) throw new Error(d.error.message || d.error);
        const c = d.choices && d.choices[0];
        if (c && c.delta && c.delta.reasoning_content) aparte += c.delta.reasoning_content;
        if (c && c.delta && c.delta.content) salida += c.delta.content;
      }
    }
  } catch (e) { if (e.name !== "AbortError") { error = true; aviso(e.message); } }
  const abortado = corte.signal.aborted;
  const resumen = separar()[1].trim();
  corte = null; $("ch-parar").hidden = true;
  if (abortado) return aviso("Compactación cancelada.");
  if (error) return;
  if (!resumen) return aviso("No se ha podido compactar la conversación.");
  await escribe("chat/guardar", chat);
  const ultimos = chat.messages.slice(-2);
  chat = { id: "c" + Date.now(), messages: [
    { role: "user", content: "Resumen de la conversación anterior:\n\n" + resumen },
    { role: "assistant", content: "Entendido." },
    ...ultimos,
  ] };
  chat.sistema = $("ch-sistema").value;
  await escribe("chat/guardar", chat);
  pintarHilo(); await listaChats();
}
$("ch-compactar").onclick = () => compactar();

// ── Plantillas: textos guardados para el chat y para los encargos ──
let listaPlantillas = [];
const DONDE = { chat: ["ch-plantilla", "ch-texto"], agente: ["ag-plantilla", "ag-tarea"] };
async function plantillas(tipo) {
  const sel = $(DONDE[tipo][0]); if (document.activeElement === sel) return;
  listaPlantillas = (await lee("plantillas")).plantillas;
  sel.innerHTML = '<option value="">Plantillas…</option>' + listaPlantillas.filter(p => p.tipo === tipo).map(p => `<option>${esc(p.nombre)}</option>`).join("") + '<option value="+">Guardar lo escrito…</option><option value="-">Borrar una…</option>';
  sel.onchange = () => seguro(async () => {
    const v = sel.value, campo = $(DONDE[tipo][1]); sel.value = ""; sel.blur();
    if (v === "+" || v === "-") {
      if (v === "+" && !campo.value.trim()) return aviso("Escribe antes el texto de la plantilla.");
      const nombre = prompt(v === "+" ? "Nombre de la plantilla" : "Nombre de la plantilla que quieres borrar"); if (!nombre) return;
      await escribe("plantillas/guardar", { nombre, tipo, texto: v === "+" ? campo.value : "" }); return plantillas(tipo);
    }
    const p = listaPlantillas.find(x => x.tipo === tipo && x.nombre === v); if (p) { campo.value = p.texto; campo.focus(); }
  });
}

// ═══ Control del servidor (en Modelos) ═══
$("v-modelos").prepend(el(`<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>Servidor</h2>
 <div class="fila"><span class="small" id="srv-estado"></span><button id="srv-arrancar">Arrancar</button><button id="srv-parar">Parar</button><button id="srv-reiniciar">Reiniciar</button></div></div></section>`));
async function verServidor() {
  const s = await lee("servidor");
  $("srv-estado").textContent = s.en_curso ? "Arrancando…" : s.error || (ultimoEstado && ultimoEstado.xeiron_ok ? "En marcha" : "Apagado");
  if (s.en_curso) setTimeout(() => seguro(verServidor), 3000);
}
$("srv-arrancar").onclick = ev => seguro(async () => { await escribe("servidor/arrancar", {}); await verServidor(); }, ev.target);
$("srv-parar").onclick = ev => confirm("¿Parar el servidor XEIRON? Se corta lo que esté generando.") && seguro(async () => { $("srv-estado").textContent = (await escribe("servidor/parar", {})).detalle; }, ev.target);
$("srv-reiniciar").onclick = ev => confirm("¿Reiniciar el servidor XEIRON?") && seguro(async () => { await escribe("servidor/parar", {}); await escribe("servidor/arrancar", {}); await verServidor(); }, ev.target);
const cargarModelos = CARGADORES.modelos;
CARGADORES.modelos = async () => { await cargarModelos(); await seguro(verServidor); };

// ═══ Lanzar agentes (en Agentes) ═══
$("v-agentes").prepend(el(`<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>Encargar un trabajo al agente</h2><span class="small">los encargos del panel se paran si cierras el panel</span></div>
 <div class="cuerpo col">
  <textarea id="ag-tarea" rows="3" placeholder="Qué debe conseguir y cómo se sabe que está hecho"></textarea>
  <div class="fila"><select id="ag-plantilla" aria-label="Plantillas"></select><input type="text" id="ag-carpeta" placeholder="Carpeta absoluta (cuanto más pequeña, mejor)" style="flex:1">
   <select id="ag-modo"><option value="lectura">Solo lectura</option><option value="edicion">Puede editar</option></select>
   <label class="small"><input type="checkbox" id="ag-comandos"> Puede ejecutar pruebas y git de lectura</label>
   <label class="small">Pasos <input type="number" id="ag-pasos" value="20" min="1" max="60"></label></div>
  <div class="fila"><span class="small">Habilidades:</span><span id="ag-hab" class="fila"></span>
   <label class="small"><input type="checkbox" id="ag-auto" checked> Elegir las que encajen</label>
   <label class="small"><input type="checkbox" id="ag-aprender"> Proponer una habilidad al terminar</label>
   <button id="ag-lanzar" style="margin-left:auto">Lanzar</button></div>
 </div></section>`));
$("v-agentes").insertBefore(el(`<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>En vivo</h2><div class="fila"><span class="small" id="ag-id">Pulsa un trabajo</span>
 <button id="ag-cancelar">Cancelar</button><button id="ag-destilar">Guardar como habilidad</button></div></div>
 <div class="tabla" id="ag-vivo" style="max-height:300px"></div>
 <div class="cuerpo fila"><input type="text" id="ag-mensaje" placeholder="Instrucción para continuar el trabajo elegido" style="flex:1"><button id="ag-continuar">Continuar</button></div></section>`), $("informe").closest(".panel"));
$("v-agentes").insertBefore(el(`<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>Cambios en los ficheros</h2><span class="small" id="ag-dif-n">Pulsa un trabajo</span></div><div class="cuerpo col" id="ag-dif"></div></section>`), $("informe").closest(".panel"));
async function verCambios() {
  const id = agenteVisto, d = await lee("agente/diff?id=" + encodeURIComponent(id)), abiertos = new Set([...document.querySelectorAll("#ag-dif details[open]")].map(x => x.dataset.r));
  $("ag-dif-n").textContent = d.ficheros.length ? `${d.ficheros.length} ficheros · ${d.carpeta}` : "este trabajo no cambió ningún fichero";
  $("ag-dif").innerHTML = d.ficheros.map(f => `<details data-r="${esc(f.ruta)}" ${abiertos.has(f.ruta) ? "open" : ""}><summary><span class="mono">${esc(f.ruta)}</span> ${f.nuevo ? '<span class="tag">nuevo</span>' : ""} <span class="small">+${f.mas} −${f.menos}</span></summary>
    ${f.lineas.length ? `<pre class="diff">${f.lineas.map(l => `<span class="${l[0] === "+" ? "m" : l[0] === "-" ? "q" : l[0] === "@" ? "c" : ""}">${esc(l)}</span>`).join("\n")}</pre><button data-deshacer="${esc(f.ruta)}" ${d.estado === "en_curso" ? "disabled" : ""}>Deshacer este cambio</button>` : '<div class="small">Está igual que antes del encargo.</div>'}</details>`).join("");
}
$("ag-dif").onclick = ev => {
  const b = ev.target.closest("[data-deshacer]"); if (!b) return;
  if (!confirm(`¿Dejar ${b.dataset.deshacer} como estaba antes del encargo? También se pierden los cambios que hayas hecho tú después (se guarda una copia).`)) return;
  seguro(async () => { const r = await escribe("agente/deshacer", { id: agenteVisto, ruta: b.dataset.deshacer }); await verCambios(); aviso(r.copia ? "Deshecho. Copia de lo que había: " + r.copia : "Deshecho."); }, b);
};
async function verPasos() {
  if (!agenteVisto) return;
  $("ag-id").textContent = agenteVisto;
  const p = (await lee("pasos?id=" + encodeURIComponent(agenteVisto))).pasos;
  $("ag-vivo").innerHTML = tabla(["Paso", "Qué", "Detalle"], p.slice().reverse().map(x => `<tr><td>${esc(x.paso)}</td><td>${esc(x.nombre || x.tipo)} ${x.ok === false ? '<span class="tag err">falló</span>' : ""}</td><td class="largo">${esc(x.texto)}</td></tr>`), "Sin pasos.");
}
const verAgenteBase = verAgente;
verAgente = async id => { await verAgenteBase(id); await seguro(verPasos); await seguro(verCambios); };
async function habilidadesEnAgente() {
  const l = (await lee("habilidades")).habilidades.filter(h => !h.borrador), marcadas = new Set([...document.querySelectorAll("#ag-hab input:checked")].map(i => i.value));
  $("ag-hab").innerHTML = l.map(h => `<label class="small"><input type="checkbox" value="${esc(h.nombre)}" ${marcadas.has(h.nombre) ? "checked" : ""}> ${esc(h.nombre)}</label>`).join("") || '<span class="small">ninguna todavía</span>';
}
const cargarAgentes = CARGADORES.agentes;
CARGADORES.agentes = async () => { await cargarAgentes(); await seguro(habilidadesEnAgente); await seguro(() => plantillas("agente")); };
$("ag-lanzar").onclick = ev => {
  if ($("ag-modo").value === "edicion" && !confirm("El agente podrá modificar archivos de esa carpeta. ¿Lanzar?")) return;
  seguro(async () => {
    const r = await escribe("agente/lanzar", { tarea: $("ag-tarea").value, carpeta: $("ag-carpeta").value, modo: $("ag-modo").value,
      comandos: $("ag-comandos").checked, max_pasos: +$("ag-pasos").value, automaticas: $("ag-auto").checked, aprender: $("ag-aprender").checked,
      habilidades: [...document.querySelectorAll("#ag-hab input:checked")].map(i => i.value) });
    agenteVisto = r.id; $("ag-tarea").value = ""; await CARGADORES.agentes(); await verAgente(r.id);
  }, ev.target);
};
$("ag-cancelar").onclick = ev => agenteVisto && seguro(async () => aviso((await escribe("agente/cancelar", { id: agenteVisto })).detalle), ev.target);
$("ag-continuar").onclick = ev => agenteVisto && seguro(async () => { await escribe("agente/continuar", { id: agenteVisto, mensaje: $("ag-mensaje").value }); $("ag-mensaje").value = ""; await CARGADORES.agentes(); }, ev.target);
$("ag-destilar").onclick = ev => agenteVisto && seguro(async () => { const r = await escribe("habilidades/destilar", { id: agenteVisto }); aviso(`Borrador «${r.nombre}» creado: revísalo y apruébalo en Aprendizaje.`); }, ev.target);

// ═══ Tareas sobre ficheros ═══
let subidos = [];
vistaNueva("tareas", "Tareas", `
<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>Tarea sobre ficheros</h2><span class="small">el modelo los lee y responde</span></div><div class="cuerpo col" id="ta-zona">
 <textarea id="ta-inst" rows="3" placeholder="Qué hacer: resumir, extraer, comparar, redactar…"></textarea>
 <textarea id="ta-rutas" rows="2" placeholder="Rutas absolutas, una por línea. O arrastra ficheros de texto aquí."></textarea>
 <div class="fila"><input type="file" id="ta-ficheros" multiple><span class="small" id="ta-adj"></span>
  <label class="small"><input type="checkbox" id="ta-razonar"> Pensar (más lento)</label><button id="ta-hacer" style="margin-left:auto">Ejecutar</button></div>
</div><pre id="ta-resp">Sin resultado todavía.</pre></section>
<section class="panel"><div class="panel-bar"><h2>Tareas programadas</h2><span class="small">solo lectura · solo si el servidor está encendido · con el panel abierto</span></div>
 <div class="cuerpo col">
  <div class="fila"><input type="text" id="pr-nombre" placeholder="Nombre"><select id="pr-tipo"><option value="tarea">Tarea sobre ficheros</option><option value="agente">Agente</option></select>
   <label class="small">A las <input type="time" id="pr-hora"></label><label class="small">o cada <input type="number" id="pr-cada" min="5" placeholder="min"> min</label></div>
  <textarea id="pr-inst" rows="2" placeholder="Instrucción"></textarea>
  <div class="fila"><input type="text" id="pr-donde" style="flex:1" placeholder="Agente: carpeta absoluta · Tarea: rutas separadas por ;"><button id="pr-guardar">Programar</button></div>
 </div><div class="tabla" id="pr-lista"></div></section>`, programadas);
function cargarTexto(ficheros) {
  for (const f of ficheros) {
    if (f.size > 1e6) { aviso(`${f.name}: más de 1 MB; pon su ruta en lugar de arrastrarlo.`); continue; }
    f.text().then(contenido => { subidos.push({ nombre: f.name, contenido }); $("ta-adj").textContent = subidos.map(s => s.nombre).join(", "); });
  }
}
$("ta-ficheros").onchange = ev => { cargarTexto(ev.target.files); ev.target.value = ""; };
$("ta-zona").ondragover = ev => ev.preventDefault();
$("ta-zona").ondrop = ev => { ev.preventDefault(); cargarTexto(ev.dataTransfer.files); };
$("ta-hacer").onclick = ev => seguro(async () => {
  $("ta-resp").textContent = "Trabajando…";
  try {
    const r = await escribe("tarea", { instruccion: $("ta-inst").value, rutas: $("ta-rutas").value.split("\n"), archivos: subidos, razonar: $("ta-razonar").checked });
    $("ta-resp").textContent = r.respuesta; subidos = []; $("ta-adj").textContent = "";
  } catch (e) { $("ta-resp").textContent = e.message; }
}, ev.target);
async function programadas() {
  await seguro(async () => {
    const l = (await lee("programadas")).programadas;
    $("pr-lista").innerHTML = tabla(["Nombre", "Tipo", "Cuándo", "Último resultado", ""], l.map(p => `<tr><td>${esc(p.nombre)}</td><td>${esc(p.tipo)}</td><td>${p.hora ? "a las " + esc(p.hora) : "cada " + p.cada_min + " min"}</td><td class="largo">${esc((p.resultado || "—").slice(0, 300))}</td><td><button data-p="${esc(p.id)}" data-activa="${p.activa ? 0 : 1}">${p.activa ? "Pausar" : "Activar"}</button> <button data-p="${esc(p.id)}" data-borrar="1">Borrar</button></td></tr>`), "No hay tareas programadas.");
  });
}
$("pr-lista").onclick = ev => {
  const b = ev.target.closest("[data-p]"); if (!b) return;
  if (b.dataset.borrar && !confirm("¿Borrar la tarea programada?")) return;
  seguro(async () => { await escribe("programadas/cambiar", { id: b.dataset.p, borrar: !!b.dataset.borrar, activa: b.dataset.activa === "1" }); await programadas(); });
};
$("pr-guardar").onclick = ev => seguro(async () => {
  await escribe("programadas/guardar", { nombre: $("pr-nombre").value, tipo: $("pr-tipo").value, hora: $("pr-hora").value, cada_min: +$("pr-cada").value, instruccion: $("pr-inst").value, donde: $("pr-donde").value });
  await programadas();
}, ev.target);

// ═══ Aprendizaje: habilidades y búsqueda ═══
vistaNueva("aprendizaje", "Aprendizaje", `
<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>Buscar en lo ya hecho</h2><span class="small">chats, encargos del agente y habilidades</span></div>
 <div class="cuerpo fila"><input type="text" id="bu-q" style="flex:1" placeholder="Al menos 3 caracteres"><button id="bu-ir">Buscar</button></div><div class="tabla" id="bu-res"></div></section>
<section class="panel"><div class="panel-bar"><h2>Habilidades</h2><span class="small">un borrador no se usa hasta que lo apruebas</span></div>
 <div class="tabla" id="ha-lista" style="max-height:260px"></div>
 <div class="cuerpo col"><input type="text" id="ha-nombre" placeholder="Nombre"><textarea id="ha-texto" rows="9" placeholder="Cuándo usarla, pasos y errores a evitar"></textarea>
  <div class="fila"><button id="ha-guardar">Guardar y aprobar</button><button id="ha-borrar">Borrar</button></div></div></section>`, habilidades);
let cacheHab = [];
async function habilidades() {
  await seguro(async () => {
    cacheHab = (await lee("habilidades")).habilidades;
    $("ha-lista").innerHTML = tabla(["Nombre", "Estado"], cacheHab.map(h => `<tr data-h="${esc(h.nombre)}" style="cursor:pointer"><td class="mono">${esc(h.nombre)}</td><td><span class="tag ${h.borrador ? "av" : "on"}">${h.borrador ? "borrador" : "aprobada"}</span></td></tr>`), "Todavía no hay habilidades. Termina un encargo y pulsa «Guardar como habilidad».");
  });
}
const elegir = n => { const h = cacheHab.find(x => x.nombre === n); if (h) { $("ha-nombre").value = h.nombre; $("ha-texto").value = h.texto; } };
$("ha-lista").onclick = ev => { const f = ev.target.closest("[data-h]"); if (f) elegir(f.dataset.h); };
$("ha-guardar").onclick = ev => seguro(async () => { await escribe("habilidades/guardar", { nombre: $("ha-nombre").value, texto: $("ha-texto").value }); await habilidades(); }, ev.target);
$("ha-borrar").onclick = ev => confirm("¿Borrar esta habilidad?") && seguro(async () => { await escribe("habilidades/borrar", { nombre: $("ha-nombre").value }); $("ha-nombre").value = $("ha-texto").value = ""; await habilidades(); }, ev.target);
$("bu-q").onkeydown = ev => ev.key === "Enter" && $("bu-ir").click();
$("bu-ir").onclick = ev => seguro(async () => {
  const r = (await lee("buscar?q=" + encodeURIComponent($("bu-q").value))).resultados;
  $("bu-res").innerHTML = tabla(["Tipo", "Título", "Extracto"], r.map(x => `<tr data-t="${esc(x.tipo)}" data-i="${esc(x.id)}" style="cursor:pointer"><td>${esc(x.tipo)}</td><td class="largo">${esc(x.titulo)}</td><td class="largo">${esc(x.extracto)}</td></tr>`), "Nada encontrado.");
}, ev.target);
$("bu-res").onclick = ev => {
  const f = ev.target.closest("[data-t]"); if (!f) return;
  if (f.dataset.t === "chat") { abrir("chat"); seguro(() => abrirChat(f.dataset.i)); }
  else if (f.dataset.t === "agente") { abrir("agentes"); seguro(() => verAgente(f.dataset.i)); }
  else elegir(f.dataset.i);
};

// ═══ Ajustes ═══
const FORMATOS_KV = { "": "Automática", bf16: "Normal, 16 bits", int8: "8 bits", k8v4: "8 y 4 bits", enr5: "5 bits, comprimida", int4: "4 bits", enr4: "4 bits, comprimida" };
// clave: [nombre, explicación, { opción: texto }]. El orden y el grupo se deciden aquí, no en config.json.
const AJUSTES = [
  ["Modelo de arranque", "", {
    XEIRON_AUTO_LOAD: ["Modelo que se carga al encender", ""],
    XEIRON_AUTOARRANQUE: ["Encender el modelo cuando otra IA lo pida", "Claude, Codex y otros programas conectados"],
  }],
  ["Valores generales de los modelos", "Valen para los modelos que no tengan los suyos. Lo que pongas en la ficha de un modelo manda sobre esto.", {
    XEIRON_CTX: ["Contexto en tokens", "«auto» = el mayor que quepa"],
    XEIRON_VARIANT: ["Forma de generar", "Los modelos que no la admiten usan la normal", { auto: "Automática", normal: "Normal, sin borrador", dflash: "Borrador de Muse", mtp: "Borrador de Qwen 27B", kv4: "Caché a 4 bits (Qwen 27B)", "mtp-kv4": "Borrador y caché a 4 bits (Qwen 27B)" }],
    XEIRON_VISION: ["Ver imágenes", "", { auto: "Automático", off: "Apagado", demanda: "Solo al usarla", residente: "Siempre en la tarjeta" }],
    XEIRON_THINKING: ["Razonar antes de responder", "Cascade-3 razona siempre, salvo que lo apagues en su ficha"],
    XEIRON_KV_DTYPE: ["Caché de contexto de Muse", "Más pequeña = más contexto en la misma memoria", FORMATOS_KV],
    XEIRON_PREFIJO_RAM_GB: ["Memoria RAM para guardar conversaciones, en GB", "Al volver a una conversación larga no hay que releerla. Muse, y Qwen 27B con la caché a 4 bits; 0 lo apaga"],
    XEIRON_DESCARGA_MIN: ["Descargar el modelo tras estos minutos sin uso (0 = nunca)", ""],
    XEIRON_DEFAULT_MAX_TOKENS: ["Longitud máxima de cada respuesta", "En tokens, si el programa que pregunta no la indica"],
  }],
  ["Conexión", "Para abrir el servidor a tu red hace falta además la variable de entorno XEIRON_API_KEY.", {
    XEIRON_HOST: ["Quién puede usar el servidor", "", { "127.0.0.1": "Solo este ordenador", "0.0.0.0": "Toda tu red" }],
    XEIRON_PORT: ["Puerto del servidor", ""],
    PANEL_HOST: ["Quién puede ver el panel", "Desde la red solo se ven el estado y los modelos", { "127.0.0.1": "Solo este ordenador", "0.0.0.0": "Toda tu red" }],
    PANEL_PORT: ["Puerto del panel", ""],
    PANEL_COMFYUI_URL: ["Dirección de ComfyUI", "Para generar imágenes"],
  }],
  ["Agente", "", {
    XEIRON_AGENTE_LOGS: ["Carpeta de trabajos del agente", ""],
    XEIRON_AGENTE_MEMORIA: ["Carpeta de memoria del agente", "«off» la apaga"],
    XEIRON_TAREA_MAX_CARACTERES: ["Texto máximo por tarea, en caracteres", ""],
  }],
  ["Avanzado", "", {
    XEIRON_MTP_K: ["Palabras que adelanta el borrador", "Solo Qwen 27B. También se puede elegir en su ficha"],
    XEIRON_VISION_MAX_PX: ["Tamaño máximo de imagen, en píxeles", "Las mayores se reducen"],
    XEIRON_PREFIX_CACHE: ["Recordar lo ya leído entre preguntas", "Las conversaciones largas responden antes"],
    XEIRON_REPETICION: ["Copiar texto que ya está en la conversación", "Acelera al repetir o editar un texto. Muse y Qwen 27B, con borrador"],
    XEIRON_TENSOR: ["Usar los núcleos tensoriales con el borrador", "RTX 30 o posterior"],
    XEIRON_KV_TRANSF: ["Transformar la caché antes de comprimirla", "Solo para pruebas: apagarlo empeora la calidad"],
    XEIRON_GEMM_INT8: ["Lectura rápida del texto (int8)", ""],
    XEIRON_FUSION_Q35: ["Unir operaciones para ir más rápido", "Solo la familia Qwen3.5 y Qwen3.8"],
    XEIRON_MONITOR_ATENCION: ["Permitir ver la atención en vivo", "Para la página Atención"],
    XEIRON_MAX_SEQ_LEN: ["Contexto de reserva", "Con un valor distinto de 4096 sustituye al contexto automático"],
    XEIRON_VRAM_LIBRE_MIN_MB: ["Memoria libre necesaria para encender, en MB", ""],
    XEIRON_ESPERA_ARRANQUE_S: ["Espera máxima al encender, en segundos", ""],
    XEIRON_SERVER_URL: ["Dirección del servidor", "La que usan el panel y las herramientas"],
    PANEL_INTERVALO: ["Segundos entre lecturas", ""],
    PANEL_HISTORIAL: ["Lecturas que se recuerdan", ""],
    XEIRON_AGENTE_PYTHON: ["Python que usa el agente", "Por seguridad, solo se cambia editando el fichero"],
    PANEL_BENCHMARK_URL: ["Adónde se envían los reportes", "Por seguridad, solo se cambia editando el fichero"],
  }]];
let originales = {};
vistaNueva("ajustes", "Ajustes", `
<section class="panel"><div class="panel-bar"><h2>Ajustes generales</h2><div class="fila"><span class="small" id="aj-nota" role="status"></span><button id="aj-reiniciar" hidden>Reiniciar el servidor</button><button id="aj-guardar" disabled>Guardar cambios</button></div></div>
 <div class="cuerpo" id="aj-campos"></div></section>`, async () => {
  if ($("aj-campos").childElementCount) return;          // no repintar mientras se edita
  await seguro(pintarAjustes);
});
const valorDe = i => i.type === "checkbox" ? i.checked : i.value;
const cambiado = i => String(valorDe(i)) !== String(originales[i.dataset.k] ?? "");
const editables = () => [...document.querySelectorAll("#aj-campos [data-k]:not([disabled])")];
function campoAjuste(c, [nombre, nota, textos = {}], modelos) {
  originales[c.clave] = c.valor;
  const valor = String(c.valor ?? ""), k = `data-k="${esc(c.clave)}" aria-label="${esc(nombre)}"`;
  const opciones = lista => lista.map(([v, t]) => `<option value="${esc(v)}" ${valor === v ? "selected" : ""}>${esc(t)}</option>`).join("");
  let control;
  if (c.tipo === "bool") control = `<input type="checkbox" ${k} ${c.valor ? "checked" : ""}>`;
  else if (c.clave === "XEIRON_AUTO_LOAD" && modelos.length) {
    const lista = modelos.map(m => [m, m + marcaTexto(m)]);
    if (!modelos.includes(valor)) lista.unshift([valor, valor ? `${valor} (no está en el disco)` : "El de fábrica"]);
    control = `<select ${k}>${opciones(lista)}</select>`;
  } else if (c.tipo === "enum") control = `<select ${k}>${opciones([...(valor && !textos[""] ? [] : [["", textos[""] || "El de fábrica"]]), ...c.opciones.map(o => [o, textos[o] || o])])}</select>`;
  else {
    const numero = c.rango && c.clave !== "XEIRON_CTX";
    control = `<input ${numero ? `type="number" min="${c.rango[0]}" max="${c.rango[1]}" step="${c.tipo === "int" ? 1 : "any"}"` : 'type="text" style="width:100%"'} ${k} value="${esc(valor)}" placeholder="El de fábrica" ${c.tipo === "fijo" ? "disabled" : ""}>`;
  }
  if (c.rango) nota = [nota, `Entre ${c.rango[0]} y ${c.rango[1]}`].filter(Boolean).join(" · ");
  return `<div class="campo"><div><div>${esc(nombre)}</div><code>${esc(c.clave)}</code></div><div>${control}${nota ? `<div class="small">${esc(nota)}</div>` : ""}${c.entorno !== null ? `<div class="small">Fijado fuera del panel: ${esc(c.entorno)}</div>` : ""}</div></div>`;
}
async function pintarAjustes() {
  const abierto = $("aj-campos").querySelector("details")?.open;
  const [d, m] = await Promise.all([lee("ajustes"), api("/api/modelos").catch(() => ({}))]);
  apuntarFirmas(m.models || []);
  const modelos = (m.models || []).filter(x => x.type === "llm").map(x => x.model_id);
  const campos = new Map(d.secciones.flatMap(s => s.campos).map(c => [c.clave, c])); originales = {};
  const grupos = AJUSTES.map(([titulo, nota, claves]) => [titulo, nota, Object.entries(claves).filter(([k]) => campos.has(k)).map(([k, info]) => { const c = campos.get(k); campos.delete(k); return campoAjuste(c, info, modelos); })]);
  grupos.at(-1)[2].push(...[...campos.values()].map(c => campoAjuste(c, [c.clave, ""], modelos)));      // los que el usuario haya añadido al fichero
  $("aj-campos").innerHTML = grupos.map(([titulo, nota, lista], i) => {
    const dentro = (nota ? `<div class="small">${esc(nota)}</div>` : "") + lista.join("");
    return i < grupos.length - 1 ? `<h2 style="margin:${i ? 22 : 4}px 0 4px">${esc(titulo)}</h2>${dentro}`
      : `<details style="margin-top:22px" ${abierto ? "open" : ""}><summary style="cursor:pointer;font-weight:600">${esc(titulo)}</summary>${dentro}</details>`;
  }).join("") + `<div class="small" style="margin-top:18px">Se guardan en <code>${esc(d.fichero)}</code></div>`;
  $("aj-guardar").disabled = true;
}
$("aj-campos").oninput = () => {
  const n = editables().filter(cambiado).length;
  $("aj-guardar").disabled = !n; $("aj-nota").textContent = n ? "Hay cambios sin guardar" : "";
};
addEventListener("beforeunload", ev => { if (editables().some(cambiado)) ev.preventDefault(); });
$("aj-guardar").onclick = () => seguro(async () => {
  const mal = editables().find(i => !i.checkValidity());
  if (mal) { mal.closest("details")?.setAttribute("open", ""); mal.reportValidity(); return; }
  const cambios = Object.fromEntries(editables().filter(cambiado).map(i => [i.dataset.k, valorDe(i)]));
  if ([cambios.XEIRON_HOST, cambios.PANEL_HOST].includes("0.0.0.0") && !confirm("Quedará accesible desde toda tu red. Define antes XEIRON_API_KEY. ¿Continuar?")) return;
  const r = await escribe("ajustes", { cambios });
  await pintarAjustes();
  const encendido = r.servidor && await api("/api/modelos").then(m => !m.local, () => false);
  $("aj-reiniciar").hidden = !encendido;
  $("aj-nota").textContent = ["Guardado.", encendido ? "Reinicia el servidor para aplicarlo." : r.servidor ? "Se aplicará al encender." : "",
    r.programas ? "Cierra y vuelve a abrir XEIRON, y los programas que lo usan, para aplicarlo." : ""].filter(Boolean).join(" ");
});
$("aj-reiniciar").onclick = ev => confirm("¿Reiniciar el servidor XEIRON? Se corta lo que esté generando.") && seguro(async () => {
  await escribe("servidor/parar", {}); await escribe("servidor/arrancar", {});
  $("aj-reiniciar").hidden = true; $("aj-nota").textContent = "El servidor se está reiniciando: tarda alrededor de un minuto.";
}, ev.target);

// Iconos del menú y de la portada (trazos de 24 × 24)
const ICONOS = {
  inicio: '<path d="M4 11l8-7 8 7v8a1 1 0 0 1-1 1h-5v-6h-4v6H5a1 1 0 0 1-1-1z"/>',
  chat: '<path d="M4 5h16v11H10l-5 4v-4H4z"/>',
  tareas: '<path d="M6 3h8l4 4v14H6zM14 3v4h4M9 12h6M9 16h6"/>',
  imagenes: '<rect x="3.5" y="4.5" width="17" height="15" rx="2"/><circle cx="9" cy="10" r="1.6"/><path d="M4 17l5-4 3.5 3 3-2.5 5 4"/>',
  monitor: '<path d="M4 20V11M9.3 20V5M14.7 20v-7M20 20V8"/>',
  agentes: '<rect x="4.5" y="8" width="15" height="11" rx="2.5"/><path d="M12 8V4M9 13v1.5M15 13v1.5"/>',
  orquestadores: '<circle cx="12" cy="5.5" r="2.5"/><circle cx="5.5" cy="18" r="2.5"/><circle cx="18.5" cy="18" r="2.5"/><path d="M10.8 7.7L6.7 15.8M13.2 7.7l4.1 8.1"/>',
  aprendizaje: '<path d="M4 5.5c3-1.3 6-1 8 .8 2-1.8 5-2.1 8-.8v13c-3-1.3-6-1-8 .8-2-1.8-5-2.1-8-.8zM12 6.3v13"/>',
  benchmark: '<path d="M4.5 18a8.5 8.5 0 1 1 15 0M12 14.5l4-5"/><circle cx="12" cy="14.5" r="1.2"/>',
  estadisticas: '<path d="M12 3.5V12l6 6"/><circle cx="12" cy="12" r="8.5"/>',
  modelos: '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9"/>',
  bajar: '<path d="M12 4v11M7.5 11l4.5 4.5 4.5-4.5M5 20h14"/>',
  ajustes: '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
  registros: '<path d="M5 4h14v16H5zM8.5 9l2.5 2.5-2.5 2.5M13 15h3"/>',
};
// Menú por grupos. Lo llama panel_monitor.js cuando ya existen todas las vistas
const GRUPOS = [["", ["inicio", "monitor"]], ["Usar", ["chat", "tareas", "imagenes"]], ["Agentes", ["agentes", "orquestadores", "aprendizaje"]],
  ["Medir", ["estadisticas", "benchmark"]], ["Sistema", ["modelos", "bajar", "ajustes", "registros"]]];
function ordenar() {
  for (const [titulo, vistas] of GRUPOS) {
    if (titulo) nav.appendChild(el(`<h3>${titulo}</h3>`));
    vistas.forEach(v => { const b = nav.querySelector(`[data-v="${v}"]`); if (!b) return; b.prepend(el(`<svg class="ico" viewBox="0 0 24 24" aria-hidden="true">${ICONOS[v] || ""}</svg>`)); nav.appendChild(b); });
  }
}
window.PANEL = { el, lee, escribe, seguro, vistaNueva, ordenar, abrirChat, iconos: ICONOS };
})();
