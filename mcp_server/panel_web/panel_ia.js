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
.hilo{height:56vh;overflow:auto;padding:14px 16px}
.msg{margin:0 0 14px}.msg .quien{font-size:11px;color:var(--muted);text-transform:uppercase}
.msg .txt{white-space:pre-wrap;word-wrap:break-word}.msg.user .txt{background:var(--surface2);border-radius:10px;padding:8px 12px;display:inline-block}
.msg pre{background:var(--surface2);border-radius:8px;max-height:340px;margin:6px 0}.msg img{max-height:140px;border-radius:8px;margin-right:6px}
.msg .acciones{margin-top:4px;opacity:0}.msg:hover .acciones,.msg:focus-within .acciones{opacity:1}.msg .acciones button{padding:1px 8px;font-size:12px}
.msg details{color:var(--muted);font-size:12px;margin:4px 0}
iframe.vista-previa{width:100%;height:340px;border:1px solid var(--line);border-radius:8px;background:#fff}
.campo{display:grid;grid-template-columns:minmax(230px,340px) 1fr;gap:10px;align-items:center;padding:4px 0}
.campo code{font-family:var(--mono);font-size:12px}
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
let chat = { id: null, messages: [] }, imagenes = [], documentos = [], corte = null;
vistaNueva("chat", "Chat", `
<div class="chat">
 <aside class="panel cuerpo"><button id="ch-nuevo">＋ Chat nuevo</button><div id="ch-lista"></div></aside>
 <section class="panel">
  <div class="panel-bar"><div class="fila">
    <label class="small"><input type="checkbox" id="ch-razonar"> Pensar antes de responder</label>
    <label class="small">Temperatura <input type="number" id="ch-temp" value="0.7" min="0" max="2" step="0.1"></label>
    <label class="small">Máx. tokens <input type="number" id="ch-max" value="2048" min="1" max="32768"></label>
    <select id="ch-plantilla" aria-label="Plantillas"></select><button id="ch-exportar">Exportar</button>
  </div><span class="small" id="ch-estado"></span></div>
  <div class="hilo" id="ch-hilo"></div>
  <div class="cuerpo col" id="ch-pie">
   <details><summary class="small">Instrucciones de sistema</summary><textarea id="ch-sistema" rows="2" placeholder="Opcional"></textarea></details>
   <textarea id="ch-texto" rows="3" placeholder="Escribe o arrastra aquí imágenes y ficheros de texto. Intro envía, Mayús+Intro salta de línea."></textarea>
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
  if (!pensando) return ["", salida];
  const m = /^[ \t]*<\/think>[ \t]*$/m.exec(salida);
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
  const d = await lee("chat?id=" + encodeURIComponent(id)); chat = { id, messages: d.messages }; pintarHilo();
}
$("ch-lista").onclick = ev => seguro(async () => {
  const b = ev.target.closest("button"); if (!b || corte) return;
  if (b.dataset.c) return abrirChat(b.dataset.c);
  if (!confirm("¿Borrar esta conversación? No se puede deshacer.")) return;
  await escribe("chat/borrar", { id: b.dataset.x });
  if (chat.id === b.dataset.x) chat = { id: null, messages: [] };
  pintarHilo(); await listaChats();
});
$("ch-nuevo").onclick = () => { if (corte) return; chat = { id: null, messages: [] }; pintarHilo(); };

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

async function enviar() {
  let texto = $("ch-texto").value.trim();
  if (corte || (!texto && !imagenes.length && !documentos.length)) return;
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
  const sistema = $("ch-sistema").value.trim(), pensar = $("ch-razonar").checked;
  const messages = (sistema ? [{ role: "system", content: sistema }] : []).concat(chat.messages.map(m => ({ role: m.role, content: m.content })));
  const resp = { role: "assistant", content: "" }; let salida = "", usados = 0, motivo = "";
  const nodo = burbuja(resp), h = $("ch-hilo"); h.appendChild(nodo);
  corte = new AbortController(); $("ch-parar").hidden = false; $("ch-enviar").disabled = true;
  const t0 = performance.now(); let primero = 0, pintado = 0;
  try {
    const r = await fetch("/api/ia/chat", { method: "POST", headers: { "Content-Type": "application/json" }, signal: corte.signal,
      body: JSON.stringify({ model: modelo, messages, razonar: pensar, temperature: +$("ch-temp").value, max_tokens: +$("ch-max").value }) });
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
        if (c && c.delta && c.delta.content) { if (!primero) primero = performance.now(); salida += c.delta.content; }
        if (c && c.finish_reason) motivo = c.finish_reason;
        if (d.usage) usados = d.usage.completion_tokens;
      }
      if (performance.now() - pintado > 80) {
        pintado = performance.now();
        const [p, a] = partir(salida, pensar);
        nodo.querySelector(".txt").innerHTML = a ? rico(a) : esc(p ? IDIOMA.T("Pensando…") + " " + p.slice(-400) : "…");
        h.scrollTop = h.scrollHeight;
      }
    }
  } catch (e) { if (e.name !== "AbortError") aviso(e.message); }
  [resp.pensado, resp.content] = partir(salida, pensar);
  const seg = (performance.now() - (primero || t0)) / 1000;
  resp.info = [primero && `primer token ${fmt((primero - t0) / 1000, 2)} s`, usados && seg > 0 && `${fmt(usados / seg, 1)} tok/s`, motivo === "length" && "cortado por máx. tokens"].filter(Boolean).join(" · ");
  if (resp.content || resp.pensado) chat.messages.push(resp);
  corte = null; $("ch-parar").hidden = true; $("ch-enviar").disabled = false; pintarHilo();
  await seguro(async () => { await escribe("chat/guardar", chat); await listaChats(); });
}

$("ch-exportar").onclick = () => {
  if (!chat.messages.length) return;
  const md = chat.messages.map(m => `## ${IDIOMA.T(m.role === "user" ? "Pregunta" : "Respuesta")}\n\n${textoDe(m)}\n`).join("\n"), a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], { type: "text/markdown" })); a.download = `chat_${chat.id || "nuevo"}.md`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};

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
 <div class="fila"><span class="small" id="srv-estado"></span><button id="srv-arrancar">Arrancar</button><button id="srv-parar">Parar</button><button id="srv-reiniciar">Reiniciar</button></div></div>
 <div class="cuerpo small">Pico de VRAM medido del 27B (RTX 5070 Ti de 16 303 MiB, mtp-kv4, contexto 81 920; A4-S a 8 192), en MiB, con visión off / a demanda / residente:
 A3-S 13 936 / 14 012 / 14 260 · A3-L 15 130 / 15 248 / 15 462 · A3-G16 15 318 / 15 340 / 15 608 · A4-S 15 442 / 15 612 / 15 760.</div></section>`));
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
let originales = {};
vistaNueva("ajustes", "Ajustes", `
<section class="panel"><div class="panel-bar"><h2>config.json</h2><div class="fila"><span class="small" id="aj-nota"></span><button id="aj-guardar">Guardar cambios</button></div></div>
 <div class="cuerpo" id="aj-campos"></div></section>`, async () => {
  if ($("aj-campos").childElementCount) return;          // no repintar mientras se edita
  await seguro(pintarAjustes);
});
async function pintarAjustes() {
  const d = await lee("ajustes"); originales = {};
  $("aj-campos").innerHTML = `<div class="small">${esc(d.fichero)}</div>` + d.secciones.map(s => `<h2 style="margin:14px 0 4px">${esc(s.nombre)}</h2><div class="small">${esc(s.nota)}</div>` + s.campos.map(c => {
    originales[c.clave] = c.valor;
    const bloqueado = c.tipo === "fijo" ? "disabled" : "";
    let control;
    if (c.tipo === "bool") control = `<input type="checkbox" data-k="${c.clave}" ${c.valor ? "checked" : ""}>`;
    else if (c.tipo === "enum") control = `<select data-k="${c.clave}">${["", ...c.opciones].map(o => `<option value="${esc(o)}" ${String(c.valor) === o ? "selected" : ""}>${esc(o || "(defecto)")}</option>`).join("")}</select>`;
    else control = `<input type="${(c.tipo === "int" || c.tipo === "float") && c.valor !== "auto" && c.clave !== "XEIRON_CTX" ? "number" : "text"}" data-k="${c.clave}" value="${esc(String(c.valor ?? ""))}" ${bloqueado} style="width:100%">`;
    return `<div class="campo"><code>${esc(c.clave)}</code><div>${control}${c.entorno !== null ? `<div class="small">el entorno manda: ${esc(c.entorno)}</div>` : ""}</div></div>`;
  }).join("")).join("");
}
$("aj-guardar").onclick = ev => seguro(async () => {
  const cambios = {};
  document.querySelectorAll("#aj-campos [data-k]:not([disabled])").forEach(i => {
    const k = i.dataset.k, v = i.type === "checkbox" ? i.checked : i.value;
    if (String(v) !== String(originales[k] ?? "")) cambios[k] = v;
  });
  if (!Object.keys(cambios).length) { $("aj-nota").textContent = "Sin cambios."; return; }
  if (cambios.XEIRON_HOST === "0.0.0.0" && !confirm("Con 0.0.0.0 el servidor queda accesible desde tu red. Define antes XEIRON_API_KEY. ¿Continuar?")) return;
  $("aj-nota").textContent = (await escribe("ajustes", { cambios })).nota;
  await pintarAjustes();
}, ev.target);

// Menú por grupos. Lo llama panel_monitor.js cuando ya existen todas las vistas
const GRUPOS = [["Usar", ["chat", "tareas", "imagenes"]], ["Vigilar", ["resumen", "equipo", "motor", "atencion"]], ["Agentes", ["agentes", "orquestadores", "aprendizaje"]],
  ["Medir", ["benchmark", "estadisticas", "peticiones"]], ["Sistema", ["modelos", "bajar", "ajustes", "registros"]]];
function ordenar() {
  for (const [titulo, vistas] of GRUPOS) {
    nav.appendChild(el(`<h3>${titulo}</h3>`));
    vistas.forEach(v => { const b = nav.querySelector(`[data-v="${v}"]`); if (b) nav.appendChild(b); });
  }
}
window.PANEL = { el, lee, escribe, seguro, vistaNueva, ordenar };
})();
