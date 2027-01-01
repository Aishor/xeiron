// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
// Licencia comercial: xeiron.forge@gmail.com

// Panel XEIRON — portada, estado en la cabecera, apagado y opciones de arranque.
// Se carga después de panel_modelos.js y antes de panel_monitor.js, que ordena el menú.
"use strict";
(() => {
const { el, lee, escribe, seguro, vistaNueva, abrirChat, iconos } = window.PANEL;
const pon = (id, t) => { const n = $(id); if (n.dataset.t !== t) { n.dataset.t = t; n.textContent = t; } };       // sin reescribir lo que no cambia
const icono = v => `<svg class="ico" viewBox="0 0 24 24" aria-hidden="true">${iconos[v] || ""}</svg>`;
let arranque = {}, instalados = null, visto = "", vueltas = 0;

vistaNueva("inicio", "Inicio", `
<section class="portada panel" id="in-portada">
 <div class="portada-marca" aria-hidden="true"></div>
 <div class="portada-estado" role="status"><span class="dot"></span><span id="in-estado">Conectando…</span></div>
 <h1 id="in-titulo">XEIRON</h1><div id="in-firma"></div><p id="in-sub"></p>
 <div class="progreso" id="in-progreso" hidden><i></i></div>
 <div class="fila" id="in-acciones"></div>
 <form id="in-pregunta" hidden><textarea id="in-texto" rows="1" placeholder="Pregunta algo al modelo…" aria-label="Pregunta algo al modelo…"></textarea><button class="pri">Preguntar</button></form>
</section>
<div class="cards" id="in-medidas">
 <div class="card"><div class="label">Memoria de la tarjeta</div><div class="value" id="in-vram" data-notr>—</div><div class="bar"><i id="in-vram-bar"></i></div></div>
 <div class="card"><div class="label">Tarjeta gráfica</div><div class="value" id="in-gpu" data-notr>—</div><div class="small" id="in-gpu-sub" data-notr></div></div>
 <div class="card"><div class="label">Velocidad de respuesta</div><div class="value" id="in-toks" data-notr>—</div><div class="small" id="in-toks-sub"></div></div>
 <div class="card"><div class="label">Peticiones desde el arranque</div><div class="value" id="in-pet" data-notr>—</div><div class="small" id="in-cola"></div></div>
</div>
<div class="fila" style="justify-content:flex-end;margin:-4px 0 0"><button data-ir="monitor">Ver todo en el Monitor</button></div>
<h2 class="seccion">Qué puedes hacer</h2>
<div class="accesos">${[["chat", "Chatear", "Preguntas, código e imágenes"], ["agentes", "Encargar un trabajo", "El agente lee, edita y prueba en una carpeta"],
  ["tareas", "Trabajar con ficheros", "Resumir, extraer o comparar"], ["imagenes", "Generar imágenes", "Con ComfyUI abierto"],
  ["bajar", "Bajar modelos", "Ver cuáles caben en tu tarjeta"], ["benchmark", "Medir la velocidad", "Prueba rápida o completa"]]
  .map(([v, t, n]) => `<button data-ir="${v}">${icono(v)}<span><b>${t}</b><span class="small">${n}</span></span></button>`).join("")}</div>
<div class="grid2" style="margin-top:22px">
 <section class="panel"><div class="panel-bar"><h2>Últimas conversaciones</h2><button data-ir="chat">Ver todas</button></div><div class="lista" id="in-chats"></div></section>
 <section class="panel"><div class="panel-bar"><h2>Últimos trabajos del agente</h2><button data-ir="agentes">Ver todos</button></div><div class="lista" id="in-agentes"></div></section>
</div>
<section class="panel"><div class="panel-bar"><h2>Usarlo desde otros programas</h2><button data-ir="orquestadores">Conectar agentes</button></div>
 <div class="cuerpo"><div class="small">Cualquier programa compatible con la API de OpenAI (Cline, Open WebUI…) funciona con estos dos datos:</div>
 <div class="dato"><span>Dirección</span><code id="in-url"></code><button data-copia="in-url">Copiar</button></div>
 <div class="dato"><span>Modelo</span><code id="in-modelo"></code><button data-copia="in-modelo">Copiar</button></div></div></section>`, inicio, true);

const ACCIONES = {
  encender: ["Encender", () => encender()], modelos: ["Elegir modelo", () => abrir("modelos")],
  bajar: ["Ver modelos para bajar", () => abrir("bajar")], chat: ["Abrir el chat", () => abrir("chat")], ajustar: ["Cambiar de modelo", () => abrir("modelos")],
};
async function encender() { await escribe("servidor/arrancar", {}); arranque = { en_curso: true, error: "" }; pintarEstado(); }

/** Qué pasa ahora mismo, en una sola palabra clave y con el texto que la explica. */
function situacion() {
  const e = ultimoEstado; if (!e) return { k: "nada", punto: "", estado: "Conectando…", titulo: "XEIRON", sub: "", hacer: [] };
  const t = e.telemetria || {}, inf = t.inference || {}, m = (t.models || [])[0], id = (t.loaded_models || [])[0] || "";
  if (e.cargando) return { k: "cargando", punto: "busy", estado: "Cargando", titulo: e.cargando.modelo ? `Cargando ${e.cargando.modelo}…` : "Cargando un modelo…", sub: "Se está poniendo en la tarjeta. Mientras tanto el servidor no contesta; suele tardar menos de un minuto.", hacer: [] };
  if (!e.xeiron_ok) {
    if (arranque.en_curso || e.encendiendo) return { k: "arrancando", punto: "busy", estado: "Encendiendo", titulo: "Encendiendo el modelo…", sub: "Se está cargando en la tarjeta. Suele tardar alrededor de un minuto.", hacer: [] };
    if (instalados === 0) return { k: "vacio", punto: "", estado: "Sin modelos", titulo: "Empieza bajando un modelo", sub: "Elige uno que quepa en tu tarjeta. Se guarda en este equipo y funciona sin conexión.", hacer: ["bajar"] };
    return { k: "apagado" + (arranque.error || ""), punto: "", estado: "Apagado", titulo: "El modelo está apagado", sub: arranque.error || "Enciéndelo para chatear, encargar trabajos o usarlo desde otros programas.", hacer: ["encender", "modelos"] };
  }
  if (!id) return { k: "sinmodelo", punto: "", estado: "Sin modelo", titulo: "Elige un modelo", sub: "El servidor está encendido, pero no hay ningún modelo en la tarjeta.", hacer: instalados === 0 ? ["bajar"] : ["modelos"] };
  const detalle = m ? [`${fmt(m.ctx / 1024)}K de contexto`, /mtp|dflash/.test(m.variant || "") && "borrador encendido", m.vision && m.vision !== "off" && "ve imágenes"].filter(Boolean).join(" · ") : "";
  const ocupado = !!inf.active;
  return { k: "listo" + id, id, punto: ocupado ? "busy" : "ok", estado: !ocupado ? "Listo" : inf.active_phase === "prefill" ? "Leyendo prompt" : "Generando", titulo: id, sub: detalle, hacer: ["chat", "ajustar"], listo: true };
}
function pintarEstado() {
  const s = situacion();
  pon("cab-estado", s.estado); pon("cab-modelo", s.listo ? s.id : ""); $("cab").className = "cab-estado " + s.punto;
  if (vista !== "inicio") return;
  $("in-portada").className = "portada panel " + s.punto; pon("in-estado", s.estado); pon("in-sub", s.sub);
  $("in-titulo").toggleAttribute("data-notr", !!s.listo); pon("in-titulo", s.titulo);
  $("in-progreso").hidden = s.k !== "arrancando" && s.k !== "cargando"; $("in-pregunta").hidden = !s.listo;
  if (visto !== s.k) {
    visto = s.k;
    $("in-acciones").innerHTML = s.hacer.map((a, i) => `<button data-hacer="${a}" ${i || s.listo ? "" : 'class="pri"'}>${ACCIONES[a][0]}</button>`).join("");
  }
  const e = ultimoEstado || {}, t = e.telemetria || {}, g = t.gpu || {}, inf = t.inference || {};
  $("in-vram").innerHTML = num(g.vram_total_mb) ? `${fmt(g.vram_used_mb / 1024, 1)} <small>/ ${fmt(g.vram_total_mb / 1024, 1)} GiB</small>` : "—";
  $("in-vram-bar").style.width = Math.min(100, g.vram_used_pct || 0) + "%";
  $("in-gpu").innerHTML = num(g.temperature_c) ? `${fmt(g.temperature_c)} °C <small>· ${fmt(g.gpu_utilization)} %</small>` : num(g.gpu_utilization) ? `${fmt(g.gpu_utilization)} <small>%</small>` : "—";
  $("in-gpu-sub").textContent = g.name || "";
  const vg = (e.velocidades || {}).generacion, ahora = inf.active && inf.active_tokens > 1 ? inf.ahora_tok_s : null, larga = vg && vg.larga.n ? vg.larga : null;
  $("in-toks").innerHTML = num(ahora) || larga ? `${fmt(num(ahora) ? ahora : larga.valor, 1)} <small>tok/s</small>` : "—";
  pon("in-toks-sub", num(ahora) ? "ahora mismo" : larga ? `media de las ${larga.n} últimas` : "sin datos todavía");
  $("in-pet").textContent = fmt(inf.total_sessions);
  const cola = t.queued ? Object.values(t.queued).reduce((a, b) => a + b, 0) : 0;
  pon("in-cola", cola ? `${cola} esperando turno` : "nadie esperando");
  $("in-url").textContent = (e.xeiron_url || "") + "/v1"; $("in-modelo").textContent = s.id || "xeiron-heavy";
}
async function listas() {
  const [c, a, m] = await Promise.all([lee("chats"), api("/api/agentes"), api("/api/modelos")].map(p => p.catch(() => null)));
  if (m) instalados = (m.models || []).filter(x => m.local ? x.file_size_gb > 0 : x.type !== "diffusion").length;       // apagado: ficheros y carpetas sin abrir
  const fecha = t => new Date(t * 1000).toLocaleDateString(IDIOMA.region, { day: "numeric", month: "short" });
  if (c) $("in-chats").innerHTML = c.chats.slice(0, 4).map(x => `<button data-chat="${esc(x.id)}"><span class="recorta" data-notr>${esc(x.titulo)}</span><span class="small" data-notr>${fecha(x.mtime)}</span></button>`).join("") || '<div class="empty">Aquí saldrán tus conversaciones.</div>';
  const clase = e => e === "terminado" ? "on" : e === "error" || e === "bloqueado" ? "err" : "av";
  if (a) $("in-agentes").innerHTML = a.agentes.slice(0, 4).map(x => `<button data-agente="${esc(x.id)}"><span class="recorta" data-notr>${esc((x.tarea || x.id).slice(0, 160))}</span><span class="tag ${clase(x.estado)}">${esc(x.estado)}</span></button>`).join("") || '<div class="empty">El agente todavía no ha hecho ningún trabajo.</div>';
}
async function inicio() {
  pintarEstado();
  if (vueltas++ % 5 === 0) await listas();
  pintarEstado();
}
$("v-inicio").onclick = ev => {
  const b = ev.target.closest("button"); if (!b) return;
  if (b.dataset.ir) return abrir(b.dataset.ir);
  if (b.dataset.hacer) return seguro(ACCIONES[b.dataset.hacer][1], b);
  if (b.dataset.chat) { abrir("chat"); return seguro(() => abrirChat(b.dataset.chat)); }
  if (b.dataset.agente) { abrir("agentes"); return seguro(() => verAgente(b.dataset.agente)); }
  if (b.dataset.copia) navigator.clipboard.writeText($(b.dataset.copia).textContent).then(() => { b.textContent = "Copiado"; setTimeout(() => b.textContent = "Copiar", 1500); });
};
$("in-pregunta").onsubmit = ev => {
  ev.preventDefault();
  const t = $("in-texto").value.trim(); if (!t) return $("in-texto").focus();
  abrir("chat");
  if ($("ch-enviar").disabled) return aviso("El chat todavía está contestando: espera a que termine.");
  $("ch-nuevo").click(); $("ch-texto").value = t; $("in-texto").value = ""; $("ch-enviar").click();
};
$("in-texto").onkeydown = ev => { if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); $("in-pregunta").requestSubmit(); } };

// ── Cabecera: estado siempre a la vista y apagado ──
$("cab").onclick = () => abrir("inicio");
const refrescarBase = refrescar;
refrescar = async () => {
  await refrescarBase();
  if (arranque.en_curso || (ultimoEstado && !ultimoEstado.xeiron_ok)) { try { arranque = await lee("servidor"); } catch { /* sin panel: ya se avisa arriba */ } }
  pintarEstado();
};
$("caido-encender").onclick = ev => seguro(encender, ev.target);
document.body.appendChild(el(`<dialog id="apagar" aria-labelledby="apagar-t"><h2 id="apagar-t">Apagar</h2>
 <p>Cerrar la ventana no apaga nada: el modelo sigue disponible para otros programas.</p>
 <div class="col"><button id="apagar-modelo"><b>Apagar solo el modelo</b><span class="small">Libera la tarjeta gráfica. El panel sigue abierto.</span></button>
 <button id="apagar-todo"><b>Cerrar XEIRON</b><span class="small">Apaga el modelo y el panel. Se paran los trabajos y descargas en marcha.</span></button></div>
 <div class="fila" style="justify-content:flex-end;margin-top:14px"><button id="apagar-no">Cancelar</button></div></dialog>`));
$("apagar-abrir").onclick = () => $("apagar").showModal();
$("apagar-no").onclick = () => $("apagar").close();
$("apagar-modelo").onclick = ev => seguro(async () => { $("apagar").close(); arranque = {}; aviso((await escribe("servidor/parar", {})).detalle); await refrescar(); }, ev.currentTarget);
$("apagar-todo").onclick = ev => seguro(async () => {
  $("apagar").close(); await api("/api/cerrar", {});
  cerrado = true; document.body.innerHTML = '<div class="adios"><div class="logo"></div><h1>XEIRON está cerrado</h1><p>Ya puedes cerrar esta ventana. Para volver a abrirlo, usa su acceso directo.</p></div>'; window.close();
}, ev.currentTarget);

// ── Opciones de arranque (en Ajustes) ──
$("v-ajustes").prepend(el(`<section class="panel" style="margin-bottom:12px"><div class="panel-bar"><h2>Al abrir XEIRON</h2><span class="small" id="cfg-nota"></span></div><div class="cuerpo col">
 <label><input type="checkbox" id="cfg-encender"> Encender el modelo al abrir XEIRON con su acceso directo</label>
 <label><input type="checkbox" id="cfg-activar"> Abrir también el panel al arrancar el servidor a mano</label>
 <label><input type="checkbox" id="cfg-navegador"> En ese caso, mostrar su ventana</label>
 <div class="fila"><button id="cfg-acceso">Crear acceso directo en el escritorio</button></div></div></section>`));
async function configuracion(cambios) {
  const c = await api("/api/config", cambios);
  for (const k of ["encender", "activar", "navegador"]) { const n = $("cfg-" + k); n.checked = c[k]; n.disabled = c.fijadas_por_entorno.includes(k); }
  pon("cfg-nota", c.fijadas_por_entorno.length ? "fijado en el .bat" : cambios ? "guardado" : "");
}
for (const k of ["encender", "activar", "navegador"]) $("cfg-" + k).onchange = ev => seguro(() => configuracion({ [k]: ev.target.checked }));
$("cfg-acceso").onclick = ev => seguro(async () => aviso("Acceso directo creado: " + (await escribe("acceso/crear", {})).ruta), ev.target);
seguro(configuracion);
RITMO.inicio = 1;
})();
