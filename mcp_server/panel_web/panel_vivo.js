// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
// Licencia comercial: xeiron.forge@gmail.com

// Panel XEIRON — el benchmark en directo: lo que escribe el modelo, las etapas y los monitores.
// Se carga después de panel_modelos.js. Sin animaciones continuas: la pantalla la pinta la misma tarjeta que se está midiendo.
"use strict";
(() => {
const { el, lee, escribe, seguro, vistaNueva } = window.PANEL;
const { PRUEBA, COMPROBACION, salud } = window.BENCH;
const QUE = { calentar: "Calentamiento", texto: "Texto", json: "JSON", imagen: "Describir una imagen", tras_imagen: "Texto tras la imagen", pregunta_imagen: "Entender una imagen" };

vistaNueva("vivo", "Benchmark en directo", `
<style>
#v-vivo{--v:#4ade80;--vs:#2aa858;--vf:#050a07;--vl:#143321;font-family:var(--mono);color:#c8f7d6}
#v-vivo .caja{background:var(--vf);border:1px solid var(--vl);border-radius:10px;padding:12px 14px;min-width:0}
#v-vivo button{background:#0b1a11;border-color:var(--vl);color:var(--v)}#v-vivo .t{color:var(--vs);font-size:11px;text-transform:uppercase;letter-spacing:.8px}
#vi-cab{display:grid;gap:8px;margin-bottom:12px}#vi-cab .fila{align-items:center;justify-content:space-between}#vi-etapa{font-size:22px;font-weight:700;color:var(--v)}
.vi-via{height:10px;background:var(--vl);border-radius:3px;overflow:hidden}.vi-via i{display:block;height:100%;width:0;background:var(--v)}
#vi-cuerpo{display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:12px;align-items:start}
#vi-term{height:calc(100vh - 215px);min-height:360px;overflow-y:auto;font-size:13px;line-height:1.5;scrollbar-color:var(--vs) transparent}
#vi-term .orden{color:#eafff0;margin-top:14px}#vi-term .orden:first-child{margin-top:0}#vi-term .orden::before{content:"> ";color:var(--v)}
#vi-term .dice{white-space:pre-wrap;overflow-wrap:anywhere;color:var(--v)}#vi-term .pie{color:var(--vs)}#vi-term .mal,#vi-lista .mal{color:#f87171}
#vi-term .ahora .dice::after{content:"█"}
#vi-lado{display:grid;gap:12px}#vi-nums{display:grid;grid-template-columns:1fr 1fr;gap:6px 14px}#vi-nums b{display:block;font-size:17px;color:var(--v);white-space:nowrap}
#vi-lista{font-size:12px;line-height:1.55}#vi-lista .bien{color:var(--v)}#vi-lista .nada{color:var(--vs)}
#v-vivo .grafica{padding:0}#v-vivo .grafica svg{height:64px}#v-vivo .grafica .empty{padding:14px;color:var(--vs)}#v-vivo .grafica text{display:none}
@media(max-width:1100px){#vi-cuerpo{grid-template-columns:minmax(0,1fr)}#vi-term{height:50vh}}
</style>
<div class="caja" id="vi-cab"><div class="fila"><span id="vi-etapa"></span><span class="fila"><button id="vi-parar">Cancelar</button><button id="vi-volver">Ver resultados</button></span></div>
 <div class="vi-via"><i id="vi-bar"></i></div><div class="fila" style="font-size:12.5px"><span><span id="vi-modelo" data-notr></span> <span id="vi-haciendo" role="status"></span></span><span id="vi-tiempo" data-notr></span></div></div>
<div id="vi-cuerpo"><div class="caja" id="vi-term" tabindex="0" aria-label="Lo que escribe el modelo"></div>
<div id="vi-lado">
 <div class="caja" id="vi-nums">
  <div><span class="t">Escribe ahora</span><b id="vi-toks">—</b></div><div><span class="t">Última lectura</span><b id="vi-leer">—</b></div>
  <div><span class="t">Texto</span><b id="vi-texto">—</b></div><div><span class="t">JSON</span><b id="vi-json">—</b></div>
  <div><span class="t">GPU</span><b id="vi-gpu">—</b></div><div><span class="t">Temperatura</span><b id="vi-temp">—</b></div>
  <div><span class="t">Potencia</span><b id="vi-w">—</b></div><div><span class="t">VRAM</span><b id="vi-vram">—</b></div>
  <div style="grid-column:1/-1"><div class="vi-via"><i id="vi-vram-bar"></i></div></div>
  <div style="grid-column:1/-1"><span class="t">Contexto</span> <span id="vi-ctx" style="font-size:12px" data-notr></span><div class="vi-via" style="margin-top:4px"><i id="vi-ctx-bar"></i></div></div></div>
 <div class="caja"><span class="t">Tokens por segundo</span><div class="grafica" id="vi-g"></div></div>
 <div class="caja"><span class="t">Comprobaciones</span><div id="vi-lista"></div></div></div></div>`, () => pintar());
// Se entra al lanzar la prueba o con «Ver en directo»: no ocupa sitio en el menú
document.querySelector('nav [data-v="vivo"]').style.display = "none";

let inicio = null, ultima = 0, largo = 0, pidiendo = false;
const nodos = new Map(), term = $("vi-term");

function entrada(p) {
  const caja = el(`<div class="ahora"><div class="orden"><span>${PRUEBA[p.prueba] || ""}</span> · <span>${QUE[p.que] || COMPROBACION[p.que] || esc(p.que)}</span>${p.vueltas > 1 ? ` <span data-notr>${p.vuelta}/${p.vueltas}</span>` : ""}</div><div class="dice" data-notr></div><div class="pie"></div></div>`);
  const t = document.createTextNode(""); caja.children[1].append(t);
  for (const n of nodos.values()) n.caja.classList.remove("ahora");
  term.append(caja);
  return { caja, t, pie: caja.children[2] };
}
function escribir(lista) {
  const abajo = term.scrollHeight - term.scrollTop - term.clientHeight < 60;       // si se ha subido a leer algo, no se le mueve
  for (const p of lista) {
    let n = nodos.get(p.n); if (!n) nodos.set(p.n, n = entrada(p));
    if (p.texto) n.t.appendData(p.texto);
    largo = p.n === ultima ? largo + p.texto.length : p.texto.length; ultima = p.n;
    const pie = p.estado === "leyendo" ? "leyendo…" : p.estado === "error" ? "la petición ha fallado"
      : p.estado === "hecho" ? `${fmt(p.leidos)} tokens leídos · ${fmt(p.tokens)} escritos · ${fmt(p.tok_s, 1)} tok/s` : "";
    ponHTML(n.pie, pie && `<span>${pie}</span>` + (p.bien === undefined ? "" : p.bien ? " · <span>correcta</span>" : ' · <span class="mal">incorrecta</span>'));
    if (p.estado === "hecho") {
      n.caja.classList.remove("ahora");
      if (p.que === "texto" || p.que === "json") $("vi-" + p.que).textContent = fmt(p.tok_s, 1);
      if (p.que !== "calentar" && p.leidos > 5000) $("vi-leer").textContent = fmt(p.leer);
    }
  }
  while (nodos.size > 40) { const [k, n] = nodos.entries().next().value; n.caja.remove(); nodos.delete(k); }
  if (abajo) term.scrollTop = term.scrollHeight;
}
function monitores() {
  const t = (ultimoEstado || {}).telemetria || {}, g = t.gpu || {}, i = t.inference || {}, m = (t.models || [])[0] || {};
  $("vi-toks").textContent = i.active && i.active_tok_s ? fmt(i.active_tok_s, 1) : "—";
  $("vi-gpu").textContent = `${fmt(g.gpu_utilization)} %`; $("vi-temp").textContent = `${fmt(g.temperature_c)} °C`; $("vi-w").textContent = `${fmt(g.power_w)} W`;
  $("vi-vram").textContent = `${fmt(g.vram_used_mb / 1024, 1)} / ${fmt(g.vram_total_mb / 1024, 1)}`; $("vi-vram-bar").style.width = Math.min(100, g.vram_used_pct || 0) + "%";
  const usado = i.active ? (i.active_prompt_tokens || 0) + (i.active_tokens || 0) : 0;
  $("vi-ctx").textContent = m.ctx ? `${fmt(usado)} / ${fmt(m.ctx)}` : ""; $("vi-ctx-bar").style.width = m.ctx ? Math.min(100, 100 * usado / m.ctx) + "%" : "0";
  if (ultimoEstado) lineas("vi-g", ultimoEstado.historial, [{ k: "tok_s", color: "--v", nombre: "Generación", u: "tok/s", d: 1 }]);
}
function cabecera(e) {
  const c = e.comprobaciones || {}, bien = Object.values(c).filter(Boolean).length, van = Object.keys(c).length;
  $("vi-etapa").textContent = e.en_curso ? e.fase === "restaurando" ? "Dejando el modelo como estaba…" : `Etapa ${Math.max(1, e.etapa)} de ${e.etapas}`
    : e.fase === "lista" ? "Prueba terminada" : e.fase === "cancelada" ? "Prueba cancelada" : e.fase === "error" ? "La prueba ha fallado" : "No hay ninguna prueba en marcha";
  $("vi-modelo").textContent = e.modelo ? (e.modelos > 1 ? `${e.posicion}/${e.modelos} ` : "") + e.modelo + " ·" : "";
  $("vi-haciendo").textContent = e.cancelando && e.en_curso ? "cancelando…" : e.en_curso ? e.fase === "cargando" ? "cargando el modelo" : e.fase === "comprobando" ? "comprobando que contesta bien" : e.fase === "midiendo" ? PRUEBA[e.prueba] : ""
    : e.fase === "error" ? e.error : e.fase === "lista" && van ? salud(Object.entries(c).map(([clave, ok]) => ({ clave, ok })))[1] : "";
  $("vi-bar").style.width = (e.total ? 100 * e.hechas / e.total : 0) + "%";
  if (e.en_curso) { const s = Math.max(0, Math.round(Date.now() / 1000 - e.desde)); $("vi-tiempo").textContent = `${Math.round(100 * e.hechas / e.total)} % · ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }
  else $("vi-tiempo").textContent = $("vi-tiempo").textContent.split(" · ").pop();            // al acabar queda solo lo que ha tardado
  $("vi-parar").hidden = !e.en_curso; $("vi-parar").disabled = !!e.cancelando;
  ponHTML($("vi-lista"), (van ? `<div data-notr>${bien}/${van}</div>` : "") + Object.entries(COMPROBACION).map(([k, t]) => `<div class="${k in c ? c[k] ? "bien" : "mal" : "nada"}"><span data-notr>${k in c ? c[k] ? "[✓]" : "[✗]" : "[ ]"}</span> <span>${t}</span></div>`).join(""));
}
async function pintar() {
  if (pidiendo) return; pidiendo = true;
  try {
    let r = await lee(`benchmark/vivo?n=${ultima}&desde=${largo}`);
    if (r.estado.desde !== inicio) {                         // otra prueba: se empieza de cero
      inicio = r.estado.desde; ultima = largo = 0; nodos.clear(); term.replaceChildren();
      for (const k of ["texto", "json", "leer"]) $("vi-" + k).textContent = "—";
      r = await lee("benchmark/vivo?n=0&desde=0");
    }
    escribir(r.peticiones); cabecera(r.estado); monitores();
  } catch { /* sin panel: ya se avisa arriba */ } finally { pidiendo = false; }
}
setInterval(() => { if (vista === "vivo" && !document.hidden) pintar(); }, 500);
$("vi-parar").onclick = () => seguro(async () => { await escribe("benchmark/cancelar", {}); await pintar(); });
$("vi-volver").onclick = () => abrir("benchmark");
RITMO.vivo = 1e9;                                            // se refresca con su propio reloj
})();
