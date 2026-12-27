// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
// Licencia comercial: xeiron.forge@gmail.com

/**
 * Recibe los reportes del benchmark de XEIRON y los guarda en esta hoja de cálculo. Instalación: LEEME.md.
 * La dirección es pública: aquí se comprueba todo. Solo entran los campos esperados, nunca como fórmula, y con tope por hora.
 * @OnlyCurrentDoc
 */
const ESQUEMAS = ["xeiron-benchmark/1"];
const MAX_BYTES = 20000, MAX_POR_HORA = 60, MAX_FILAS = 50000;
const PRUEBAS = ["base_32k", "borrador_32k", "base_64k", "borrador_64k", "vision_32k", "borrador_vision_32k"];
const ESTADOS = ["ok", "no_cabe", "no_admite", "error"];
const MEDIDAS = ["texto", "codigo", "lectura", "con_imagen", "tras_imagen", "imagen_ms"];
const CAB_REPORTES = ["recibido", "id", "fecha", "tipo", "modelo", "sha256", "gb", "gpu", "vram_gb", "vram_otros_gb", "limite_w", "gpu_temp", "pcie", "cpu", "hilos", "ram_gb", "driver", "so", "xeiron", "fiable", "nombre"];
const CAB_PRUEBAS = ["id", "modelo", "gpu", "vram_gb", "prueba", "estado", "variante", "tokens_prompt", "vram_mb"]
  .concat(...MEDIDAS.map(m => [m, m + "_min", m + "_max", m + "_n"]));

function doPost(e) {
  try { return responder(guardar(e)); }
  catch (err) { return responder({ ok: false, error: err && err.publico ? err.message : "error interno" }); }
}
function doGet() { return responder({ ok: true, servicio: "xeiron-benchmark" }); }
function responder(o) { return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON); }
function falla(m) { const e = new Error(m); e.publico = true; throw e; }

// Texto corto y sin caracteres raros. El apóstrofo evita que Sheets lo tome por una fórmula, un número o una fecha (SHA «12e45678»).
function texto(v, max) {
  const s = String(v === undefined || v === null ? "" : v).replace(/[^\p{L}\p{N} ._:/()+@-]/gu, "").trim().slice(0, max);
  return /^[=+\-@]/.test(s) || /^[\d.,:/eE+ -]+$/.test(s) ? "'" + s : s;
}
function numero(v, min, max) {
  if (v === undefined || v === null) return "";
  if (typeof v !== "number" || !isFinite(v) || v < min || v > max) falla("número fuera de rango");
  return v;
}
function medida(m, max) {
  if (m === undefined || m === null) return ["", "", "", ""];
  if (typeof m !== "object") falla("medida no válida");
  return [numero(m.mediana, 0, max), numero(m.min, 0, max), numero(m.max, 0, max), numero(m.n, 1, 20)];
}

function guardar(e) {
  const cuerpo = e && e.postData && e.postData.contents;
  if (!cuerpo) falla("falta el reporte");
  if (cuerpo.length > MAX_BYTES) falla("reporte demasiado grande");
  let d; try { d = JSON.parse(cuerpo); } catch (_) { falla("no es JSON"); }
  const r = d && d.reporte;
  if (!r || ESQUEMAS.indexOf(r.esquema) < 0) falla("versión de reporte no admitida: actualiza XEIRON");
  if (!/^[0-9a-f]{32}$/.test(r.id)) falla("identificador no válido");
  if (!/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(Z|[+-]\d\d:\d\d)$/.test(r.fecha)) falla("fecha no válida");
  if (r.tipo !== "rapida" && r.tipo !== "completa") falla("tipo no válido");
  const m = r.modelo || {}, q = r.equipo || {}, modelo = texto(m.id, 100), gpu = texto(q.gpu, 80);
  if (!modelo || !gpu) falla("faltan el modelo o la tarjeta");
  if (!Array.isArray(r.pruebas) || !r.pruebas.length || r.pruebas.length > PRUEBAS.length) falla("pruebas no válidas");
  const vram = numero(q.vram_gb, 0, 1000);

  const reporte = [new Date(), r.id, r.fecha, r.tipo, modelo, texto(m.sha256, 64), numero(m.gb, 0, 2000), gpu, vram, numero(q.vram_otros_gb, 0, 1000),
    numero(q.limite_w, 0, 2000), numero(q.gpu_temp, 0, 150), texto(q.pcie, 12), texto(q.cpu, 80), numero(q.hilos, 1, 2048), numero(q.ram_gb, 0, 16384),
    texto(q.driver, 30), texto(q.so, 60), texto(r.xeiron, 40), r.fiable === true ? "sí" : "no", texto(d.nombre, 40)];
  const vistas = {};
  const pruebas = r.pruebas.map(p => {
    if (!p || PRUEBAS.indexOf(p.prueba) < 0 || vistas[p.prueba] || ESTADOS.indexOf(p.estado) < 0) falla("prueba no válida");
    vistas[p.prueba] = true;
    return [r.id, modelo, gpu, vram, p.prueba, p.estado, texto(p.variante, 20), numero(p.tokens_prompt, 0, 1e6), numero(p.vram_mb, 0, 1e6)]
      .concat(...MEDIDAS.map(k => medida(p[k], k === "imagen_ms" ? 600000 : 100000)));
  });

  const cerrojo = LockService.getScriptLock();
  if (!cerrojo.tryLock(20000)) falla("ocupado: prueba en un momento");
  try {
    const libro = SpreadsheetApp.getActiveSpreadsheet();
    const hr = hoja(libro, "Reportes", CAB_REPORTES), hp = hoja(libro, "Pruebas", CAB_PRUEBAS);
    if (hr.getLastRow() > 1 && hr.getRange(2, 2, hr.getLastRow() - 1, 1).createTextFinder(r.id).matchEntireCell(true).findNext()) return { ok: true, repetido: true };
    if (hp.getLastRow() > MAX_FILAS) falla("la hoja está llena");
    const props = PropertiesService.getScriptProperties(), hora = Math.floor(Date.now() / 3600000);
    const c = JSON.parse(props.getProperty("tope") || "{}"), n = c.hora === hora ? c.n : 0;
    if (n >= MAX_POR_HORA) falla("demasiados reportes en esta hora: prueba más tarde");
    // primero las pruebas: si algo falla a medias, el reintento no se da por repetido
    hp.getRange(hp.getLastRow() + 1, 1, pruebas.length, CAB_PRUEBAS.length).setValues(pruebas);
    hr.getRange(hr.getLastRow() + 1, 1, 1, CAB_REPORTES.length).setValues([reporte]);
    props.setProperty("tope", JSON.stringify({ hora: hora, n: n + 1 }));
    SpreadsheetApp.flush();
  } finally { cerrojo.releaseLock(); }
  return { ok: true };
}

function hoja(libro, nombre, cabecera) {
  let h = libro.getSheetByName(nombre);
  if (!h) {
    h = libro.insertSheet(nombre);
    h.getRange(1, 1, 1, cabecera.length).setValues([cabecera]).setFontWeight("bold");
    h.setFrozenRows(1);
  }
  return h;
}
