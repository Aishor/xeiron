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
const ESQUEMAS = ["xeiron-benchmark/2"];
const MAX_BYTES = 20000, MAX_POR_HORA = 60, MAX_FILAS = 50000;
const PRUEBAS = ["base_32k", "borrador_32k", "base_64k", "borrador_64k", "vision_32k", "borrador_vision_32k"];
const ESTADOS = ["ok", "no_cabe", "no_admite", "error"];
const MEDIDAS = ["texto", "json", "lectura", "con_imagen", "tras_imagen", "imagen_ms"];
const TOPES = { lectura: 100000, imagen_ms: 600000 }, TOPE_ESCRITURA = 5000;      // tok/s, salvo imagen_ms
// Qué puede traer cada prueba; la primera medida es obligatoria si ha salido bien.
const CON_MEDIDAS = {
  base: ["texto", "json", "lectura"], borrador: ["texto", "json", "lectura"],
  vision: ["con_imagen", "imagen_ms"], borrador_vision: ["con_imagen", "imagen_ms", "tras_imagen"]
};
// Las dos hojas empiezan igual (recibido, nombre, id): así se ve de quién es cada prueba.
const CAB_REPORTES = ["recibido", "nombre", "id", "fecha", "tipo", "modelo", "sha256", "gb", "gpu", "vram_gb", "vram_otros_gb", "limite_w", "gpu_temp", "pcie", "cpu", "hilos", "ram_gb", "driver", "so", "xeiron", "fiable", "correctas", "preguntas", "fallos"];
const COMPROBACIONES = ["dato", "cruce", "extraer", "ordenar", "cuentas", "logica", "python", "formato", "revisar", "herramienta", "largo", "imagen"];
const CAB_PRUEBAS = ["recibido", "nombre", "id", "modelo", "gpu", "vram_gb", "prueba", "estado", "variante", "tokens_prompt", "tokens_texto", "tokens_json", "vram_mb"]
  .concat(...MEDIDAS.map(m => [m, m + "_min", m + "_max", m + "_n"]));

function doPost(e) {
  try { return responder(guardar(e)); }
  catch (err) { return responder({ ok: false, error: err && err.publico ? err.message : "error interno" }); }
}
function doGet() { return responder({ ok: true, servicio: "xeiron-benchmark" }); }
function responder(o) { return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON); }
function falla(m) { const e = new Error(m); e.publico = true; throw e; }

// Texto corto y sin caracteres raros. El apóstrofo hace que Sheets lo guarde siempre como texto, nunca como fórmula, número o fecha
// (SHA «12e45678», nombre «March 5»); en la celda no se ve.
function texto(v, max) {
  const s = String(v === undefined || v === null ? "" : v).replace(/[^\p{L}\p{N} ._:/()+@-]/gu, "").trim().slice(0, max);
  return s ? "'" + s : "";
}
function numero(v, min, max) {
  if (v === undefined || v === null) return "";
  if (typeof v !== "number" || !isFinite(v) || v < min || v > max) falla("número fuera de rango");
  return v;
}
function medida(m, max) {
  if (m === undefined || m === null) return ["", "", "", ""];
  if (typeof m !== "object") falla("medida no válida");
  const v = [numero(m.mediana, 0, max), numero(m.min, 0, max), numero(m.max, 0, max), numero(m.n, 1, 20)];
  if (v.indexOf("") >= 0 || !Number.isInteger(v[3]) || v[0] <= 0 || v[1] > v[0] || v[0] > v[2]) falla("medida incoherente");
  return v;
}
function fechaValida(f) {
  const t = typeof f === "string" && /^(\d{4})-(\d\d)-(\d\d)T\d\d:\d\d:\d\d(Z|[+-]\d\d:\d\d)$/.exec(f);
  return !!t && !isNaN(Date.parse(f)) && new Date(Date.UTC(+t[1], t[2] - 1, +t[3])).getUTCDate() === +t[3];     // ni mes 99 ni 31 de febrero
}
function medidasDe(p) {
  const suyas = CON_MEDIDAS[p.prueba.replace(/_\d+k$/, "")], trae = k => p[k] !== undefined && p[k] !== null;
  if (p.estado === "ok" ? !trae(suyas[0]) : MEDIDAS.some(trae)) falla("las medidas no cuadran con el estado de la prueba");
  if (MEDIDAS.some(k => trae(k) && suyas.indexOf(k) < 0)) falla("medida de otra prueba");
  return [].concat(...MEDIDAS.map(k => medida(p[k], TOPES[k] || TOPE_ESCRITURA)));
}

function comprobacionesDe(lista) {
  if (!Array.isArray(lista) || !lista.length || lista.length > COMPROBACIONES.length) falla("comprobaciones no válidas");
  const vistas = {}, fallos = [];
  for (const c of lista) {
    if (!c || COMPROBACIONES.indexOf(c.clave) < 0 || vistas[c.clave] || typeof c.ok !== "boolean") falla("comprobación no válida");
    vistas[c.clave] = true;
    if (!c.ok) fallos.push(c.clave);
  }
  return [lista.length - fallos.length, lista.length, fallos.join(" ")];
}

function guardar(e) {
  const cuerpo = e && e.postData && e.postData.contents;
  if (!cuerpo) falla("falta el reporte");
  if (cuerpo.length > MAX_BYTES) falla("reporte demasiado grande");
  let d; try { d = JSON.parse(cuerpo); } catch (_) { falla("no es JSON"); }
  const r = d && d.reporte;
  if (!r || ESQUEMAS.indexOf(r.esquema) < 0) falla("versión de reporte no admitida: actualiza XEIRON");
  if (typeof r.id !== "string" || !/^[0-9a-f]{32}$/.test(r.id)) falla("identificador no válido");
  if (!fechaValida(r.fecha)) falla("fecha no válida");
  if (r.tipo !== "rapida" && r.tipo !== "completa") falla("tipo no válido");
  const m = r.modelo || {}, q = r.equipo || {}, modelo = texto(m.id, 100), gpu = texto(q.gpu, 80);
  if (!modelo || !gpu) falla("faltan el modelo o la tarjeta");
  if (!Array.isArray(r.pruebas) || !r.pruebas.length || r.pruebas.length > PRUEBAS.length) falla("pruebas no válidas");
  const vram = numero(q.vram_gb, 1, 1000);

  const recibido = new Date(), nombre = texto(d.nombre, 40) || "(sin nombre)";
  const reporte = [recibido, nombre, texto(r.id, 32), texto(r.fecha, 25), r.tipo, modelo, texto(m.sha256, 64), numero(m.gb, 0, 2000), gpu, vram, numero(q.vram_otros_gb, 0, 1000),
    numero(q.limite_w, 0, 2000), numero(q.gpu_temp, 0, 150), texto(q.pcie, 12), texto(q.cpu, 80), numero(q.hilos, 1, 2048), numero(q.ram_gb, 0, 16384),
    texto(q.driver, 30), texto(q.so, 60), texto(r.xeiron, 40), r.fiable === true ? "sí" : "no"].concat(comprobacionesDe(r.comprobaciones));
  const vistas = {};
  const pruebas = r.pruebas.map(p => {
    if (!p || PRUEBAS.indexOf(p.prueba) < 0 || vistas[p.prueba] || ESTADOS.indexOf(p.estado) < 0) falla("prueba no válida");
    vistas[p.prueba] = true;
    return [recibido, nombre, texto(r.id, 32), modelo, gpu, vram, p.prueba, p.estado, texto(p.variante, 20), numero(p.tokens_prompt, 0, 1e6), numero(p.tokens_texto, 0, 1e6), numero(p.tokens_json, 0, 1e6), numero(p.vram_mb, 0, 1e6)]
      .concat(medidasDe(p));
  });

  const cerrojo = LockService.getScriptLock();
  if (!cerrojo.tryLock(20000)) falla("ocupado: prueba en un momento");
  try {
    const libro = SpreadsheetApp.getActiveSpreadsheet();
    const hr = hoja(libro, "Reportes 2", CAB_REPORTES), hp = hoja(libro, "Pruebas 2", CAB_PRUEBAS);
    if (hr.getLastRow() > 1 && hr.getRange(2, CAB_REPORTES.indexOf("id") + 1, hr.getLastRow() - 1, 1).createTextFinder(r.id).matchEntireCell(true).findNext()) return { ok: true, repetido: true };
    if (hp.getLastRow() > MAX_FILAS) falla("la hoja está llena");
    const props = PropertiesService.getScriptProperties(), hora = Math.floor(Date.now() / 3600000);
    const c = JSON.parse(props.getProperty("tope") || "{}"), n = c.hora === hora ? c.n : 0;
    if (n >= MAX_POR_HORA) falla("demasiados reportes en esta hora: prueba más tarde");
    // primero las pruebas: si algo falla a medias, el reintento no se da por repetido
    hp.getRange(hp.getLastRow() + 1, 1, pruebas.length, CAB_PRUEBAS.length).setValues(pruebas);
    hr.getRange(hr.getLastRow() + 1, 1, 1, CAB_REPORTES.length).setValues([reporte]);
    for (const h of [hr, hp]) h.getRange(2, 1, h.getLastRow() - 1, 1).setNumberFormat("dd/mm/yyyy hh:mm:ss");      // «recibido», con la hora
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
