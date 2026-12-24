# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# -*- coding: utf-8 -*-
"""
Ficha de carga por modelo: preferencias (auto o fijadas a mano), perfiles, roles ligero/pesado y el cálculo de cuánto
contexto y qué extras caben en la memoria LIBRE de la tarjeta. Sin torch: solo cuentas y un JSON.

Cada ajuste vale "auto" o un valor. Precedencia (de menos a más): configuración del servidor, perfil activo de la ficha,
ajustes a mano de la ficha, lo que pida la llamada. Lo del servidor es común a todos los modelos, así que es una
preferencia: si no cabe, se reduce solo. Lo de la ficha y la llamada se respeta o se rechaza.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

AJUSTES = ("ctx", "vision", "borrador", "kv4", "razonamiento")
_VALIDOS = {"vision": ("off", "demanda", "residente"), "borrador": ("si", "no"), "kv4": ("si", "no"),
            "razonamiento": ("si", "no")}

PERFILES_BASE: Dict[str, Dict[str, Any]] = {
    "auto": {},
    "rapido": {"vision": "off", "ctx": 16384, "razonamiento": "no"},
    "contexto": {"vision": "off", "borrador": "no", "kv4": "si"},
    "imagenes": {"vision": "demanda"},
    "calidad": {"razonamiento": "si"},
}

ROLES = {"ligero": "xeiron-light", "pesado": "xeiron-heavy"}     # nombres de modelo que cualquier cliente puede pedir

SQNR_MINIMO_ROL = 12.0      # dB: por debajo (Muse A2-S, 8,4) falla código sencillo y entra en bucles; solo se usa si el usuario lo elige

ESCALONES_CTX = (4096, 8192, 16384, 32768, 65536, 102400)        # 100K es lo mayor probado


# ─────────────────────────── ajustes ───────────────────────────

class Ajustes(dict):
    """Ajustes de una carga; `blandos` son los que vienen del servidor y se pueden reducir si no caben."""
    blandos: frozenset = frozenset()


def limpiar(ajustes: Optional[dict], con_auto: bool = False) -> Dict[str, Any]:
    """Valida un dict de ajustes y quita los vacíos (y los "auto", salvo con_auto). ValueError con el nombre del ajuste que no vale."""
    res: Dict[str, Any] = {}
    for k, v in (ajustes or {}).items():
        if k not in AJUSTES:
            raise ValueError(f"ajuste desconocido: {k} (valen: {', '.join(AJUSTES)})")
        if v is None or v == "" or v == "auto":
            if v == "auto" and con_auto:
                res[k] = v
            continue
        if k == "ctx":
            try:
                v = int(v)
            except (TypeError, ValueError):
                raise ValueError(f"ctx '{v}' no es un número") from None
            if v < 512:
                raise ValueError("ctx mínimo: 512")
        else:
            v = {True: "si", False: "no"}.get(v, v) if isinstance(v, bool) else v
            if v not in _VALIDOS[k]:
                raise ValueError(f"{k} '{v}' no válido ({' | '.join(_VALIDOS[k])} | auto)")
        res[k] = v
    return res


def de_peticion(variante: Optional[str] = None, vision: Optional[str] = None, ctx: Optional[int] = None) -> Dict[str, Any]:
    """variant/vision/ctx de la API (normal|mtp|kv4|mtp-kv4|dflash) como ajustes."""
    res: Dict[str, Any] = {}
    if variante:
        if variante not in ("normal", "mtp", "kv4", "mtp-kv4", "dflash"):
            raise ValueError(f"variante '{variante}' no válida (normal | mtp | kv4 | mtp-kv4 | dflash)")
        res["borrador"] = "si" if (variante.startswith("mtp") or variante == "dflash") else "no"
        res["kv4"] = "si" if variante.endswith("kv4") else "no"
    if vision:
        res["vision"] = vision
    if ctx:
        res["ctx"] = ctx
    return limpiar(res)


def del_servidor(config) -> Dict[str, Any]:
    """Lo configurado en el servidor (variable de entorno, argumento o valor distinto del de fábrica); "auto" = nada."""
    def fijada(var):
        return os.environ.get(var, "").lower() not in ("", "auto")
    res: Dict[str, Any] = {}
    if config.variante != "normal" or fijada("XEIRON_VARIANT"):
        res.update(de_peticion(variante=config.variante))
    if config.vision != "off" or fijada("XEIRON_VISION"):
        res["vision"] = config.vision
    if config.ctx or config.max_seq_len != 4096:
        res["ctx"] = config.ctx or config.max_seq_len
    return res


class Fichas:
    """Preferencias guardadas en un JSON junto a los modelos (models-export/ está fuera de git)."""

    def __init__(self, ruta: Path):
        self.ruta = Path(ruta)
        self._cerrojo = threading.RLock()        # el panel guarda desde varios hilos

    def _leer(self) -> dict:
        try:
            d = json.loads(self.ruta.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except OSError:
            return {}
        except ValueError:                       # dañado: se aparta para no perderlo al guardar encima
            danado = self.ruta.with_suffix(".danado.json")
            try:
                os.replace(self.ruta, danado)
                print(f"[!] {self.ruta.name} no se puede leer: apartado como {danado.name}; se usan los valores automáticos.")
            except OSError:
                pass
            return {}

    def _escribir(self, d: dict) -> None:
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ruta.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.ruta)

    def ficha(self, model_id: str) -> dict:
        f = self._leer().get("modelos", {}).get(model_id, {})
        return {"perfil": f.get("perfil", "auto"), "ajustes": f.get("ajustes", {}), "mis_perfiles": f.get("mis_perfiles", {})}

    def perfiles(self, model_id: str) -> Dict[str, dict]:
        return {**PERFILES_BASE, **self.ficha(model_id)["mis_perfiles"]}

    def guardar(self, model_id: str, perfil: Optional[str] = None, ajustes: Optional[dict] = None,
                guardar_como: Optional[str] = None, borrar: Optional[str] = None) -> dict:
        """ajustes sustituye a los fijados a mano ({} = todo en auto). guardar_como crea un perfil propio con ellos."""
        with self._cerrojo:
            return self._guardar(model_id, perfil, ajustes, guardar_como, borrar)

    def _guardar(self, model_id, perfil, ajustes, guardar_como, borrar) -> dict:
        f = self.ficha(model_id)
        if borrar:
            if borrar not in f["mis_perfiles"]:
                raise ValueError(f"'{borrar}' no es un perfil propio")
            del f["mis_perfiles"][borrar]
            if f["perfil"] == borrar:
                f["perfil"] = "auto"
        if ajustes is not None:
            f["ajustes"] = limpiar(ajustes, con_auto=True)
        if guardar_como:
            nombre = str(guardar_como).strip()[:40]
            if not nombre or nombre in PERFILES_BASE:
                raise ValueError(f"nombre de perfil no válido: '{guardar_como}'")
            f["mis_perfiles"][nombre] = {**{**PERFILES_BASE, **f["mis_perfiles"]}.get(f["perfil"], {}), **f["ajustes"]}
            f["perfil"], f["ajustes"] = nombre, {}
        if perfil:
            if perfil not in {**PERFILES_BASE, **f["mis_perfiles"]}:
                raise ValueError(f"perfil desconocido: {perfil}")
            f["perfil"] = perfil
        d = self._leer()
        d.setdefault("modelos", {})[model_id] = f
        self._escribir(d)
        return f

    def efectivos(self, model_id: str, servidor: dict, peticion: dict, perfil: Optional[str] = None) -> Ajustes:
        f = self.ficha(model_id)
        perfiles = {**PERFILES_BASE, **f["mis_perfiles"]}
        if perfil and perfil not in perfiles:
            raise ValueError(f"perfil desconocido: {perfil}")
        # un perfil pedido en la llamada sustituye también a los ajustes a mano de la ficha
        guardado = perfiles[perfil] if perfil else {**perfiles.get(f["perfil"], {}), **f["ajustes"]}
        propios = {**limpiar(guardado, con_auto=True), **peticion}
        res = Ajustes({k: v for k, v in {**servidor, **propios}.items() if v != "auto"})
        res.blandos = frozenset(k for k in servidor if k not in propios)
        return res

    def roles(self) -> Dict[str, Optional[str]]:
        r = self._leer().get("roles", {})
        return {k: r.get(k) for k in ROLES}

    def guardar_roles(self, roles: dict) -> dict:
        with self._cerrojo:
            d = self._leer()
            actuales = d.setdefault("roles", {})
            for k, v in roles.items():
                if k not in ROLES:
                    raise ValueError(f"rol desconocido: {k} (ligero | pesado)")
                actuales[k] = v or None
            self._escribir(d)
            return self.roles()


# ─────────────────────────── memoria ───────────────────────────

BASE_MB = 1400.0                         # contexto CUDA, grafos, tampones y prefill


@dataclass
class Capacidades:
    """Lo que hace falta saber del fichero para estimar la memoria (MiB)."""
    model_id: str
    pesos_mb: float                      # texto (sin visión, borrador ni embeddings)
    kv_bytes_token: float = 16384.0
    vision: bool = False
    vision_mb: float = 1000.0
    borrador: bool = False               # DFlash-2 o MTP disponible
    borrador_mb: float = 1150.0
    por_turnos: bool = False             # la visión a demanda codifica en la memoria del borrador (prestamo_vram.py)
    kv4: bool = False                    # el decodificador admite KV a 4 bits
    ctx_max: int = ESCALONES_CTX[-1]
    calibrado: bool = False              # medido en una tarjeta real: se puede negar una carga; si no, solo avisar
    base_mb: float = BASE_MB
    arquitectura: str = ""               # model_type del config.json: para saber si este entorno sabe abrirlo


@dataclass
class Plan:
    ctx: int
    vision: str
    borrador: bool
    kv4: bool
    estimado_mb: float
    presupuesto_mb: float
    cabe: bool
    avisos: List[str] = field(default_factory=list)
    reducido: bool = False               # se soltó algo que pedía el servidor porque no cabía

    def a_dict(self) -> dict:
        return {"ctx": self.ctx, "vision": self.vision, "borrador": self.borrador, "kv4": self.kv4,
                "estimado_mb": round(self.estimado_mb), "presupuesto_mb": round(self.presupuesto_mb) if self.presupuesto_mb != float("inf") else None,
                "cabe": self.cabe, "avisos": self.avisos}


def estimar_mb(cap: Capacidades, ctx: int, vision: str, borrador: bool, kv4: bool) -> float:
    mb = cap.pesos_mb + cap.base_mb + ctx * cap.kv_bytes_token / (4 if kv4 else 1) / 2**20
    if vision == "demanda":
        prestado = cap.borrador_mb if borrador and cap.por_turnos else 0.0
        mb += max(0.0, 0.92 * cap.vision_mb - prestado)
    elif vision == "residente":
        mb += cap.vision_mb + 250.0
    if borrador:
        mb += cap.borrador_mb + 200.0
    return mb


def planificar(cap: Capacidades, pedido: Dict[str, Any], libre_mb: Optional[float], reserva_mb: float = 256.0) -> Plan:
    """Plan con lo pedido; si no cabe, suelta por orden contexto, borrador y visión, pero solo los que venían del servidor."""
    blandos = getattr(pedido, "blandos", frozenset())
    # pedir "por defecto" algo que este modelo no lleva no merece aviso
    actual = {k: v for k, v in pedido.items() if k not in blandos or not (
        (k == "vision" and not cap.vision) or (k == "borrador" and not cap.borrador) or (k == "kv4" and not cap.kv4))}
    recortado = actual.get("ctx", 0) > cap.ctx_max
    if recortado:
        actual["ctx"] = cap.ctx_max
    p = _planificar(cap, actual, libre_mb, reserva_mb)
    if recortado and "ctx" not in blandos:
        p.avisos.insert(0, f"Este modelo admite como mucho {cap.ctx_max} tokens de contexto.")
    for k in ("ctx", "borrador", "vision"):
        if p.cabe or k not in blandos or k not in actual:
            continue
        if k == "ctx":
            cap = replace(cap, ctx_max=min(cap.ctx_max, actual["ctx"]))
        actual.pop(k)
        p = _planificar(cap, actual, libre_mb, reserva_mb)
        if p.cabe:
            p.reducido = True
            p.avisos.append("Los valores por defecto del servidor no cabían con este modelo: se han reducido.")
    return p


def _planificar(cap: Capacidades, pedido: Dict[str, Any], libre_mb: Optional[float], reserva_mb: float) -> Plan:
    """
    Elige lo que no esté fijado. Orden de preferencia: conservar 32K de contexto, visión y borrador; si no, sacrificar
    el borrador, luego la visión, y solo al final bajar de 32K. libre_mb=None (sin GPU/NVML): todo lo que lleve el modelo.
    """
    avisos: List[str] = []
    presupuesto = float("inf") if libre_mb is None else libre_mb - reserva_mb

    visiones = [pedido["vision"]] if "vision" in pedido else (["demanda", "off"] if cap.vision else ["off"])
    borradores = [pedido["borrador"] == "si"] if "borrador" in pedido else ([True, False] if cap.borrador else [False])
    kv4s = [pedido["kv4"] == "si"] if "kv4" in pedido else ([True] if cap.kv4 else [False])
    if not cap.vision and visiones != ["off"]:
        avisos.append("Este modelo no lleva visión: se carga solo con texto.")
        visiones = ["off"]
    if not cap.borrador and True in borradores:
        avisos.append("Este modelo no lleva borrador: se carga sin especulación.")
        borradores = [False]
    if not cap.kv4 and True in kv4s:
        avisos.append("La cache KV a 4 bits solo está validada en Qwen3.8-27B: se usa la normal.")
        kv4s = [False]

    fijo = "ctx" in pedido
    ctxs = [pedido["ctx"]] if fijo else [c for c in ESCALONES_CTX if c <= cap.ctx_max] or [cap.ctx_max]
    combos = [(v, b, k) for v in visiones for b in borradores for k in kv4s]

    def mayor(v, b, k):
        return next((c for c in reversed(ctxs) if estimar_mb(cap, c, v, b, k) <= presupuesto), 0)

    for minimo in ([0] if fijo else [32768, 16384, 8192, 0]):
        for v, b, k in combos:
            c = mayor(v, b, k)
            if c and c >= minimo:
                return Plan(c, v, b, k, estimar_mb(cap, c, v, b, k), presupuesto, True, avisos)

    v, b, k = min(combos, key=lambda x: estimar_mb(cap, ctxs[0], *x))
    est = estimar_mb(cap, ctxs[0], v, b, k)
    if libre_mb is not None and est <= libre_mb - 100:                      # entra, pero comiéndose el margen: se respeta lo pedido y se avisa
        avisos.append("Va muy justo de memoria: si otro programa usa la tarjeta, puede ir muy lento.")
        return Plan(ctxs[0], v, b, k, est, presupuesto, True, avisos)
    avisos.append(f"No cabe: hacen falta ~{est / 1024:.1f} GB y hay {max(0.0, presupuesto) / 1024:.1f} GB utilizables.")
    return Plan(ctxs[0], v, b, k, est, presupuesto, False, avisos)


def alternativa(cap: Capacidades, libre_mb: Optional[float], reserva_mb: float = 256.0) -> str:
    """Texto con lo que sí cabe dejando todo en automático."""
    p = planificar(cap, {}, libre_mb, reserva_mb)
    if not p.cabe:
        return "Ni en automático cabe: cierra programas que usen la tarjeta o elige un modelo de menos bits."
    return (f"En automático cabe con contexto {p.ctx}, visión {p.vision}, borrador {'sí' if p.borrador else 'no'}.")


def variante_de(borrador: bool, kv4: bool, muse: bool) -> str:
    if muse:
        return "dflash" if borrador else "normal"
    if borrador:
        return "mtp-kv4" if kv4 else "mtp"
    return "kv4" if kv4 else "normal"


# ─────────────────────────── del fichero a las capacidades ───────────────────────────

def borrador_aparte(xeiron_path) -> Optional[str]:
    """Borrador DFlash-2 en su propio fichero: XEIRON_DFLASH_DRAFT o <carpeta del modelo>/dflash2/*_3b.xeiron."""
    ruta = os.environ.get("XEIRON_DFLASH_DRAFT") or next(
        (str(p) for p in sorted((Path(xeiron_path).parent / "dflash2").glob("*_3b.xeiron"))), None)
    return ruta if ruta and Path(ruta).is_file() else None


def capacidades(info, tensores: dict, config_json: Optional[dict] = None) -> Capacidades:
    """info: ModelInfo; tensores: tabla del TOC del .xeiron; config_json: config.json embebido."""
    nombre = info.model_id.lower()
    muse, es_27b = "muse" in nombre, "qwen3.8-27b" in nombre
    grupos = {"texto": 0.0, "embed": 0.0, "visual": 0.0, "dflash": 0.0, "mtp": 0.0}
    for clave, e in tensores.items():
        g = clave.split(".")[0]
        g = g if g in ("visual", "dflash", "mtp") else ("embed" if "embed_tokens" in clave else "texto")
        grupos[g] += (e.get("length") or 0) / 2**20 if isinstance(e, dict) else 0.0
    pesos = grupos["texto"] + (0.0 if muse else grupos["embed"])       # Muse deja los embeddings en RAM
    if not pesos:
        pesos = info.file_size_bytes / 2**20

    cfg = (config_json or {}).get("text_config") or config_json or {}
    capas = int(cfg.get("num_hidden_layers") or 0)
    tipos = cfg.get("layer_types") or []
    completas = sum(t == "full_attention" for t in tipos) if tipos else capas
    cabezas = int(cfg.get("num_key_value_heads") or cfg.get("num_attention_heads") or 0)
    dim = int(cfg.get("head_dim") or 0)
    kv = completas * cabezas * dim * 4.0                                # K y V en bf16
    if muse:
        kv = 15800.0                                                    # medido (2026-12-21)
    # Muse puede guardar la caché cuantizada (launch_server_muse.bat); el borrador DFlash-2 solo lee bf16
    kv_dtype = os.environ.get("XEIRON_KV_DTYPE", "bf16").lower() if muse else "bf16"
    kv *= {"int8": 0.52, "fp8": 0.52, "int4": 0.27}.get(kv_dtype, 1.0)
    aparte = None if info.has_dflash or not muse else borrador_aparte(info.xeiron_path)
    if aparte:
        grupos["dflash"] = os.path.getsize(aparte) / 2**20
    maximo = int(cfg.get("max_position_embeddings") or ESCALONES_CTX[-1])
    return Capacidades(
        model_id=info.model_id, pesos_mb=pesos, kv_bytes_token=kv or 40960.0,
        vision=info.has_vision, vision_mb=grupos["visual"] or 1000.0,
        borrador=(info.has_dflash or bool(aparte) or es_27b) and kv_dtype == "bf16",          # 27B: la capa MTP también puede ir en un fichero aparte
        borrador_mb=grupos["dflash"] or grupos["mtp"] or 1200.0,
        # medido (2026-12-23, A4-S): sin los grafos del prefill corto el pico baja ~300 MiB
        base_mb=BASE_MB - (300.0 if muse and os.environ.get("XEIRON_PREFILL_GRAFO", "1") == "0" else 0.0),
        por_turnos=muse, kv4=es_27b, ctx_max=maximo, calibrado=muse or es_27b,
        arquitectura=str((config_json or {}).get("model_type") or "") if not (config_json or {}).get("auto_map") else "")
