# SPDX-License-Identifier: GPL-3.0-only
"""
Vigilante del motor: lo que el panel enseña del interior de un modelo cargado.

  memoria()   qué ocupa cada sección del modelo (atención, MLP, normas, embeddings...) y la KV-cache, en VRAM y en RAM
  kv()        formato, capacidad y ocupación de la KV-cache por capa
  trozos()    avance del prefill por trozos: tamaño y tiempo de cada uno
  secciones() tiempo de GPU de cada capa en el último trozo de prefill medido
  atencion()  "momentos" de atención: a qué posiciones del contexto mira el último token, por cabeza o por capa

Se engancha por fuera con hooks: no cambia los decodificadores ni los kernels y vale para la cache a 4 bits del 27B, la
StaticCache, el anillo y la cache cuantizada de Muse. Reglas:
  - El hilo HTTP solo lee estructuras de Python: nunca lanza trabajo a la GPU (rompería la captura de un CUDA Graph).
  - La atención se calcula en el hilo de inferencia, entre dos tokens y solo mientras alguien mira (`vigilar`).
  - Para eso hacen falta la consulta y el RoPE de cada capa: se copian a buffers fijos DENTRO del grafo (~10 KB por capa y
    token), así que los hooks de atención se ponen antes de capturarlo y solo con XEIRON_MONITOR_ATENCION=true.
Los identificadores de tokens viven en memoria mientras dura el modelo; nada de esto se escribe en disco.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional

import torch

MAX_COLUMNAS = 160            # columnas del mapa: cada una agrupa posiciones contiguas
MAX_T_DECODE = 4              # tokens por paso de decode (verificación MTP incluida)
REPOSO = 9                    # descanso tras cada captura automática, en veces lo que duró
BLOQUE = 2048                 # posiciones de la cache que se descuantizan a la vez
MB = 1024 * 1024


def _bytes(t) -> int:
    return t.numel() * t.element_size() if isinstance(t, torch.Tensor) else 0


def _tensores(valor):
    if isinstance(valor, torch.Tensor):
        yield valor
    elif isinstance(valor, dict):
        for v in valor.values():
            yield from _tensores(v)
    elif isinstance(valor, (list, tuple)):
        for v in valor:
            yield from _tensores(v)


def _config_texto(modelo):
    cfg = getattr(modelo, "config", None)
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def _tronco(modelo):
    """(módulo que contiene `layers`, nombre completo de esa lista) del modelo de texto, o (None, "")."""
    n = getattr(_config_texto(modelo), "num_hidden_layers", None)
    for nombre, m in modelo.named_modules():
        capas = getattr(m, "layers", None)
        if isinstance(capas, torch.nn.ModuleList) and len(capas) == n:
            return m, (nombre + "." if nombre else "") + "layers"
    return None, ""


def _capturando() -> bool:
    return torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()   # sin CUDA iniciada, esa llamada tumba el proceso


class Vigilante:
    def __init__(self, modelo, decoder, tokenizer=None, con_atencion: bool = False):
        self.modelo, self.decoder, self.tok = modelo, decoder, tokenizer
        self.tronco, self.ruta_capas = _tronco(modelo)
        self.capas = list(self.tronco.layers) if self.tronco is not None else []
        self._cuda = any(p.is_cuda for p in modelo.parameters()) or any(b.is_cuda for b in modelo.buffers())
        self.con_atencion = bool(con_atencion and decoder is not None and self.capas)
        self._cerrojo = threading.Lock()
        self._hooks: list = []
        self._memoria: Optional[dict] = None
        self._memoria_t = 0.0
        self._mira_hasta = 0.0
        self._mira_capa: Optional[int] = None      # None = todas las capas
        self._cada = 0                             # tokens entre capturas; 0 = automático
        self._atencion_hasta = self._descanso_hasta = 0.0
        self._ultima_pos = -1
        self.momentos: deque = deque(maxlen=60)
        self.error_atencion = ""
        self._sesion: Dict[str, Any] = {"ids": [], "prompt": 0, "activa": False, "t0": 0.0, "reutilizados": 0}
        self._trozos: List[dict] = []
        self._marcas: list = []
        self._tiempos: List[float] = []
        self._q: Dict[int, torch.Tensor] = {}
        self._rope: Dict[int, Optional[tuple]] = {}
        self._pasos = 0
        if self.tronco is not None:
            self._hooks.append(self.tronco.register_forward_pre_hook(self._al_entrar, with_kwargs=True))
            for i, capa in enumerate(self.capas):
                self._hooks.append(capa.register_forward_pre_hook(lambda m, a, i=i: self._marca(i)))
            self._hooks.append(self.capas[-1].register_forward_hook(lambda m, a, o: self._marca(len(self.capas))))
        if self.con_atencion:
            for i, capa in enumerate(self.capas):
                att = getattr(capa, "self_attn", None)
                if att is None or not hasattr(att, "q_proj"):
                    continue
                self._hooks.append(att.register_forward_pre_hook(
                    lambda m, a, kw, i=i: self._guardar_rope(i, kw.get("position_embeddings")), with_kwargs=True))
                self._hooks.append(att.q_proj.register_forward_hook(lambda m, a, o, i=i: self._guardar_q(i, o)))

    def quitar(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ---- avisos de la cola (hilo de inferencia) ------------------------------------------------------------------------
    def empezar(self, ids: List[int]) -> None:
        with self._cerrojo:
            self._sesion = {"ids": list(ids), "prompt": len(ids), "activa": True, "t0": time.perf_counter(), "reutilizados": 0}
            self._trozos = []
            self._pasos = 0
            self._marcas = []
            self._ultima_pos = -1

    def al_token(self, token: int) -> None:
        """Tras cada token generado. Aquí la GPU no tiene ningún grafo en captura: es el único sitio donde se calcula."""
        self._sesion["ids"].append(int(token))
        self._pasos += 1
        if self._marcas:
            self._leer_marcas()
        # El primer token sale del prefill: los buffers de la consulta aún son del paso de decode anterior
        if self.con_atencion and self._pasos > 1 and time.time() < self._atencion_hasta and self._toca():
            t0 = time.perf_counter()
            try:
                m = self._momento()
                if m is not None:
                    self.momentos.append(m)
                    self.error_atencion = ""
            except Exception as e:                       # mirar nunca puede tumbar una respuesta
                self.error_atencion = f"{type(e).__name__}: {str(e)[:200]}"
                self._atencion_hasta = 0.0
            self._descanso_hasta = time.perf_counter() + REPOSO * (time.perf_counter() - t0)

    def _toca(self) -> bool:
        """cada=0 (automático): capturar cuesta más cuanto más contexto hay, así que se reparte para gastar ~10 % del tiempo."""
        return self._pasos % self._cada == 0 if self._cada else time.perf_counter() >= self._descanso_hasta

    def terminar(self) -> None:
        self._sesion["activa"] = False

    # ---- hooks ---------------------------------------------------------------------------------------------------------
    def _al_entrar(self, modulo, args, kw):
        x = kw.get("inputs_embeds")
        x = x if x is not None else kw.get("input_ids")
        if x is None:
            x = args[0] if args else None
        s = self._sesion
        if x is None or not s["activa"] or self._pasos or _capturando():
            return
        T = int(x.shape[1])
        with self._cerrojo:
            if not self._trozos:
                s["reutilizados"] = int((getattr(getattr(self.decoder, "_prefijo", None), "ultimo", None) or (0, 0))[0])
            desde = s["reutilizados"] + sum(t["n"] for t in self._trozos)
            if desde + T <= s["prompt"]:                 # lo demás son calentamientos o repeticiones
                self._trozos.append({"desde": desde, "n": T, "t": time.perf_counter() - s["t0"]})

    def _marca(self, i: int) -> None:
        """Marca de tiempo al entrar en la capa i del prefill. Solo con alguien mirando y fuera de los grafos."""
        s = self._sesion
        if not s["activa"] or self._pasos or time.time() >= self._mira_hasta or _capturando():
            return
        if i == 0:
            self._marcas = []
        if len(self._marcas) != i:                       # se empezó a mirar a mitad de un trozo
            return
        if self._cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self._marcas.append(ev)
        else:
            self._marcas.append(time.perf_counter())

    def _leer_marcas(self) -> None:
        m, self._marcas = self._marcas, []
        if len(m) == len(self.capas) + 1:
            self._tiempos = [a.elapsed_time(b) if hasattr(a, "elapsed_time") else (b - a) * 1000.0 for a, b in zip(m, m[1:])]

    def _copiar(self, dic, clave, x):
        destino = dic.get(clave)
        if destino is None or destino.shape != x.shape:
            if _capturando():                            # reservar dentro de un grafo ataría el buffer a su memoria
                return None
            destino = dic[clave] = torch.empty_like(x)
        destino.copy_(x)
        return destino

    def _guardar_q(self, i: int, y: torch.Tensor) -> None:
        if y.dim() == 3 and (y.shape[1] <= MAX_T_DECODE or i not in self._q):
            self._copiar(self._q, i, y[0, 0].detach())   # fila 0 = token ya confirmado (las siguientes son borradores MTP)

    def _guardar_rope(self, i: int, pe) -> None:
        if pe is None:
            self._rope[i] = None
            return
        cos, sin = pe
        if cos.shape[-2] <= MAX_T_DECODE or i not in self._rope:
            par = self._rope.get(i) or (None, None)
            nuevo = []
            for viejo, x in zip(par, (cos, sin)):
                fila = x.reshape(-1, x.shape[-2], x.shape[-1])[0, 0].detach()
                if viejo is None or viejo.shape != fila.shape:
                    if _capturando():
                        return
                    viejo = torch.empty_like(fila)
                viejo.copy_(fila)
                nuevo.append(viejo)
            self._rope[i] = tuple(nuevo)

    # ---- atención ------------------------------------------------------------------------------------------------------
    def vigilar(self, capa: Optional[int] = None, segundos: float = 15.0, cada: int = 0, atencion: bool = True) -> dict:
        """El panel renueva esto mientras tiene la vista abierta; sin renovación, se deja de calcular."""
        self._mira_hasta = time.time() + min(max(float(segundos), 1.0), 120.0)
        if atencion:                                     # la vista del motor solo pide los tiempos por capa
            self._mira_capa = capa if capa in self.capas_atencion() else None
            self._cada = min(max(int(cada), 0), 256)
            self._atencion_hasta = self._mira_hasta
            self._ultima_pos = -1                        # al cambiar de capa, la misma posición vuelve a valer
        return {"capa": self._mira_capa, "cada": self._cada}

    def capas_atencion(self) -> List[int]:
        return [i for i, c in enumerate(self.capas) if hasattr(getattr(c, "self_attn", None), "q_proj")]

    def _posicion(self) -> int:
        for nombre in ("pb", "pos"):                     # DecodificadorMTP / DecodificadorGrafo
            p = getattr(self.decoder, nombre, None)
            if isinstance(p, torch.Tensor):
                return int(p.reshape(-1)[0].item())
        return len(self._sesion["ids"]) - 2

    def _consulta(self, i: int) -> Optional[torch.Tensor]:
        """Consulta [cabezas, dim] de la capa i, normalizada y con RoPE, como la usa la atención del modelo."""
        y = self._q.get(i)
        if y is None or i not in self._rope:
            return None
        att = self.capas[i].self_attn
        d, H = att.head_dim, _config_texto(self.modelo).num_attention_heads
        q = y.view(H, -1)[:, :d]                         # Qwen3.5 devuelve [consulta | puerta] por cabeza
        if hasattr(att, "qk_norm"):
            q = q.float()
            q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + att.qk_norm.variance_epsilon) * att.qk_scale_factor
        elif hasattr(att, "q_norm"):
            q = att.q_norm(q[None, None])[0, 0]          # la del modelo: en unos el factor es `peso` y en otros `1 + peso`
        q = q.float()
        if self._rope[i] is not None:
            cos, sin = (x.float() for x in self._rope[i])
            r = cos.shape[-1]
            a, b = q[:, :r].chunk(2, -1)
            q = torch.cat((q[:, :r] * cos + torch.cat((-b, a), -1) * sin, q[:, r:]), -1)
        return q

    def _claves(self, i: int, P: int):
        """(función(a, b) -> claves [cabezas_kv, b-a, dim] fp32, posición real de cada hueco, consulta necesita Hadamard)."""
        rt = getattr(self.decoder, "rt", None)
        if rt is not None and i in getattr(rt, "slot", {}):
            c, s = rt.cache, rt.slot[i]

            def leer(a, b):
                cod = c.kc[s, :, a:b]
                idx = torch.stack((cod & 15, cod >> 4), -1).flatten(-2).long()
                return rt.LM[idx].float() * c.ks[s, :, a:b, None]
            return leer, torch.arange(P + 1, device=c.kc.device), True
        capa = self.decoder.cache.layers[i]
        if getattr(capa, "es_enr", False):
            if not capa.is_initialized:
                return None, None, False
            K = capa.expandir(P + 1)[0][0]                       # solo mientras alguien mira la atención
            return (lambda a, b: K[:, a:b].float()), torch.arange(P + 1, device=K.device), False
        cuant = getattr(capa, "k_q", None) is not None
        datos = capa.k_q if cuant else capa.keys
        if datos is None or not datos.numel():
            return None, None, False

        def leer(a, b):
            if cuant:
                from nucleo.transformer.tools.cache_kv_cuant import _descuantizar
                return _descuantizar(capa.k_q[:1, :, a:b], capa.k_s[:1, :, a:b], torch.float32)[0]
            return datos[0, :, a:b].float()
        if getattr(capa, "anillo", False):
            R = capa.max_cache_len
            s = torch.arange(min(R, P + 1), device=datos.device)
            pos = s + R * torch.div(P - s, R, rounding_mode="floor")
            return leer, torch.where(P - pos < capa.ventana, pos, -1), False
        return leer, torch.arange(min(P + 1, datos.shape[2]), device=datos.device), False

    @torch.no_grad()
    def pesos_atencion(self, i: int, P: int):
        """Pesos [cabezas, huecos] del token de la posición P en la capa i, y la posición real de cada hueco (-1 = no se ve)."""
        q = self._consulta(i)
        if q is None:
            return None, None
        leer, pos, rotada = self._claves(i, P)
        if leer is None:
            return None, None
        if rotada:
            q = q @ self.decoder.rt.H.float()
        n, escala = pos.shape[0], float(self.capas[i].self_attn.scaling)
        S = torch.empty(q.shape[0], n, device=q.device)
        for a in range(0, n, BLOQUE):
            K = leer(a, min(a + BLOQUE, n))                                    # [kv, m, d]
            qg = q.view(K.shape[0], -1, q.shape[-1])                            # [kv, G, d]
            S[:, a:a + K.shape[1]] = (qg @ K.transpose(-1, -2)).reshape(q.shape[0], -1) * escala
        S.masked_fill_(pos < 0, float("-inf"))
        return torch.softmax(S, -1), pos

    def _momento(self) -> Optional[dict]:
        t0 = time.perf_counter()
        P = self._posicion()
        ids = self._sesion["ids"]
        if P < 1 or P == self._ultima_pos:
            return None
        self._ultima_pos = P                             # con MTP salen varios tokens de un mismo paso: una captura basta
        capas = [self._mira_capa] if self._mira_capa is not None else self.capas_atencion()
        col = min(MAX_COLUMNAS, P + 1)
        filas, medias = [], torch.zeros(P + 1, device="cpu")
        nombres, entropias = [], []
        acumulada = None
        for i in capas:
            A, pos = self.pesos_atencion(i, P)
            if A is None:
                continue
            cubo = torch.clamp(pos, min=0) * col // (P + 1)
            unidad = A if self._mira_capa is not None else A.mean(0, keepdim=True)
            filas.append(torch.zeros(unidad.shape[0], col, device=A.device).index_add_(1, cubo, unidad))
            entropias.append(-(unidad * torch.log2(unidad.clamp_min(1e-12))).sum(-1))
            por_pos = torch.zeros(P + 1, device=A.device).index_add_(0, torch.clamp(pos, min=0), A.mean(0))
            acumulada = por_pos if acumulada is None else acumulada + por_pos
            nombres += [f"cabeza {h}" for h in range(unidad.shape[0])] if self._mira_capa is not None else [f"capa {i}"]
        if not filas:
            return None
        medias = acumulada / max(len(filas), 1)
        v, k = medias.topk(min(16, P + 1))
        mapa = torch.cat(filas).cpu()
        v, k, ent = v.tolist(), k.tolist(), torch.cat(entropias).tolist()
        return {
            "t": time.time(), "token": P - self._sesion["prompt"] + 1, "posicion": P, "capa": self._mira_capa,
            "texto": self._texto(ids[P]) if P < len(ids) else "", "prompt": self._sesion["prompt"],
            "filas": nombres, "columnas": col, "mapa": [[round(x, 5) for x in f] for f in mapa.tolist()],
            "entropia": [round(e, 2) for e in ent],
            "principales": [{"pos": p, "peso": round(w, 5), "texto": self._texto(ids[p]) if p < len(ids) else ""}
                            for p, w in zip(k, v)],
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _texto(self, ident: int) -> str:
        try:
            return self.tok.decode([ident]) if self.tok is not None else str(ident)
        except Exception:
            return str(ident)

    # ---- lecturas (hilo HTTP: solo metadatos) --------------------------------------------------------------------------
    def tokens_en_cache(self) -> int:
        """Tokens con K/V válidos: durante el prefill, los de los trozos ya empezados."""
        s = self._sesion
        if s["activa"] and not self._pasos:
            return s["reutilizados"] + sum(t["n"] for t in self._trozos)
        return max(len(s["ids"]) - 1, 0) if s["ids"] else 0

    def kv(self) -> dict:
        d = self.decoder
        if d is None:
            return {"capas": [], "reservado_mb": 0.0, "usado_mb": 0.0, "tokens": 0, "ctx": 0}
        n, ctx = self.tokens_en_cache(), int(getattr(d, "max_len", 0) or 0)
        rt, capas = getattr(d, "rt", None), []
        for i, c in enumerate(getattr(getattr(d, "cache", None), "layers", [])):
            if rt is not None and i in getattr(rt, "slot", {}):
                b = sum(_bytes(t[0]) for t in (rt.cache.kc, rt.cache.vc, rt.cache.ks, rt.cache.vs))
                capas.append(self._fila_kv(i, "global", "4 bits", b, n, rt.max_len))
                continue
            estados = [t for k in ("recurrent_states", "conv_states") for t in _tensores(getattr(c, k, None))]
            if estados:
                capas.append({"capa": i, "tipo": "lineal", "formato": "estado", "mb": round(sum(map(_bytes, estados)) / MB, 2),
                              "usado_mb": round(sum(map(_bytes, estados)) / MB, 2), "tokens": n, "capacidad": None})
                continue
            if getattr(c, "es_enr", False):                      # caché con enrejado: códigos y escalas, sin K/V en bf16
                capas.append(self._fila_kv(i, "global", f"enr{c.bits}", c.bytes_kv(), n, int(c.max_cache_len)))
                continue
            q = getattr(c, "k_q", None)
            ts = [q, c.v_q, c.k_s, c.v_s] if q is not None else [getattr(c, "keys", None), getattr(c, "values", None)]
            formato = getattr(c, "modo", "") if q is not None else (str(ts[0].dtype).replace("torch.", "") if ts[0] is not None else "")
            ventana = bool(getattr(c, "anillo", False) or getattr(c, "is_sliding", False))
            capas.append(self._fila_kv(i, "ventana" if ventana else "global", formato, sum(map(_bytes, ts)), n,
                                       int(getattr(c, "max_cache_len", 0) or 0)))
        extra = 0
        if rt is not None and hasattr(rt, "bytes_cache"):       # la capa MTP también tiene su hueco en la cache a 4 bits
            extra = max(rt.bytes_cache() / MB - sum(c["mb"] for c in capas if c["formato"] == "4 bits"), 0.0)
        return {"capas": capas, "tokens": n, "ctx": ctx, "mtp_mb": round(extra, 1),
                "reservado_mb": round(sum(c["mb"] for c in capas) + extra, 1),
                "usado_mb": round(sum(c["usado_mb"] for c in capas), 1)}

    @staticmethod
    def _fila_kv(i, tipo, formato, b, n, cap) -> dict:
        dentro = min(n, cap)
        return {"capa": i, "tipo": tipo, "formato": formato, "mb": round(b / MB, 2),
                "usado_mb": round(b / MB * dentro / cap, 2) if cap else 0.0, "tokens": dentro, "capacidad": cap}

    def trozos(self) -> dict:
        with self._cerrojo:
            s, lista = dict(self._sesion), [dict(t) for t in self._trozos]
        fin = time.perf_counter() - s["t0"] if s["activa"] and not self._pasos else None
        for a, b in zip(lista, lista[1:]):
            a["ms"] = round((b["t"] - a["t"]) * 1000, 1)
        if lista and fin is not None:
            lista[-1]["en_curso"] = True
        return {"tamano": int(getattr(self.decoder, "trozo", 0) or 0), "lista": lista[-400:], "prompt": s["prompt"],
                "reutilizados": s["reutilizados"], "generados": len(s["ids"]) - s["prompt"], "activa": s["activa"]}

    def memoria(self) -> dict:
        """Bytes por sección. Los pesos no cambian: se recalcula como mucho cada 30 s (la visión a demanda sí entra y sale)."""
        if self._memoria is None or time.time() - self._memoria_t > 30:
            self._memoria, self._memoria_t = self._medir_pesos(), time.time()
        r = dict(self._memoria)
        d = self.decoder
        kv = self.kv()
        prefijo = sum(s.bytes() for s in getattr(getattr(d, "_prefijo", None), "_slots", []) if hasattr(s, "bytes"))
        r["kv_mb"], r["prefijo_ram_mb"] = kv["reservado_mb"], round(prefijo / MB, 1)
        if torch.cuda.is_initialized():
            asignada, reservada = torch.cuda.memory_allocated() / MB, torch.cuda.memory_reserved() / MB
            r["torch_mb"] = {"asignada": round(asignada, 1), "reservada": round(reservada, 1),
                             "trabajo": round(max(asignada - r["vram_mb"] - r["kv_mb"], 0.0), 1),
                             "cache": round(max(reservada - asignada, 0.0), 1)}
        return r

    def _medir_pesos(self) -> dict:
        vistos, grupos, capas = set(), {}, {}
        raices = [("", self.modelo)]
        if getattr(self.decoder, "mtp", None) is not None:
            raices.append(("mtp.", self.decoder.mtp))
        for prefijo, raiz in raices:
            for nombre, t in list(raiz.named_parameters()) + list(raiz.named_buffers()):
                try:
                    clave = t.untyped_storage().data_ptr()
                except Exception:
                    continue
                if not t.numel() or t.device.type == "meta" or clave in vistos:
                    continue
                vistos.add(clave)
                donde, b = ("vram" if t.is_cuda else "ram"), t.untyped_storage().nbytes()      # todo el bloque: Muse une varias proyecciones en uno
                n, indice, parte = prefijo + nombre, None, "otros"
                if prefijo:
                    parte = "mtp"
                elif self.ruta_capas and n.startswith(self.ruta_capas + "."):
                    indice, _, resto = n[len(self.ruta_capas) + 1:].partition(".")
                    parte = "atención" if "attn" in resto.split(".")[0] else "mlp" if resto.startswith("mlp") else "normas"
                elif "vis" in n.split(".")[0] or ".vis" in n:
                    parte = "visión"
                elif "embed" in n:
                    parte = "embeddings"
                elif "lm_head" in n:
                    parte = "salida"
                g = grupos.setdefault(parte, {"vram": 0, "ram": 0})
                g[donde] += b
                if indice is not None:
                    c = capas.setdefault(int(indice), {"atención": 0, "mlp": 0, "normas": 0})
                    c[parte] += b
        filas = []
        tipos = getattr(_config_texto(self.modelo), "layer_types", None) or []
        for i, c in sorted(capas.items()):
            pesos = sum(m.in_features * m.out_features for m in self.capas[i].modules()
                        if hasattr(m, "in_features") and hasattr(m, "out_features"))
            total = sum(c.values())
            filas.append({"capa": i, "tipo": tipos[i] if i < len(tipos) else "", "atencion_mb": round(c["atención"] / MB, 2),
                          "mlp_mb": round(c["mlp"] / MB, 2), "normas_mb": round(c["normas"] / MB, 3),
                          "bits": round(8 * (c["atención"] + c["mlp"]) / pesos, 2) if pesos else None, "mb": round(total / MB, 2)})
        return {"grupos": [{"parte": k, "vram_mb": round(v["vram"] / MB, 1), "ram_mb": round(v["ram"] / MB, 1)}
                           for k, v in sorted(grupos.items(), key=lambda x: -x[1]["vram"] - x[1]["ram"])],
                "vram_mb": round(sum(v["vram"] for v in grupos.values()) / MB, 1),
                "ram_mb": round(sum(v["ram"] for v in grupos.values()) / MB, 1), "capas": filas}

    def secciones(self) -> List[float]:
        return [round(x, 2) for x in self._tiempos]

    def atencion(self) -> dict:
        return {"activa": self.con_atencion, "mirando": time.time() < self._atencion_hasta, "capa": self._mira_capa,
                "capas": self.capas_atencion(), "error": self.error_atencion, "momentos": list(self.momentos)}

    def estado(self, con_mapas: bool = False, desde: float = 0.0) -> dict:
        """desde: solo los momentos de atención posteriores a esa hora (los 60 juntos son 2 MB: pedirlos siempre frena al modelo)."""
        r = {"memoria": self.memoria(), "kv": self.kv(), "trozos": self.trozos(), "tiempos_capa_ms": self.secciones()}
        a = self.atencion()
        a["momentos"] = [m for m in a["momentos"] if m["t"] > desde] if con_mapas else []
        r["atencion"] = a
        return r
