# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
decode_dflash_muse.py
===============================================================================
Decodificacion especulativa de Muse-Glimmer con el borrador DFlash-2 (5 capas, difusion por bloques de 16) en .xeiron. Dos CUDA Graphs por ronda:
  1. borrador: incorpora a su cache los estados de las 16 posiciones de la ronda anterior y propone 15 tokens de una pasada;
  2. verificacion: el modelo grande procesa [ancla, d1..d(T-1)] (T = 16, 8 o 4) y se aceptan los que coinciden con su propia eleccion.
Los rechazados no se deshacen: la posicion avanza menos y se sobrescriben (cache_anillo.py: anillo con holgura; el borrador guarda la posicion de
cada hueco). Un borrador malo solo baja la velocidad: cada token lo decide el modelo grande, igual que sin borrador salvo el redondeo de
procesar T filas a la vez. Con temperatura: aceptacion exacta con probabilidad p(d) y remuestreo del residuo.
Arquitectura del borrador adaptada de z-lab/dflash (MIT, (c) 2026 Z Lab).
===============================================================================
"""
from __future__ import annotations

import json
import os
from collections import deque
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from nucleo.transformer.tools.arbol_aceptar import caminar, caminar_temperatura, compactar
from nucleo.transformer.tools.cache_anillo import CapaAnillo, CapaGlobalPos
from nucleo.transformer.tools.cache_kv_cuant import CapaGlobalPosCuant
from nucleo.transformer.tools.control_borrador import ControlBorrador
from nucleo.transformer.tools.decode_grafo_cuda import DecodificadorGrafo, probs_filtradas
from nucleo.transformer.tools.repeticion import BuscadorRepeticion

BF = torch.bfloat16
BLOQUE = 16


def _rms(x, w, eps=1e-5):
    y = x.float()
    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def _girar(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


class BorradorDFlash:
    """Borrador con las lineales comprimidas (GEMV int8 de produccion); solo los dos diccionarios del selector se expanden a bf16 (~207 MB)."""

    def __init__(self, ruta: str, emb: torch.Tensor, lm_head, dev):
        from nucleo.common.reader import XeironReader
        from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar, _rotar_hadamard
        r = XeironReader(str(ruta), verify_sha256=False)
        # el borrador va en su fichero o dentro del .xeiron del modelo (claves "dflash.*", integrar_mtp_xeiron.py --tipo dflash)
        dentro = (r.cuantizacion or {}).get("dflash_integrada")
        pre = "dflash." if dentro else ""
        c = dentro["config"] if dentro else r.config_embebida
        c = c() if callable(c) else c
        c = json.loads(c) if isinstance(c, (str, bytes)) else c
        c = c.get("config.json", c) if isinstance(c, dict) else c
        c = json.loads(c) if isinstance(c, (str, bytes)) else c
        d = c["dflash_config"]
        self.w, self.lin = {}, {}
        for k in r.keys():
            if not k.startswith(pre):
                continue
            n, e = k[len(pre):], r.get_entry(k)
            if not str(e.quant_fmt).startswith("clifford_polar"):
                self.w[n] = r.load_tensor_raw(k, device=str(dev)).to(device=dev, dtype=BF)
                continue
            t = r.load_clifford_tensors(k, device=str(dev))
            capa = LinearCliffordPolar(in_features=e.shape[1], out_features=e.shape[0], packed_bytes=t["packed_bytes"], centers=t["centers"],
                                       gravity=t["gravity"], r_packed=t.get("r_packed"), sub_scales=t.get("sub_scales"), tabla_enr=t.get("tabla_enr"), block_size=e.block_size,
                                       pad_len=e.pad_len, bits=e.bits, quant_fmt=str(e.quant_fmt), hadamard_group=getattr(e, "hadamard_group", 0) or 0).to(dev)
            if n.endswith("codebook"):
                m = capa.reconstruir_peso().clone()
                if capa.hadamard_group:
                    for a in range(0, m.shape[0], 16384):
                        m[a:a + 16384] = _rotar_hadamard(m[a:a + 16384].float(), capa.hadamard_group).to(BF)
                self.w[n] = m
            else:
                self.lin[n[:-len(".weight")]] = capa
        from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import registrar_capas
        registrar_capas(self.lin.values())
        self.dev, self.lm, self.mascara = dev, lm_head, emb[d["mask_token_id"]].to(dev, BF).view(1, -1)
        self.ids, self.L, self.hd = d["target_layer_ids"], c["num_hidden_layers"], c["head_dim"]
        self.H, self.Hkv, self.V = c["num_attention_heads"], c["num_key_value_heads"], c["sliding_window"]
        self.topk, self.gs = d["selector_top_k"], d["conv_group_size"]
        self.mult, self.tope = float(d.get("output_multiplier", 1.0)), d.get("final_logit_softcapping")
        assert d["block_size"] == BLOQUE
        self.arbol = False                                  # XEIRON_DFLASH_ARBOL: proponer() devuelve un arbol (buffers tok, prof, padre, anc)
        self.R = self.V + 2 * BLOQUE
        self.inv = 1.0 / (c["rope_parameters"]["rope_theta"] ** (torch.arange(0, self.hd, 2, device=dev).float() / self.hd))
        self.k = torch.zeros(self.L, self.Hkv, self.R, self.hd, dtype=BF, device=dev)
        self.v = torch.zeros_like(self.k)
        self.pos = torch.full((self.R,), -1, dtype=torch.long, device=dev)            # posicion que guarda cada hueco (-1: vacio)
        self.rel = torch.arange(BLOQUE, device=dev)

    def pesos(self) -> list:
        """Tensores constantes del borrador; su VRAM se presta a la vision mientras codifica (prestamo_vram.py)."""
        return [*self.w.values(), *(b for capa in self.lin.values() for b in capa.buffers())]

    def _rope(self, x, p):
        f = p.float()[:, None] * self.inv
        e = torch.cat((f, f), -1)
        return x * e.cos().to(x.dtype) + _girar(x) * e.sin().to(x.dtype)

    def _conv(self, h, din, base):
        T, D = h.shape
        b = h.view(T, D // self.gs, self.gs)
        o = 0
        for j in range(base.shape[0]):
            v = b if j == 0 else F.pad(b[:-j], (0, 0, 0, 0, j, 0))
            o = o + (base[j].view(1, -1, self.gs) + din[:, j, :, None]) * v
        return o.reshape(T, D)

    def _kv(self, i, z, p):
        P = f"layers.{i}.self_attn."
        n = z.shape[0]
        k = _rms(self.lin[P + "k_proj"](z).view(n, self.Hkv, self.hd), self.w[P + "k_norm.weight"]).transpose(0, 1)
        return self._rope(k, p), self.lin[P + "v_proj"](z).view(n, self.Hkv, self.hd).transpose(0, 1)

    @torch.no_grad()
    def ingerir(self, f: torch.Tensor, ini: int) -> None:
        """Prefill: estados [n, 5*D] de las posiciones ini..ini+n-1, de 64 en 64 filas (el tope del GEMV por bloques)."""
        n = f.shape[0]
        for a in range(max(0, n - self.V), n, 64):
            z = f[a:a + 64]
            p = torch.arange(ini + a, ini + a + z.shape[0], device=self.dev)
            c = _rms(self.lin["fc"](z), self.w["hidden_norm.weight"])
            s = p % self.R
            for i in range(self.L):
                k, v = self._kv(i, c, p)
                self.k[i].index_copy_(1, s, k)
                self.v[i].index_copy_(1, s, v)
            self.pos.index_copy_(0, s, p)

    def leer(self, f, f0):
        """Dentro del grafo: incorpora 16 estados de las posiciones f0..f0+15 sin proponer nada (rondas de copia)."""
        c = _rms(self.lin["fc"](f), self.w["hidden_norm.weight"])
        pc = f0 + self.rel
        s = pc % self.R
        for i in range(self.L):
            k, v = self._kv(i, c, pc)
            self.k[i].index_copy_(1, s, k)
            self.v[i].index_copy_(1, s, v)
        self.pos.index_copy_(0, s, pc)

    def olvidar_desde(self, p: int) -> None:
        self.pos.masked_fill_(self.pos >= p, -1)

    def proponer(self, f, f0, ancla_emb, ancla, p0, n=BLOQUE - 1):
        """Dentro del grafo. f [16, 5*D] con posiciones f0..f0+15 (las rechazadas quedan enmascaradas: posicion >= p0); ancla en p0; n = propuestas que se van a comprobar (solo esas pasan por lm_head). -> [n] tokens"""
        w, lin, B = self.w, self.lin, BLOQUE
        c = _rms(lin["fc"](f), w["hidden_norm.weight"])
        pc, p = f0 + self.rel, p0 + self.rel
        s = pc % self.R
        self.pos.index_copy_(0, s, pc)
        ok = (self.pos >= 0) & (self.pos < p0)
        masc = torch.cat((ok[None] & ((p[:, None] - self.pos[None]) < self.V), torch.ones(B, B, dtype=torch.bool, device=self.dev)), 1)[None, None]
        h = torch.cat((ancla_emb.view(1, -1), self.mascara.expand(B - 1, -1)))
        pp = torch.cat((pc, p))
        for i in range(self.L):
            P = f"layers.{i}."
            r = h
            x = _rms(h, w[P + "input_layernorm.weight"])
            din = lin[P + "attention_conv.kernel_projection"](x).view(B, 2, 2, -1)
            x = self._conv(x, din[:, 0], w[P + "attention_conv.base_kernel"][0])
            k, v = self._kv(i, torch.cat((c, x)), pp)                       # una sola lectura de k_proj y v_proj para contexto y bloque
            self.k[i].index_copy_(1, s, k[:, :B])
            self.v[i].index_copy_(1, s, v[:, :B])
            q = _rms(lin[P + "self_attn.q_proj"](x).view(B, self.H, self.hd), w[P + "self_attn.q_norm.weight"]).transpose(0, 1)
            o = F.scaled_dot_product_attention(self._rope(q, p)[None], torch.cat((self.k[i], k[:, B:]), 1)[None], torch.cat((self.v[i], v[:, B:]), 1)[None],
                                               attn_mask=masc, enable_gqa=True)
            x = lin[P + "self_attn.o_proj"](o[0].transpose(0, 1).reshape(B, -1))
            h = r + self._conv(x, din[:, 1], w[P + "attention_conv.base_kernel"][1])
            r = h
            x = _rms(h, w[P + "post_attention_layernorm.weight"])
            din = lin[P + "mlp_conv.kernel_projection"](x).view(B, 2, 2, -1)
            x = self._conv(x, din[:, 0], w[P + "mlp_conv.base_kernel"][0])
            x = lin[P + "mlp.down_proj"](F.silu(lin[P + "mlp.gate_proj"](x)) * lin[P + "mlp.up_proj"](x))
            h = r + self._conv(x, din[:, 1], w[P + "mlp_conv.base_kernel"][1])
        h = _rms(h, w["norm.weight"])[1:n + 1]
        lg = self.lm(h).float() * self.mult
        if self.tope:
            lg = torch.tanh(lg / self.tope) * self.tope
        u, cand = lg.topk(self.topk, -1)
        z = lin["candidate_selector.hidden_projection"](h).float()
        if self.arbol:
            from nucleo.transformer.Code_Cpp import arbol
            tok, prof, padre, anc = arbol.construir(u, cand, z, w["candidate_selector.predecessor_codebook"],
                                                    w["candidate_selector.successor_codebook"], ancla, n + 1)
            self.tok[:n + 1].copy_(tok)
            self.prof[:n + 1].copy_(prof)
            self.padre[:n + 1].copy_(padre)
            self.anc[:n + 1].copy_(anc)
            return tok[1:].to(torch.long)
        suc = w["candidate_selector.successor_codebook"][cand].float()                       # [15, topk, rango]
        pre, ant, camino = w["candidate_selector.predecessor_codebook"], ancla.view(1), []
        for j in range(n):
            a = pre.index_select(0, ant)[0].float() * z[j]
            ant = cand[j].index_select(0, (u[j] + suc[j] @ a).argmax().view(1))
            camino.append(ant)
        return torch.cat(camino)


def kv_por_defecto(cfg, device="cuda") -> str:
    """enr5 (5,25 bits, Code_Cpp/kv_enr.py) si la tarjeta y el modelo lo admiten; si no, bf16. XEIRON_KV_DTYPE manda sobre esto."""
    apta = torch.device(device).type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    return "enr5" if apta and cfg.head_dim == 128 and cfg.num_attention_heads == 16 * cfg.num_key_value_heads else "bf16"


class DecodificadorDFlashMuse(DecodificadorGrafo):
    TAMS = (16, 8, 4)
    T = BLOQUE              # la cola de inferencia reserva T + 1 posiciones libres

    def __init__(self, modelo, ruta_borrador: str, max_len: int = 4096, device: str = "cuda", tams=None):
        antes = os.environ.get("XEIRON_KV_DTYPE")
        kv = (antes or kv_por_defecto(modelo.config.get_text_config(), device)).lower()      # cache KV de las 13 capas globales; las de ventana siguen en bf16
        if kv not in ("bf16", "int8", "k8v4", "int4", "enr4", "enr5"):
            raise RuntimeError(f"DFlash con Muse: XEIRON_KV_DTYPE={kv} no vale (bf16, int8, k8v4, int4, enr4 o enr5)")
        previo = os.environ.get("XEIRON_ANILLO_TAM")
        os.environ["XEIRON_ANILLO_TAM"] = str(modelo.config.get_text_config().sliding_window + BLOQUE)
        os.environ["XEIRON_KV_DTYPE"] = kv                                 # lo lee el decodificador base
        try:
            super().__init__(modelo, max_len=max_len, device=device)
        finally:
            os.environ.pop("XEIRON_ANILLO_TAM", None)
            os.environ.pop("XEIRON_KV_DTYPE", None)
            if antes is not None:
                os.environ["XEIRON_KV_DTYPE"] = antes
            if previo is not None:
                os.environ["XEIRON_ANILLO_TAM"] = previo
        if not self._sin_mascara_muse:
            raise RuntimeError("DecodificadorDFlashMuse requiere la fusion de Muse-Glimmer")
        self._muse_cubos = ()                       # el prefill con grafo no deja leer los estados intermedios que necesita el borrador
        for i, c in enumerate(self.cache.layers):
            if not isinstance(c, CapaAnillo) and not kv.startswith("enr"):          # la de enrejado ya sabe escribir en la posicion del borrador
                self.cache.layers[i] = CapaGlobalPos(max_cache_len=max_len) if kv == "bf16" else CapaGlobalPosCuant(max_cache_len=max_len, modo=kv)
            self.cache.layers[i].pos_ext = self.pos
        self.tams = tuple(tams or self.TAMS)
        base = modelo.model.language_model if hasattr(modelo.model, "language_model") else modelo.model
        D = self.emb.weight.shape[1]
        self.borr = BorradorDFlash(ruta_borrador, self.emb.weight, modelo.lm_head, self.dev)
        # el decodificador base mira la VRAM libre ANTES de cargar el borrador: se repite aqui su modo de poca memoria
        if self.dev.type == "cuda" and torch.cuda.mem_get_info(self.dev)[0] < int(float(os.environ.get("XEIRON_DFLASH_VRAM_HOLGADA_GB", "4")) * 2**30):
            self.trozo = min(self.trozo, int(os.environ.get("XEIRON_TROZO_PREFILL", "512")))
            if "XEIRON_GEMM_INT8_MIN_T" not in os.environ:
                from nucleo.transformer.Code_Triton import dequantizer as _dq
                _dq._GEMM_INT8_MIN_T = 0          # tampoco los prompts cortos por la ruta bf16 (507 MiB)
        self.F = torch.zeros(BLOQUE, len(self.borr.ids) * D, dtype=BF, device=self.dev)      # estados de la ultima ronda
        self.f0 = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.ancla = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.ancla_emb = torch.zeros(1, D, dtype=BF, device=self.dev)
        self.ent = torch.zeros(1, BLOQUE, D, dtype=BF, device=self.dev)
        self.prop = torch.zeros(BLOQUE - 1, dtype=torch.long, device=self.dev)
        self._est, self._modo = {}, None
        # arbol de candidatos: las filas de la verificacion son nodos; en cadena prof[t]=t y anc[t]=(2<<t)-1
        self.arbol = os.environ.get("XEIRON_DFLASH_ARBOL", "1") != "0"    # XEIRON_DFLASH_ARBOL=0: cadena
        if self.arbol:
            b = self.borr
            b.arbol = True
            b.tok, b.prof, b.padre, b.anc = (torch.zeros(BLOQUE, dtype=torch.int32, device=self.dev) for _ in range(4))
            self._en_cadena()
            for c in self.cache.layers:
                c.anc, c.prof = b.anc, b.prof
        ult = self.borr.ids[-1]
        for i in self.borr.ids:
            base.layers[i].register_forward_hook(lambda _m, _a, y, i=i: self._gancho(i, y, i == ult))
        if self._prefijo is not None:              # la cache del borrador viaja con las copias del prefijo
            self._prefijo.anillos += [SimpleNamespace(keys=self.borr.k, values=self.borr.v), SimpleNamespace(keys=self.borr.pos, values=self.borr.pos)]
        self.g_borr, self.g_ver, self.sal = {}, {}, {}
        self.rondas = self.emitidos = self.sueltos = 0
        self.control = ControlBorrador() if os.environ.get("XEIRON_DFLASH_PAUSA", "0") == "1" else None
        self.uso = {t: 0 for t in self.tams}
        self.copiar = os.environ.get("XEIRON_REPETICION", "1") == "1"     # prompt lookup: rondas que copian de la conversacion (repeticion.py)
        self.copias = self.copiados = 0             # rondas de copia y tokens que confirmaron

    def _en_cadena(self):
        """Buffers del arbol en forma de cadena (rondas de copia, pausa y captura): la verificacion de siempre."""
        t = torch.arange(BLOQUE, dtype=torch.int32, device=self.dev)
        self.borr.prof.copy_(t)
        self.borr.padre.copy_(t - 1)
        self.borr.anc.copy_((2 << t) - 1)

    # ---- estados intermedios del modelo grande ----
    def _gancho(self, i, y, ultimo):
        if self._modo is None:
            return
        self._est[i] = (y[0] if isinstance(y, tuple) else y)[0]
        if not ultimo:
            return
        f = torch.cat([self._est[j] for j in self.borr.ids], -1) if self._modo == "verificar" else None
        if f is not None:
            self.F[:f.shape[0]].copy_(f)
            self.f0.copy_(self.pos)
        else:
            T = self._est[i].shape[0]
            fin = int(self.cache.layers[0].cumulative_length)
            a = max(0, T - self.borr.V)
            for s in range(a, T, 64):
                z = torch.cat([self._est[j][s:s + 64] for j in self.borr.ids], -1)
                self.borr.ingerir(z, fin - T + s)
            m = min(BLOQUE, T)
            self.F[BLOQUE - m:].copy_(torch.cat([self._est[j][T - m:] for j in self.borr.ids], -1))
            self.f0.fill_(fin - BLOQUE)
        self._est.clear()

    def _verificando(self, v: bool) -> None:
        self._modo = "verificar" if v else "prefill"
        for c in self.cache.layers:
            c.verificando = v

    @property
    def stats(self) -> dict:
        return {"emitidos": self.emitidos, "ciclos": self.rondas, "aceptados": self.emitidos - self.rondas}      # claves que lee el panel

    # ---- grafos ----
    def _paso_borrador(self, T):
        self.prop[:T - 1].copy_(self.borr.proponer(self.F, self.f0, self.ancla_emb, self.ancla, self.pos, T - 1))

    def _paso_verificar(self, T):
        prof = self.borr.prof[:T] if self.arbol else torch.arange(T, device=self.dev)
        out = self.m(inputs_embeds=self.ent[:, :T], cache=self.cache, position_ids=(self.pos + prof).view(1, T),
                     attention_mask={"full_attention": None, "sliding_attention": None}, use_cache=True, logits_to_keep=T)
        return out.logits[0], out.logits[0].argmax(-1)

    def _grafo(self, fn):
        from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import invalidar_cache_x
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        invalidar_cache_x()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._pool):
            r = fn()
        invalidar_cache_x()
        return g, r

    def _capturar(self) -> None:
        from nucleo.transformer.Code_Cpp import gemv_int8_dispatch as gd
        self._pool = torch.cuda.graph_pool_handle()
        previo, gd.ANCHO = gd.ANCHO, os.environ.get("XEIRON_DFLASH_ANCHO", "1") == "1"
        try:
            for T in (*sorted(self.tams, reverse=True), *((1,) if self.control else ())):      # T = 1: paso suelto mientras el borrador esta en pausa
                self.g_ver[T], self.sal[T] = self._grafo(lambda T=T: self._paso_verificar(T))
            for T in sorted(self.tams, reverse=True):
                self.g_borr[T], _ = self._grafo(lambda T=T: self._paso_borrador(T))
            self.g_leer = self._grafo(lambda: self.borr.leer(self.F, self.f0))[0] if self.copiar else None
        finally:
            gd.ANCHO = previo
        if any(k[-1] == "tensor" for k in gd._GRIDS):
            self.COSTE, self.COSTE_COPIA = self.COSTE_TENSOR, self.COSTE_COPIA_TENSOR

    # ---- bucle ----
    def _embeber(self, ids):
        return self.emb(torch.tensor([ids], device=self.emb.weight.device))

    COSTE = {16: 37.2, 8: 29.3, 4: 25.8}       # ms por ronda (borrador + verificacion) medidos en la RTX 5070 Ti
    COSTE_TENSOR = {16: 31.3, 8: 27.2, 4: 25.8}      # lo mismo si las matrices van por tensor cores (A3-S con enrejado sin centro, 32K)

    COSTE_COPIA = {16: 37.4, 8: 24.6}          # ronda de copia: solo verificar
    COSTE_COPIA_TENSOR = {16: 25.7, 8: 21.7}
    COSTE_LEER = 2.0                           # lo que costara luego que el borrador lea los estados de esa ronda

    def _elegir_copia(self, busca):
        """(tokens copiados, longitud de la coincidencia) si se espera que rindan mas por ms que el borrador neuronal; si no, None."""
        d, largo = self._vista = busca.proponer(max(self.tams) - 1)
        if not d:
            return None
        T = max((t for t in self.tams if t in self.COSTE_COPIA), key=lambda t: busca.esperados(largo, t - 1) / (self.COSTE_COPIA[t] + self.COSTE_LEER))
        copia = busca.esperados(largo, T - 1) / (self.COSTE_COPIA[T] + self.COSTE_LEER)
        h = self._hist or [4]                   # sin rondas todavia: lo que suele aceptar
        borrador = max(sum(min(e, t) for e in h) / len(h) / self.COSTE.get(t, 37.2) for t in self.tams)
        return (d[:T - 1], largo) if copia > busca.MARGEN * borrador else None

    def _guardar_estados(self, pend, ini, p):
        """Antes de una ronda sin borrador: aparta las filas de F que el borrador aun no ha leido, que la verificacion va a pisar."""
        f0 = int(self.f0)
        if not pend:
            ini = f0
        pend.append(self.F[:p - f0].clone())
        if sum(len(x) for x in pend) > 2048:                 # solo ve los ultimos 2048 (cada fila son 5 estados de 6656: 136 MB como mucho)
            f = torch.cat(pend)
            pend[:], ini = [f[-2048:]], ini + len(f) - 2048
        return ini

    def _devolver_estados(self, pend, ini, p):
        """El borrador vuelve a trabajar: lee lo apartado y la ronda recibe en F las ultimas filas (las que sobren caen en p o despues: no se miran)."""
        f = torch.cat(pend)
        while len(f) > BLOQUE:
            if self.g_leer is None or len(f) > 40 * BLOQUE:  # sin grafo (borrador en pausa) o muy atrasado: de golpe
                self.borr.ingerir(f[:-BLOQUE], ini)
                f, ini = f[-BLOQUE:], p - BLOQUE
            else:
                self.F.copy_(f[:BLOQUE])
                self.f0.fill_(ini)
                self.g_leer.replay()
                f, ini = f[BLOQUE:], ini + BLOQUE
        self.F[:len(f)].copy_(f)
        self.f0.fill_(ini)
        pend.clear()

    def _elegir(self) -> int:
        """Filas a verificar: las que mas tokens por ms habrian dado en las ultimas rondas."""
        if len(self._hist) < 4:
            return max(self.tams)
        return max(self.tams, key=lambda T: sum(min(e, T) for e in self._hist) / self.COSTE.get(T, 37.2))

    @torch.no_grad()
    def generar(self, input_ids, max_new_tokens, eos_token_id=None, temperature=0.0, top_p=1.0, top_k=0, min_new_tokens=0,
                on_token=None, n_borradores=None, reutilizar=False):
        n = input_ids.shape[1]
        if n + max_new_tokens + BLOQUE > self.max_len:
            raise ValueError(f"prompt ({n}) + max_new_tokens ({max_new_tokens}) + {BLOQUE} > max_len ({self.max_len})")
        eos = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or [])

        def leer():
            self._verificando(False)
            if not reutilizar:
                self.borr.pos.fill_(-1)
            return self._prefill(input_ids, reutilizar)
        try:
            lg = leer()
            if not self.g_borr:
                self.pos.fill_(n)
                self._verificando(True)
                self._capturar()
                lg = leer()
            self.borr.olvidar_desde(n)
            self._verificando(True)
            z = int(self._muestrear(lg, temperature, top_p, top_k))
            gen, p = [z], n
            if on_token:
                on_token(z)
            self._hist = deque(maxlen=8)
            pend, ini = [], 0                       # estados que el borrador aun no ha leido (en pausa o en rondas de copia)
            busca = BuscadorRepeticion(input_ids.view(-1).tolist() + [z]) if self.copiar else None
            en_f0 = False                           # pausa: las filas de F ya estan en pend
            if self.control:
                self.control.reiniciar()
            while len(gen) < max_new_tokens and not (gen[-1] in eos and len(gen) > min_new_tokens):
                self.pos.fill_(p)
                if self.control and not self.control.usar_borrador():
                    if not en_f0:                   # filas aceptadas de la ultima ronda, antes de que el paso suelto pise F
                        ini, en_f0 = self._guardar_estados(pend, ini, p), True
                    if self.arbol:
                        self._en_cadena()
                    self.ent[:, :1].copy_(self._embeber([z]), non_blocking=True)
                    self.g_ver[1].replay()
                    pend.append(self.F[:1].clone())
                    lgs, arg = self.sal[1]
                    z = int(arg[0]) if temperature <= 0 else int(torch.multinomial(probs_filtradas(lgs, temperature, top_p, top_k)[0], 1))
                    self.control.anotar_token()
                    self.sueltos += 1
                    p += 1
                    gen.append(z)
                    if busca:
                        busca.anadir([z])
                    if on_token:
                        on_token(z)
                    continue
                copia = self._elegir_copia(busca) if busca else None
                if copia:
                    d, largo = copia
                    T = len(d) + 1
                    if not en_f0:
                        ini = self._guardar_estados(pend, ini, p)
                    self.prop[:T - 1].copy_(torch.tensor(d), non_blocking=True)
                    if self.arbol:
                        self._en_cadena()
                else:
                    if pend:
                        if not en_f0:               # lo que dejo en F la ultima ronda de copia
                            ini = self._guardar_estados(pend, ini, p)
                        self._devolver_estados(pend, ini, p)
                    T = self._elegir()
                    self.ancla.fill_(z)
                    self.ancla_emb.copy_(self.emb.weight[z:z + 1], non_blocking=True)
                    self.g_borr[T].replay()
                    d = self.prop[:T - 1].tolist()
                en_f0 = False
                self.ent[:, :T].copy_(self._embeber([z] + d), non_blocking=True)
                self.g_ver[T].replay()
                lgs, arg = self.sal[T]
                if self.arbol and not copia:
                    padre = self.borr.padre[:T].tolist()
                    toks = [z] + d
                    if temperature <= 0:
                        camino, z = caminar(arg, toks, padre)
                    else:
                        camino, z = caminar_temperatura(probs_filtradas(lgs, temperature, top_p, top_k), toks, padre)
                    k = len(camino) - 1
                    d = [toks[m] for m in camino[1:]]             # la rama aceptada, ya como cadena
                    if camino != list(range(k + 1)):
                        compactar(self.cache.layers, camino, p)
                        self.F[:k + 1] = self.F[torch.tensor(camino, device=self.dev)]
                elif temperature <= 0:
                    a = arg.tolist()
                    k = 0
                    while k < T - 1 and d[k] == a[k]:
                        k += 1
                    z = a[k]
                else:
                    P = probs_filtradas(lgs, temperature, top_p, top_k)
                    dt = self.prop[:T - 1]
                    acc = (torch.rand(T - 1, device=self.dev) < P[:T - 1].gather(1, dt[:, None])[:, 0]).long().cumprod(0)
                    k = int(acc.sum())
                    fila = P[k].clone()
                    if k < T - 1:
                        fila[d[k]] = 0.0
                    z = int(torch.multinomial(fila, 1))
                self.rondas += 1
                self.uso[T] += 1
                self.emitidos += k + 1
                e = min(2 * T, BLOQUE) if k + 1 >= T else k + 1   # ronda aceptada entera: no se sabe hasta donde habria llegado
                if copia:
                    busca.anotar(largo, k, T - 1)
                    self.copias += 1
                    self.copiados += k + 1
                else:
                    self._hist.append(e)
                    if busca:
                        busca.observar(*self._vista)
                if busca:
                    busca.anadir(d[:k] + [z])
                p += k + 1
                if self.control and not copia:
                    mejor = max(self.tams, key=lambda t: min(e, t) / self.COSTE.get(t, 37.2))     # se juzga al borrador, no la T elegida
                    self.control.anotar_ronda(mejor, min(e, mejor))
                for t in d[:k] + [z]:
                    gen.append(t)
                    if on_token:
                        on_token(t)
                    if (t in eos and len(gen) > min_new_tokens) or len(gen) >= max_new_tokens:
                        break
        finally:
            self._verificando(False)
            self._modo = None
        return torch.tensor(gen, device=self.dev)
