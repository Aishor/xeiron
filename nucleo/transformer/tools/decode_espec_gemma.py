# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
decode_espec_gemma.py
===============================================================================
Decodificacion ESPECULATIVA de Gemma 4 con el borrador `-assistant` (MTP) de Google, apta para CUDA Graph.
El borrador no tiene cache propia: sus 4 capas hacen atencion cruzada a la KV del modelo grande (ultima capa deslizante + ultima global) y reciben, por cada
token a borrador, concat(embedding del ultimo token, estado oculto del modelo grande) -> pre_projection. Siempre consulta en la MISMA posicion (la del token
`z` aun no procesado) y encadena su propio estado (post_projection) entre pasos. Logits por centroides (top-32 de 2048 grupos de 128 tokens).
Ciclo (UN grafo por ciclo, una sincronizacion con la CPU por ciclo):
  1. K pasos del borrador desde (z, h) -> d1..dK
  2. verificacion: el modelo grande procesa [z, d1..dK] (T = K+1) con atencion causal por fila (atencion_multi.py) y escribe su KV
  3. aceptacion voraz: n = prefijo de coincidencias entre d_j y el argmax del modelo grande; se emiten tgt[0..n] (n+1 tokens), z' = tgt[n], h' = hidden[n]
  4. pos += n+1: deshacer los rechazados es solo avanzar menos (las caches usan la posicion como indice; ver cache_anillo.py: anillo con holgura K)
Salida identica a la del modelo grande salvo redondeo numerico del bloque T>1 (misma distribucion).
===============================================================================
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Optional

import torch

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from nucleo.transformer.Code_Triton.atencion_multi import atencion_multi
from nucleo.transformer.Code_Triton.gemma_fusion import rmsnorm_fusionado, rmsnorm_rope_fusionado
from nucleo.transformer.tools.cache_anillo import CapaAnillo, CapaGlobalPos
from nucleo.transformer.tools.decode_grafo_cuda import DecodificadorGrafo, probs_filtradas


_LINEALES_BORRADOR = ("pre_projection", "post_projection", "lm_head", "q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _cuantizar_borrador(a, bits: int, ruta: str, device) -> None:
    """Sustituye las lineales del borrador por LinearCliffordPolar de `bits` (forja XEIRON real: bloque 256, 8 anillos; impar = asimetrico)
    -> el GEMV INT8 de produccion. El borrador lee ~0,78 GB por token propuesto en bf16 (la lm_head de 262144x1024 son 0,54 GB).
    Resultado guardado en models-work/borradores/ (la forja tarda; el fichero se reutiliza mientras no cambien los pesos)."""
    from nucleo.transformer.tools.compiler import transmutar_capa_clifford_polar
    from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar
    cache = _ROOT / "models-work" / "borradores" / f"{Path(ruta).name}_{bits}b.pt"
    datos = torch.load(cache, map_location="cpu") if cache.exists() else {}
    nuevos = False
    for nombre, mod in list(a.named_modules()):
        if not isinstance(mod, torch.nn.Linear) or nombre.split(".")[-1] not in _LINEALES_BORRADOR:
            continue
        if nombre not in datos:
            r = transmutar_capa_clifford_polar(mod.weight.data.float(), bits=bits, block_size=256, layer_name=nombre,
                                               sub_blocks=8, asym=bool(bits % 2))
            datos[nombre] = {k: r[k] for k in ("packed_bytes", "centers", "gravity", "sub_scales", "tipo")}
            nuevos = True
        r = datos[nombre]
        q = LinearCliffordPolar(in_features=mod.in_features, out_features=mod.out_features, packed_bytes=r["packed_bytes"].to(device),
                                centers=r["centers"].to(device), gravity=r["gravity"].to(device), sub_scales=r["sub_scales"].to(device),
                                block_size=256, bits=bits, quant_fmt=r["tipo"]).to(device)
        padre = a.get_submodule(nombre.rsplit(".", 1)[0]) if "." in nombre else a
        setattr(padre, nombre.rsplit(".", 1)[-1], q)
    if nuevos:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(datos, cache)
    a.model.embed_tokens.weight.data = torch.empty(0, device=device, dtype=torch.bfloat16)   # solo la usaba la lm_head atada (entrada = inputs_embeds)
    torch.cuda.empty_cache()


class BorradorGemma:
    def __init__(self, ruta: str, device: str = "cuda", bits: int = 0):
        """bits = 0: borrador en bf16; 4-6: lineales cuantizadas con XEIRON (ver _cuantizar_borrador)."""
        from transformers import Gemma4UnifiedAssistantForCausalLM
        a = Gemma4UnifiedAssistantForCausalLM.from_pretrained(ruta, dtype=torch.bfloat16).to(device).eval()
        if bits:
            _cuantizar_borrador(a, bits, ruta, device)
        self.a = a
        cfg = a.config.get_text_config()
        self.tipos = list(cfg.layer_types)
        self.capas = a.model.layers
        self.rot = a.model.rotary_emb
        self.norma = a.model.norm
        self.me = a.masked_embedding              # None en el 12B (use_ordered_embeddings=False): logits sobre el vocabulario completo
        self.lm = a.lm_head.weight if isinstance(a.lm_head, torch.nn.Linear) else None
        if self.me is not None:
            self.top_k = a.config.centroid_intermediate_top_k
            self.nc = a.config.num_centroids
            self.orden = self.me.token_ordering.view(self.nc, -1)
        self.kv: dict = {}                      # tipo -> (keys, values, anillo, ventana); lo fija el motor

    @torch.no_grad()
    def paso(self, e: torch.Tensor, h: torch.Tensor, p32: torch.Tensor, p64: torch.Tensor):
        """e: embedding del ultimo token [1,1,Hb]; h: estado oculto del modelo grande [1,1,Hb]; p32/p64: posicion de la consulta (tensor [1])."""
        a = self.a
        x = a.pre_projection(torch.cat([e, h], -1))
        pid = p64.view(1, 1)
        pe = {t: self.rot(x, pid, t) for t in set(self.tipos)}
        for i, capa in enumerate(self.capas):
            t = self.tipos[i]
            k, v, anillo, ventana = self.kv[t]
            at = capa.self_attn
            res = x
            q = at.q_proj(capa.input_layernorm(x)).view(1, 1, -1, at.head_dim)
            cos, sin = pe[t]
            q = rmsnorm_rope_fusionado(q, at.q_norm.weight, at.q_norm.eps, cos, sin)          # [1,Hq,1,D]
            o = atencion_multi(q[0].transpose(0, 1), k, v, p32, at.scaling, ring=anillo, ventana=ventana, ult_off=-1)
            o = at.o_proj(o.reshape(1, 1, -1))
            n = capa.post_attention_layernorm
            x = rmsnorm_fusionado(o, n.weight, n.eps, residual=res)
            res = x
            m = capa.mlp(capa.pre_feedforward_layernorm(x))
            n = capa.post_feedforward_layernorm
            x = rmsnorm_fusionado(m, n.weight, n.eps, residual=res, escalar=capa.layer_scalar)
        x = self.norma(x)                                                                    # [1,1,Hd]
        if self.lm is None:
            tok = a.lm_head(x).view(-1).argmax().view(1)                                     # lm_head cuantizada
        elif self.me is None:
            tok = (self.lm @ x.view(-1)).argmax().view(1)
        else:
            top = self.me.centroids(x).topk(self.top_k, -1).indices.view(-1)                 # [top_k]
            cand = self.orden[top].reshape(-1)                                               # [top_k * V/nc]
            tok = cand[(self.lm[cand] @ x.view(-1)).argmax()].view(1)
        return tok, a.post_projection(x)


class DecodificadorEspecGemma(DecodificadorGrafo):
    def __init__(self, modelo, ruta_borrador: str, max_len: int = 4096, n_borradores: int = 3, device: str = "cuda", bits_borrador: int = 4):
        self.K = n_borradores
        ventana = modelo.config.get_text_config().sliding_window
        previo = os.environ.get("XEIRON_ANILLO_TAM")
        os.environ["XEIRON_ANILLO_TAM"] = str(ventana + self.K)       # holgura = K huecos extra (ver atencion_multi.py)
        try:
            super().__init__(modelo, max_len=max_len, device=device)
        finally:
            if previo is None:
                os.environ.pop("XEIRON_ANILLO_TAM", None)
            else:
                os.environ["XEIRON_ANILLO_TAM"] = previo
        if not any(isinstance(c, CapaAnillo) for c in self.cache.layers):
            raise RuntimeError("DecodificadorEspecGemma requiere la fusion de Gemma 4 (cache en anillo)")
        from transformers.cache_utils import StaticLayer
        for i, c in enumerate(self.cache.layers):
            if not getattr(c, "is_sliding", False):
                self.cache.layers[i] = CapaGlobalPos(max_cache_len=max_len)
        for c in self.cache.layers:
            c.pos_ext = self.pos
        self.borr = BorradorGemma(ruta_borrador, device, bits=bits_borrador)
        self.z = torch.zeros(1, dtype=torch.long, device=self.dev)
        hb = modelo.config.get_text_config().hidden_size
        self.h = torch.zeros(1, 1, hb, dtype=torch.bfloat16, device=self.dev)
        self.res = torch.zeros(self.K + 2, dtype=torch.long, device=self.dev)
        self.grafo_m: Optional[torch.cuda.CUDAGraph] = None      # grafo de MUESTREO (el voraz es self.grafo); se recaptura si cambian los parametros
        self.clave_m = None
        self.ciclos = 0
        self.emitidos = 0
        # Estado oculto final (salida de la norma final = hidden_states[-1] de HF, comprobado igual bit a bit) por un gancho: pedir
        # output_hidden_states=True devolvia los 49 estados de TODO el prompt (16K tokens = ~6 GB: el prefill desbordaba la VRAM).
        norma = next(mod for nombre, mod in modelo.named_modules() if nombre.endswith("language_model.norm"))
        self._oculto = {}
        norma.register_forward_hook(lambda mod, a, o: self._oculto.__setitem__("h", o))

    @property
    def stats(self) -> dict:
        return {"emitidos": self.emitidos, "ciclos": self.ciclos}      # misma interfaz que DecodificadorMTP (tok/ciclo en el chat)

    @property
    def ks(self) -> tuple:
        return (self.K,)                       # misma interfaz que DecodificadorMTP (comando /mtp del chat)

    def set_borradores(self, k) -> None:
        if k != self.K:
            raise ValueError(f"Gemma: K fijo = {self.K} (el grafo se captura para ese K; arranca con --mtp-k para cambiarlo)")

    def _verif(self, v: bool) -> None:
        for c in self.cache.layers:
            c.verificando = v

    @torch.no_grad()
    def _prefill_h(self, ids: torch.Tensor):
        self._verif(False)
        self.cache.reset()
        n = ids.shape[1]
        out = self.m(input_ids=ids.to(self.dev), past_key_values=self.cache, cache_position=torch.arange(n, device=self.dev),
                     use_cache=True, logits_to_keep=1)
        return out.logits[:, -1, :], self._oculto.pop("h")[:, -1:]

    def _enlazar_kv(self) -> None:
        capas = self.cache.layers
        ult_d = max(i for i, c in enumerate(capas) if getattr(c, "anillo", False))
        ult_g = max(i for i, c in enumerate(capas) if not getattr(c, "is_sliding", False))
        d, g = capas[ult_d], capas[ult_g]
        self.borr.kv = {"sliding_attention": (d.keys, d.values, True, d.ventana),
                        "full_attention": (g.keys, g.values, False, 0)}

    def _ciclo(self, muestreo=None) -> None:
        K, T = self.K, self.K + 1
        p32 = self.pos.to(torch.int32)
        tk, hh, ds = self.z, self.h, []
        for _ in range(K):
            tk, hh = self.borr.paso(self.emb(tk.view(1, 1)), hh, p32, self.pos)
            ds.append(tk)
        toks = torch.cat([self.z] + ds)
        cp = self.pos + torch.arange(T, device=self.dev)
        # position_ids EXPLICITOS: HF los deriva de get_seq_length() de la cache, que aqui no avanza (la posicion la lleva `pos`)
        out = self.m(input_ids=toks.view(1, T), past_key_values=self.cache, cache_position=cp, position_ids=cp.unsqueeze(0),
                     use_cache=True, logits_to_keep=T)
        d = torch.cat(ds)
        H = self._oculto.pop("h")[0]
        if muestreo is None:
            tgt = out.logits[0].argmax(-1)
            n_acc = (d == tgt[:K]).to(torch.long).cumprod(0).sum().view(1)
            salida = tgt
            z_nuevo = torch.gather(tgt, 0, n_acc)
        else:
            # Muestreo exacto con borrador determinista (distribucion q = one-hot): se acepta d_j con probabilidad p_j(d_j); al rechazar se muestrea del
            # residuo (p con d_j anulado, renormalizado); si se aceptan los K, el token extra sale de p_K. Conserva la distribucion del modelo grande.
            temp, top_p, top_k = muestreo
            P = probs_filtradas(out.logits[0].float(), temp, top_p, top_k)                  # [T, V]
            u = torch.rand(K, device=self.dev)
            pd = P[:K].gather(1, d.view(K, 1)).view(K)
            n_acc = (u < pd).to(torch.long).cumprod(0).sum().view(1)
            fila = P.index_select(0, n_acc)[0]
            excluir = torch.cat([d, d[-1:]]).index_select(0, n_acc)                           # solo cuenta si n_acc < K
            fila = fila.masked_fill((torch.arange(fila.shape[0], device=self.dev) == excluir) & (n_acc < K), 0.0)
            ruido = torch.empty_like(fila).exponential_()
            z_nuevo = (fila / ruido).argmax().view(1)                                         # muestreo por exponenciales (apto para el grafo)
            salida = torch.cat([d, d[:1]]).scatter(0, n_acc, z_nuevo)
        self.z.copy_(z_nuevo)
        self.h.copy_(H.index_select(0, n_acc).view(1, 1, -1))
        self.res[:T].copy_(salida)
        self.res[T:T + 1].copy_(n_acc)
        self.pos.add_(n_acc + 1)

    def _capturar_ciclo(self, muestreo=None) -> torch.cuda.CUDAGraph:
        self._verif(True)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._ciclo(muestreo)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._ciclo(muestreo)
        return g

    @torch.no_grad()
    def generar(self, input_ids: torch.Tensor, max_new_tokens: int, eos_token_id=None, temperature: float = 0.0,
                top_p: float = 1.0, top_k: int = 0, on_token=None, **kw) -> torch.Tensor:
        n = input_ids.shape[1]
        if n + max_new_tokens + 2 * self.K + 4 > self.max_len:
            raise ValueError(f"prompt ({n}) + max_new_tokens ({max_new_tokens}) + holgura > max_len ({self.max_len})")
        eos = set([eos_token_id] if isinstance(eos_token_id, int) else (eos_token_id or []))
        muestreo = (float(temperature), float(top_p), int(top_k)) if temperature > 0 else None
        lg, h = self._prefill_h(input_ids)
        self._enlazar_kv()
        recapturar = (muestreo is None and self.grafo is None) or (muestreo is not None and self.clave_m != muestreo)
        if recapturar:
            self.z.copy_(lg.argmax(-1)); self.h.copy_(h); self.pos.fill_(n)
            g = self._capturar_ciclo(muestreo)
            if muestreo is None:
                self.grafo = g
            else:
                self.grafo_m, self.clave_m = g, muestreo
            lg, h = self._prefill_h(input_ids)
            self._enlazar_kv()
        grafo = self.grafo if muestreo is None else self.grafo_m
        z0 = lg.argmax(-1) if muestreo is None else self._muestrear(lg, *muestreo).view(1)
        self.z.copy_(z0); self.h.copy_(h); self.pos.fill_(n)
        gen = [int(z0)]
        if on_token:
            on_token(gen[0])
        T = self.K + 1
        while len(gen) < max_new_tokens and gen[-1] not in eos:
            grafo.replay()
            r = self.res.tolist()
            nuevos = r[:r[T] + 1]
            self.ciclos += 1
            self.emitidos += len(nuevos)
            for t in nuevos:
                gen.append(t)
                if on_token:
                    on_token(t)
                if t in eos or len(gen) >= max_new_tokens:
                    break
        return torch.tensor(gen, device=self.dev)
