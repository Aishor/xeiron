# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
decode_grafo_cuda.py
===============================================================================
Decodificacion autoregresiva con el paso de 1 token capturado en un CUDA Graph.

Por que: en decode cada token lanza miles de operaciones pequenas (normas, RoPE,
Hadamard, lineales...). En CPUs lentas cada lanzamiento cuesta ~50 us, y medido en
Qwen3-4B el ~95% del tiempo por token era espera de CPU, no GPU. Capturando el
forward de 1 token una vez y relanzandolo con replay(), el coste de CPU por token
pasa a ser una sola llamada.

Uso:
    dec = DecodificadorGrafo(modelo, max_len=4096)
    ids_nuevos = dec.generar(input_ids, max_new_tokens=200, eos_token_id=...)
El prefill (prompt) va en modo normal (eager); solo el bucle de decode usa el grafo.
===============================================================================
"""
from __future__ import annotations

from typing import Callable, Iterable, Optional

import os
import torch
from transformers import StaticCache

# Vocabularios por debajo de esto se dejan en VRAM (coste despreciable); por encima, a RAM de CPU.
# Qwen3.8-27B: 248320 x 5120 x 2B (bf16) = 2.54GB, demasiado para "gratis" en un presupuesto de 16GB.
_VOCAB_CPU_UMBRAL = 100_000


class DecodificadorGrafo:
    def __init__(self, modelo, max_len: int = 4096, device: str = "cuda", embeddings_en_cpu: Optional[bool] = None,
                 kv4: bool = False, trozo_prefill: int = 2048):
        self.m = modelo
        self.max_len = max_len
        self.dev = torch.device(device)
        self.kv4 = kv4
        self.trozo = trozo_prefill
        self.cache = StaticCache(config=modelo.config, max_cache_len=max_len)
        # Las capas de ventana deslizante de HF (Gemma 4) llevan un contador en Python (cumulative_length_int) que la captura del grafo
        # congela: el decode daba basura (PPL 77.620 vs 32). Con la fusion de Gemma instalada se usa un ANILLO de `ventana` posiciones
        # (cache_anillo.py, la atencion de decode la hace gemma_fusion); sin ella, capas estaticas completas (la mascara aplica la ventana).
        from transformers.cache_utils import StaticLayer
        from nucleo.transformer.tools.cache_anillo import CapaAnillo
        try:
            from nucleo.transformer.Code_Triton.gemma_fusion import activa as _fusion_activa
            con_anillo_g = _fusion_activa()
        except Exception:
            con_anillo_g = False
        try:
            from nucleo.transformer.fusion_muse_glimmer import activa as _fusion_muse_activa
            con_anillo_m = _fusion_muse_activa()
        except Exception:
            con_anillo_m = False
        con_anillo = (con_anillo_g or con_anillo_m) and not os.environ.get("XEIRON_SIN_ANILLO")
        kv_dtype = os.environ.get("XEIRON_KV_DTYPE", "bf16").lower()
        kv_scope = os.environ.get("XEIRON_KV_SCOPE", "global").lower()
        usar_kv_cuant = con_anillo_m and kv_dtype in ("int8", "fp8", "int4", "k8v4")
        if usar_kv_cuant:
            from nucleo.transformer.tools.cache_kv_cuant import CapaAnilloCuant, StaticLayerCuant
        con_enr = con_anillo_m and kv_dtype in ("enr4", "enr5")
        if con_enr:
            from nucleo.transformer.Code_Cpp.kv_enr import CapaGlobalEnr, transformadas
            transf = transformadas(modelo.config.model_type, len(self.cache.layers))
        for i, capa in enumerate(self.cache.layers):
            if getattr(capa, "is_sliding", False):
                if con_anillo:
                    if usar_kv_cuant and kv_scope == "all":
                        self.cache.layers[i] = CapaAnilloCuant(capa.max_cache_len, largo_mascara=max_len, modo=kv_dtype, tam=int(os.environ.get("XEIRON_ANILLO_TAM", 0)))
                    else:
                        self.cache.layers[i] = CapaAnillo(capa.max_cache_len, largo_mascara=max_len, tam=int(os.environ.get("XEIRON_ANILLO_TAM", 0)))
                else:
                    self.cache.layers[i] = StaticLayer(max_cache_len=max_len)
            elif con_enr:
                self.cache.layers[i] = CapaGlobalEnr(max_cache_len=max_len, bits=int(kv_dtype[-1]), transf=transf.get(i))
            elif usar_kv_cuant:
                self.cache.layers[i] = StaticLayerCuant(max_cache_len=max_len, modo=kv_dtype)
        self.inp = torch.zeros(1, 1, dtype=torch.long, device=self.dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=self.dev)
        import sys as _sys
        if "nucleo.transformer.fusion_qwen3_5" in _sys.modules:
            # atencion split-KV: lee solo pos+1 huecos. Con kv4 se limpia, para no dejar la posicion de un decodificador anterior
            _sys.modules["nucleo.transformer.fusion_qwen3_5"].fijar_posicion(None if kv4 else self.pos)
        self._prefijo = None            # reutilizacion del prefijo del prompt (solo kv4; ver prefijo_cache.py)
        self.abortar = None             # threading.Event opcional: si se activa, el prefill por trozos se interrumpe
        if kv4:
            # Cache KV de atencion completa a 4 bits (kv4_modelo.py): la StaticCache de HF solo lleva los estados
            # de la atencion lineal; las posiciones se pasan explicitas (position_ids) y la mascara es nula.
            from nucleo.transformer.tools.kv4_modelo import Kv4Runtime
            self.rt = Kv4Runtime(modelo, max_len, device=device)
            self.rt.pos = self.pos                  # el kernel lee la posicion del token que se procesa
            self.rt.instalar(modelo)
            from nucleo.transformer.tools.prefijo_cache import PrefijoGDN
            cfg_t = modelo.config.get_text_config() if hasattr(modelo.config, "get_text_config") else modelo.config
            self._prefijo = PrefijoGDN(self.cache, cfg_t.layer_types, alinear=self.trozo if os.environ.get("XEIRON_PREFIJO_EXACTO", "1") == "1" else 0, kv=self.rt.cache)
        # Embeddings en RAM de CPU (vocabularios enormes: 2.5GB en Qwen3.8-27B): la busqueda de
        # una fila por token se hace en CPU y el grafo recibe el vector ya embebido.
        self.emb = modelo.get_input_embeddings()
        # Si embed_tokens y lm_head estan atados (tie_word_embeddings=true, p.ej. Qwen3-4B), es el
        # MISMO Parameter: moverlo a CPU tambien mueve lm_head, y el matmul final revienta (device
        # mismatch contra el hidden_state en GPU). Solo se ofrece el ahorro cuando estan separados.
        atados = modelo.get_output_embeddings() is self.emb or getattr(modelo.config, "tie_word_embeddings", False)
        if embeddings_en_cpu is None:
            embeddings_en_cpu = (not atados) and self.emb.weight.shape[0] > _VOCAB_CPU_UMBRAL
        elif embeddings_en_cpu and atados:
            raise ValueError("embeddings_en_cpu=True pero el modelo tiene tie_word_embeddings -- "
                             "movería tambien lm_head.weight a CPU, rompiendo el forward")
        if embeddings_en_cpu and self.emb.weight.device.type != "cpu":
            self.emb.weight.data = self.emb.weight.data.cpu()
            torch.cuda.empty_cache()
        self.emb_cpu = self.emb.weight.device.type == "cpu"
        if self.emb_cpu:
            self.inp_emb = torch.zeros(1, 1, self.emb.weight.shape[1], dtype=self.emb.weight.dtype, device=self.dev)
        self.grafo: Optional[torch.cuda.CUDAGraph] = None
        self.logits: Optional[torch.Tensor] = None
        self._sin_mascara_muse = (
            not kv4
            and getattr(modelo.config, "model_type", "") == "muse_glimmer"
            and con_anillo_m
        )
        if self._sin_mascara_muse and self.dev.type == "cuda":
            libre_vram, _ = torch.cuda.mem_get_info(self.dev)
            if libre_vram < int(2.5 * (1024 ** 3)):
                self.trozo = min(self.trozo, int(os.environ.get("XEIRON_TROZO_PREFILL", "512")))
                if "XEIRON_GEMM_INT8_MIN_T" not in os.environ:
                    from nucleo.transformer.Code_Triton import dequantizer as _dq
                    _dq._GEMM_INT8_MIN_T = 0          # poca VRAM: tampoco los prompts cortos por la ruta bf16 (507 MiB)
        self._sin_mascara_qwen3 = False
        _ft = _sys.modules.get("nucleo.transformer.fusion_qwen3_te")
        if (not kv4 and _ft is not None and bool(getattr(_ft, "_ORIG", None))
                and getattr(_ft, "_DEC", False) and getattr(_ft, "_ATTN", False)
                and getattr(modelo.config, "model_type", "") == "qwen3"
                and not any(getattr(c, "anillo", False) for c in self.cache.layers)):
            hd = getattr(modelo.config, "head_dim", None) or (modelo.config.hidden_size // modelo.config.num_attention_heads)
            if hd in (64, 128, 256, 512):
                self._sin_mascara_qwen3 = True
        self._prefill_cubos: tuple[int, ...] = ()
        if os.environ.get("XEIRON_PREFILL_GRAFO", "1") != "0" and not kv4 and self._sin_mascara_qwen3 and not self.emb_cpu:
            cubos_str = os.environ.get("XEIRON_PREFILL_GRAFO_CUBOS", "32,64,128,256")
            self._prefill_cubos = tuple(sorted({int(x) for x in cubos_str.split(",") if x.strip() and 0 < int(x) <= max_len}))
        # Muse-Glimmer: prefill corto (desde cache vacia) en CUDA Graph por cubos de longitud. Con 512 tokens la GPU esperaba a la CPU el
        # 37 % del tiempo (2.344 lanzamientos; sonda_prefill_corto.py, 2026-12-20). Solo con las caches estandar (CapaAnillo/StaticLayer).
        self._muse_cubos: tuple[int, ...] = ()
        if (self._sin_mascara_muse and os.environ.get("XEIRON_PREFILL_GRAFO", "1") != "0"
                and all(type(c) in (CapaAnillo, StaticLayer) for c in self.cache.layers)):
            vent = min((c.ventana for c in self.cache.layers if isinstance(c, CapaAnillo)), default=max_len)
            cubos_str = os.environ.get("XEIRON_PREFILL_GRAFO_CUBOS_MUSE", "128,256,512")
            self._muse_cubos = tuple(sorted({int(x) for x in cubos_str.split(",")
                                             if x.strip() and 0 < int(x) <= min(max_len, vent, self.trozo)}))
        if self._sin_mascara_muse and all(type(c) is CapaAnillo for c in self.cache.layers if getattr(c, "anillo", False)):
            from nucleo.transformer.tools.prefijo_anillo import PrefijoAnillo
            self._prefijo = PrefijoAnillo(self.cache)
        self._muse_grafos: Optional[dict[int, torch.cuda.CUDAGraph]] = None
        self._muse_hid: dict[int, torch.Tensor] = {}
        self._muse_refs = None
        self._prefill_grafos: Optional[dict[int, torch.cuda.CUDAGraph]] = None
        self._prefill_hid: dict[int, torch.Tensor] = {}
        self._prefill_ids: Optional[torch.Tensor] = None
        self._prefill_cpos: Optional[torch.Tensor] = None

    def _entrada_paso(self) -> dict:
        return {"inputs_embeds": self.inp_emb} if self.emb_cpu else {"input_ids": self.inp}

    def _fijar_token(self, token: int) -> None:
        if self.emb_cpu:
            v = self.emb.weight[token].view(1, 1, -1)
            if hasattr(self.emb, "embed_norm") and self.emb.embed_norm is not None:
                v = self.emb.embed_norm(v)
            self.inp_emb.copy_(v, non_blocking=True)
        else:
            self.inp.fill_(token)

    def _paso(self) -> torch.Tensor:
        if self.kv4:
            from nucleo.transformer.tools.kv4_modelo import MASCARA_NULA
            out = self.m(**self._entrada_paso(), past_key_values=self.cache, position_ids=self.pos.view(1, 1),
                         attention_mask=MASCARA_NULA, use_cache=True, logits_to_keep=1)
            return out.logits[:, -1, :]
        if self._sin_mascara_muse:
            out = self.m(**self._entrada_paso(), cache=self.cache, position_ids=self.pos.view(1, 1),
                         attention_mask={"full_attention": None, "sliding_attention": None}, use_cache=True, logits_to_keep=1)
            return out.logits[:, -1, :]
        if self._sin_mascara_qwen3:
            out = self.m(**self._entrada_paso(), past_key_values=self.cache, position_ids=self.pos.view(1, 1),
                         attention_mask={"full_attention": None}, use_cache=True, logits_to_keep=1)
            return out.logits[:, -1, :]
        out = self.m(**self._entrada_paso(), past_key_values=self.cache, cache_position=self.pos,
                     use_cache=True, logits_to_keep=1)
        return out.logits[:, -1, :]

    def _capturar(self) -> None:
        # Calentamiento en stream lateral (compila Triton, reserva buffers) antes de capturar;
        # escribe en la posicion actual de la cache, que el primer replay sobrescribe igual.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._paso()
        torch.cuda.current_stream().wait_stream(s)
        self.grafo = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.grafo):
            self.logits = self._paso()

    def _fwd_prefill_cubo(self, B: int) -> torch.Tensor:
        return self.m.model(
            input_ids=self._prefill_ids[:, :B],
            past_key_values=self.cache,
            position_ids=self._prefill_cpos[:B].unsqueeze(0),
            attention_mask={"full_attention": None},
            use_cache=True,
            prefill_desde_cero=True,
        ).last_hidden_state

    def _capturar_prefill_grafos(self) -> None:
        max_c, min_c = self._prefill_cubos[-1], self._prefill_cubos[0]
        self._prefill_ids = torch.zeros(1, max_c, dtype=torch.long, device=self.dev)
        self._prefill_cpos = torch.arange(max_c, device=self.dev)
        # Preasignar StaticLayer, _SCRATCH global y kernels Triton en stream principal antes de capturar.
        with torch.no_grad():
            _ = self._fwd_prefill_cubo(max_c)
            if min_c != max_c:
                _ = self._fwd_prefill_cubo(min_c)
        torch.cuda.synchronize()
        pool = torch.cuda.graph_pool_handle()
        grafos: dict[int, torch.cuda.CUDAGraph] = {}
        for B in self._prefill_cubos:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                with torch.no_grad():
                    for _ in range(2):
                        _ = self._fwd_prefill_cubo(B)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                with torch.no_grad():
                    self._prefill_hid[B] = self._fwd_prefill_cubo(B)
            grafos[B] = g
        self._prefill_grafos = grafos

    def _fwd_muse_cubo(self, B: int) -> torch.Tensor:
        return self.m.model(inputs_embeds=self._muse_emb[:, :B], cache=self.cache,
                            position_ids=self._muse_pos[:B].unsqueeze(0),
                            attention_mask={"full_attention": None, "sliding_attention": None},
                            use_cache=True).last_hidden_state

    def _capturar_muse_grafos(self) -> None:
        """Un grafo por cubo B: prefill de B tokens desde cache vacia. El relleno (B - n tokens al final) no altera 0..n-1 (mascara
        causal) y tras el replay los contadores de la cache se fijan a n: el decode sobrescribe desde n y enmascara lo demas."""
        from nucleo.transformer.tools import cache_anillo as _ca
        from nucleo.transformer.Code_Triton import gemm_xeiron as _gk
        max_c = self._muse_cubos[-1]
        H = self.m.config.get_text_config().hidden_size
        self._muse_emb = torch.zeros(1, max_c, H, dtype=torch.bfloat16, device=self.dev)
        self._muse_pos = torch.arange(max_c, device=self.dev)
        pool = torch.cuda.graph_pool_handle()
        grafos: dict[int, torch.cuda.CUDAGraph] = {}
        # 3 cubos x 3 anchos de K = 9 formas de x: con el tope de 4 la cache de buffers se vaciaria A MITAD de la captura y un grafo ya
        # capturado apuntaria a memoria liberada.
        _gk._XBUF_MAX = max(_gk._XBUF_MAX, 4 * len(self._muse_cubos) + 8)
        _ca.DESDE_CERO = True
        try:
            for B in reversed(self._muse_cubos):            # el mayor primero: reserva el scratch del GEMM a su tamano maximo
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):                     # calentamiento: autoajuste del GEMM, compilacion Triton, buffers por forma
                    for _ in range(2):
                        self.cache.reset()
                        self._fwd_muse_cubo(B)
                torch.cuda.current_stream().wait_stream(s)
                self.cache.reset()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    self._muse_hid[B] = self._fwd_muse_cubo(B)
                grafos[B] = g
        finally:
            _ca.DESDE_CERO = False
        # Los buffers que el grafo usa (x cuantizada por forma, scratch del peso int8) viven en dicts que el resto del codigo vacia:
        # se guardan aqui para que su memoria no se reutilice mientras existan los grafos.
        self._muse_refs = (list(_gk._XBUF.values()), dict(_gk._WQ_SCRATCH))
        self._muse_grafos = grafos

    def _prefill_muse_grafo(self, input_ids: torch.Tensor) -> torch.Tensor:
        n = input_ids.shape[1]
        if self._muse_grafos is None:
            try:
                self._capturar_muse_grafos()
            except (torch.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower():
                    raise
                # Sin sitio para los grafos (contexto grande en 16 GB): se sigue por el camino normal, sin grafo de prefill.
                print(f"[!] Sin VRAM para los grafos del prefill ({str(e)[:80]}); prefill sin grafo.")
                self._muse_cubos, self._muse_grafos, self._muse_hid, self._muse_refs = (), None, {}, None
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                return None
        B = next(c for c in self._muse_cubos if c >= n)
        e = self.emb(input_ids.cpu() if self.emb_cpu else input_ids.to(self.dev))
        self._muse_emb[:, :n].copy_(e, non_blocking=True)
        if n < B:
            self._muse_emb[:, n:B].zero_()
        self.cache.reset()
        self._muse_grafos[B].replay()
        for c in self.cache.layers:
            c.cumulative_length.fill_(n)
        from nucleo.transformer.Code_Triton import gemm_xeiron as _gk
        from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import invalidar_cache_x
        _gk._ULTIMA_X.clear()                  # el replay reescribio los buffers de x sin que lo sepa la cache por identidad
        invalidar_cache_x()
        cfg = self.m.config.get_text_config()
        lg = self.m.lm_head(self._muse_hid[B][:, n - 1:n])[:, -1, :]
        lg = torch.tanh(lg * cfg.output_multiplier / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
        return lg

    @property
    def soporta_prefijo(self) -> bool:
        return self._prefijo is not None

    @torch.no_grad()
    def _prefill(self, input_ids: torch.Tensor, reutilizar: bool = False) -> torch.Tensor:
        n = input_ids.shape[1]
        pm = self._prefijo if (self._sin_mascara_muse and reutilizar) else None      # prefijo en modelos con anillo (Muse)
        ids_m = input_ids[0].tolist() if pm is not None else None
        p_m = pm.abrir(ids_m) if pm is not None else 0
        if self._muse_cubos and p_m == 0 and n <= self._muse_cubos[-1]:
            if self._prefijo is not None and pm is None:
                self._prefijo.invalidar()
            lg = self._prefill_muse_grafo(input_ids)
            if lg is not None:
                if pm is not None:
                    pm.guardar(n)
                    pm.cerrar(ids_m)
                return lg
        if self._prefill_cubos and not reutilizar and n <= self._prefill_cubos[-1]:
            if self._prefill_grafos is None:
                self._capturar_prefill_grafos()
            B = next(c for c in self._prefill_cubos if c >= n)
            self._prefill_ids[:, :n].copy_(input_ids.to(self.dev))
            if n < B:
                self._prefill_ids[:, n:B].zero_()
            # No hace falta cache.reset() ni empty_cache(): la mascara causal impide que el relleno
            # posterior influya en 0..n-1, y el decode sobrescribe desde pos=n leyendo solo hasta _N_VALID_BUF.
            # Proyectamos lm_head unicamente sobre la posicion n-1 en vez de las B filas.
            self._prefill_grafos[B].replay()
            # replay() muta _prefill_hid[B] in-place sin incrementar _version, y el grafo de decode pisa _XBUF:
            # invalidamos _ULTIMA_X para que lm_head cuantice la salida del nuevo prefill.
            from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import invalidar_cache_x
            invalidar_cache_x()
            return self.m.lm_head(self._prefill_hid[B][:, n - 1 : n])[:, -1, :]
        pf = self._prefijo if (self.kv4 and reutilizar) else None
        ids = input_ids[0].tolist() if pf is not None else None
        # prefijo ya procesado (K/V a 4 bits + estados GDN restaurados): solo se calculan los tokens nuevos
        p = pf.abrir(ids, False) if pf is not None else 0
        if self._prefijo is not None and pf is None and pm is None:
            self._prefijo.invalidar()               # un prefill sin reutilizacion deja un estado que el registro ya no describe
        if p == 0 and p_m == 0:
            self.cache.reset()
        if self.kv4:
            # prefill por trozos: la atencion de cada trozo lee el pasado cuantizado y escribe el suyo
            from nucleo.transformer.tools.kv4_modelo import MASCARA_NULA
            s_ult = p + ((n - 1 - p) // self.trozo) * self.trozo      # inicio del ultimo trozo
            for s in range(p, n, self.trozo):
                if self.abortar is not None and self.abortar.is_set():
                    from nucleo.transformer.tools.prefijo_cache import PrefillInterrumpido
                    raise PrefillInterrumpido()
                if pf is not None and s > 0 and s in (s_ult, pf.corte):
                    pf.guardar(s, None)                               # red de seguridad si cambia el final del prompt, o acaba lo compartido con otros chats
                e = min(s + self.trozo, n)
                ids_t = input_ids[:, s:e]
                entrada = ({"inputs_embeds": self.emb(ids_t.cpu()).to(self.dev)} if self.emb_cpu
                           else {"input_ids": ids_t.to(self.dev)})
                self.pos.fill_(s)
                out = self.m(**entrada, past_key_values=self.cache, position_ids=torch.arange(s, e, device=self.dev)[None],
                             attention_mask=MASCARA_NULA, use_cache=True, logits_to_keep=1)
            if pf is not None:
                pf.guardar(n, None)
                pf.cerrar(ids, False)
            torch.cuda.empty_cache()          # los bloques de trabajo del prefill no hacen falta durante la generacion
            return out.logits[:, -1, :]
        # Por trozos de self.trozo tokens (como kv4): con el GEMM int8 del prefill, una pasada de 8000 filas reservaba ~2 GB de
        # intermedios (W predecodificado + x cuantizada + activaciones). StaticCache + mascara causal => mismo resultado salvo
        # redondeo. XEIRON_PREFILL_TROZOS=0 vuelve a la pasada unica.
        paso = self.trozo if os.environ.get("XEIRON_PREFILL_TROZOS", "1") == "1" else n
        cortes = pm.cortes(p_m, n, paso) if pm is not None else list(range(p_m, n, paso)) + [n]
        if self._sin_mascara_muse and len(cortes) > 2 and cortes[-1] - cortes[-2] < 128 <= paso // 2:
            # Un ultimo trozo de < 128 tokens no usa el GEMM int8 sino la ruta bf16, que reserva 507 MiB (gate+up densos): el A4-S a
            # 100K se quedaba sin VRAM segun la longitud del prompt. Se le pasan tokens del trozo anterior.
            cortes[-2] = n - 128
        for s, e in zip(cortes[:-1], cortes[1:]):
            if self._sin_mascara_muse and self.abortar is not None and self.abortar.is_set():
                from nucleo.transformer.tools.prefijo_cache import PrefillInterrumpido
                raise PrefillInterrumpido()
            if pm is not None and s > p_m and (s == cortes[-2] or s == pm.corte):
                pm.guardar(s)                          # si cambia el final del prompt (o al capturar el grafo) solo se relee el ultimo trozo; o acaba lo compartido con otros chats
            ids_t = input_ids[:, s:e]
            entrada = ({"inputs_embeds": self.emb(ids_t.cpu()).to(self.dev)} if self.emb_cpu
                       else {"input_ids": ids_t.to(self.dev)})
            if self._sin_mascara_muse:
                out = self.m(**entrada, cache=self.cache,
                             position_ids=torch.arange(s, e, device=self.dev).unsqueeze(0),
                             attention_mask={"full_attention": None, "sliding_attention": None},
                             use_cache=True, logits_to_keep=1)
            else:
                out = self.m(**entrada, past_key_values=self.cache,
                             cache_position=torch.arange(s, e, device=self.dev), use_cache=True, logits_to_keep=1)
        lg = out.logits[:, -1, :]
        if pm is not None:
            pm.guardar(n)
            pm.cerrar(ids_m)
        del out, entrada
        if self._sin_mascara_muse:
            try:
                from nucleo.transformer.Code_Triton import gemm_xeiron as _gk
                _gk._WQ_SCRATCH.clear()
                from nucleo.transformer import fusion_qwen3_te as _fq
                _fq._SCRATCH.clear()      # peso bf16 de los prompts de < 128 tokens (507 MiB): no retenerlo
            except Exception:
                pass
        torch.cuda.empty_cache()              # como en kv4: el asignador retenia ~1 GB de bloques del prefill (desglose_vram 2026-11-27)
        return lg

    @torch.no_grad()
    def generar(self, input_ids: torch.Tensor, max_new_tokens: int, eos_token_id=None,
                temperature: float = 0.0, top_p: float = 1.0, top_k: int = 0,
                min_new_tokens: int = 0, on_token: Optional[Callable[[int], None]] = None,
                n_borradores=None, reutilizar: bool = False) -> torch.Tensor:
        """n_borradores: se ignora (misma firma que DecodificadorMTP.generar). on_token(id): callback opcional, llamado tras cada token nuevo -- para streaming en vivo
        (el bucle de decode ya es secuencial, decodificar y mostrar cada token no cuesta throughput).
        reutilizar (kv4 y Muse): aprovecha el prefijo del prompt anterior si el nuevo empieza igual (agentes que reenvian el historial)."""
        n = input_ids.shape[1]
        if n + max_new_tokens > self.max_len:
            raise ValueError(f"prompt ({n}) + max_new_tokens ({max_new_tokens}) > max_len ({self.max_len})")
        eos = set([eos_token_id] if isinstance(eos_token_id, int) else (eos_token_id or []))

        logits_prefill = self._prefill(input_ids, reutilizar)
        if self.grafo is None:
            self._fijar_token(int(logits_prefill.argmax(-1)))
            self.pos.fill_(n)
            self._capturar()
            # El calentamiento de la captura avanzo la cache. En KV es inocuo (reescribe la misma
            # posicion), pero el estado recurrente de la atencion lineal se ACUMULA: hay que rehacer.
            logits_prefill = self._prefill(input_ids, reutilizar)
        siguiente = self._muestrear(logits_prefill, temperature, top_p, top_k)
        if on_token:
            on_token(int(siguiente))

        generados = [siguiente]
        for i in range(1, max_new_tokens):
            token = int(siguiente)
            if token in eos and i > min_new_tokens:
                break
            self._fijar_token(token)
            self.pos.fill_(n + i - 1)
            self.grafo.replay()
            siguiente = self._muestrear(self.logits, temperature, top_p, top_k)
            if on_token:
                on_token(int(siguiente))
            generados.append(siguiente)
        return torch.stack(generados).view(-1)

    @staticmethod
    def _muestrear(logits: torch.Tensor, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
        logits = logits[0].float()
        if temperature <= 0:
            return logits.argmax()
        if top_k and top_k > 0:
            v, i = torch.topk(logits / temperature, min(top_k, logits.shape[-1]))
            p = torch.softmax(v, dim=-1)
            if top_p < 1.0:
                p = p.masked_fill(p.cumsum(-1) - p > top_p, 0.0)
                p = p / p.sum()
            return i[torch.multinomial(p, 1)[0]]
        return torch.multinomial(probs_filtradas(logits.view(1, -1), temperature, top_p, top_k)[0], 1)[0]


def probs_filtradas(L: torch.Tensor, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
    """L [T, V] -> probabilidades [T, V] normalizadas tras temperature, top_k y top_p (en ese orden).
    Unica implementacion del filtrado: la usan el decode normal y el especulativo (decode_mtp), asi que
    ambos muestrean exactamente de la misma distribucion. Con top_k solo se ordenan los k candidatos,
    no el vocabulario entero (248K tokens en Qwen3.8: ordenarlo entero costaba ~2-3 ms por token)."""
    L = L.float() / temperature
    if top_k and top_k > 0:
        v, i = torch.topk(L, min(top_k, L.shape[-1]), dim=-1)          # ya ordenados de mayor a menor
        p = torch.softmax(v, dim=-1)
        if top_p < 1.0:
            p = p.masked_fill(p.cumsum(-1) - p > top_p, 0.0)
            p = p / p.sum(-1, keepdim=True)
        return torch.zeros_like(L).scatter_(-1, i, p)
    P = torch.softmax(L, dim=-1)
    if top_p < 1.0:
        orden, idx = torch.sort(P, dim=-1, descending=True)
        orden = orden.masked_fill(orden.cumsum(-1) - orden > top_p, 0.0)
        P = torch.zeros_like(P).scatter_(-1, idx, orden / orden.sum(-1, keepdim=True))
    return P
