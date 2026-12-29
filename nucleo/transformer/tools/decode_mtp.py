# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
decode_mtp.py
===============================================================================
Decodificacion especulativa con la capa MTP propia de Qwen3.5/3.8 (mtp_num_hidden_layers=1),
greedy, con todos los pasos capturados en CUDA Graphs. K = 1 o 2 borradores por ciclo.

Ciclo (aceptacion medida en Qwen3.8-27B XEIRON: 86% el 1er borrador, 65% los dos seguidos):
  pendiente t en la posicion p, borradores d1..dK (de la MTP) para p+1..p+K.
  1. grafo V: el tronco procesa [t, d1..dK] en [p..p+K] -> predicciones a0..aK y estados H0..HK.
     La atencion lineal (GDN) va token a token con el kernel recurrente fusionado y conserva el
     estado tras cada token; el conv previo se copia.
  2. c = borradores aceptados (d_i == a_{i-1} seguidos). Se emiten d1..dc y a_c.
     Si c < K, el grafo R_c deja el GDN como tras procesar c+1 tokens (sin rehacer nada; la KV de
     atencion completa en posiciones posteriores se sobrescribe mas tarde).
  3. La MTP procesa las c+1 celdas (H_i, tok[p+i+1]) -> borrador d1'; si K = 2, una celda mas con su
     propio residual y d1' -> d2'.
El tronco decide cada token: el texto es el mismo que sin MTP salvo empates exactos de logits.

Capa MTP: [norm_e(embed(tok[i+1])), norm_h(H[i])] -> fc -> 1 capa de atencion completa (con su propia
cache KV) -> mtp.norm -> lm_head (compartido). H = estado final POST-norm del tronco. Celda i en la
posicion RoPE i. Pesos en bf16 denso (0.8 GB) desde <base>/mtp/mtp_head.safetensors.
===============================================================================
"""
from __future__ import annotations

import os

import copy
import functools
import time
import weakref
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import StaticCache
from transformers.models.qwen3_5 import modeling_qwen3_5 as _modelado
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm, apply_rotary_pos_emb


def _cuantizar_lineales_mtp(capa_mtp: nn.Module, bits: int, ruta_cache: str, device) -> None:
    """Sustituye las lineales de la capa MTP (fc, q/k/v/o, gate/up/down) por LinearCliffordPolar con la
    receta del cuerpo del modelo (asimetrico, 8 anillos, Hadamard 64, bloque 256): pasan por la GEMV
    INT8 y ocupan ~1/4 de VRAM que en bf16. La forja (funciones de produccion del compilador) se hace
    una vez y se guarda en ruta_cache."""
    import os
    from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar
    from nucleo.transformer.tools.compiler import transmutar_capa_clifford_polar
    guardado = torch.load(ruta_cache, map_location=device) if os.path.exists(ruta_cache) else {}
    nuevo = {}
    for nombre, mod in list(capa_mtp.named_modules()):
        if not isinstance(mod, nn.Linear) or mod.in_features % 256:
            continue
        res = guardado.get(nombre)
        if res is None:
            r = transmutar_capa_clifford_polar(mod.weight.data.float().to(device), bits=bits, block_size=256,
                                               layer_name="mtp." + nombre, hadamard_group=64, sub_blocks=8, asym=True)
            res = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in r.items()
                   if k in ("packed_bytes", "centers", "gravity", "sub_scales", "tipo")}
            nuevo[nombre] = res
        lin = LinearCliffordPolar(in_features=mod.in_features, out_features=mod.out_features,
                                  packed_bytes=res["packed_bytes"], centers=res["centers"], gravity=res["gravity"],
                                  sub_scales=res.get("sub_scales"), block_size=256, bits=bits,
                                  quant_fmt=res["tipo"], hadamard_group=64).to(device)
        padre, _, hijo = nombre.rpartition(".")
        setattr(capa_mtp.get_submodule(padre) if padre else capa_mtp, hijo, lin)
    if nuevo:
        guardado.update({k: {kk: (vv.cpu() if isinstance(vv, torch.Tensor) else vv) for kk, vv in v.items()}
                         for k, v in nuevo.items()})
        torch.save({k: {kk: (vv.cpu() if isinstance(vv, torch.Tensor) else vv) for kk, vv in v.items()}
                    for k, v in guardado.items()}, ruta_cache)


class CapaMTP(nn.Module):
    def __init__(self, modelo, ruta_pesos: str, max_len: int, device, bits: int = 0, rt=None):
        super().__init__()
        self.rt = rt                       # Kv4Runtime: la capa MTP usa la cache KV a 4 bits (no reserva la suya)
        cfg = copy.deepcopy(modelo.config.get_text_config() if hasattr(modelo.config, "get_text_config") else modelo.config)
        cfg.layer_types = ["full_attention"]
        D = cfg.hidden_size
        self.rotary = modelo.model.rotary_emb
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(D, cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(D, cfg.rms_norm_eps)
        self.fc = nn.Linear(2 * D, D, bias=False)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(cfg, 0)])
        self.norm = Qwen3_5RMSNorm(D, cfg.rms_norm_eps)
        if str(ruta_pesos).endswith(".xeiron"):
            self._cargar_xeiron(ruta_pesos, device)
        else:
            sd = {k[4:]: v for k, v in load_file(ruta_pesos).items() if k.startswith("mtp.")}
            self.load_state_dict(sd, strict=True)
            self.to(device=device, dtype=torch.bfloat16).eval()
        if bits:
            _cuantizar_lineales_mtp(self, bits, ruta_pesos.replace(".safetensors", f"_xeiron{bits}b.pt"), device)
            torch.cuda.empty_cache()
        at = self.layers[0].self_attn
        self.hd, self.nkv = at.head_dim, cfg.num_key_value_heads
        if rt is None:
            self.k_cache = torch.zeros(1, self.nkv, max_len, self.hd, dtype=torch.bfloat16, device=device)
            self.v_cache = torch.zeros_like(self.k_cache)
            self.idx_k = torch.arange(max_len, device=device)

    def _cargar_xeiron(self, ruta: str, device) -> None:
        """Carga la MTP desde un .xeiron (forjar_mtp_xeiron.py): tensores passthrough en bf16 y lineales cuantizadas
        como LinearCliffordPolar (GEMV INT8). El .xeiron bf16 lo trae todo passthrough."""
        from nucleo.common.reader import XeironReader
        from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar
        reader = XeironReader(ruta, verify_sha256=True)
        self.to(dtype=torch.bfloat16)
        claves = [k for k in reader.keys() if k.startswith("mtp.")]     # el .xeiron puede ser el del modelo con la MTP integrada
        if not claves:
            raise RuntimeError(f"{ruta}: no contiene ninguna capa MTP (claves 'mtp.*')")
        cuantizadas = [k for k in claves if reader.get_entry(k).quant_fmt != "passthrough"]
        sd = {k[4:]: reader.load_tensor_raw(k) for k in claves if k not in cuantizadas}
        faltan, sobran = self.load_state_dict(sd, strict=False)
        esperadas = {k[4:] for k in cuantizadas}
        if sobran or set(faltan) != esperadas:
            raise RuntimeError(f"{ruta}: claves inesperadas {sobran} / faltan {set(faltan) - esperadas}")
        self.to(device=device)
        for k in cuantizadas:
            nombre = k[4:].removesuffix(".weight")
            e = reader.get_entry(k)
            t = reader.load_clifford_tensors(k, device=device)
            lin = LinearCliffordPolar(in_features=e.shape[1], out_features=e.shape[0], packed_bytes=t["packed_bytes"],
                                      centers=t["centers"], gravity=t["gravity"], sub_scales=t.get("sub_scales"),
                                      r_packed=t.get("r_packed"), block_size=e.block_size, pad_len=e.pad_len,
                                      bits=e.bits, act_scale=t.get("act_scale"), quant_fmt=e.quant_fmt,
                                      hadamard_group=getattr(e, "hadamard_group", 0)).to(device)
            padre, _, hijo = nombre.rpartition(".")
            setattr(self.get_submodule(padre) if padre else self, hijo, lin)
        reader.close()
        self.eval()
        self.bits_xeiron = {reader.get_entry(k).bits for k in cuantizadas} if cuantizadas else {16}

    def forward(self, emb: torch.Tensor, h: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """emb, h: [1, T, D]; pos: [T] (posiciones absolutas). Devuelve el residual de salida [1, T, D]
        y escribe K/V de estas celdas en su cache."""
        x = self.fc(torch.cat([self.pre_fc_norm_embedding(emb), self.pre_fc_norm_hidden(h)], -1))
        capa = self.layers[0]
        at = capa.self_attn
        res = x
        y = capa.input_layernorm(x)
        T = y.shape[1]
        if (self.rt is not None and T <= self.rt.max_t and y.dtype == torch.bfloat16
                and at.q_norm.weight.dtype == torch.bfloat16 and at.k_norm.weight.dtype == torch.bfloat16):
            cos, sin = self.rotary(y, pos.view(1, 1, -1).expand(3, 1, -1))
            if cos.dtype == torch.bfloat16 and sin.dtype == torch.bfloat16:
                att = self.rt.atender_qkv_fusionado(
                    self.rt.slot_mtp, at.q_proj(y), at.k_proj(y), at.v_proj(y),
                    at.q_norm.weight, at.k_norm.weight,
                    float(getattr(at.q_norm, "eps", getattr(at.q_norm, "variance_epsilon", 1e-6))),
                    cos, sin, pos[:1],
                )
                x = res + at.o_proj(att)
                x = x + capa.mlp(capa.post_attention_layernorm(x))
                return x
        q, gate = torch.chunk(at.q_proj(y).view(1, T, -1, self.hd * 2), 2, dim=-1)
        gate = gate.reshape(1, T, -1)
        q = at.q_norm(q).transpose(1, 2)
        k = at.k_norm(at.k_proj(y).view(1, T, -1, self.hd)).transpose(1, 2)
        v = at.v_proj(y).view(1, T, -1, self.hd).transpose(1, 2)
        cos, sin = self.rotary(y, pos.view(1, 1, -1).expand(3, 1, -1))
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.rt is not None:
            o = self.rt.atender(self.rt.slot_mtp, q[0].transpose(0, 1).contiguous(), k[0].transpose(0, 1).contiguous(),
                                v[0].transpose(0, 1).contiguous(), pos[:1])
            a = o.to(y.dtype).reshape(1, T, -1) * torch.sigmoid(gate)
        else:
            self.k_cache.index_copy_(2, pos, k)
            self.v_cache.index_copy_(2, pos, v)
            mask = self.idx_k.view(1, 1, 1, -1) <= pos.view(1, 1, -1, 1)            # [1,1,T,max_len]
            a = F.scaled_dot_product_attention(q, self.k_cache, self.v_cache, attn_mask=mask,
                                               scale=at.scaling, enable_gqa=True)
            a = a.transpose(1, 2).reshape(1, T, -1) * torch.sigmoid(gate)
        x = res + at.o_proj(a)
        x = x + capa.mlp(capa.post_attention_layernorm(x))
        return x


@functools.lru_cache(maxsize=1)
def _kernels_fla() -> tuple:
    """(chunk, recurrente) de fla, o (None, None). transformers <= 5.14 los usaba solo; desde 5.25 tira de versiones en torch puro y
    Qwen3.8-27B leia a la mitad de velocidad (8K: 6,7 s frente a 3,9 s; 2026-12-29)."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        return chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    except ImportError:
        return None, None


def _delta_por_tokens(mod, query, key, value, g, beta, initial_state, use_qk_l2norm_in_kernel=False):
    """Regla delta con compuerta token a token (T <= 4 con estado previo), con el kernel recurrente
    fusionado del modulo (fla si esta instalado). Los estados intermedios (tras el token 1, 2, ...)
    quedan referenciados en mod._estados_tras: si se rechaza un borrador, el estado correcto es uno de
    ellos, sin rehacer el paso ni copiar (dentro de un CUDA Graph los tensores tienen direccion fija)."""
    # transformers <= 5.14 lo guarda en el modulo; desde 5.25 es una funcion de modeling_qwen3_5
    rec = getattr(mod, "recurrent_gated_delta_rule", None) or _kernels_fla()[1] or _modelado.torch_recurrent_gated_delta_rule
    S = initial_state
    outs, estados = [], []
    for i in range(query.shape[1]):
        sl = slice(i, i + 1)
        o, S = rec(query[:, sl].contiguous(), key[:, sl].contiguous(), value[:, sl].contiguous(),
                   g=g[:, sl].contiguous(), beta=beta[:, sl].contiguous(), initial_state=S,
                   output_final_state=True, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
        outs.append(o)
        if i < query.shape[1] - 1:                 # el estado final ya lo guarda la cache
            estados.append(S)
    mod._estados_tras = estados
    return torch.cat(outs, 1), S


_capa_gdn = [lambda: None]  # referencia debil al GatedDeltaNet que se ejecuta (transformers >= 5.25): una normal retendria sus pesos al descargar


def _anotar_capa(mod, _args):
    _capa_gdn[0] = weakref.ref(mod)


def _envolver_chunk(original, capa):
    """Con estado previo y 2-4 tokens, va token a token para conservar los estados intermedios."""
    def envoltura(query, key, value, g=None, beta=None, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False, **kw):
        mod = capa()
        if mod is not None and initial_state is not None and query.shape[1] <= 4:
            return _delta_por_tokens(mod, query, key, value, g, beta, initial_state, use_qk_l2norm_in_kernel)
        return original(query, key, value, g=g, beta=beta, initial_state=initial_state,
                        output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)

    envoltura._parcheado_mtp = True
    return envoltura


def parchear_gdn_pocos_tokens(modelo):
    """Con 2-4 tokens y estado previo HF usa el camino 'chunk', que solo devuelve el estado FINAL. Se
    sustituye por el kernel recurrente token a token para disponer de los estados intermedios
    (rechazo de borradores sin rehacer el paso). El prefill (sin estado) sigue igual."""
    mods = [l.linear_attn for l in modelo.model.layers if hasattr(l, "linear_attn")]
    for mod in mods:
        if getattr(mod, "_parcheado_mtp", False):
            continue
        if hasattr(mod, "chunk_gated_delta_rule"):          # transformers <= 5.14: el kernel es un atributo del modulo
            mod.chunk_gated_delta_rule = _envolver_chunk(mod.chunk_gated_delta_rule, lambda _m=mod: _m)
        else:                                               # >= 5.25: funcion del modulo de modelado, comun a todas las capas
            if not getattr(_modelado.torch_chunk_gated_delta_rule, "_parcheado_mtp", False):
                _modelado.torch_chunk_gated_delta_rule = _envolver_chunk(_kernels_fla()[0] or _modelado.torch_chunk_gated_delta_rule,
                                                                         lambda: _capa_gdn[0]())
            mod.register_forward_pre_hook(_anotar_capa)     # para saber que capa la esta llamando
        mod._parcheado_mtp = True
    return mods


K_COPIA = 7                                      # borradores de una ronda de copia (prompt lookup, repeticion.py): 8 tokens por verificacion


def cabeza_reducida(lm_head, ruta_ids: str):
    """lm_head de los BORRADORES sobre un subconjunto de vocabulario (fichero de ids int32, p.ej. los
    tokens frecuentes): mismas filas empaquetadas, sin recodificar. El tronco sigue verificando con el
    lm_head completo, asi que esto solo puede bajar la aceptacion, nunca cambiar el texto."""
    import numpy as np
    from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar
    ids = torch.from_numpy(np.fromfile(ruta_ids, dtype=np.int32).astype(np.int64))
    O = lm_head.out_features
    assert 0 <= int(ids.min()) and int(ids.max()) < O, "ids del vocabulario de borrador fuera de rango"
    sel = ids.to(lm_head.packed_bytes.device)
    filas = lambda t: t.view(O, -1)[sel].contiguous().view(-1) if t is not None else None
    cab = LinearCliffordPolar(in_features=lm_head.in_features, out_features=len(ids),
                              packed_bytes=filas(lm_head.packed_bytes), centers=filas(lm_head.centers),
                              gravity=filas(lm_head.gravity), sub_scales=filas(lm_head.sub_scales),
                              block_size=lm_head.block_size, bits=lm_head.bits, quant_fmt=lm_head.quant_fmt,
                              hadamard_group=lm_head.hadamard_group)
    return cab, sel


class PoliticaBorradores:
    """Elige cuantos borradores (K) usar en cada ciclo maximizando tokens esperados por milisegundo.

    Aceptacion: p_j = P(se acepta el borrador j | se aceptaron los anteriores), estimada en vivo con conteos que decaen
    (a priori 0.81 / 0.80 / 0.50, medidos en el 27B). Tokens esperados por ciclo: E(K) = 1 + sum_j prod_{i<=j} p_i.
    Coste del ciclo a contexto corto, MEDIDO (RTX 5070 Ti, cache 4b, kernel de decode): K = 0..3 -> 24.6 / 30.1 / 34.2 / 41.8 ms
    (el 3er borrador cuesta +7.6 ms: cadena de MTP con sincronizacion y embedding en CPU, verificacion de 4 tokens) mas la
    atencion de la cache 4b, que crece con T y con el contexto (a 64K: 3.8 / 5.3 / 6.5 / 9.4 ms para T = 1..4)."""
    P0 = (0.81, 0.80, 0.50)
    BASE_MS = (24.6, 30.1, 34.2, 41.8)
    ATT64K = (3.8, 5.3, 6.5, 9.4)              # ms por paso de la atencion a 65536 posiciones, T = 1..4
    SONDEO_CICLOS = 3

    def __init__(self, ks, decaimiento: float = 0.97, kv4: bool = True):
        self.ks = sorted(k for k in ks if k > 0)
        self.n = [2.0, 2.0, 2.0]                # pseudointentos a priori: pocos, para aprender rapido de la aceptacion real
        self.a = [p * n for p, n in zip(self.P0, self.n)]
        self.dec = decaimiento
        self.esc = 1.0                          # tiempo real / tiempo del modelo (EMA)
        self.kv4 = kv4
        # sondeos: la aceptacion de un borrador solo se aprende usandolo; cada `sondeo_cada` ciclos se prueba el K
        # siguiente durante SONDEO_CICLOS ciclos. Si el sondeo no compensa, el intervalo se duplica (hasta 96).
        self.sondeo_cada, self.desde_sondeo = 8, 0
        self.k_sondeo, self.sondeo_restante = None, 0

    def p(self, j: int) -> float:
        return self.a[j] / self.n[j]

    def esperados(self, K: int) -> float:
        e, prod = 1.0, 1.0
        for j in range(K):
            prod *= self.p(j)
            e += prod
        return e

    def coste_ms(self, K: int, ctx: int) -> float:
        att = self.ATT64K[K] * max(0, ctx - 3000) / 65536 if self.kv4 else 0.0   # la base ya incluye ~3K de contexto
        return self.BASE_MS[K] + att

    def elegir(self, ctx: int) -> int:
        if self.sondeo_restante > 0:
            self.sondeo_restante -= 1
            return self.k_sondeo
        K = max(self.ks, key=lambda k: self.esperados(k) / self.coste_ms(k, ctx))
        if self.k_sondeo is not None:           # acaba de terminar un sondeo: se sube o se espera mas
            self.sondeo_cada = 8 if K >= self.k_sondeo else min(self.sondeo_cada * 2, 96)
            self.k_sondeo = None
        self.desde_sondeo += 1
        if self.desde_sondeo >= self.sondeo_cada and K < max(self.ks):
            self.k_sondeo = min(k for k in self.ks if k > K)
            self.sondeo_restante = self.SONDEO_CICLOS - 1
            self.desde_sondeo = 0
            return self.k_sondeo
        return K

    def actualizar(self, K: int, c: int, ciclo_ms: float, ctx: int) -> None:
        """K borradores propuestos, c aceptados, ciclo_ms medido."""
        for j in range(min(c, K - 1) + 1):      # el borrador j se comprobo si se aceptaron los j anteriores
            if j < K:
                self.n[j] += 1.0
                self.a[j] += 1.0 if j < c else 0.0
        for j in range(3):                      # los conteos decaen; con un suelo de 2 pseudointentos para no perder el a priori
            self.n[j] *= self.dec
            self.a[j] *= self.dec
            if self.n[j] < 2.0:
                f = 2.0 / self.n[j]
                self.n[j] *= f
                self.a[j] *= f
        if K > 0:
            self.esc = 0.9 * self.esc + 0.1 * (ciclo_ms / self.coste_ms(K, ctx))


class DecodificadorMTP:
    def __init__(self, modelo, ruta_mtp: str, max_len: int = 4096, device: str = "cuda", n_borradores: int = 2,
                 vocab_borrador: Optional[str] = None, bits_mtp: int = 0, kv4: bool = False,
                 trozo_prefill: int = 2048, ks: Optional[tuple] = None):
        """n_borradores: K por defecto de cada generacion. ks: los K para los que se capturan grafos (por defecto solo
        n_borradores); cada peticion puede elegir cualquiera de ellos (o 'auto') en generar(n_borradores=...). K=0 es
        decodificacion normal sin MTP. Cada K captura ~0.3-0.5 GB de grafos: capturar solo los que se vayan a usar."""
        ks = tuple(sorted(set(ks if ks else (n_borradores,))))
        assert all(0 <= k <= 3 for k in ks) and n_borradores in ks, f"K debe estar en 0..3 y n_borradores {n_borradores} en ks {ks}"
        import sys as _sys
        if "nucleo.transformer.fusion_qwen3_5" in _sys.modules:
            # la posicion global de la atencion fusionada es de DecodificadorGrafo; aqui no vale (el servidor puede haber creado
            # antes uno en este proceso) y la atencion debe caer a SDPA
            _sys.modules["nucleo.transformer.fusion_qwen3_5"].fijar_posicion(None)
        self.m = modelo
        self.ks = ks
        self.K = n_borradores                      # K por defecto
        self.K_max = max(ks)
        self.T = self.K_max + 1                    # tokens por verificacion maximos
        self.cadena = self.K_max >= 2              # hace falta la celda encadenada (2o borrador y siguientes)
        self.max_len = max_len
        self.dev = torch.device(device)
        self.kv4 = kv4
        self.trozo = trozo_prefill
        self.cache = StaticCache(config=modelo.config, max_cache_len=max_len)
        self.emb = modelo.get_input_embeddings()
        # Como DecodificadorGrafo: la tabla de embeddings (2.5 GB en el 27B) va a RAM de CPU si no esta atada al
        # lm_head; _embed busca la fila en CPU y el grafo recibe el vector ya embebido. Sin esto el MTP ocupaba
        # ~2.5 GB de VRAM de mas, justo lo que necesita la cache de contexto largo.
        atados = modelo.get_output_embeddings() is self.emb or getattr(modelo.config, "tie_word_embeddings", False)
        if not atados and self.emb.weight.shape[0] > 100_000 and self.emb.weight.device.type != "cpu":
            self.emb.weight.data = self.emb.weight.data.cpu()
            torch.cuda.empty_cache()
        self.emb_dev = self.emb.weight.device
        self.D = D = self.emb.weight.shape[1]
        self.rt = None
        self._prefijo = None
        self.abortar = None                    # threading.Event opcional: si se activa, el prefill por trozos se interrumpe
        if kv4:
            from nucleo.transformer.tools.kv4_modelo import Kv4Runtime
            self.rt = Kv4Runtime(modelo, max_len, capas_extra=1, device=device)   # +1: la capa MTP
            self.rt.instalar(modelo)
            from nucleo.transformer.tools.prefijo_cache import PrefijoGDN
            cfg_t = modelo.config.get_text_config() if hasattr(modelo.config, "get_text_config") else modelo.config
            self._prefijo = PrefijoGDN(self.cache, cfg_t.layer_types, alinear=self.trozo if os.environ.get("XEIRON_PREFIJO_EXACTO", "1") == "1" else 0, kv=self.rt.cache)    # reutilizacion del prefijo del prompt (prefijo_cache.py)
            self._ar = torch.arange(self.T + 8, device=self.dev)
        self.mtp = CapaMTP(modelo, ruta_mtp, max_len, self.dev, bits=bits_mtp, rt=self.rt)
        self._mods_gdn = parchear_gdn_pocos_tokens(modelo)
        self.cab_borr, self.ids_borr = (cabeza_reducida(modelo.lm_head, vocab_borrador) if vocab_borrador
                                        else (None, None))
        z = lambda *s, dt=torch.bfloat16: torch.zeros(*s, dtype=dt, device=self.dev)
        # entradas estaticas de los grafos: una verificacion por K (T = K + 1 tokens)
        self.eV = {k: z(1, k + 1, D) for k in ks}
        # MTP con c = 1..T celdas; la cadena (2o borrador y siguientes) usa una celda con el residual de la ultima
        self.me = {c: z(1, c, D) for c in range(1, self.T + 1)}
        self.mh = {c: z(1, c, D) for c in range(1, self.T + 1)}
        self.mp = {c: z(c, dt=torch.long) for c in range(1, self.T + 1)}
        self.ce, self.ch, self.cp = z(1, 1, D), z(1, 1, D), z(1, dt=torch.long)
        self.gV = None
        self._pool_grafos = torch.cuda.graph_pool_handle()
        # Ronda de copia: un grafo mas de verificacion (8 tokens) y sus rechazos. Solo con el GDN fusionado, que es el que sabe rehacer la recurrencia.
        from nucleo.transformer.tools.repeticion import BuscadorRepeticion
        self._Buscador = BuscadorRepeticion
        self.copiar = os.environ.get("XEIRON_REPETICION", "1") == "1" and self.K_max >= 1
        self.ms_ronda = {}                       # ms medidos por ronda (EMA): K normal (con sus borradores) y "copia"
        self.copias = self.copiados = 0
        self.stats = {"ciclos": 0, "aceptados": 0, "emitidos": 0, "por_k": {k: [0, 0] for k in ks}}

    def set_borradores(self, k) -> None:
        """K (o 'auto') por defecto de las siguientes generaciones: se puede cambiar entre peticiones, en vivo."""
        self._validar_k(k)
        self.K = k

    def _validar_k(self, k):
        if k != "auto" and k not in self.ks:
            raise ValueError(f"n_borradores={k!r} no capturado: disponibles {self.ks} o 'auto' (si hay mas de uno)")
        if k == "auto" and len([x for x in self.ks if x > 0]) < 2:
            raise ValueError("'auto' necesita al menos dos K con MTP capturados (p. ej. ks=(1, 2, 3))")

    # ---- utilidades -----------------------------------------------------------------------------
    def _embed(self, ids) -> torch.Tensor:
        t = torch.as_tensor(ids, dtype=torch.long).view(1, -1)
        return self.emb(t.to(self.emb_dev)).to(self.dev)

    def _tronco(self, emb, pbase=None, solo_ultimo=False):
        # La StaticCache de HF ignora cache_position: escribe K/V y deriva la posicion RoPE de su
        # contador interno cumulative_length. Se fija a la posicion base DENTRO del grafo (desde un
        # buffer que se rellena antes de cada replay), asi un rechazo no desalinea las posiciones.
        if self.kv4:
            # kv4: las capas de atencion completa no actualizan la cache de HF, asi que la posicion se pasa explicita
            from nucleo.transformer.tools.kv4_modelo import MASCARA_NULA
            self.rt.pos.copy_(pbase)
            torch._foreach_copy_(self._conv_copia, self._conv)
            pid = (self.rt.pos + self._ar[:emb.shape[1]]).view(1, -1)
            H = self.m.model(inputs_embeds=emb, past_key_values=self.cache, position_ids=pid,
                             attention_mask=MASCARA_NULA, use_cache=True).last_hidden_state
            Hl = H[:, -1:] if solo_ultimo else H
            L = self.m.lm_head(Hl)
            return H, L.argmax(-1).view(-1), L
        if pbase is not None:
            for c in self._contadores:
                c.copy_(pbase)
            torch._foreach_copy_(self._conv_copia, self._conv)   # conv previo, para un posible rechazo
        H = self.m.model(inputs_embeds=emb, past_key_values=self.cache, use_cache=True).last_hidden_state
        Hl = H[:, -1:] if solo_ultimo else H
        L = self.m.lm_head(Hl)
        return H, L.argmax(-1).view(-1), L

    def _celdas_mtp(self, emb, h, pos, residual_a=None):
        """Celdas MTP -> (borrador argmax, logits [V]) desde la ultima; opcionalmente copia su residual
        (entrada de la celda encadenada del 2o borrador). Con vocabulario reducido los logits son None."""
        R = self.mtp(emb, h, pos)
        if residual_a is not None:
            residual_a.copy_(R[:, -1:])
        h = self.mtp.norm(R[:, -1:])
        if self.cab_borr is None:
            L = self.m.lm_head(h).view(-1)
            return L.argmax().view(1), L
        return self.ids_borr[self.cab_borr(h).argmax(-1).view(-1)], None

    @staticmethod
    def _probs(L: torch.Tensor, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
        """L [T, V] -> probabilidades [T, V] normalizadas: el MISMO filtrado que el decode normal
        (decode_grafo_cuda.probs_filtradas), para que el muestreo especulativo sea exacto."""
        try:
            from nucleo.transformer.tools.decode_grafo_cuda import probs_filtradas
        except ImportError:
            from decode_grafo_cuda import probs_filtradas
        return probs_filtradas(L, temperature, top_p, top_k)

    def _aceptar_muestreo(self, P: torch.Tensor, ds: list, qs: list):
        """Muestreo especulativo (Leviathan et al.). Fila i de P = distribucion del tronco tras el token i
        de la verificacion; qs[i] = distribucion de la que se muestreo el borrador ds[i] (None: borrador
        determinista, q one-hot). Se acepta ds[i] con probabilidad min(1, p(d)/q(d)); si se rechaza, se
        muestrea de norm(max(p - q, 0)); si se aceptan todos, de la fila siguiente. Resultado: misma
        distribucion que muestrear del tronco sin MTP. Devuelve (c aceptados, token final)."""
        K = len(ds)
        idx = torch.tensor(ds, device=P.device)
        ratio = P[torch.arange(K, device=P.device), idx]
        if qs[0] is not None:
            ratio = ratio / torch.stack([q[d] for q, d in zip(qs, ds)])
        ratio = ratio.tolist()
        c = 0
        while c < K and torch.rand(()).item() < ratio[c]:
            c += 1
        if c == K:
            return c, int(torch.multinomial(P[K], 1))
        if qs[c] is None:
            res = P[c].clone()
            res[ds[c]] = 0.0
        else:
            res = (P[c] - qs[c]).clamp_min(0.0)
        if float(res.sum()) <= 0:                      # sin residual (p <= q en todo): se acepta d
            return c + 1, int(torch.multinomial(P[c + 1], 1))
        return c, int(torch.multinomial(res, 1))

    def _preparar_estado(self):
        if self.kv4:
            self._contadores = []
            self.pb = torch.zeros((), dtype=torch.long, device=self.dev)
        else:
            self._contadores = [c for c in (getattr(l, "cumulative_length", None) for l in self.cache.layers)
                                if isinstance(c, torch.Tensor)]
            self.pb = torch.zeros_like(self._contadores[0])
        capas = [self.cache.layers[mod.layer_idx] for mod in self._mods_gdn]
        self._rec = [c.recurrent_states[0] for c in capas]
        self._conv = [c.conv_states[0] for c in capas]
        self._conv_copia = [torch.empty_like(t) for t in self._conv]
        self._capas_gdn = capas

    def _fijar_tras(self, n: int, T: int):
        """Rechazo: deja el GDN como tras procesar solo los n primeros tokens de una verificacion de T tokens.
        Recurrente: estado guardado durante la verificacion. Conv (ultimas K entradas, K >= T):
        [previo[n:], x_1..x_n] = [copia[..., n:], ahora[..., K-T : K-T+n]]."""
        torch._foreach_copy_(self._rec, [mod._estados_tras[n - 1] for mod in self._mods_gdn])
        Kc = self._conv[0].shape[-1]
        a = Kc - T
        nuevos = [torch.cat([c0[..., n:], c[..., a:a + n]], -1) for c0, c in zip(self._conv_copia, self._conv)]
        torch._foreach_copy_(self._conv, nuevos)

    def _capturar(self, fn, n_calent=2):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(n_calent):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        # una unica reserva de memoria para TODOS los grafos: solo se reproduce uno a la vez, asi que reutilizan los mismos
        # intermedios (los juegos de grafos de varios K costaban ~0.9 GB de GPU cada uno). Las salidas y los estados
        # intermedios del rechazo siguen referenciados desde self.* y no se pisan.
        with torch.cuda.graph(g, pool=self._pool_grafos):
            salida = fn()
        return g, salida

    def _capturar_todo(self, n: int):
        from nucleo.transformer.Code_Cpp import gemv_int8_dispatch as gd
        antes, gd.FILAS = gd.FILAS, True      # la verificacion son 2..4 filas: kernel GEMV de 4 salidas por lectura de x
        try:
            self._capturar_grafos(n)
        finally:
            gd.FILAS = antes

    def _capturar_grafos(self, n: int):
        self._preparar_estado()
        assert self._conv[0].shape[-1] >= self.T, "conv_kernel_size < tokens por verificacion"
        self.pb.fill_(n)
        for c in range(1, self.T + 1):
            self.mp[c].copy_(torch.arange(n, n + c))
        self.cp.fill_(n + self.T)
        # un juego de grafos por K: el tronco con K+1 tokens y los rechazos (cada uno DESPUES de su verificacion, que
        # es la que deja los estados intermedios del GDN referenciados en mod._estados_tras)
        self.gV, self.HV, self.aV, self.LV, self.gR = {}, {}, {}, {}, {}
        for k in self.ks:
            self.gV[k], (self.HV[k], self.aV[k], self.LV[k]) = self._capturar(lambda k=k: self._tronco(self.eV[k], self.pb))
            self.gR[k] = {j: self._capturar(lambda j=j, k=k: self._fijar_tras(j, k + 1))[0] for j in range(1, k + 1)}
        self._capturar_copia()
        # celdas MTP (compartidas entre K): c = 1..T celdas; con cadena, dejan su residual en self.ch
        self.gM, self.dM, self.qM = {}, {}, {}
        if self.K_max >= 1:
            for c in range(1, self.T + 1):
                self.gM[c], (self.dM[c], self.qM[c]) = self._capturar(
                    lambda c=c: self._celdas_mtp(self.me[c], self.mh[c], self.mp[c], self.ch if self.cadena else None))
        if self.cadena:
            # celda encadenada: emb = embed(borrador anterior), h = residual de la celda anterior (self.ch); deja su
            # propio residual en self.ch para el borrador siguiente (3er borrador)
            self.gC, (self.dC, self.qC) = self._capturar(
                lambda: self._celdas_mtp(self.ce, self.ch, self.cp, self.ch if self.K_max >= 3 else None))

    def _capturar_copia(self) -> None:
        """Grafo de 8 tokens y los rechazos de 1 a 7. Si algo de la fusion no cubre 8 tokens, se queda sin rondas de copia."""
        from nucleo.transformer import fusion_qwen3_5 as fq
        T = K_COPIA + 1
        if not self.copiar or self.gV.get("copia") is not None:
            return
        self.eC = torch.zeros(1, T, self.D, dtype=torch.bfloat16, device=self.dev)
        for mod, r in zip(self._mods_gdn, self._rec):
            mod._rec_ini, mod._rehacer = torch.empty_like(r), None
        antes = fq.MAX_T_GDN, (self.rt.max_t if self.rt else None)
        fq.MAX_T_GDN = T
        if self.rt:
            self.rt.max_t = T
        try:
            self._tronco(self.eC, self.pb)
            if any(mod._rehacer is None for mod in self._mods_gdn):
                self.copiar = False
                return
            self.gV["copia"], (self.HV["copia"], self.aV["copia"], self.LV["copia"]) = self._capturar(lambda: self._tronco(self.eC, self.pb))
            # 8 celdas MTP sin borrador, para ponerla al dia despues de copiar. Las que sobren caen en posiciones futuras, que se reescriben antes de leerse.
            self.eA, self.hA = torch.zeros_like(self.eC), torch.zeros_like(self.eC)
            self.pA = torch.zeros(T, dtype=torch.long, device=self.dev)
            self.gA = self._capturar(lambda: self.mtp(self.eA, self.hA, self.pA))[0]
            self.gR["copia"] = {n: self._capturar(lambda n=n: [fq.rehacer_gdn(m, c, n) for m, c in zip(self._mods_gdn, self._capas_gdn)])[0] for n in range(1, T)}
        finally:
            fq.MAX_T_GDN = antes[0]
            if self.rt:
                self.rt.max_t = antes[1]
            if not self.copiar:
                for mod in self._mods_gdn:
                    mod._rec_ini = mod._rehacer = None

    def _elegir_copia(self, busca, K):
        """(tokens, longitud) si se espera que copiar rinda mas por ms que la MTP con K borradores; si no, None."""
        d, largo = self._vista = busca.proponer(K_COPIA)
        if not d:
            return None
        ms = self.ms_ronda.get("copia", 1.35 * self.ms_ronda.get(K, 42.0)) + self.ms_ronda.get("al dia", 4.0)
        n, a = self.stats["por_k"][K]            # tokens por ronda de la MTP
        media = self._media_mtp if self._media_mtp else (a / n if n else 1.0 + 0.8 * K)
        return (d, largo) if busca.esperados(largo, K_COPIA) / ms > busca.MARGEN * media / self.ms_ronda.get(K, 42.0) else None

    def _anotar_ms(self, clave, ms):
        self.ms_ronda[clave] = ms if clave not in self.ms_ronda else 0.85 * self.ms_ronda[clave] + 0.15 * min(ms, 3 * self.ms_ronda[clave])

    def _poner_al_dia(self, pend):
        """Celdas MTP de las rondas de copia, que se dejaron sin hacer: todas menos la ultima ronda, de una pasada y sin borrador."""
        H = torch.cat([h for h, _, _ in pend], 1)
        toks = [t for _, ts, _ in pend for t in ts]
        p0 = pend[0][2]
        for a in range(0, len(toks), K_COPIA + 1):
            b = min(a + K_COPIA + 1, len(toks))
            self.eA[:, :b - a].copy_(self._embed(toks[a:b]))
            self.hA[:, :b - a].copy_(H[:, a:b])
            self.pA.copy_(torch.arange(p0 + a, p0 + a + K_COPIA + 1))
            self.gA.replay()
        pend.clear()

    @staticmethod
    def _elegir(d_arg, L, prob):
        """Borrador: argmax (greedy, prob None) o muestra de q = prob(L)."""
        if prob is None or L is None:
            return int(d_arg[0]), None
        Q = prob(L.view(1, -1))[0]
        return int(torch.multinomial(Q, 1)), Q

    def _cadena(self, d1, q1, pos: int, prob, K: int):
        """Completa los K borradores: el 2o sale de la celda encadenada en la posicion pos, el 3o de la misma celda
        (que deja su residual en self.ch) en la posicion pos + 1."""
        ds, qs = [d1], [q1]
        for j in range(1, K):
            self.ce.copy_(self._embed([ds[-1]])); self.cp.fill_(pos + j - 1)
            self.gC.replay()
            d, q = self._elegir(self.dC, self.qC, prob)
            ds.append(d); qs.append(q)
        return ds, qs

    def _borradores(self, c: int, p: int, toks, H, prob=None, K: int = 1):
        """c celdas MTP en las posiciones p..p+c-1 con (H_i, toks[i]) -> (K borradores, sus q)."""
        self.me[c].copy_(self._embed(toks)); self.mh[c].copy_(H); self.mp[c].copy_(torch.arange(p, p + c))
        self.gM[c].replay()
        d1, q1 = self._elegir(self.dM[c], self.qM[c], prob)
        return self._cadena(d1, q1, p + c, prob, K)

    @property
    def soporta_prefijo(self) -> bool:
        return self._prefijo is not None

    def _prefill_kv4(self, ids: list, muestreo: bool, prob, celdas: bool = True, reutilizar: bool = False):
        """Prefill por trozos con la cache a 4 bits: cada trozo pasa por el tronco y por las celdas MTP de sus
        posiciones (celda i = (H[i], tok[i+1])), sin materializar H de todo el prompt. La ultima celda usa el
        primer token generado. Devuelve (t, borrador argmax, logits de la MTP).
        reutilizar: si el prompt empieza igual que el anterior se restaura su estado (K/V a 4 bits + GDN) y solo se
        procesan los tokens nuevos; la celda MTP del ultimo token reutilizado se recalcula (usaba el token generado)."""
        from nucleo.transformer.tools.kv4_modelo import MASCARA_NULA
        n = len(ids)
        pf = self._prefijo if reutilizar else None
        p = pf.abrir(ids, celdas) if pf is not None else 0
        if self._prefijo is not None and pf is None:
            self._prefijo.invalidar()                     # un prefill sin reutilizacion deja un estado que el registro ya no describe
        if p == 0:
            self.cache.reset()
        h_prev = None
        if p > 0:
            h_prev = pf.h_restaurada
            if celdas:
                # la celda p-1 se calculo con el token generado entonces; ahora el siguiente token es ids[p]
                self.mtp(self._embed(ids[p:p + 1]), h_prev, torch.arange(p - 1, p, device=self.dev))
        s_ult = p + ((n - 1 - p) // self.trozo) * self.trozo     # inicio del ultimo trozo
        for s in range(p, n, self.trozo):
            if self.abortar is not None and self.abortar.is_set():
                from nucleo.transformer.tools.prefijo_cache import PrefillInterrumpido
                raise PrefillInterrumpido()
            if pf is not None and s > 0 and s in (s_ult, pf.corte):
                pf.guardar(s, h_prev)                     # red de seguridad si cambia el final del prompt, o acaba lo compartido con otros chats
            e = min(s + self.trozo, n)
            self.rt.pos.fill_(s)
            H = self.m.model(inputs_embeds=self._embed(ids[s:e]), past_key_values=self.cache,
                             position_ids=torch.arange(s, e, device=self.dev).view(1, -1),
                             attention_mask=MASCARA_NULA, use_cache=True).last_hidden_state
            h_prev = H[:, -1:]
            if e < n:
                if celdas:
                    self.mtp(self._embed(ids[s + 1:e + 1]), H, torch.arange(s, e, device=self.dev))
                continue
            L = self.m.lm_head(H[:, -1:])
            t = int(torch.multinomial(prob(L[0])[0], 1)) if muestreo else int(L.argmax(-1).view(-1)[-1])
            d_arg, Lq = (self._celdas_mtp(self._embed(ids[s + 1:n] + [t]), H, torch.arange(s, n, device=self.dev),
                                          self.ch if self.cadena else None) if celdas else (None, None))
        if pf is not None:
            pf.guardar(n, h_prev)
            pf.cerrar(ids, celdas)
        torch.cuda.empty_cache()              # los bloques de trabajo del prefill no hacen falta durante la generacion
        return t, d_arg, Lq

    # ---- generacion -----------------------------------------------------------------------------
    @torch.no_grad()
    def generar(self, input_ids: torch.Tensor, max_new_tokens: int, eos_token_id=None,
                temperature: float = 0.0, top_p: float = 1.0, top_k: int = 0, min_new_tokens: int = 0,
                on_token: Optional[Callable[[int], None]] = None, n_borradores=None,
                reutilizar: bool = False) -> torch.Tensor:
        """Misma firma que DecodificadorGrafo.generar mas n_borradores: K de ESTA peticion (0 = sin MTP, 1..3, o 'auto' =
        la politica elige K en cada ciclo segun la aceptacion medida y el contexto; None = el K por defecto, ver
        set_borradores). K solo cambia la velocidad, no el resultado. temperature <= 0: greedy (texto identico al decode
        normal salvo empates exactos). temperature > 0: muestreo especulativo (Leviathan et al.): misma distribucion que
        muestrear sin MTP."""
        muestreo = temperature > 0
        prob = lambda L: self._probs(L, temperature, top_p, top_k)
        prob_b = prob if muestreo else None               # borradores muestreados de q (o argmax)
        sel = self.K if n_borradores is None else n_borradores
        self._validar_k(sel)
        auto = sel == "auto"
        pol = PoliticaBorradores(self.ks, kv4=self.kv4) if auto else None
        ids = input_ids.view(-1).tolist()
        n = len(ids)
        if n + max_new_tokens + self.T + 1 > self.max_len:
            raise ValueError("prompt + max_new_tokens > max_len")
        eos = set([eos_token_id] if isinstance(eos_token_id, int) else (eos_token_id or []))
        K = pol.elegir(n) if auto else sel
        celdas_prompt = K > 0 or auto                     # con K=0 fijo no hace falta la MTP en el prompt

        def prefill():
            self.cache.reset()
            H, pred, L = self._tronco(self._embed(ids), solo_ultimo=True)
            if muestreo:
                return H, int(torch.multinomial(prob(L[0, -1:])[0], 1))
            return H, int(pred[-1])

        d_arg = Lq = None
        if self.kv4:
            t, d_arg, Lq = self._prefill_kv4(ids, muestreo, prob, celdas_prompt, reutilizar)
            if self.gV is None:
                self._capturar_todo(n)
                t, d_arg, Lq = self._prefill_kv4(ids, muestreo, prob, celdas_prompt, reutilizar)
        else:
            H, t = prefill()
            if self.gV is None:
                # los calentamientos de las capturas avanzan la cache -> se rehace el prefill
                self._capturar_todo(n)
                H, t = prefill()
            if celdas_prompt:
                # MTP sobre el prompt (eager): celdas 0..n-1 con (H[i], tok[i+1]), la ultima con el token t
                d_arg, Lq = self._celdas_mtp(self._embed(ids[1:] + [t]), H, torch.arange(n, device=self.dev),
                                             self.ch if self.cadena else None)
        if K > 0:
            d1, q1 = self._elegir(d_arg, Lq, prob_b)
            ds, qs = self._cadena(d1, q1, n, prob_b, K)
        else:
            ds, qs = [], []

        gen = [t]
        if on_token:
            on_token(t)
        p = n  # posicion de t
        copia_ok = self.copiar and "copia" in self.gV and n + max_new_tokens + K_COPIA + 2 <= self.max_len and K > 0
        busca = self._Buscador(ids + [t]) if copia_ok else None
        pend, self._media_mtp, faltan = [], None, False   # celdas MTP atrasadas; tokens por ronda recientes de la MTP; ds por calcular
        while len(gen) < max_new_tokens and t not in eos:
            t_ciclo = time.perf_counter()
            copia = self._elegir_copia(busca, K) if busca else None
            if copia:
                d, largo = copia
                self.eC.copy_(self._embed([t] + d)); self.pb.fill_(p)
                self.gV["copia"].replay()
                if muestreo:
                    c, ultimo = self._aceptar_muestreo(prob(self.LV["copia"][0]), d, [None] * K_COPIA)
                else:
                    a = self.aV["copia"].tolist()
                    c = 0
                    while c < K_COPIA and d[c] == a[c]:
                        c += 1
                    ultimo = a[c]
                if c < K_COPIA:
                    self.gR["copia"][c + 1].replay()
                nuevos = d[:c] + [ultimo]
                pend.append((self.HV["copia"][:, :c + 1].clone(), nuevos, p))
                if sum(len(x[1]) for x in pend[:-1]) >= 256:       # la ultima ronda se queda: de ella sale el borrador
                    ult = pend.pop()
                    self._poner_al_dia(pend)
                    pend.append(ult)
                busca.anotar(largo, c, K_COPIA)
                busca.anadir(nuevos)
                self.copias += 1
                self.copiados += c + 1
                self.stats["ciclos"] += 1
                self.stats["aceptados"] += c
                t, p, faltan = ultimo, p + c + 1, True
                for tok in nuevos:
                    if len(gen) >= max_new_tokens:
                        break
                    gen.append(tok)
                    self.stats["emitidos"] += 1
                    if on_token:
                        on_token(tok)
                    if tok in eos:
                        t = tok
                        break
                self._anotar_ms("copia", (time.perf_counter() - t_ciclo) * 1000)
                continue
            if faltan:                                    # la MTP pone al dia las celdas de las rondas anteriores y propone desde la ultima
                H, tk, p0 = pend.pop()
                if len(tk) > self.T:
                    pend.append((H[:, :-1], tk[:-1], p0))
                    H, tk, p0 = H[:, -1:], tk[-1:], p0 + len(tk) - 1
                if pend:                                  # se cobra a la copia, no a la MTP
                    n_dia = sum(len(x[1]) for x in pend)
                    self._poner_al_dia(pend)
                    torch.cuda.synchronize()
                    ahora = time.perf_counter()
                    self._anotar_ms("al dia", (ahora - t_ciclo) * 1000 / (-(-n_dia // (K_COPIA + 1))))
                    t_ciclo = ahora
                ds, qs = self._borradores(len(tk), p0, tk, H, prob_b, K) if K > 0 else ([], [])
                faltan = False
            self.eV[K].copy_(self._embed([t] + ds)); self.pb.fill_(p)
            self.gV[K].replay()
            if muestreo:
                if K == 0:
                    c, ultimo = 0, int(torch.multinomial(prob(self.LV[K][0])[0], 1))
                else:
                    c, ultimo = self._aceptar_muestreo(prob(self.LV[K][0]), ds, qs)
            else:
                a = self.aV[K].tolist()
                c = 0
                while c < K and ds[c] == a[c]:
                    c += 1
                ultimo = a[c]
            self.stats["ciclos"] += 1
            self.stats["aceptados"] += c
            self.stats["por_k"][K][0] += 1
            self.stats["por_k"][K][1] += c + 1
            if c < K:
                self.gR[K][c + 1].replay()
            nuevos = ds[:c] + [ultimo]
            celdas = ds[:c] + [ultimo]                    # tok[p+i+1] para i = 0..c
            if auto:
                pol.actualizar(K, c, (time.perf_counter() - t_ciclo) * 1000, p)
                K_sig = pol.elegir(p + c + 1)
            else:
                K_sig = K
            if busca:                                     # se calculan al empezar la ronda siguiente, y solo si no toca copiar
                pend.append((self.HV[K][:, :c + 1].clone(), celdas, p))
                faltan = True
            elif K_sig > 0:
                ds, qs = self._borradores(c + 1, p, celdas, self.HV[K][:, :c + 1], prob_b, K_sig)
            else:
                ds, qs = [], []
            K = K_sig
            t, p = ultimo, p + c + 1
            if busca:
                busca.observar(*self._vista)
                busca.anadir(nuevos)
                self._media_mtp = c + 1.0 if self._media_mtp is None else 0.85 * self._media_mtp + 0.15 * (c + 1)
                self._anotar_ms(K, (time.perf_counter() - t_ciclo) * 1000)
            for tok in nuevos:
                if len(gen) >= max_new_tokens:
                    break
                gen.append(tok)
                self.stats["emitidos"] += 1
                if on_token:
                    on_token(tok)
                if tok in eos:
                    t = tok
                    break
        return torch.tensor(gen[:max_new_tokens])
