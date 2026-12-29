# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
kv4_modelo.py - cache KV de atencion completa a 4 bits (Hadamard + Lloyd-Max, ~4.06 bits/valor) integrada en el
modelo de Hugging Face (Qwen3.5 / Qwen3.8 hibridos) para los decodificadores rapidos (grafo y MTP).

Sustituye la atencion de las capas de atencion completa por una que escribe y lee CacheKVq4
(Code_Cpp/kv_q4.py). La StaticCache de HF sigue llevando los estados de la atencion lineal (GDN), pero NO reserva
K/V de las capas de atencion completa (se reserva de forma perezosa en su primer update, que aqui no ocurre):
64 KB/token en bf16 -> ~16.6 KB/token.

  Decode / verificacion MTP (T <= 4 tokens): kernel de flash-decoding sobre la cache cuantizada.
  Prefill (T > 3, por trozos): el trozo actual se atiende exacto (causal) y el pasado se descuantiza por bloques y se
      combina con softmax en linea (atencion eficiente de PyTorch con log-sum-exp); despues el trozo se cuantiza y
      se escribe. Todo se calcula en el espacio rotado por Hadamard (q.k y sum a v son invariantes a la rotacion).

Las posiciones son EXPLICITAS: las capas de atencion completa ya no actualizan la cache de HF, que era de donde el
modelo derivaba la posicion RoPE; los decodificadores pasan position_ids y una mascara nula.
"""
from __future__ import annotations

import math
import os

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

from nucleo.transformer.Code_Cpp.kv_q4 import CacheKVq4, HD

MAX_T_DECODE = 4                                  # tokens por llamada del kernel de decode (verificacion MTP)
_LM_NIVEL = [-2.7326, -2.0690, -1.6181, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
             0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326]
# mascara "nula" para el modelo: evita construir mascaras [T, max_len] y la atencion lineal no las necesita (batch 1)
MASCARA_NULA = {"full_attention": None, "linear_attention": None}


class Kv4Runtime:
    def __init__(self, modelo, max_len: int, capas_extra: int = 0, device="cuda", bloque: int = 8192):
        cfg = modelo.config.get_text_config() if hasattr(modelo.config, "get_text_config") else modelo.config
        self.capas = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
        self.slot = {i: s for s, i in enumerate(self.capas)}
        self.slot_mtp = len(self.capas) if capas_extra else None
        self.nkv, self.G = cfg.num_key_value_heads, cfg.num_attention_heads // cfg.num_key_value_heads
        if cfg.head_dim != HD or self.G != 6:
            raise NotImplementedError(f"--kv4 esta implementado para head_dim={HD} y 6 cabezas de consulta por cabeza KV "
                                      f"(Qwen3.8-27B); este modelo tiene head_dim={cfg.head_dim}, G={self.G}")
        self.dev = torch.device(device)
        self.max_len = max_len
        self.cache = CacheKVq4(len(self.capas) + capas_extra, self.nkv, max_len, self.dev, grupo=self.G)
        self.pos = torch.zeros(1, dtype=torch.long, device=self.dev)     # posicion base del paso actual (troncal)
        self.max_t = MAX_T_DECODE                                       # decode_mtp lo sube a 8 al capturar la ronda de copia: va de 4 en 4
        self.LM = torch.tensor(_LM_NIVEL, device=self.dev)
        self.H = self.cache.H                                           # Hadamard 256 bf16 (simetrica, ortogonal)
        self.bloque = bloque
        self.escala = HD ** -0.5
        self._lse_ok = None
        # cuDNN (aten._scaled_dot_product_cudnn_attention, devuelve LSE): x1.41-1.44 mas rapido que la ruta "efficient" con las
        # formas del 27B y acepta GQA nativa (Q con 24 cabezas, K/V con 4: sin repeat_interleave). Interruptor para volver a
        # la ruta anterior: XEIRON_SDPA_CUDNN=0. self._cudnn_ok: None = sin probar, True = funciona, False = no disponible.
        self._cudnn_ok = None if os.environ.get("XEIRON_SDPA_CUDNN", "1") != "0" else False
        self.error_cudnn = None
        self.ruta_sdpa = None                                           # "cudnn" | "efficient" | "manual" (ultima usada, diagnostico)

    # ---- memoria -------------------------------------------------------------------------------------
    def bytes_cache(self) -> int:
        c = self.cache
        return sum(t.numel() * t.element_size() for t in (c.kc, c.vc, c.ks, c.vs))

    # ---- atencion ------------------------------------------------------------------------------------
    def atender(self, slot: int, q, k, v, pos1: torch.Tensor):
        """q [T, H, 256], k/v [T, nkv, 256] (post-RoPE, SIN rotar) bf16; pos1: int64 [1] en GPU = posicion del
        primer token. Escribe K/V en la cache y devuelve la salida de atencion [T, H, 256] fp32."""
        T = q.shape[0]
        if T <= MAX_T_DECODE:
            self.cache.escribir(slot, k, v, pos1)
            return self.cache.atender(slot, q, pos1)
        return self._prefill(slot, q, k, v, pos1)

    def atender_qkv_fusionado(self, slot: int, q_proj_out, k_proj_out, v_proj_out, wq, wk, eps: float, cos, sin, pos1: torch.Tensor):
        T, n = q_proj_out.shape[1], MAX_T_DECODE
        if T <= n:
            return self.cache.atender_qkv_fusionado(slot, q_proj_out, k_proj_out, v_proj_out, wq, wk, eps, cos, sin, pos1)
        # el kernel escribe K/V antes de atender, asi que cada grupo ve a los anteriores
        return torch.cat([self.cache.atender_qkv_fusionado(slot, q_proj_out[:, a:a + n].contiguous(), k_proj_out[:, a:a + n].contiguous(), v_proj_out[:, a:a + n].contiguous(),
                                                           wq, wk, eps, cos[..., a:a + n, :].contiguous(), sin[..., a:a + n, :].contiguous(), pos1 + a).clone()
                          for a in range(0, T, n)], 1)

    def _descuantizar(self, slot: int, s: int, e: int):
        """K y V rotados [nkv, e-s, 256] bf16 de las posiciones s..e-1."""
        c = self.cache
        salida = []
        for cod, esc in ((c.kc, c.ks), (c.vc, c.vs)):
            b = cod[slot, :, s:e]
            idx = torch.stack((b & 15, b >> 4), -1).reshape(self.nkv, e - s, HD).long()
            salida.append((self.LM[idx] * esc[slot, :, s:e, None]).to(torch.bfloat16))
        return salida

    def _sdpa_lse(self, Q, K, V, causal: bool):
        """Atencion con log-sum-exp. Q [1,H,T,D]; K/V [1,H,L,D] o, con GQA, [1,nkv,L,D] (H multiplo de nkv) bf16
        -> (salida fp32 [1,H,T,D], lse fp32 [1,H,T]). Orden de rutas: cuDNN (GQA nativa) -> efficient -> softmax explicito."""
        T = Q.shape[2]
        if self._cudnn_ok is not False:
            try:
                o, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
                    Q, K.contiguous(), V.contiguous(), None, True, 0.0, causal, False, scale=self.escala)
                self._cudnn_ok = True
                self.ruta_sdpa = "cudnn"
                return o.float(), lse.reshape(lse.shape[0], lse.shape[1], -1)[..., :T].float()    # lse: [1,H,T,1] -> [1,H,T]
            except Exception as e:
                if self._cudnn_ok:
                    raise
                self._cudnn_ok = False
                self.error_cudnn = f"{type(e).__name__}: {str(e)[:400]}"            # motivo, para diagnostico
                print(f"[!] kv4: atencion cuDNN no disponible, se usa la ruta anterior ({self.error_cudnn})", flush=True)
        G = Q.shape[1] // K.shape[1]
        if G > 1:                                                        # las rutas de reserva necesitan K/V con todas las cabezas
            K, V = K.repeat_interleave(G, 1), V.repeat_interleave(G, 1)
        if self._lse_ok is not False:
            try:
                o, lse, *_ = torch.ops.aten._scaled_dot_product_efficient_attention(
                    Q, K, V, None, True, 0.0, causal, scale=self.escala)
                self._lse_ok = True
                self.ruta_sdpa = "efficient"
                return o.float(), lse[..., :T].float()
            except Exception:
                if self._lse_ok:
                    raise
                self._lse_ok = False
        # respaldo: por trozos de consultas, softmax explicito en fp32
        self.ruta_sdpa = "manual"
        salidas, lses = [], []
        L = K.shape[2]
        for a in range(0, T, 256):
            q = Q[:, :, a:a + 256].float()
            s = (q @ K.float().transpose(-1, -2)) * self.escala
            if causal:
                fila = torch.arange(a, min(a + 256, T), device=Q.device).view(-1, 1)
                s = s.masked_fill(torch.arange(L, device=Q.device).view(1, -1) > fila, float("-inf"))
            lse = torch.logsumexp(s, -1)
            salidas.append(torch.softmax(s, -1) @ V.float()); lses.append(lse)
        return torch.cat(salidas, 2), torch.cat(lses, 2)

    def _prefill(self, slot: int, q, k, v, pos1: torch.Tensor):
        T, H, _ = q.shape
        start = int(pos1.item())
        G = self.G
        Hm = self.H
        qr = (q.to(torch.bfloat16) @ Hm).transpose(0, 1)[None]                      # [1,H,T,D]
        exp = lambda x: x.transpose(0, 1)[None]                                      # [T,nkv,D] -> [1,nkv,T,D] (la GQA la resuelve _sdpa_lse)
        kr, vr = (k.to(torch.bfloat16) @ Hm), (v.to(torch.bfloat16) @ Hm)            # [T,nkv,D]
        o, lse = self._sdpa_lse(qr, exp(kr), exp(vr), True)                          # trozo actual, causal
        m, num, den = lse, o, torch.ones_like(lse)                                   # acumulador de softmax en linea
        num = o.clone()
        for s in range(0, start, self.bloque):
            e = min(s + self.bloque, start)
            Kb, Vb = self._descuantizar(slot, s, e)
            ob, lb = self._sdpa_lse(qr, Kb[None], Vb[None], False)
            mn = torch.maximum(m, lb)
            a, b = torch.exp(m - mn), torch.exp(lb - mn)
            num = num * a[..., None] + ob * b[..., None]
            den = den * a + b
            m = mn
        salida = (num / den[..., None])[0].transpose(0, 1)                            # [T,H,D] rotado
        self.cache.escribir(slot, k, v, pos1)                                         # cuantiza y guarda el trozo
        return salida @ Hm.float()

    # ---- instalacion ---------------------------------------------------------------------------------
    def instalar(self, modelo) -> None:
        _parchear_atencion()
        for i in self.capas:
            at = modelo.model.layers[i].self_attn
            at._kv4 = (self, self.slot[i])


_ORIG = None


def _parchear_atencion():
    global _ORIG
    if _ORIG is not None:
        return
    _ORIG = mq.Qwen3_5Attention.forward

    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kw):
        kv = getattr(self, "_kv4", None)
        if kv is None:
            return _ORIG(self, hidden_states, position_embeddings, attention_mask, past_key_values, **kw)
        rt, slot = kv
        B, T = hidden_states.shape[:2]
        assert B == 1, "--kv4 solo soporta batch 1"
        if (T <= rt.max_t and hidden_states.dtype == torch.bfloat16
                and hasattr(self.q_norm, "weight") and hasattr(self.k_norm, "weight")
                and self.q_norm.weight.dtype == torch.bfloat16 and self.k_norm.weight.dtype == torch.bfloat16):
            cos, sin = position_embeddings
            if cos.dtype == torch.bfloat16 and sin.dtype == torch.bfloat16:
                att = rt.atender_qkv_fusionado(
                    slot, self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states),
                    self.q_norm.weight, self.k_norm.weight,
                    float(getattr(self.q_norm, "eps", getattr(self.q_norm, "variance_epsilon", 1e-6))),
                    cos, sin, rt.pos,
                )
                return self.o_proj(att), None
        q, gate = torch.chunk(self.q_proj(hidden_states).view(B, T, -1, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(B, T, -1)
        q = self.q_norm(q.view(B, T, -1, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(B, T, -1, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, -1, self.head_dim).transpose(1, 2)
        q, k = mq.apply_rotary_pos_emb(q, k, *position_embeddings)
        o = rt.atender(slot, q[0].transpose(0, 1).contiguous(), k[0].transpose(0, 1).contiguous(),
                       v[0].transpose(0, 1).contiguous(), rt.pos)
        att = o.to(hidden_states.dtype).reshape(B, T, -1)
        return self.o_proj(att * torch.sigmoid(gate)), None

    mq.Qwen3_5Attention.forward = forward
