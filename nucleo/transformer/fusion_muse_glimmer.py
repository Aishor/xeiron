# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
fusion_muse_glimmer.py
===============================================================================
Fusion de kernels Triton y despacho de atencion/prefill para Muse-Glimmer-1.5-30B
(HF `transformers.models.muse_glimmer.modeling_muse_glimmer`, solo texto).

Caracteristicas especificas de la arquitectura:
  - 4 normas por capa `MuseGlimmerTextCenteredRMSNorm`: `output * (1.0 + w)` con `self.eps`
    (`input_layernorm` y `pre_feedforward_layernorm` con rms_norm_eps=1e-5;
    `post_attention_layernorm` y `post_feedforward_layernorm` con post_norm_eps=1e-8).
  - `MuseGlimmerRMSNorm` (`qk_norm`, `embed_norm`, `norm` final): `with_scale` True/False, `self.variance_epsilon`.
  - 39 capas `sliding_attention` (ventana 2048, RoPE) y 13 `full_attention` (`position_embeddings=None`, NoPE).
  - `query_states = qk_norm(q) * qk_scale_factor` (3.87); `key_states = qk_norm(k)`.
  - Atencion con puerta: `attn_output = attn_output * sigmoid(gate_proj(hidden_states))`.
  - En decode (`T == 1`, CUDA Graph): usa `atencion_decode` (split-KV) tanto en las capas
    de anillo (`CapaAnillo`, `n_valid = cumulative_length.clamp(max=max_cache_len)`) como en
    las globales (`StaticLayer`, `n_valid = cumulative_length`), sin syncs ni mascaras 4D.
  - En prefill (`T > 1`): reutiliza `proyecciones()` (con `gemm_xeiron_cat`) y `silu_mul_cat`
    de `fusion_qwen3_te.py`, y ejecuta SDPA con `enable_gqa=True` y mascara causal / ventana.

Activar: `instalar()`. Desactivar: `desinstalar()`. Opt-out: `XEIRON_SIN_FUSION=1`.
===============================================================================
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_ORIG: dict = {}


@triton.jit
def _centered_rms_kernel(
    X, W, R, Y, D, eps,
    HAS_R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    x = tl.load(X + row * D + offs, mask=m, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / D
    w = tl.load(W + offs, mask=m, other=0.0).to(tl.float32)
    y = (x * tl.rsqrt(ms + eps) * (1.0 + w)).to(X.dtype.element_ty)
    if HAS_R:
        r = tl.load(R + row * D + offs, mask=m, other=0.0).to(tl.float32)
        y = (r + y.to(tl.float32)).to(X.dtype.element_ty)
    tl.store(Y + row * D + offs, y, mask=m)


@triton.jit
def _rms_kernel(
    X, W, Y, D, eps,
    HAS_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    x = tl.load(X + row * D + offs, mask=m, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / D
    y = x * tl.rsqrt(ms + eps)
    if HAS_W:
        y = y * tl.load(W + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + row * D + offs, y.to(X.dtype.element_ty), mask=m)


@triton.jit
def _rbf(v):
    """Redondea fp32 a bf16 (al par mas cercano) y devuelve fp32 sin permitir fusion FMA."""
    u = v.to(tl.int32, bitcast=True)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & -65536
    return u.to(tl.float32, bitcast=True)


@triton.jit
def _qk_norm_rope_kernel(
    X, COS, SIN, Y, H, T, D, HALF, eps, escala,
    HAS_ROPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Normaliza cada cabeza (sin peso), multiplica por `escala`, aplica RoPE opcional y escribe en [B, H, T, D]."""
    row = tl.program_id(0)  # (b*T + t)*H + h
    h = row % H
    bt = row // H
    t = bt % T
    b = bt // T
    offs = tl.arange(0, BLOCK)
    m = offs < HALF
    x1 = tl.load(X + row * D + offs, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(X + row * D + HALF + offs, mask=m, other=0.0).to(tl.float32)
    ms = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
    inv = tl.rsqrt(ms + eps)
    n1 = _rbf(_rbf(x1 * inv) * escala)
    n2 = _rbf(_rbf(x2 * inv) * escala)
    if HAS_ROPE:
        c1 = tl.load(COS + bt * D + offs, mask=m, other=0.0).to(tl.float32)
        c2 = tl.load(COS + bt * D + HALF + offs, mask=m, other=0.0).to(tl.float32)
        s1 = tl.load(SIN + bt * D + offs, mask=m, other=0.0).to(tl.float32)
        s2 = tl.load(SIN + bt * D + HALF + offs, mask=m, other=0.0).to(tl.float32)
        o1 = (_rbf(n1 * c1) + _rbf((-n2) * s1)).to(X.dtype.element_ty)
        o2 = (_rbf(n2 * c2) + _rbf(n1 * s2)).to(X.dtype.element_ty)
    else:
        o1 = n1.to(X.dtype.element_ty)
        o2 = n2.to(X.dtype.element_ty)
    base = ((b * H + h) * T + t) * D
    tl.store(Y + base + offs, o1, mask=m)
    tl.store(Y + base + HALF + offs, o2, mask=m)


@triton.jit
def _mul_sigmoid_kernel(A, G, Y, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    a = tl.load(A + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(G + offs, mask=m, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g).to(A.dtype.element_ty).to(tl.float32)
    tl.store(Y + offs, (a * sig).to(A.dtype.element_ty), mask=m)


def centered_rms_fusionado(x: torch.Tensor, w: torch.Tensor, eps: float, residual: torch.Tensor | None = None) -> torch.Tensor:
    D = x.shape[-1]
    xc = x.contiguous()
    y = torch.empty_like(xc)
    rows = xc.numel() // D
    r = residual.contiguous() if residual is not None else xc
    _centered_rms_kernel[(rows,)](
        xc, w, r, y, D, float(eps),
        HAS_R=(residual is not None),
        BLOCK=triton.next_power_of_2(D),
        num_warps=4 if D <= 1024 else 8,
    )
    return y.view(x.shape)


def rms_fusionado(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    D = x.shape[-1]
    xc = x.contiguous()
    y = torch.empty_like(xc)
    rows = xc.numel() // D
    _rms_kernel[(rows,)](
        xc, w if w is not None else xc, y, D, float(eps),
        HAS_W=(w is not None),
        BLOCK=triton.next_power_of_2(D),
        num_warps=4 if D <= 1024 else 8,
    )
    return y.view(x.shape)


def qk_norm_rope_fusionado(
    x: torch.Tensor,
    eps: float,
    escala: float = 1.0,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> torch.Tensor:
    """x [B, T, H, D] -> [B, H, T, D] con qk_norm, escala opcional y RoPE opcional."""
    B, T, H, D = x.shape
    xc = x.contiguous()
    y = torch.empty((B, H, T, D), device=x.device, dtype=x.dtype)
    half = D // 2
    has_rope = (cos is not None and sin is not None)
    cc = cos.contiguous() if has_rope else xc
    sc = sin.contiguous() if has_rope else xc
    _qk_norm_rope_kernel[(B * T * H,)](
        xc, cc, sc, y, H, T, D, half, float(eps), float(escala),
        HAS_ROPE=has_rope,
        BLOCK=triton.next_power_of_2(half),
        num_warps=4,
    )
    return y


def mul_sigmoid_fusionado(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    ac = a.contiguous()
    gc = g.contiguous()
    y = torch.empty_like(ac)
    n = ac.numel()
    _mul_sigmoid_kernel[(triton.cdiv(n, 1024),)](ac, gc, y, n, BLOCK=1024)
    return y


def activa() -> bool:
    return bool(_ORIG)


# --------------------------------------------------------------------------------------------------------------------------------
# Atencion del prefill con FlexAttention (kernel Triton tipo FlashAttention-2, compilado con formas dinamicas): GQA nativo y mascara
# por bloques que se salta los bloques fuera de la ventana. Medido 2026-12-20 (bench_atencion_prefill.py, 5070 Ti, trozo 2048):
# 2,1x en las capas globales y 4,5x en las deslizantes frente a SDPA (kernel memory-efficient de CUTLASS; PyTorch para Windows no trae
# FlashAttention). XEIRON_FLEX_ATENCION=0 vuelve a SDPA. No se usa dentro del grafo del prefill corto (DESDE_CERO): alli la atencion
# es despreciable y crear la mascara no es apto para captura.
_FLEX = {"fn": None, "fallo": False, "mascaras": {}, "off": None}


# Funciones de mascara FIJAS (una por tipo): el desplazamiento del trozo va en un tensor que se fija antes de cada llamada. Con una
# closure nueva por trozo, torch.compile recompilaria el kernel en cada trozo del prefill.
def _mm_global(b, h, qq, kk):
    return (qq + _FLEX["off"][0]) >= kk


def _mm_ventana(b, h, qq, kk):
    d = qq + _FLEX["off"][1] - kk
    return (d >= 0) & (d < _FLEX["off"][2])


def _mascara_bloques(T, L, W, device):
    """BlockMask de un trozo de T consultas sobre L claves (causal; W > 0: ventana) calculada bloque a bloque con la distancia minima y
    maxima. create_block_mask materializa la mascara T x L en int64: con T = 2048 y L = 100K pide mas de 1 GB solo para esto."""
    from torch.nn.attention.flex_attention import BlockMask
    B = 128
    q0 = torch.arange(0, T, B, device=device)
    k0 = torch.arange(0, L, B, device=device)
    q1, k1 = (q0 + B - 1).clamp(max=T - 1), (k0 + B - 1).clamp(max=L - 1)
    dmin = (q0 + (L - T))[:, None] - k1[None]
    dmax = (q1 + (L - T))[:, None] - k0[None]
    algo, todo = dmax >= 0, dmin >= 0
    if W:
        algo, todo = algo & (dmin < W), todo & (dmax < W)
    # un bloque incompleto (borde de T o L) nunca cuenta como lleno, igual que en create_block_mask
    todo = todo & (q0 + B <= T)[:, None] & (k0 + B <= L)[None]

    def lista(m):
        return (m.sum(-1).to(torch.int32)[None, None],
                torch.argsort(m.to(torch.int32), dim=-1, descending=True, stable=True).to(torch.int32)[None, None])

    return BlockMask.from_kv_blocks(*lista(algo & ~todo), *lista(todo), BLOCK_SIZE=B, mask_mod=_mm_ventana if W else _mm_global,
                                    seq_lengths=(T, L), compute_q_blocks=False)


def _atencion_flex(mod, q, k, v, capa, T):
    if _FLEX["fallo"] or os.environ.get("XEIRON_FLEX_ATENCION", "1") == "0":
        return None
    from nucleo.transformer.tools import cache_anillo as _ca
    if _ca.DESDE_CERO or torch.cuda.is_current_stream_capturing():
        return None
    try:
        from torch.nn.attention.flex_attention import flex_attention
        if _FLEX["fn"] is None:
            _FLEX["fn"] = torch.compile(flex_attention, dynamic=True)
        if getattr(capa, "anillo", False):
            L = k.shape[2]
            W = int(capa.ventana)
            tipo = "v"
        else:
            L = int(capa.cumulative_length)          # ya incluye este trozo (update antes de la atencion)
            k, v = k[:, :, :L], v[:, :, :L]
            W = 0
            tipo = "g"
        prev = L - T
        if _FLEX["off"] is None:
            _FLEX["off"] = torch.zeros(3, dtype=torch.int32, device=q.device)
        off = _FLEX["off"]
        if W:
            off[1:3].copy_(torch.tensor([prev, W], dtype=torch.int32), non_blocking=True)
        else:
            off[0:1].fill_(prev)
        clave = (tipo, T, L, W)
        bm = _FLEX["mascaras"].get(clave)
        if bm is None:
            if len(_FLEX["mascaras"]) > 64:
                _FLEX["mascaras"].clear()
            bm = _FLEX["mascaras"][clave] = _mascara_bloques(T, L, W, q.device)
        # Con GQA y trozos cortos (<= 512, o el ultimo del prompt) PyTorch elige su kernel de decode, que no compila con bloques de 128.
        return _FLEX["fn"](q, k, v, block_mask=bm, scale=mod.scaling, enable_gqa=True,
                           kernel_options={"FORCE_USE_FLEX_ATTENTION": True})
    except torch.OutOfMemoryError:
        raise                                        # falta de VRAM: no es un fallo de FlexAttention, no desactivarla
    except Exception as e:  # noqa: BLE001 - cualquier fallo de compilacion: se vuelve a SDPA para siempre
        if "out of memory" in str(e).lower():
            raise
        _FLEX["fallo"] = True
        print(f"[!] FlexAttention no disponible ({type(e).__name__}: {str(e)[:120]}); prefill con SDPA.")
        return None


def instalar() -> bool:
    """Sustituye los forward de MuseGlimmerText* y MuseGlimmerModel por versiones fusionadas."""
    if os.environ.get("XEIRON_SIN_FUSION") == "1":
        return False
    try:
        from transformers.models.muse_glimmer import modeling_muse_glimmer as M
    except Exception:
        return False
    if _ORIG:
        return True

    from nucleo.transformer import fusion_qwen3_te as fq3
    from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import gemv_unidas

    _ORIG.update(
        rms=M.MuseGlimmerRMSNorm.forward,
        crms=M.MuseGlimmerTextCenteredRMSNorm.forward,
        attn=M.MuseGlimmerTextAttention.forward,
        mlp=M.MuseGlimmerTextMLP.forward,
        capa=M.MuseGlimmerTextDecoderLayer.forward,
        mm=M.MuseGlimmerModel.forward,
    )

    def _ok(t: torch.Tensor) -> bool:
        return t.is_cuda and t.dtype == torch.bfloat16 and not t.requires_grad

    def rms_fwd(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not _ok(hidden_states):
            return _ORIG["rms"](self, hidden_states)
        return rms_fusionado(hidden_states, self.weight if self.with_scale else None, self.variance_epsilon)

    def crms_fwd(self, x: torch.Tensor) -> torch.Tensor:
        if not _ok(x):
            return _ORIG["crms"](self, x)
        return centered_rms_fusionado(x, self.weight, self.eps, residual=None)

    def mlp_fwd(self, x: torch.Tensor) -> torch.Tensor:
        if not _ok(x):
            return _ORIG["mlp"](self, x)
        # Prefill: gate+up concatenados en GEMM int8 si aplica
        if x.numel() // x.shape[-1] > 64:
            res = fq3.proyecciones((self.gate_proj, self.up_proj), x)
            if res is not None:
                gu, sizes = res
                return self.down_proj(fq3.silu_mul_cat(gu, sizes[0]))
        else:                                       # decode y verificacion: gate+up en un solo lanzamiento (unir_filas al cargar)
            res = gemv_unidas((self.gate_proj, self.up_proj), x)
            if res is not None:
                return self.down_proj(fq3.silu_mul_cat(res[0], res[1][0]))
        g = self.gate_proj(x)
        u = self.up_proj(x)
        return self.down_proj(fq3.silu_mul(g, u))

    def attn_fwd(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask=None,
        cache=None,
        **kwargs,
    ):
        if not _ok(hidden_states):
            return _ORIG["attn"](
                self, hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        B, T = input_shape[0], input_shape[1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        qkvg = None
        if T > 64:
            res = fq3.proyecciones((self.q_proj, self.k_proj, self.v_proj, self.gate_proj), hidden_states)
            if res is not None:
                cat_y, sizes = res
                q_raw, k_raw, v_raw, gate_raw = cat_y.split(sizes, dim=-1)
                qkvg = (q_raw, k_raw, v_raw, gate_raw)
        if qkvg is None:
            res = gemv_unidas((self.q_proj, self.k_proj, self.v_proj), hidden_states) if T <= 16 else None
            if res is not None:
                q_raw, k_raw, v_raw = res[0].split(res[1], dim=-1)
            else:
                q_raw = self.q_proj(hidden_states)
                k_raw = self.k_proj(hidden_states)
                v_raw = self.v_proj(hidden_states)
            gate_raw = self.gate_proj(hidden_states)

        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        query_states = qk_norm_rope_fusionado(
            q_raw.view(hidden_shape),
            self.qk_norm.variance_epsilon,
            escala=self.qk_scale_factor,
            cos=cos,
            sin=sin,
        )
        key_states = qk_norm_rope_fusionado(
            k_raw.view(hidden_shape),
            self.qk_norm.variance_epsilon,
            escala=1.0,
            cos=cos,
            sin=sin,
        )
        value_states = v_raw.view(hidden_shape).transpose(1, 2).contiguous()

        capa = cache.layers[self.layer_idx] if cache is not None else None
        # Cache global con enrejado (Code_Cpp/kv_enr.py): se comprime el token (o los T de la verificacion) y la atencion lee los codigos.
        if getattr(capa, "es_enr", False) and capa.is_initialized and (capa.verificando or T == 1):
            pos = capa.pos_ext if capa.verificando else capa.cumulative_length.reshape(1).to(torch.int64)
            capa.escribir(key_states, value_states, pos)
            o = capa.atender(query_states, pos, self.scaling, anc=getattr(capa, "anc", None) if capa.verificando else None)
            if not capa.verificando:
                capa.cumulative_length.add_(1)
            return self.o_proj(mul_sigmoid_fusionado(o.reshape(*input_shape, -1), gate_raw)), None
        # Verificacion especulativa (decode_dflash_muse): T consultas a la vez, cada una con su mascara causal o de ventana; longitud en tensor.
        if getattr(capa, "verificando", False):
            from nucleo.transformer.Code_Triton.atencion_multi import atencion_multi
            if getattr(capa, "es_cuant", False):
                capa.escribir(key_states, value_states)
                o = atencion_multi(query_states[0].transpose(0, 1), capa.k_q, capa.v_q, capa.pos_ext.to(torch.int32), self.scaling, k_s=capa.k_s, v_s=capa.v_s,
                                   anc=getattr(capa, "anc", None), prof=getattr(capa, "prof", None))
                return self.o_proj(mul_sigmoid_fusionado(o.reshape(*input_shape, -1), gate_raw)), None
            k_c, v_c = cache.update(key_states, value_states, self.layer_idx)
            anillo = getattr(capa, "anillo", False)
            o = atencion_multi(query_states[0].transpose(0, 1), k_c, v_c, capa.pos_ext.to(torch.int32), self.scaling,
                               ring=anillo, ventana=int(capa.ventana) if anillo else 0,
                               anc=getattr(capa, "anc", None), prof=getattr(capa, "prof", None))
            return self.o_proj(mul_sigmoid_fusionado(o.reshape(*input_shape, -1), gate_raw)), None
        # Decode con la cache global en int8 o int4: el kernel la lee directamente. Por update() se descuantizaba la cache ENTERA a bf16 en
        # cada token (A4-S a 100K: 32,7 tok/s y ~200 MiB mas en el grafo).
        if (T == 1 and getattr(capa, "es_cuant", False) and not getattr(capa, "anillo", False) and capa.modo != "fp8"
                and getattr(capa, "is_initialized", False) and not os.environ.get("XEIRON_SIN_ATENCION_TRITON")):
            from nucleo.transformer.Code_Triton.atencion_decode import atencion_decode, aplicable
            if aplicable(query_states, capa.k_q):
                from nucleo.transformer.tools.cache_kv_cuant import _cuantizar
                kq, ks = _cuantizar(key_states, capa.modo_k)
                vq, vs = _cuantizar(value_states, capa.modo_v)
                idx = capa.cumulative_length.reshape(1)
                for dst, src in ((capa.k_q, kq), (capa.v_q, vq), (capa.k_s, ks), (capa.v_s, vs)):
                    dst.index_copy_(2, idx, src)
                capa.cumulative_length.add_(1)
                o = atencion_decode(query_states, capa.k_q, capa.v_q, capa.cumulative_length.to(torch.int32).reshape(1), self.scaling,
                                    capa.k_s, capa.v_s)
                attn_out = mul_sigmoid_fusionado(o.transpose(1, 2).reshape(*input_shape, -1), gate_raw)
                return self.o_proj(attn_out), None
        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        # Decode (T == 1): split-KV apto para CUDA Graph (anillo y global)
        if (
            capa is not None
            and T == 1
            and not os.environ.get("XEIRON_SIN_ATENCION_TRITON")
            and getattr(capa, "is_initialized", False)
            and key_states.shape[2] == capa.max_cache_len
        ):
            from nucleo.transformer.Code_Triton.atencion_decode import atencion_decode, aplicable

            if aplicable(query_states, key_states):
                if getattr(capa, "anillo", False):
                    n_valid = capa.cumulative_length.clamp(max=capa.max_cache_len).to(torch.int32).reshape(1)
                else:
                    n_valid = capa.cumulative_length.to(torch.int32).reshape(1)
                o = atencion_decode(query_states, key_states, value_states, n_valid, self.scaling)
                attn_out = o.transpose(1, 2).reshape(*input_shape, -1)
                attn_out = mul_sigmoid_fusionado(attn_out, gate_raw)
                return self.o_proj(attn_out), None

        # Prefill (T > 1) o fallback sin split-KV
        if capa is not None and T > 1:
            o = _atencion_flex(self, query_states, key_states, value_states, capa, T)
            if o is not None:
                attn_out = o.transpose(1, 2).reshape(*input_shape, -1)
                attn_out = mul_sigmoid_fusionado(attn_out, gate_raw)
                return self.o_proj(attn_out), None
            if getattr(capa, "anillo", False):
                L_kv = key_states.shape[2]
                prev_n = L_kv - T
                W = int(capa.ventana)
                if prev_n == 0 and T <= W:
                    attn_out = F.scaled_dot_product_attention(
                        query_states, key_states, value_states,
                        is_causal=True, scale=self.scaling, enable_gqa=True,
                    )
                else:
                    q_idx = prev_n + torch.arange(T, device=hidden_states.device)[:, None]
                    k_idx = torch.arange(L_kv, device=hidden_states.device)[None, :]
                    dk = q_idx - k_idx
                    mask = (dk >= 0) & (dk < W)
                    attn_out = F.scaled_dot_product_attention(
                        query_states, key_states, value_states,
                        attn_mask=mask, scale=self.scaling, enable_gqa=True,
                    )
            else:
                from nucleo.transformer.tools import cache_anillo as _ca
                valid_len = T if _ca.DESDE_CERO else int(capa.cumulative_length)   # en el grafo del prefill: cache vacia
                k_use = key_states[:, :, :valid_len]
                v_use = value_states[:, :, :valid_len]
                if valid_len == T:
                    attn_out = F.scaled_dot_product_attention(
                        query_states, k_use, v_use,
                        is_causal=True, scale=self.scaling, enable_gqa=True,
                    )
                else:
                    from torch.nn.attention.bias import causal_lower_right
                    attn_out = F.scaled_dot_product_attention(
                        query_states, k_use, v_use,
                        attn_mask=causal_lower_right(T, valid_len),
                        scale=self.scaling, enable_gqa=True,
                    )
            attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1)
            attn_out = mul_sigmoid_fusionado(attn_out, gate_raw)
            return self.o_proj(attn_out), None

        # Camino general (sin cache o fallback)
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        attn_iface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, M.eager_attention_forward)
        attn_out, attn_weights = attn_iface(
            self, query_states, key_states, value_states, attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        attn_out = attn_out.reshape(*input_shape, -1)
        attn_out = mul_sigmoid_fusionado(attn_out, gate_raw)
        return self.o_proj(attn_out), attn_weights

    def capa_fwd(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        if not _ok(hidden_states):
            return _ORIG["capa"](
                self, hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h, _ = self.self_attn(
            hidden_states=h,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        n_pa = self.post_attention_layernorm
        h = centered_rms_fusionado(h, n_pa.weight, n_pa.eps, residual=residual)
        residual = h
        h = self.pre_feedforward_layernorm(h)
        h = self.mlp(h)
        n_pf = self.post_feedforward_layernorm
        return centered_rms_fusionado(h, n_pf.weight, n_pf.eps, residual=residual)

    def mm_fwd(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        # En modo solo texto en CUDA evitamos `llm_input_ids[multimodal_mask] = 0` (indexado booleano incompatible con CUDA Graph).
        if (
            pixel_values is None
            and pixel_values_videos is None
            and mm_encoder_outputs is None
            and input_ids is not None
            and inputs_embeds is None
            and input_ids.is_cuda
        ):
            mm_mask = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
            llm_ids = torch.where(mm_mask, 0, input_ids)
            embeds = self.get_input_embeddings()(llm_ids)
            outputs = self.language_model(
                input_ids=None,
                position_ids=position_ids,
                attention_mask=attention_mask,
                cache=cache,
                inputs_embeds=embeds,
                use_cache=use_cache,
                **kwargs,
            )
            return M.MuseGlimmerModelOutputWithPast(**outputs, image_outputs=None, video_outputs=None)
        return _ORIG["mm"](
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    M.MuseGlimmerRMSNorm.forward = rms_fwd
    M.MuseGlimmerTextCenteredRMSNorm.forward = crms_fwd
    M.MuseGlimmerTextMLP.forward = mlp_fwd
    M.MuseGlimmerTextAttention.forward = attn_fwd
    M.MuseGlimmerTextDecoderLayer.forward = capa_fwd
    M.MuseGlimmerModel.forward = mm_fwd
    return True


def desinstalar() -> None:
    if not _ORIG:
        return
    from transformers.models.muse_glimmer import modeling_muse_glimmer as M

    M.MuseGlimmerRMSNorm.forward = _ORIG["rms"]
    M.MuseGlimmerTextCenteredRMSNorm.forward = _ORIG["crms"]
    M.MuseGlimmerTextMLP.forward = _ORIG["mlp"]
    M.MuseGlimmerTextAttention.forward = _ORIG["attn"]
    M.MuseGlimmerTextDecoderLayer.forward = _ORIG["capa"]
    M.MuseGlimmerModel.forward = _ORIG["mm"]
    _ORIG.clear()
