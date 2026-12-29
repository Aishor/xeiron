# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
fusion_qwen3_5.py
===============================================================================
Kernels fusionados para Qwen3.5/3.8 de texto (HF `modeling_qwen3_5`, model_type qwen3_5_text; el 27B de produccion).
Perfil de partida (A3-S, decode normal, CUDA Graph, 2026-11-27): 24,4 ms/token, 4561 lanzamientos; GEMV 14,8 ms, el resto
son normas, copias y la atencion SDPA que recorre toda la cache reservada.

  rms1p        RMSNorm de Qwen3.5: (x/rms(x)) * (1 + w), todo en fp32 y un solo redondeo a bf16 (igual que HF)
  add_rms1p    h = res + y (bf16) ; n = rms1p(h)                    (residual + post_attention_layernorm)
  silu_mul     silu(gate) * up                                       (reutilizado de fusion_qwen3_te)
  GDN decode   1 token con estado: conv causal (4 tomas) + silu + desplazamiento del estado en UN kernel; beta/g en otro;
               el kernel recurrente de fla se llama con GVA nativo (sin repeat_interleave de q/k) y con el estado EN SITIO
               (sin tensor nuevo + copia a la cache). Se replican los redondeos de HF (beta = sigmoid en bf16, g en fp32).
  atencion     decode de 1 token con StaticCache: atencion split-KV de Code_Triton/atencion_decode.py, que lee solo las
               posiciones validas (SDPA recorria los max_len huecos). Necesita la posicion actual en un tensor de la GPU:
               `fijar_posicion(t)` (lo hace DecodificadorGrafo).

  mascara      la atencion se registra como "xeiron_q35" en ALL_ATTENTION_FUNCTIONS y TAMBIEN en
               ALL_MASK_ATTENTION_FUNCTIONS (mascara de SDPA). Sin lo segundo HF no crea mascara para un nombre que no
               conoce y las pasadas de varios tokens (verificacion MTP, prefill por trozos) pierden la causalidad SIN error.

Activacion: por defecto desde 2026-11-27 en generate_qwen_xeiron.cargar_modelo_xeiron (solo model_type qwen3_5*, en GPU).
Opt-out: XEIRON_FUSION_Q35=0 (no se instala), XEIRON_SIN_FUSION=1 o XEIRON_FUSION_LLM=0 (todo),
         XEIRON_FUSION_Q35_{NORM,GDN,ATTN,MLP}=0 por pieza.
Fuera del caso rapido (T>1, sin estado, CPU, dtype distinto) cada pieza cae al forward original de HF.
===============================================================================
"""
from __future__ import annotations

import inspect
import os

import torch
import triton
import triton.language as tl

_ORIG: dict = {}
_POS = None                      # tensor int64 [1] con la posicion del token que se decodifica (la fija el decodificador)
_K_REC_2D: bool | None = None    # cachea si el kernel recurrente de fla usa grid 2D (program_id(1)) o 1D
_NORM = os.environ.get("XEIRON_FUSION_Q35_NORM", "1") != "0"
_GDN = os.environ.get("XEIRON_FUSION_Q35_GDN", "1") != "0"
_ATTN = os.environ.get("XEIRON_FUSION_Q35_ATTN", "1") != "0"
_MLP = os.environ.get("XEIRON_FUSION_Q35_MLP", "1") != "0"


def fijar_posicion(pos: torch.Tensor | None) -> None:
    global _POS
    _POS = pos


def _ok(x: torch.Tensor) -> bool:
    return x.is_cuda and x.dtype == torch.bfloat16 and not x.requires_grad


# ------------------------------------------------------------------ normas
@triton.jit
def _rms1p_kernel(X, W, OUT, D, stride_x, eps, BLOCK: tl.constexpr):
    fila = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    x = tl.load(X + fila * stride_x + cols, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + fila * D + cols, ((x * r) * (1.0 + w)).to(tl.bfloat16), mask=m)


@triton.jit
def _add_rms1p_kernel(RES, Y, W, OUT_H, OUT_N, D, stride_r, stride_y, eps, BLOCK: tl.constexpr):
    fila = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    a = tl.load(RES + fila * stride_r + cols, mask=m, other=0.0).to(tl.float32)
    b = tl.load(Y + fila * stride_y + cols, mask=m, other=0.0).to(tl.float32)
    h = (a + b).to(tl.bfloat16)
    tl.store(OUT_H + fila * D + cols, h, mask=m)
    x = h.to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT_N + fila * D + cols, ((x * r) * (1.0 + w)).to(tl.bfloat16), mask=m)


def rms1p(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    D = x.shape[-1]
    x2 = x.reshape(-1, D)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    out = torch.empty((x2.shape[0], D), dtype=x.dtype, device=x.device)
    _rms1p_kernel[(x2.shape[0],)](x2, w, out, D, x2.stride(0), eps, BLOCK=triton.next_power_of_2(D))
    return out.reshape(x.shape)


def add_rms1p(res: torch.Tensor, y: torch.Tensor, w: torch.Tensor, eps: float):
    D = res.shape[-1]
    r2, y2 = res.reshape(-1, D), y.reshape(-1, D)
    if r2.stride(-1) != 1:
        r2 = r2.contiguous()
    if y2.stride(-1) != 1:
        y2 = y2.contiguous()
    h = torch.empty((r2.shape[0], D), dtype=res.dtype, device=res.device)
    n = torch.empty_like(h)
    _add_rms1p_kernel[(r2.shape[0],)](r2, y2, w, h, n, D, r2.stride(0), y2.stride(0), eps, BLOCK=triton.next_power_of_2(D))
    return h.reshape(res.shape), n.reshape(res.shape)


# ------------------------------------------------------------------ GDN, 1 token
@triton.jit
def _rbf(v):
    u = v.to(tl.int32, bitcast=True)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & -65536
    return u.to(tl.float32, bitcast=True)


@triton.jit
def _conv_paso_kernel(X, ST, W, OUT, C, s_sc, s_wc, S: tl.constexpr, KW: tl.constexpr, BLOCK: tl.constexpr):
    """X [C] bf16 entrada nueva; ST [C, S] estado (las S ultimas entradas); W [C, KW]. Ventana = (estado + x)[-KW:].
    out = silu(conv) con redondeo a bf16 tras la conv y tras la silu; estado <- (estado + x)[-S:]."""
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = c < C
    x = tl.load(X + c, mask=m, other=0.0)
    acc = tl.zeros([BLOCK], tl.float32)
    for j in tl.static_range(KW - 1):
        sv = tl.load(ST + c * s_sc + (S - (KW - 1) + j), mask=m, other=0.0).to(tl.float32)
        acc += sv * tl.load(W + c * s_wc + j, mask=m, other=0.0).to(tl.float32)
    acc += x.to(tl.float32) * tl.load(W + c * s_wc + (KW - 1), mask=m, other=0.0).to(tl.float32)
    y = _rbf(acc)
    tl.store(OUT + c, (y * tl.sigmoid(y)).to(tl.bfloat16), mask=m)
    for j in tl.static_range(S - 1):
        v = tl.load(ST + c * s_sc + (j + 1), mask=m, other=0.0)
        tl.store(ST + c * s_sc + j, v, mask=m)
    tl.store(ST + c * s_sc + (S - 1), x, mask=m)


@triton.jit
def _beta_g_kernel(B, A, ALOG, DTB, BETA, G, N, HV: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    i_hv = i % HV
    b = tl.load(B + i, mask=m, other=0.0).to(tl.float32)
    tl.store(BETA + i, tl.sigmoid(b).to(tl.bfloat16), mask=m)                 # HF: b.sigmoid() en bf16
    a = tl.load(A + i, mask=m, other=0.0).to(tl.float32)
    z = a + tl.load(DTB + i_hv, mask=m, other=0.0).to(tl.float32)
    sp = tl.where(z > 20.0, z, tl.log(1.0 + tl.exp(z)))                     # F.softplus(beta=1, threshold=20)
    g = -tl.exp(tl.load(ALOG + i_hv, mask=m, other=0.0).to(tl.float32)) * sp
    tl.store(G + i, g, mask=m)


def _puede_proy_ba(mod) -> bool:
    pb, pa = getattr(mod, "in_proj_b", None), getattr(mod, "in_proj_a", None)
    return (
        isinstance(pb, torch.nn.Linear)
        and isinstance(pa, torch.nn.Linear)
        and pb.bias is None
        and pa.bias is None
        and pb.weight.dtype == torch.bfloat16
        and pa.weight.dtype == torch.bfloat16
        and pb.weight.is_contiguous()
        and pa.weight.is_contiguous()
        and pb.in_features == mod.hidden_size
        and pa.in_features == mod.hidden_size
        and pb.out_features == mod.num_v_heads
        and pa.out_features == mod.num_v_heads
    )


@triton.jit
def _proy_ba_beta_g_kernel(
    X, WB, WA, ALOG, DTB, BETA, G,
    D: tl.constexpr, HV: tl.constexpr, T: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Fusiona in_proj_b + in_proj_a ([T, D] @ [D, HV] bf16) + sigmoid/softplus en 1 kernel."""
    pid = tl.program_id(0)
    es_b = pid < HV
    hv = tl.where(es_b, pid, pid - HV)
    w_ptr = tl.where(es_b, WB, WA) + hv * D

    acc0 = 0.0
    acc1 = 0.0
    acc2 = 0.0
    acc3 = 0.0
    for k0 in range(0, D, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        m = offs < D
        w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
        if T >= 1:
            x0 = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
            acc0 += tl.sum(w * x0, axis=0)
        if T >= 2:
            x1 = tl.load(X + D + offs, mask=m, other=0.0).to(tl.float32)
            acc1 += tl.sum(w * x1, axis=0)
        if T >= 3:
            x2 = tl.load(X + 2 * D + offs, mask=m, other=0.0).to(tl.float32)
            acc2 += tl.sum(w * x2, axis=0)
        if T >= 4:
            x3 = tl.load(X + 3 * D + offs, mask=m, other=0.0).to(tl.float32)
            acc3 += tl.sum(w * x3, axis=0)

    if es_b:
        if T >= 1:
            b0 = _rbf(acc0)
            tl.store(BETA + hv, tl.sigmoid(b0).to(tl.bfloat16))
        if T >= 2:
            b1 = _rbf(acc1)
            tl.store(BETA + HV + hv, tl.sigmoid(b1).to(tl.bfloat16))
        if T >= 3:
            b2 = _rbf(acc2)
            tl.store(BETA + 2 * HV + hv, tl.sigmoid(b2).to(tl.bfloat16))
        if T >= 4:
            b3 = _rbf(acc3)
            tl.store(BETA + 3 * HV + hv, tl.sigmoid(b3).to(tl.bfloat16))
    else:
        alog = tl.load(ALOG + hv).to(tl.float32)
        dtb = tl.load(DTB + hv).to(tl.float32)
        neg_exp_a = -tl.exp(alog)
        if T >= 1:
            z0 = _rbf(acc0) + dtb
            sp0 = tl.where(z0 > 20.0, z0, tl.log(1.0 + tl.exp(z0)))
            tl.store(G + hv, neg_exp_a * sp0)
        if T >= 2:
            z1 = _rbf(acc1) + dtb
            sp1 = tl.where(z1 > 20.0, z1, tl.log(1.0 + tl.exp(z1)))
            tl.store(G + HV + hv, neg_exp_a * sp1)
        if T >= 3:
            z2 = _rbf(acc2) + dtb
            sp2 = tl.where(z2 > 20.0, z2, tl.log(1.0 + tl.exp(z2)))
            tl.store(G + 2 * HV + hv, neg_exp_a * sp2)
        if T >= 4:
            z3 = _rbf(acc3) + dtb
            sp3 = tl.where(z3 > 20.0, z3, tl.log(1.0 + tl.exp(z3)))
            tl.store(G + 3 * HV + hv, neg_exp_a * sp3)


@triton.jit
def _conv_multi_kernel(
    X, ST, W, OUT, C, s_xt, s_sc, s_wc, s_ot,
    T: tl.constexpr, S: tl.constexpr, KW: tl.constexpr, BLOCK: tl.constexpr,
):
    """Conv causal 1D + silu + actualizacion de estado para T tokens consecutivos (T <= MAX_T_GDN)."""
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = c < C
    for t in tl.static_range(T):
        acc = tl.zeros([BLOCK], tl.float32)
        for j in tl.static_range(KW):
            pos = t - (KW - 1) + j
            if pos < 0:
                xv = tl.load(ST + c * s_sc + (S + pos), mask=m, other=0.0).to(tl.float32)
            else:
                xv = tl.load(X + pos * s_xt + c, mask=m, other=0.0).to(tl.float32)
            wv = tl.load(W + c * s_wc + j, mask=m, other=0.0).to(tl.float32)
            acc += xv * wv
        y = _rbf(acc)
        tl.store(OUT + t * s_ot + c, (y * tl.sigmoid(y)).to(tl.bfloat16), mask=m)
    # Actualizar estado ST[c, 0..S-1] con las ultimas S entradas de [ST_prev, X[0..T-1]]
    if T >= S:
        for j in tl.static_range(S):
            v = tl.load(X + (T - S + j) * s_xt + c, mask=m, other=0.0)
            tl.store(ST + c * s_sc + j, v, mask=m)
    else:
        for j in tl.static_range(S - T):
            v = tl.load(ST + c * s_sc + (j + T), mask=m, other=0.0)
            tl.store(ST + c * s_sc + j, v, mask=m)
        for j in tl.static_range(T):
            v = tl.load(X + j * s_xt + c, mask=m, other=0.0)
            tl.store(ST + c * s_sc + (S - T + j), v, mask=m)


@triton.jit
def _gdn_rec_multi_kernel(
    Y_ptr, G_ptr, BETA_ptr, O_ptr, HS, HT_INTER,
    scale, s_yt,
    T: tl.constexpr, H: tl.constexpr, HV: tl.constexpr,
    KD: tl.constexpr, VD: tl.constexpr, KEY_DIM: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr,
    GUARDAR_INTERMEDIOS: tl.constexpr,
):
    """Regla delta recurrente fusionada para T tokens (1 <= T <= MAX_T_GDN), leyendo Q/K/V directo de Y [T, C]."""
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(VD, BV)
    i_v = pid % NV
    i_hv = pid // NV
    i_h = i_hv // (HV // H)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < KD
    mask_v = o_v < VD
    mask_h = mask_k[:, None] & mask_v[None, :]

    p_h = HS + i_hv * KD * VD + o_k[:, None] * VD + o_v[None, :]
    b_h = tl.load(p_h, mask=mask_h, other=0.0).to(tl.float32)

    for t in tl.static_range(T):
        base_y = Y_ptr + t * s_yt
        b_q = tl.load(base_y + i_h * KD + o_k, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(base_y + KEY_DIM + i_h * KD + o_k, mask=mask_k, other=0.0).to(tl.float32)
        b_v = tl.load(base_y + 2 * KEY_DIM + i_hv * VD + o_v, mask=mask_v, other=0.0).to(tl.float32)

        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale

        b_beta = tl.load(BETA_ptr + t * HV + i_hv).to(tl.float32)
        b_g = tl.load(G_ptr + t * HV + i_hv).to(tl.float32)

        b_h = b_h * tl.exp(b_g)
        b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
        b_h = b_h + b_k[:, None] * b_v[None, :]
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(O_ptr + (t * HV + i_hv) * VD + o_v, b_o.to(O_ptr.dtype.element_ty), mask=mask_v)

        if GUARDAR_INTERMEDIOS and t < T - 1:
            p_hi = HT_INTER + t * (HV * KD * VD) + i_hv * KD * VD + o_k[:, None] * VD + o_v[None, :]
            tl.store(p_hi, b_h, mask=mask_h)

    tl.store(p_h, b_h, mask=mask_h)


def _gdn_paso(self, hidden_states, cache_params):
    """Devuelve la salida del GatedDeltaNet para 1 token con estado previo, o None si no aplica."""
    capa = cache_params.layers[self.layer_idx]
    st = capa.conv_states[0]
    hs = capa.recurrent_states[0]
    w = self.conv1d.weight
    if (self.conv1d.bias is not None or hs.dtype != torch.float32 or not hs.is_contiguous() or st.dtype != torch.bfloat16
            or st.stride(-1) != 1 or st.shape[0] != 1 or st.shape[-1] < self.conv_kernel_size - 1 or self.activation not in ("silu", "swish")):
        return None
    from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd_kernel as K_REC
    global _K_REC_2D
    if _K_REC_2D is None:
        _src = getattr(K_REC, "src", None) or getattr(getattr(K_REC, "fn", None), "src", "")
        _K_REC_2D = "program_id(1)" in _src
    dev = hidden_states.device
    C = self.conv_dim
    mixed = self.in_proj_qkv(hidden_states).reshape(C)
    if mixed.stride(0) != 1:
        mixed = mixed.contiguous()
    z = self.in_proj_z(hidden_states)
    HV, H, Kd, Vd = self.num_v_heads, self.num_k_heads, self.head_k_dim, self.head_v_dim
    beta = torch.empty(HV, dtype=torch.bfloat16, device=dev)
    g = torch.empty(HV, dtype=torch.float32, device=dev)
    if _puede_proy_ba(self):
        x2d = hidden_states.reshape(1, self.hidden_size)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        _proy_ba_beta_g_kernel[(2 * HV,)](
            x2d, self.in_proj_b.weight, self.in_proj_a.weight,
            self.A_log, self.dt_bias, beta, g,
            D=self.hidden_size, HV=HV, T=1, BLOCK_K=min(1024, triton.next_power_of_2(self.hidden_size)),
            num_warps=4,
        )
    else:
        b = self.in_proj_b(hidden_states).reshape(-1).contiguous()
        a = self.in_proj_a(hidden_states).reshape(-1).contiguous()
        _beta_g_kernel[(1,)](b, a, self.A_log, self.dt_bias, beta, g, HV, HV=HV, BLOCK=triton.next_power_of_2(HV))
    st2 = st[0]
    w2 = w.reshape(C, -1)
    y = torch.empty(C, dtype=torch.bfloat16, device=dev)
    _conv_paso_kernel[(triton.cdiv(C, 512),)](mixed, st2, w2, y, C, st2.stride(0), w2.stride(0),
                                             S=st.shape[-1], KW=self.conv_kernel_size, BLOCK=512)
    q, k, v = y[:self.key_dim], y[self.key_dim:2 * self.key_dim], y[2 * self.key_dim:]
    o = torch.empty(HV * Vd, dtype=torch.bfloat16, device=dev)
    BK = triton.next_power_of_2(Kd)
    BV = min(8, triton.next_power_of_2(Vd))
    nv = triton.cdiv(Vd, BV)
    grid_rec = (nv, HV) if _K_REC_2D else (nv * HV,)
    K_REC[grid_rec](
        q=q, k=k, v=v, g=g, gk=None, gv=None, beta=beta, A_log=None, dt_bias=None, o=o, h0=hs, ht=hs, cu_seqlens=None,
        scale=Kd ** -0.5, T=1, H=H, HV=HV, K=Kd, V=Vd, BK=BK, BV=BV, IS_BETA_HEADWISE=True, USE_QK_L2NORM_IN_KERNEL=True,
        APPLY_BETA_SIGMOID=False, ALLOW_NEG_EIGVAL=False, STATE_V_FIRST=False, num_warps=1, num_stages=3)
    out = self.norm(o.reshape(-1, Vd), z.reshape(-1, Vd)).reshape(1, 1, -1)
    return self.out_proj(out)


# Tokens por paso con estado previo que atiende el GDN fusionado. decode_mtp lo sube a 8 mientras captura la ronda de copia (prompt lookup).
MAX_T_GDN = 4


def rehacer_gdn(mod, capa, n: int) -> None:
    """Rechazo de una verificacion de mas de 4 tokens: deja la capa como tras procesar solo los n primeros. Guardar un estado por token costaria
    ~150 MB cada uno en el 27B; aqui se parte del estado inicial (mod._rec_ini) y se repite solo la recurrencia con las q/k/v ya calculadas."""
    y, g, beta, mixed, st0 = mod._rehacer
    hs, st = capa.recurrent_states[0], capa.conv_states[0]
    hs.copy_(mod._rec_ini)
    HV, H, Kd, Vd = mod.num_v_heads, mod.num_k_heads, mod.head_k_dim, mod.head_v_dim
    BV = min(8, triton.next_power_of_2(Vd))
    _gdn_rec_multi_kernel[(triton.cdiv(Vd, BV) * HV,)](
        y, g, beta, torch.empty((n, HV * Vd), dtype=torch.bfloat16, device=y.device), hs, hs, Kd ** -0.5, y.stride(0),
        T=n, H=H, HV=HV, KD=Kd, VD=Vd, KEY_DIM=mod.key_dim, BK=triton.next_power_of_2(Kd), BV=BV, GUARDAR_INTERMEDIOS=False, num_warps=1, num_stages=3)
    S = st.shape[-1]
    st[0].copy_(torch.cat([st0, mixed.t()], -1)[:, n:n + S])


def _gdn_paso_multi(self, hidden_states, cache_params):
    """GDN fusionado para 2 <= T <= 4 tokens con estado previo (verificacion MTP):
    evita el fallback a HF (conv_depthwise2d, repeat_interleave, copias y bucle Python)."""
    T = hidden_states.shape[1]
    capa = cache_params.layers[self.layer_idx]
    st = capa.conv_states[0]
    hs = capa.recurrent_states[0]
    w = self.conv1d.weight
    if (self.conv1d.bias is not None or hs.dtype != torch.float32 or not hs.is_contiguous()
            or st.dtype != torch.bfloat16 or st.stride(-1) != 1 or st.shape[0] != 1
            or st.shape[-1] < self.conv_kernel_size - 1 or self.activation not in ("silu", "swish")):
        return None
    dev = hidden_states.device
    C = self.conv_dim
    mixed = self.in_proj_qkv(hidden_states).reshape(T, C)
    if not mixed.is_contiguous():
        mixed = mixed.contiguous()
    z = self.in_proj_z(hidden_states)

    HV, H, Kd, Vd = self.num_v_heads, self.num_k_heads, self.head_k_dim, self.head_v_dim
    n_bg = T * HV
    beta = torch.empty(n_bg, dtype=torch.bfloat16, device=dev)
    g = torch.empty(n_bg, dtype=torch.float32, device=dev)
    if _puede_proy_ba(self):
        x2d = hidden_states.reshape(T, self.hidden_size)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        for i in range(0, T, 4):                    # el kernel lleva escritos hasta 4 tokens
            _proy_ba_beta_g_kernel[(2 * HV,)](
                x2d[i:], self.in_proj_b.weight, self.in_proj_a.weight,
                self.A_log, self.dt_bias, beta[i * HV:], g[i * HV:],
                D=self.hidden_size, HV=HV, T=min(4, T - i), BLOCK_K=min(1024, triton.next_power_of_2(self.hidden_size)),
                num_warps=4,
            )
    else:
        b = self.in_proj_b(hidden_states).reshape(n_bg).contiguous()
        a = self.in_proj_a(hidden_states).reshape(n_bg).contiguous()
        blk_bg = min(256, triton.next_power_of_2(n_bg))
        _beta_g_kernel[(triton.cdiv(n_bg, blk_bg),)](
            b, a, self.A_log, self.dt_bias, beta, g, n_bg, HV=HV, BLOCK=blk_bg,
        )

    st2 = st[0]
    w2 = w.reshape(C, -1)
    largo = T > 4
    if largo:
        st0 = st2.clone()
        self._rec_ini.copy_(hs)
    y = torch.empty((T, C), dtype=torch.bfloat16, device=dev)
    _conv_multi_kernel[(triton.cdiv(C, 512),)](
        mixed, st2, w2, y, C, mixed.stride(0), st2.stride(0), w2.stride(0), y.stride(0),
        T=T, S=st.shape[-1], KW=self.conv_kernel_size, BLOCK=512,
    )

    o = torch.empty((T, HV * Vd), dtype=torch.bfloat16, device=dev)

    if largo:
        self._rehacer = (y, g, beta, mixed, st0)
    guardar_inter = bool(getattr(self, "_parcheado_mtp", False)) and not largo
    if guardar_inter:
        bufs = self.__dict__.setdefault("_estados_tras_buf", {})
        buf = bufs.get(T)
        if buf is None or buf.device != dev:
            buf = torch.empty((T - 1, 1, HV, Kd, Vd), dtype=torch.float32, device=dev)
            bufs[T] = buf
        self._estados_tras = [buf[j] for j in range(T - 1)]
        ht_inter = buf
    else:
        ht_inter = hs

    BK = triton.next_power_of_2(Kd)
    BV = min(8, triton.next_power_of_2(Vd))
    nv = triton.cdiv(Vd, BV)
    _gdn_rec_multi_kernel[(nv * HV,)](
        y, g, beta, o, hs, ht_inter,
        Kd ** -0.5, y.stride(0),
        T=T, H=H, HV=HV, KD=Kd, VD=Vd, KEY_DIM=self.key_dim, BK=BK, BV=BV,
        GUARDAR_INTERMEDIOS=guardar_inter,
        num_warps=1, num_stages=3,
    )
    out = self.norm(o.reshape(-1, Vd), z.reshape(-1, Vd)).reshape(1, T, -1)
    return self.out_proj(out)


# ------------------------------------------------------------------ parches
def _parchear() -> None:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    from nucleo.transformer.fusion_qwen3_te import silu_mul
    _ORIG.update({"norm": M.Qwen3_5RMSNorm.forward, "capa": M.Qwen3_5DecoderLayer.forward, "mlp": M.Qwen3_5MLP.forward,
                  "gdn": M.Qwen3_5GatedDeltaNet.forward, "attn_fn": M.ALL_ATTENTION_FUNCTIONS})
    o_norm, o_capa, o_mlp, o_gdn = _ORIG["norm"], _ORIG["capa"], _ORIG["mlp"], _ORIG["gdn"]
    # transformers 5.25 llama "cache" a lo que antes era past_key_values (capa y atencion) y cache_params (GDN)
    kw_capa = "cache" if "cache" in inspect.signature(o_capa).parameters else "past_key_values"
    kw_gdn = "cache" if "cache" in inspect.signature(o_gdn).parameters else "cache_params"

    def f_norm(self, x):
        if not _NORM or not _ok(x):
            return o_norm(self, x)
        return rms1p(x, self.weight, self.eps)

    def f_mlp(self, x):
        if not _MLP or not _ok(x) or self.config.hidden_act not in ("silu", "swish"):
            return o_mlp(self, x)
        return self.down_proj(silu_mul(self.gate_proj(x), self.up_proj(x)))

    # transformers 5.25 llama "cache" a lo que antes era past_key_values (capa y atencion) y cache_params (GDN)
    kw_capa = "cache" if "cache" in inspect.signature(o_capa).parameters else "past_key_values"
    kw_gdn = "cache" if "cache" in inspect.signature(o_gdn).parameters else "cache_params"

    def f_gdn(self, hidden_states, cache_params=None, attention_mask=None, cache=None, **kwargs):
        cache_params = cache if cache is not None else cache_params
        if (_GDN and _ok(hidden_states) and hidden_states.shape[0] == 1 and 1 <= hidden_states.shape[1] <= MAX_T_GDN
                and cache_params is not None and cache_params.has_previous_state(self.layer_idx)):
            r = _gdn_paso(self, hidden_states, cache_params) if hidden_states.shape[1] == 1 else _gdn_paso_multi(self, hidden_states, cache_params)
            if r is not None:
                return r
        return o_gdn(self, hidden_states, attention_mask=attention_mask, **{kw_gdn: cache_params}, **kwargs)

    def f_capa(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None, past_key_values=None, cache=None, **kwargs):
        past_key_values = cache if cache is not None else past_key_values
        if not _NORM or not _ok(hidden_states):
            return o_capa(self, hidden_states, position_embeddings, attention_mask=attention_mask, position_ids=position_ids,
                          **{kw_capa: past_key_values}, **kwargs)
        residual = hidden_states
        h = rms1p(hidden_states, self.input_layernorm.weight, self.input_layernorm.eps)
        if self.block_type == "linear_attention":
            h = self.linear_attn(hidden_states=h, attention_mask=attention_mask, **{kw_gdn: past_key_values}, **kwargs)
        else:
            h, _ = self.self_attn(hidden_states=h, attention_mask=attention_mask, position_ids=position_ids,
                                  position_embeddings=position_embeddings, **{kw_capa: past_key_values}, **kwargs)
        h2, n = add_rms1p(residual, h, self.post_attention_layernorm.weight, self.post_attention_layernorm.eps)
        return h2 + self.mlp(n)

    M.Qwen3_5RMSNorm.forward = f_norm
    M.Qwen3_5MLP.forward = f_mlp
    M.Qwen3_5GatedDeltaNet.forward = f_gdn
    M.Qwen3_5DecoderLayer.forward = f_capa

    # atencion de decode: se registra una implementacion propia que delega en SDPA salvo en decode de 1 token con StaticCache
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF
    sdpa = AF["sdpa"]

    def atencion_xeiron(module, query, key, value, attention_mask, **kw):
        if _ATTN and _POS is not None and query.shape[2] == 1 and query.shape[0] == 1 and _ok(query) and key.shape[2] > 1:
            from nucleo.transformer.Code_Triton.atencion_decode import atencion_decode, aplicable
            if aplicable(query, key):
                n = (_POS.reshape(-1)[-1:] + 1).to(torch.int32)
                o = atencion_decode(query, key, value, n, kw.get("scaling") or module.scaling)
                return o.transpose(1, 2), None
        return sdpa(module, query, key, value, attention_mask, **kw)

    AF.register("xeiron_q35", atencion_xeiron)
    # Sin esto HF no crea mascara para un nombre desconocido (masking_utils: "no mask needed") y las pasadas de VARIOS
    # tokens con StaticCache (verificacion MTP, prefill por trozos) pierden la causalidad. Misma mascara que SDPA.
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS as MF
    MF.register("xeiron_q35", MF["sdpa"])


def activar(modelo=None, forzar: bool = False) -> bool:
    """Parchea las clases HF y, si se pasa el modelo, le pone la atencion 'xeiron_q35' (cae a SDPA fuera del decode)."""
    if not forzar and (os.environ.get("XEIRON_SIN_FUSION") or os.environ.get("XEIRON_FUSION_LLM", "1") == "0"):
        return False
    if not _ORIG:
        _parchear()
    if modelo is not None:
        cfg = modelo.config.get_text_config() if hasattr(modelo.config, "get_text_config") else modelo.config
        if getattr(cfg, "_attn_implementation", None) == "sdpa":
            cfg._attn_implementation = "xeiron_q35"
            modelo.config._attn_implementation = "xeiron_q35"
    return True


def desactivar() -> None:
    if not _ORIG:
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    M.Qwen3_5RMSNorm.forward = _ORIG["norm"]
    M.Qwen3_5DecoderLayer.forward = _ORIG["capa"]
    M.Qwen3_5MLP.forward = _ORIG["mlp"]
    M.Qwen3_5GatedDeltaNet.forward = _ORIG["gdn"]
    _ORIG.clear()
