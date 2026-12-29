# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
fusion_qwen3_te.py
===============================================================================
Kernels Triton que fusionan las operaciones pequenas del bloque de Qwen3 (HF `modeling_qwen3`) para el LLM usado como text encoder
(Z-Image-Turbo: Qwen3-4B; Krea-2-Turbo: la misma familia). Perfil de partida (.xeiron 4b, prefill de 512 tokens, 2026-11-23): ~5300
lanzamientos de kernel por forward; la GPU trabaja ~123 ms pero la pared son ~213 ms (limitado por lanzamiento).

  rms          rmsnorm(x) * w                                       (input_layernorm, norma final; HF: 6 kernels -> 1)
  add_rms      h = res + y ; n = rmsnorm(h) * w                     (residual + post_attention_layernorm; devuelve h y n)
  silu_mul     silu(gate) * up                                       (Qwen3MLP)
  qk_norm_rope rope(rmsnorm_por_cabeza(q|k) * w), escrito ya en el    (q_norm/k_norm + rotary + transpose a (B, H, T, D); ~13 kernels -> 1)
               layout (B, H, T, D) que consume la atencion

Se replican los redondeos intermedios a bf16 de HF (normalizado -> bf16 -> * peso; cada producto de RoPE -> bf16; suma -> bf16), de
modo que el resultado coincide con el original salvo ulps de rsqrt/silu.

Activar: `activar()` (o XEIRON_FUSION_LLM=1 donde lo lea el motor). Solo actua con CUDA + bf16 y sin gradiente; la atencion con
`past_key_values` (decodificacion con cache) sigue con el forward original. `desactivar()` restaura las clases.
===============================================================================
"""
from __future__ import annotations

import inspect
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _rbf(v):
    """Redondea un fp32 a bf16 (al par mas cercano) y lo devuelve como fp32, con aritmetica ENTERA: el compilador no puede fusionar
    producto y suma en una multiplicacion-suma de un solo redondeo (con .to(bf16).to(fp32) lo hacia: 15 % de elementos a 1 ulp en el RoPE)."""
    u = v.to(tl.int32, bitcast=True)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & -65536
    return u.to(tl.float32, bitcast=True)


@triton.jit
def _rms_kernel(X, W, OUT, D, stride_x, eps, BLOCK: tl.constexpr):
    fila = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    x = tl.load(X + fila * stride_x + cols, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    n = (x * r).to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + fila * D + cols, (n * w).to(tl.bfloat16), mask=m)


@triton.jit
def _add_rms_kernel(RES, Y, W, OUT_H, OUT_N, D, stride_r, stride_y, eps, BLOCK: tl.constexpr):
    fila = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    a = tl.load(RES + fila * stride_r + cols, mask=m, other=0.0).to(tl.float32)
    b = tl.load(Y + fila * stride_y + cols, mask=m, other=0.0).to(tl.float32)
    h = (a + b).to(tl.bfloat16)
    tl.store(OUT_H + fila * D + cols, h, mask=m)
    x = h.to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    n = (x * r).to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT_N + fila * D + cols, (n * w).to(tl.bfloat16), mask=m)


@triton.jit
def _silu_mul_kernel(A, B, OUT, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    a = tl.load(A + i, mask=m, other=0.0).to(tl.float32)
    s = (a * tl.sigmoid(a)).to(tl.bfloat16).to(tl.float32)
    b = tl.load(B + i, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + i, (s * b).to(tl.bfloat16), mask=m)


@triton.jit
def _silu_mul_cat_kernel(Y, OUT, I, stride_y, stride_o, BLOCK: tl.constexpr):
    fila = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = cols < I
    a = tl.load(Y + fila * stride_y + cols, mask=m, other=0.0).to(tl.float32)
    s = (a * tl.sigmoid(a)).to(tl.bfloat16).to(tl.float32)
    b = tl.load(Y + fila * stride_y + I + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + fila * stride_o + cols, (s * b).to(tl.bfloat16), mask=m)


@triton.jit
def _qk_norm_rope_kernel(X, W, COS, SIN, OUT, T, H, stride_xr, eps, HALF: tl.constexpr):
    fila = tl.program_id(0)          # b * T + t
    h = tl.program_id(1)
    b = fila // T
    t = fila - b * T
    d = tl.arange(0, HALF)
    base = X + fila * stride_xr + h * (2 * HALF)
    x1 = tl.load(base + d).to(tl.float32)
    x2 = tl.load(base + HALF + d).to(tl.float32)
    r = tl.rsqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / (2 * HALF) + eps)
    w1 = tl.load(W + d).to(tl.float32)
    w2 = tl.load(W + HALF + d).to(tl.float32)
    y1 = ((x1 * r).to(tl.bfloat16).to(tl.float32) * w1).to(tl.bfloat16).to(tl.float32)
    y2 = ((x2 * r).to(tl.bfloat16).to(tl.float32) * w2).to(tl.bfloat16).to(tl.float32)
    cb = fila * (2 * HALF)
    c1 = tl.load(COS + cb + d).to(tl.float32)
    c2 = tl.load(COS + cb + HALF + d).to(tl.float32)
    s1 = tl.load(SIN + cb + d).to(tl.float32)
    s2 = tl.load(SIN + cb + HALF + d).to(tl.float32)
    # rotate_half(y) = cat(-y2, y1);   out = y * cos + rotate_half(y) * sin   (cada producto y la suma se redondean a bf16, como HF)
    o1 = (_rbf(y1 * c1) + _rbf((-y2) * s1)).to(tl.bfloat16)
    o2 = (_rbf(y2 * c2) + _rbf(y1 * s2)).to(tl.bfloat16)
    ob = OUT + ((b * H + h) * T + t) * (2 * HALF)
    tl.store(ob + d, o1)
    tl.store(ob + HALF + d, o2)


@triton.jit
def _kv_rope_cache_kernel(
    K_IN, V_IN, W_K, COS, SIN,
    K_CACHE, V_CACHE, POS_PTR, CUM_PTR, N_VALID_PTR,
    skh, skn, svh, svn, eps,
    HALF: tl.constexpr,
):
    h = tl.program_id(0)
    pos = tl.load(POS_PTR).to(tl.int64)
    if h == 0:
        tl.store(CUM_PTR, pos + 1)
        tl.store(N_VALID_PTR, (pos + 1).to(tl.int32))
    d = tl.arange(0, HALF)
    kb = K_IN + h * (2 * HALF)
    x1 = tl.load(kb + d).to(tl.float32)
    x2 = tl.load(kb + HALF + d).to(tl.float32)
    r = tl.rsqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / (2 * HALF) + eps)
    w1 = tl.load(W_K + d).to(tl.float32)
    w2 = tl.load(W_K + HALF + d).to(tl.float32)
    y1 = ((x1 * r).to(tl.bfloat16).to(tl.float32) * w1).to(tl.bfloat16).to(tl.float32)
    y2 = ((x2 * r).to(tl.bfloat16).to(tl.float32) * w2).to(tl.bfloat16).to(tl.float32)
    c1 = tl.load(COS + d).to(tl.float32)
    c2 = tl.load(COS + HALF + d).to(tl.float32)
    s1 = tl.load(SIN + d).to(tl.float32)
    s2 = tl.load(SIN + HALF + d).to(tl.float32)
    o1 = (_rbf(y1 * c1) + _rbf((-y2) * s1)).to(tl.bfloat16)
    o2 = (_rbf(y2 * c2) + _rbf(y1 * s2)).to(tl.bfloat16)
    kc = K_CACHE + h * skh + pos * skn
    tl.store(kc + d, o1)
    tl.store(kc + HALF + d, o2)
    vb = V_IN + h * (2 * HALF)
    vc = V_CACHE + h * svh + pos * svn
    tl.store(vc + d, tl.load(vb + d))
    tl.store(vc + HALF + d, tl.load(vb + HALF + d))


def silu_mul_cat(y: torch.Tensor, I: int) -> torch.Tensor:
    """y: (..., 2*I) = [gate | up] (salida del GEMM fusionado). Devuelve silu(gate) * up, (..., I)."""
    y2 = y.reshape(-1, 2 * I)
    out = torch.empty((y2.shape[0], I), dtype=y.dtype, device=y.device)
    _silu_mul_cat_kernel[(y2.shape[0], triton.cdiv(I, 1024))](y2, out, I, y2.stride(0), out.stride(0), BLOCK=1024)
    return out.reshape(*y.shape[:-1], I)


_SCRATCH: dict = {}


def _scratch(n: int, dev) -> torch.Tensor:
    """Un unico bufer bf16 de pesos decuantizados, compartido por todas las capas y crecido bajo demanda (como `w_` de ExLlamaV3)."""
    b = _SCRATCH.get(dev)
    if b is None or b.numel() < n:
        b = torch.empty(n, dtype=torch.bfloat16, device=dev)
        _SCRATCH[dev] = b
    return b


def _dequant_filas(DQ, l, r0: int, r1: int, out: torch.Tensor) -> None:
    """Decuantiza las filas [r0, r1) de `l` en `out` (1D bf16 contiguo). Misma llamada que reconstruir_peso, sobre vistas desplazadas."""
    K = l.in_features
    if getattr(l, "enr", 0):                       # sin descompresion por tramos: se copia del peso completo
        out[:(r1 - r0) * K].copy_(l.reconstruir_peso()[r0:r1].reshape(-1))
        return
    nb_fila = K // l.block_size
    b0, b1 = r0 * nb_fila, r1 * nb_fila
    bits_val = l._bits_val()
    bpb = l.block_size * bits_val // 8
    packed = l.packed_bytes.reshape(-1)[b0 * bpb:b1 * bpb]
    sub = l.sub_scales.reshape(l.centers.shape[0], -1)[b0:b1] if l.sub_blocks else l.centers[b0:b1]
    DQ._dequant_clifford_polar_kernel[(b1 - b0,)](
        packed, l.centers[b0:b1], l.gravity[b0:b1], sub, out, b1 - b0,
        BITS=bits_val, BLOCK_SIZE=l.block_size, NSUB=l.sub_blocks, ASYM=l.asym, num_warps=2 if bits_val <= 4 else 4)


def proyecciones(lins, x: torch.Tensor):
    """Aplica varias proyecciones lineales con la MISMA entrada. Si son LinearCliffordPolar sin sesgo ni escala de activacion y con el mismo
    Hadamard, decuantiza todas en el bufer compartido y hace UN GEMM (N = suma de salidas): menos GEMMs, mas grandes, y un solo bufer.
    Devuelve la salida concatenada (..., N) y la lista de tamaños; None si no es aplicable (el llamador usa la ruta normal)."""
    if not _PROY or x.dtype != torch.bfloat16 or not x.is_cuda:
        return None
    try:
        from nucleo.transformer.Code_Triton import dequantizer as DQ
    except Exception:
        return None
    l0 = lins[0]
    rows = x.numel() // x.shape[-1]
    if rows <= DQ._GEMV_MAX_TOKENS or rows <= 64:
        return None
    if DQ._GEMM_INT8 and rows >= DQ._GEMM_INT8_MIN_T:
        # Camino int8 (XEIRON_GEMM_INT8=1): rotar x una vez, cuantizarla una vez y UN GEMM concatenado (gemm_xeiron_cat).
        if not _INT8CAT or len(lins) < 2 or not all(isinstance(l, DQ.LinearCliffordPolar) for l in lins)                 or l0.act_scale is not None or getattr(l0, "sin_gemm_int8", False):
            return None
        from nucleo.transformer.Code_Triton import gemm_xeiron as GK
        xi = x
        if l0.hadamard_group and l0.hadamard_group > 0:
            xi = DQ._rotar_hadamard_compartida(x, l0.hadamard_group)
        y = GK.gemm_xeiron_cat(lins, xi.reshape(-1, xi.shape[-1]).contiguous(), origen=xi)
        if y is None:
            return None
        return y.reshape(*x.shape[:-1], y.shape[-1]), [l.out_features for l in lins]
    for l in lins:
        if not isinstance(l, DQ.LinearCliffordPolar) or l.act_scale is not None or l.bias is not None                 or getattr(l, "sin_gemm_int8", False) or l.hadamard_group != l0.hadamard_group                 or l.in_features != l0.in_features or l.block_size != l0.block_size                 or l.out_features * l.in_features != l.centers.shape[0] * l.block_size:
            return None
    K = l0.in_features
    sizes = [l.out_features for l in lins]
    xi = x
    if l0.hadamard_group and l0.hadamard_group > 0:
        xi = DQ._rotar_hadamard_compartida(x, l0.hadamard_group)
    if _SLICE > 0:
        # Por trozos de _SLICE filas de salida: el peso decuantizado de un trozo (~16 MB) cabe en la L2 de 48 MB y se relee de ella en el
        # GEMM, en vez de escribir 100 MB a HBM y volver a leerlos (la L2 de la 5070 Ti es de 48 MB; gate+up decuantizado son 100 MB).
        buf = _scratch(_SLICE * K, x.device)
        N = sum(sizes)
        y = torch.empty((*x.shape[:-1], N), dtype=x.dtype, device=x.device)
        y2 = y.view(-1, N)
        xi2 = xi.reshape(-1, K)
        off = 0
        for l, n in zip(lins, sizes):
            for r0 in range(0, n, _SLICE):
                r1 = min(n, r0 + _SLICE)
                w = buf[:(r1 - r0) * K]
                _dequant_filas(DQ, l, r0, r1, w)
                torch.mm(xi2, w.view(r1 - r0, K).t(), out=y2[:, off + r0:off + r1])
            off += n
        return y, sizes
    buf = _scratch(sum(sizes) * K, x.device)
    off = 0
    for l, n in zip(lins, sizes):
        l.reconstruir_peso(device=x.device, out=buf[off:off + n * K])
        off += n * K
    return torch.nn.functional.linear(xi, buf[:off].view(sum(sizes), K)), sizes


def _ok(x: torch.Tensor) -> bool:
    return x.is_cuda and x.dtype == torch.bfloat16 and not x.requires_grad


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    D = x.shape[-1]
    x2 = x.reshape(-1, D)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    out = torch.empty((x2.shape[0], D), dtype=x.dtype, device=x.device)
    _rms_kernel[(x2.shape[0],)](x2, w, out, D, x2.stride(0), eps, BLOCK=triton.next_power_of_2(D))
    return out.reshape(x.shape)


def add_rms(res: torch.Tensor, y: torch.Tensor, w: torch.Tensor, eps: float):
    D = res.shape[-1]
    r2, y2 = res.reshape(-1, D), y.reshape(-1, D)
    if r2.stride(-1) != 1:
        r2 = r2.contiguous()
    if y2.stride(-1) != 1:
        y2 = y2.contiguous()
    h = torch.empty((r2.shape[0], D), dtype=res.dtype, device=res.device)
    n = torch.empty_like(h)
    _add_rms_kernel[(r2.shape[0],)](r2, y2, w, h, n, D, r2.stride(0), y2.stride(0), eps, BLOCK=triton.next_power_of_2(D))
    return h.reshape(res.shape), n.reshape(res.shape)


def silu_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a.contiguous(), b.contiguous()
    out = torch.empty_like(a)
    N = a.numel()
    _silu_mul_kernel[(triton.cdiv(N, 1024),)](a, b, out, N, BLOCK=1024)
    return out


_N_VALID_BUF: dict = {}


def _n_valid_buf(dev) -> torch.Tensor:
    b = _N_VALID_BUF.get(dev)
    if b is None:
        b = torch.empty(1, dtype=torch.int32, device=dev)
        _N_VALID_BUF[dev] = b
    return b


def qk_norm_rope(x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, B: int, T: int, H: int, eps: float):
    """x: (B*T, H*D) salida de q_proj/k_proj; cos/sin: (B, T, D). Devuelve (B, H, T, D) con q_norm|k_norm y RoPE aplicados."""
    D = w.shape[0]
    x2 = x.reshape(B * T, H * D)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    cos, sin = cos.contiguous(), sin.contiguous()
    out = torch.empty((B, H, T, D), dtype=x.dtype, device=x.device)
    _qk_norm_rope_kernel[(B * T, H)](x2, w, cos, sin, out, T, H, x2.stride(0), eps, HALF=D // 2)
    return out


# --------------------------- parches de las clases HF -----------------------------------------------------------------------
_CUDNN_MIN_T = int(os.environ.get("XEIRON_SDPA_CUDNN_MIN_T", "1024"))   # 0 = nunca. Medido (5070 Ti, GQA 32/8, D=128, causal): cuDNN 60-90 TFLOPs vs 29-38 del backend eficiente con T >= 2048


def _sdpa_ctx(T: int):
    """Atencion de prefill con cuDNN cuando hay muchos tokens (con T <= 512 empatan); el backend eficiente queda de respaldo si cuDNN no admite la forma."""
    import contextlib
    if _CUDNN_MIN_T and T >= _CUDNN_MIN_T:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        return sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION], set_priority=True)
    return contextlib.nullcontext()


_ORIG: dict = {}
_PROY = os.environ.get("XEIRON_FUSION_PROJ", "1") != "0"
_INT8CAT = os.environ.get("XEIRON_FUSION_INT8CAT", "1") != "0"
_SALTAR_ULTIMA = os.environ.get("XEIRON_TE_SALTAR_ULTIMA", "0") == "1"   # SOLO para text encoders: la ultima capa deja de ejecutarse
_DEC = os.environ.get("XEIRON_FUSION_DECODE", "1") != "0"   # atencion de decodificacion split-KV
_ATTN = os.environ.get("XEIRON_FUSION_ATTN", "1") != "0"
_SLICE = int(os.environ.get("XEIRON_FUSION_SLICE", "0"))   # filas de salida por trozo (0 = peso entero)


def _parchear() -> None:
    from transformers.models.qwen3 import modeling_qwen3 as M
    C = M
    _ORIG.update({"norm": C.Qwen3RMSNorm.forward, "mlp": C.Qwen3MLP.forward, "attn": C.Qwen3Attention.forward,
                  "capa": C.Qwen3DecoderLayer.forward})
    o_norm, o_mlp, o_attn, o_capa = _ORIG["norm"], _ORIG["mlp"], _ORIG["attn"], _ORIG["capa"]
    # transformers 5.25 llama "cache" a lo que antes era past_key_values
    kw_attn = "cache" if "cache" in inspect.signature(o_attn).parameters else "past_key_values"
    kw_capa = "cache" if "cache" in inspect.signature(o_capa).parameters else "past_key_values"

    def f_norm(self, hidden_states):
        if not _ok(hidden_states) or self.weight.dtype != hidden_states.dtype:
            return o_norm(self, hidden_states)
        return rms(hidden_states, self.weight, self.variance_epsilon)

    def f_mlp(self, x):
        if not _ok(x):
            return o_mlp(self, x)
        r = proyecciones([self.gate_proj, self.up_proj], x)
        act = silu_mul_cat(r[0], r[1][0]) if r is not None else silu_mul(self.gate_proj(x), self.up_proj(x))
        rd = proyecciones([self.down_proj], act) if _SLICE > 0 else None
        return rd[0] if rd is not None else self.down_proj(act)

    def f_attn(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, cache=None, **kwargs):
        past_key_values = cache if cache is not None else past_key_values
        # DECODIFICACION (1 token, cache estatica de HF): norma q/k + RoPE fusionados y atencion split-KV de Code_Triton/atencion_decode.py, que lee SOLO
        # las posiciones validas (la ruta SDPA de HF recorre los max_len huecos y copia K,V a 32 cabezas con repeat_kv en cada token).
        if (_DEC and _ATTN and hidden_states.shape[1] == 1 and hidden_states.shape[0] == 1 and past_key_values is not None
                and _ok(hidden_states) and self.q_norm.weight.dtype == hidden_states.dtype and kwargs.get("position_ids") is not None
                and hasattr(past_key_values, "layers")):
            capa = past_key_values.layers[self.layer_idx]
            if getattr(capa, "is_initialized", False) and hasattr(capa, "max_cache_len") and not getattr(capa, "anillo", False):
                from nucleo.transformer.Code_Triton.atencion_decode import atencion_decode, aplicable
                B, T, _ = hidden_states.shape
                Hq, Hk = self.config.num_attention_heads, self.config.num_key_value_heads
                cos, sin = position_embeddings
                q = qk_norm_rope(self.q_proj(hidden_states), self.q_norm.weight, cos, sin, B, T, Hq, self.q_norm.variance_epsilon)
                kp = self.k_proj(hidden_states).reshape(-1)
                vp = self.v_proj(hidden_states).reshape(-1)
                kf, vf = capa.keys, capa.values
                if (aplicable(q, kf) and vf.stride(3) == 1
                        and kf.dtype == hidden_states.dtype and vf.dtype == hidden_states.dtype
                        and hasattr(capa, "cumulative_length") and capa.cumulative_length.is_cuda
                        and kp.is_contiguous() and vp.is_contiguous()):
                    pos_t = kwargs["position_ids"].reshape(-1)[-1:]
                    n = _n_valid_buf(hidden_states.device)
                    _kv_rope_cache_kernel[(Hk,)](
                        kp, vp, self.k_norm.weight, cos.contiguous(), sin.contiguous(),
                        kf, vf, pos_t, capa.cumulative_length, n,
                        kf.stride(1), kf.stride(2), vf.stride(1), vf.stride(2),
                        self.k_norm.variance_epsilon, HALF=self.head_dim // 2,
                    )
                    o = atencion_decode(q, kf, vf, n, self.scaling)
                    return self.o_proj(o.transpose(1, 2).reshape(B, T, -1).contiguous()), None
                k = qk_norm_rope(kp.view(B, T, -1), self.k_norm.weight, cos, sin, B, T, Hk, self.k_norm.variance_epsilon)
                v = vp.view(B, T, Hk, self.head_dim).transpose(1, 2)
                kf, vf = past_key_values.update(k, v, self.layer_idx)
                if aplicable(q, kf):
                    n = (kwargs["position_ids"].reshape(-1)[-1:] + 1).to(torch.int32)
                    o = atencion_decode(q, kf, vf, n, self.scaling)
                    return self.o_proj(o.transpose(1, 2).reshape(B, T, -1).contiguous()), None
                # no aplicable: la cache ya se actualizo; seguir con SDPA sobre las claves/valores completos y la mascara de HF
                iface = C.ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, C.eager_attention_forward)
                out, w = iface(self, q, kf, vf, attention_mask, dropout=0.0, scaling=self.scaling, sliding_window=self.sliding_window, **kwargs)
                return self.o_proj(out.reshape(B, T, -1).contiguous()), w
        # HF crea una DynamicCache por defecto (use_cache=True) incluso para un encoder: el prefill con cache VACIA tambien se fusiona
        # (la cache se rellena con update(), como hace HF); solo la decodificacion con cache ya llena sigue con el forward original.
        prefill_cero = bool(kwargs.pop("prefill_desde_cero", False))
        vacia = True
        if past_key_values is not None and not prefill_cero:
            try:
                vacia = past_key_values.get_seq_length(self.layer_idx) == 0
            except Exception:
                vacia = False
        if not _ATTN or not vacia or not _ok(hidden_states) or self.q_norm.weight.dtype != hidden_states.dtype or self.head_dim % 2:
            with _sdpa_ctx(hidden_states.shape[1]):
                return o_attn(self, hidden_states, position_embeddings, attention_mask, **{kw_attn: past_key_values}, **kwargs)
        B, T, _ = hidden_states.shape
        D = self.head_dim
        Hq, Hk = self.config.num_attention_heads, self.config.num_key_value_heads
        cos, sin = position_embeddings
        r = proyecciones([self.q_proj, self.k_proj, self.v_proj], hidden_states)
        if r is not None:
            qkv, (nq, nk, nv) = r
            qp, kp, vp = qkv[..., :nq], qkv[..., nq:nq + nk], qkv[..., nq + nk:]
        else:
            qp, kp, vp = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        q = qk_norm_rope(qp, self.q_norm.weight, cos, sin, B, T, Hq, self.q_norm.variance_epsilon)
        k = qk_norm_rope(kp, self.k_norm.weight, cos, sin, B, T, Hk, self.k_norm.variance_epsilon)
        v = vp.reshape(B, T, Hk, D).transpose(1, 2)
        if past_key_values is not None:
            if prefill_cero and hasattr(past_key_values, "layers"):
                capa = past_key_values.layers[self.layer_idx]
                if not getattr(capa, "is_initialized", False):
                    capa.lazy_initialization(k, v)
                capa.keys[:, :, :T, :].copy_(k)
                capa.values[:, :, :T, :].copy_(v)
                if hasattr(capa, "cumulative_length") and isinstance(capa.cumulative_length, torch.Tensor):
                    capa.cumulative_length.fill_(T)
            else:
                k, v = past_key_values.update(k, v, self.layer_idx)
        iface = C.ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, C.eager_attention_forward)
        with _sdpa_ctx(T):
            out, w = iface(self, q, k, v, attention_mask, dropout=0.0 if not self.training else self.attention_dropout,
                           scaling=self.scaling, sliding_window=self.sliding_window, **kwargs)
        out = out.reshape(B, T, -1).contiguous()
        ro = proyecciones([self.o_proj], out) if _SLICE > 0 else None
        return (ro[0] if ro is not None else self.o_proj(out)), w

    def f_capa(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False,
               position_embeddings=None, cache=None, **kwargs):
        past_key_values = cache if cache is not None else past_key_values
        if _SALTAR_ULTIMA and self.self_attn.layer_idx == self.self_attn.config.num_hidden_layers - 1:
            return hidden_states   # text encoder: ni Z-Image (hidden_states[-2]) ni Krea2 (capas hasta la 35) consumen la salida de la ultima capa
        if not _ok(hidden_states) or self.input_layernorm.weight.dtype != hidden_states.dtype:
            return o_capa(self, hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                          **{kw_capa: past_key_values}, use_cache=use_cache, position_embeddings=position_embeddings, **kwargs)
        h = rms(hidden_states, self.input_layernorm.weight, self.input_layernorm.variance_epsilon)
        a, _ = self.self_attn(hidden_states=h, attention_mask=attention_mask, position_ids=position_ids,
                              **{kw_attn: past_key_values}, use_cache=use_cache, position_embeddings=position_embeddings, **kwargs)
        h2, n = add_rms(hidden_states, a, self.post_attention_layernorm.weight, self.post_attention_layernorm.variance_epsilon)
        return h2 + self.mlp(n)

    C.Qwen3RMSNorm.forward = f_norm
    C.Qwen3MLP.forward = f_mlp
    C.Qwen3Attention.forward = f_attn
    C.Qwen3DecoderLayer.forward = f_capa


def activar(forzar: bool = False) -> bool:
    if _ORIG:
        return True
    if not forzar and os.environ.get("XEIRON_FUSION_LLM", "1") == "0":
        return False
    import transformers
    if not transformers.__version__.startswith(("5.14.", "5.25.")):
        # Los parches replican el forward de Qwen3 de transformers 5.14 y 5.25; con otra version podrian generar texto sin
        # sentido SIN dar error. Mejor no fusionar que fusionar mal.
        import warnings
        warnings.warn(f"fusion_qwen3_te: transformers {transformers.__version__} no es 5.14.x ni 5.25.x; "
                      "fusion desactivada. El modelo funciona igual, sin la fusion de kernels.", RuntimeWarning, stacklevel=2)
        return False
    _parchear()
    return True


def desactivar() -> None:
    if not _ORIG:
        return
    from transformers.models.qwen3 import modeling_qwen3 as C
    C.Qwen3RMSNorm.forward = _ORIG["norm"]
    C.Qwen3MLP.forward = _ORIG["mlp"]
    C.Qwen3Attention.forward = _ORIG["attn"]
    C.Qwen3DecoderLayer.forward = _ORIG["capa"]
    _ORIG.clear()
