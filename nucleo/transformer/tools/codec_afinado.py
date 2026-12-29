# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
codec_afinado.py
===============================================================================
XEIRON: codificador AFINADO DENTRO DEL TENSOR para el codec polar (etapa 1 de la calibracion de Z-Image-Turbo).
EXPERIMENTAL: no toca `transmutar_capa_clifford_polar`.

Conserva formato y kernel de decodificacion: el resultado tiene las mismas claves que `transmutar_capa_clifford_polar` (packed_bytes,
centers, gravity, sub_scales ...) y se empaqueta con la misma `_empaquetar_indices`; r = gravity * s_anillo * r_norm, sin tablas.

COMPENSACION ESTILO GPTQ POR PLANOS (cuartetos = 2 planos de 2 pesos)
----------------------------------------------------------------------
Con H = E[x x^T] (capturar_activaciones_z_image.py --modo calib) y U = cholesky superior de H^-1 (amortiguada):

    E = e @ inv(U_pp)                  U_pp = bloque 2x2 de U de las columnas del plano, e = (a, b) - q
    W[:, resto] -= E @ U[plano, resto]
    perdida del plano = ||E||^2        (elige el codigo entre los vecinos del redondeo: radio +-dr, angulo +-dt)

Parametros del bloque (centro, gravity, escalas de anillo): por defecto se fijan al empezar cada panel de `block_size` columnas con los
pesos YA compensados; el error del panel se propaga de una vez a las columnas siguientes (lote perezoso de GPTQ). Los pesos que se
salen del radio del anillo se recortan en radio conservando el angulo.

Opciones (todas conservan formato y kernel):
  header_fp16    parametros redondeados a fp16 ANTES de codificar (el decodificador lee fp16); gravity hacia arriba.
  clip           gravity x clip (<1 recorta los extremos del bloque a cambio de mas resolucion para el resto).
  act_order      cuantiza los planos por energia de entrada descendente (diag de H); los parametros de bloque se fijan antes, con
                 los pesos originales ("grupos estaticos"), porque el orden ya no recorre los bloques de uno en uno.
  refit          con los indices fijos, reajusta centro y escalas de anillo por minimos cuadrados con la metrica H (por fila, cerrado),
                 los requantiza al formato (fp16 + nibble de anillo) y se queda, fila a fila, con lo que tenga menos error.
  hadamard_group cuantiza W' = W R y usa H' = R H R (R = Walsh-Hadamard por grupos a lo largo de K, la misma del kernel).
===============================================================================
"""
from __future__ import annotations

import math
import os
from typing import Dict, Optional

import torch

from nucleo.transformer.tools.compiler import _empaquetar_indices, _rotar_hadamard_2d

_ASIM = {4: (3, 5), 6: (5, 7)}
_GENERICO_ASIM = {2: (1, 3), 3: (2, 4), 5: (4, 6), 7: (6, 8)}
_DOS_PI = 6.283185307179586
_PI = 3.141592653589793


def _repartos(bits: int, asym: bool):
    generico = bool(asym) and bits in _GENERICO_ASIM
    tabla = {**_ASIM, **_GENERICO_ASIM} if generico else _ASIM
    r_bits, th_bits = tabla.get(bits, (bits, bits))
    return r_bits, th_bits, generico


def cholesky_hinv(H: torch.Tensor, percdamp: float = 0.01, modo: str = "media") -> torch.Tensor:
    """U = cholesky superior de la inversa de H amortiguada.
    modo "media": lambda = percdamp * media(diag H) (GPTQ original; vale para DiT).
    modo "mediana": lambda = percdamp * mediana(diag H). En un LLM con activaciones masivas la media es hasta ~70x la mediana y la
                    amortiguacion "media" casi anula la compensacion en el 99 % de los canales.
    modo "relativa": H + percdamp * diag(H) (cada canal se amortigua con su propia energia)."""
    H = H.clone().float()
    muertos = torch.diag(H) == 0
    if muertos.any():
        H[muertos, muertos] = 1.0
    d = torch.diag(H)
    if modo == "media":
        H.diagonal().add_(percdamp * torch.mean(d))
    elif modo == "mediana":
        H.diagonal().add_(percdamp * torch.median(d))
    elif modo == "relativa":
        H.diagonal().add_(percdamp * d)
    else:
        raise ValueError(f"modo de amortiguacion desconocido: {modo}")
    L = torch.linalg.cholesky(H)
    return torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)


def _parametros_bloque(pan: torch.Tensor, sub_blocks: int, header_fp16: bool, clip: float, validas: Optional[int] = None):
    """Centro (M,1), gravity (M,1), escala efectiva por anillo (M, n_anillos) y nibble de anillo (M, sub) de un panel (M, block_size).
    `validas`: si el panel es un bloque final corto, cuantas columnas son reales; el relleno no cuenta."""
    M, bs = pan.shape
    NQ = bs // 4
    centro = (pan if validas is None else pan[:, :validas]).mean(dim=1, keepdim=True)
    if header_fp16:
        centro = centro.half().float()
    V = pan - centro
    if validas is not None:
        V[:, validas:] = 0.0
    V = V.view(M, NQ, 4)
    rmax_q = torch.maximum(torch.sqrt(V[:, :, 0] ** 2 + V[:, :, 1] ** 2), torch.sqrt(V[:, :, 2] ** 2 + V[:, :, 3] ** 2))
    if sub_blocks:
        g_sub = rmax_q.view(M, sub_blocks, NQ // sub_blocks).amax(dim=2) * clip
        grav = g_sub.amax(dim=1, keepdim=True).clamp(min=1e-6)
        if header_fp16:
            grav = (grav * 1.0005).half().float().clamp(min=1e-6)
        sidx = torch.clamp(torch.ceil((g_sub / grav).clamp(min=1e-6) * 16.0), 1, 16)
        return centro, grav, grav * (sidx / 16.0), (sidx - 1).long()
    grav = (rmax_q.amax(dim=1, keepdim=True) * clip).clamp(min=1e-6)
    if header_fp16:
        grav = (grav * 1.0005).half().float().clamp(min=1e-6)
    return centro, grav, grav.clone(), None


@torch.no_grad()
def _refit_minimos_cuadrados(W0, H, u, centro, s_ring, sub_blocks, block_size, header_fp16, filas_por_trozo=32):
    """Reajuste por fila de centro (por bloque) y escala (por anillo) minimizando (w - q) H (w - q)^T con q = c_p + s_pk * u.
    Devuelve centro (M,P), gravity (M,P), nibbles (M,P,sub) o None, y la reconstruccion (M,K) ya en el formato (fp16 + nibble)."""
    M, K = W0.shape
    P = K // block_size
    nr = sub_blocks if sub_blocks else 1
    L = block_size // nr
    ns = P * nr
    dev = W0.device
    Hv = H.view(K, ns, L)
    HB = H.view(K, P, block_size).sum(-1)                         # H @ indicador de bloque      (K, P)
    Gcc = HB.view(P, block_size, P).sum(1)                        # indicador^T H indicador       (P, P)
    HW = W0 @ H                                                   # (M, K)
    rc = HW.view(M, P, block_size).sum(-1)                        # (M, P)
    rs = (HW.view(M, ns, L) * u.view(M, ns, L)).sum(-1)           # (M, ns)
    tr = torch.diagonal(H).mean()
    c_out = torch.empty((M, P), device=dev)
    s_out = torch.empty((M, ns), device=dev)
    for r0 in range(0, M, filas_por_trozo):
        r1 = min(M, r0 + filas_por_trozo)
        R = r1 - r0
        uv = u[r0:r1].view(R, ns, L)
        HU = torch.einsum("knl,rnl->rkn", Hv, uv)                 # H @ U_m                       (R, K, ns)
        Gcs = HU.view(R, P, block_size, ns).sum(2)                # (R, P, ns)
        Gss = (HU.view(R, ns, L, ns) * uv.unsqueeze(-1)).sum(2)   # (R, ns, ns)
        n = P + ns
        G = torch.empty((R, n, n), device=dev)
        G[:, :P, :P] = Gcc
        G[:, :P, P:] = Gcs
        G[:, P:, :P] = Gcs.transpose(1, 2)
        G[:, P:, P:] = Gss
        G.diagonal(dim1=1, dim2=2).add_(1e-6 * tr)
        rhs = torch.cat([rc[r0:r1], rs[r0:r1]], dim=1).unsqueeze(-1)
        th = torch.linalg.solve(G, rhs).squeeze(-1)
        c_out[r0:r1] = th[:, :P]
        s_out[r0:r1] = th[:, P:]
        del HU, Gcs, Gss, G
    # al formato: escalas >= 0, gravity = max de anillos (fp16 hacia arriba), nibble de 4 bits
    s = s_out.clamp(min=1e-8).view(M, P, nr)
    grav = s.amax(-1).clamp(min=1e-6)
    if header_fp16:
        grav = (grav * 1.0005).half().float()
    if sub_blocks:
        nib = torch.clamp(torch.round(s / grav.unsqueeze(-1) * 16.0) - 1, 0, 15).long()
        s_q = grav.unsqueeze(-1) * (nib + 1).float() / 16.0
    else:
        nib, s_q = None, grav.unsqueeze(-1)
    # centro de nuevo con las escalas ya cuantizadas: Gcc c = rc - Gcs s_q (por fila)
    s_flat = s_q.view(M, ns)
    rhs_c = rc.clone()
    for r0 in range(0, M, filas_por_trozo):
        r1 = min(M, r0 + filas_por_trozo)
        R = r1 - r0
        HU = torch.einsum("knl,rnl->rkn", Hv, u[r0:r1].view(R, ns, L))
        rhs_c[r0:r1] -= torch.einsum("rpn,rn->rp", HU.view(R, P, block_size, ns).sum(2), s_flat[r0:r1])
        del HU
    Gcc_r = Gcc + 1e-6 * tr * torch.eye(P, device=dev)
    c = torch.linalg.solve(Gcc_r, rhs_c.T).T
    if header_fp16:
        c = c.half().float()
    Q = c.repeat_interleave(block_size, dim=1) + s_flat.repeat_interleave(L, dim=1) * u
    return c, grav, nib, Q


def _perdida_filas(W0, Q, H):
    D = W0 - Q
    return ((D @ H) * D).sum(dim=1)


@torch.no_grad()
def transmutar_gptq_polar(
    W_target: torch.Tensor,
    H: torch.Tensor,
    bits: int = 4,
    block_size: int = 256,
    sub_blocks: int = 8,
    asym: bool = True,
    header_fp16: bool = True,
    percdamp: float = 0.01,
    dr: int = 1,
    dt: int = 2,
    compensar: bool = True,
    act_order: bool = False,
    clip: float = 1.0,
    refit: bool = False,
    hadamard_group: int = 0,
    device: Optional[str] = None,
    damp_modo: str = "media",
    bloque_corto: bool = False,
) -> Dict:
    """Forja polar con compensacion GPTQ por planos. W_target (M, K) con K multiplo de block_size; H (K, K) = E[x x^T].

    `bloque_corto=True` admite K no multiplo de block_size (multiplo de 8): cada fila acaba en un bloque corto con su propia cabecera,
    asi que ningun bloque cruza filas (al reves que transmutar_gptq_polar_flujo). El relleno solo existe durante el calculo: no entra
    en los parametros del bloque ni en H, y no se guarda. El resultado lleva `disposicion="fila"` y `packed_bytes` (M, K*bits/8);
    centers, gravity y sub_scales tienen M*ceil(K/block_size) bloques, en orden de fila."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    M, K = W_target.shape
    K_real, resto = K, K % block_size
    if block_size % 4 or (resto and not bloque_corto):
        raise ValueError(f"K={K} debe ser multiplo de block_size={block_size}")
    if resto:
        if K % 8:
            raise ValueError(f"K={K}: el bloque corto exige un multiplo de 8")
        if refit or hadamard_group:
            raise ValueError("bloque_corto no admite refit ni hadamard_group")
        K += block_size - resto
    if sub_blocks not in (0, 2, 4, 8, 16) or (sub_blocks and (block_size // 4) % sub_blocks):
        raise ValueError(f"sub_blocks={sub_blocks} no valido para block_size={block_size}")
    r_bits, th_bits, generico = _repartos(bits, asym)
    TH_N, R_N = 1 << th_bits, 1 << r_bits
    TH_STEP = _DOS_PI / TH_N
    TH_BASE = -_PI + _PI / TH_N
    R_STEP, R_BASE = 1.0 / R_N, 0.5 / R_N
    th_tab = TH_BASE + torch.arange(TH_N, device=device, dtype=torch.float32) * TH_STEP
    cos_t, sin_t = torch.cos(th_tab), torch.sin(th_tab)

    W0 = W_target.to(device=device, dtype=torch.float32).clone()
    Hd = H.to(device=device, dtype=torch.float32).clone()
    if resto:
        W0 = torch.nn.functional.pad(W0, (0, K - K_real))
        Hd = torch.nn.functional.pad(Hd, (0, K - K_real, 0, K - K_real))
    had = 0
    if hadamard_group and K % hadamard_group == 0:
        W0 = _rotar_hadamard_2d(W0, hadamard_group)
        Hd = _rotar_hadamard_2d(_rotar_hadamard_2d(Hd, hadamard_group).T.contiguous(), hadamard_group).T.contiguous()  # R H R
        had = hadamard_group
    muertos = torch.diag(Hd) == 0
    if muertos.any():
        W0[:, muertos] = 0.0

    P = K // block_size
    NQ = block_size // 4
    NPL = block_size // 2
    anillo_planos = NPL // sub_blocks if sub_blocks else NPL
    nr = sub_blocks if sub_blocks else 1
    NTOT = P * NPL

    # orden de planos (indice global o = p*NPL + pl) y permutacion de columnas
    if act_order:
        dH = torch.diag(Hd).clone()
        dH[K_real:] = -1.0                          # el relleno, siempre al final
        orden = torch.argsort(dH[0::2] + dH[1::2], descending=True)
    else:
        orden = torch.arange(NTOT, device=device)
    colperm = torch.stack([2 * orden, 2 * orden + 1], dim=1).reshape(-1)
    Wc = W0[:, colperm].clone()
    reales = colperm[:K_real]                       # sin relleno: tampoco cuenta en la amortiguacion
    U = cholesky_hinv(Hd[reales][:, reales], percdamp, damp_modo)
    if resto:
        U_real, U = U, torch.eye(K, device=device)
        U[:K_real, :K_real] = U_real
    validas = [None] * P                            # columnas reales de cada bloque (None = todas)
    if resto:
        validas[-1] = resto
    orden_l = orden.tolist()

    centro_all = torch.empty((M, P), device=device)
    grav_all = torch.empty((M, P), device=device)
    gring_all = torch.empty((M, P, nr), device=device)
    nib_all = torch.empty((M, P, sub_blocks), dtype=torch.long, device=device) if sub_blocks else None
    if act_order:                                   # grupos estaticos: parametros con los pesos originales
        for p in range(P):
            c_, g_, gr_, nb_ = _parametros_bloque(W0[:, p * block_size:(p + 1) * block_size], sub_blocks, header_fp16, clip, validas[p])
            centro_all[:, p], grav_all[:, p], gring_all[:, p] = c_.view(-1), g_.view(-1), gr_
            if sub_blocks:
                nib_all[:, p] = nb_

    idx_th = torch.empty((M, P, NPL), dtype=torch.int32, device=device)
    idx_r = torch.empty((M, P, NPL), dtype=torch.int32, device=device)
    Wq_p = torch.empty_like(Wc)
    offs_dr = torch.arange(-dr, dr + 1, device=device).view(-1, 1, 1)
    offs_dt = torch.arange(-dt, dt + 1, device=device).view(1, -1, 1)
    ar = torch.arange(M, device=device)
    _tri = None
    if compensar:
        try:
            from nucleo.transformer.tools import codec_afinado_triton as _tri
            if not _tri.disponible(Wc, block_size):
                _tri = None
        except Exception:
            _tri = None
    if _tri is not None:
        orden_t = orden.to(device=device, dtype=torch.int32).contiguous()
        U_c = U.contiguous()                        # cholesky(upper=True) devuelve una vista traspuesta: el kernel lee por filas
        Err_t = torch.empty((M, block_size), device=device)

    for t0 in range(0, NTOT, NPL):                  # trozo de NPL planos = block_size columnas (permutadas)
        c0, c1 = 2 * t0, 2 * (t0 + NPL)
        if not act_order:                           # panel = bloque t0 // NPL, parametros con los pesos ya compensados
            p = t0 // NPL
            c_, g_, gr_, nb_ = _parametros_bloque(Wc[:, c0:c1], sub_blocks, header_fp16, clip, validas[p])
            centro_all[:, p], grav_all[:, p], gring_all[:, p] = c_.view(-1), g_.view(-1), gr_
            if sub_blocks:
                nib_all[:, p] = nb_
        if _tri is not None:                        # panel entero en un lanzamiento (codec_afinado_triton.py)
            _tri.panel_gptq(Wc, Err_t, Wq_p, U_c, orden_t, centro_all, gring_all,
                            cos_t, sin_t, idx_r, idx_th, t0, NPL, block_size, sub_blocks, anillo_planos, nr,
                            TH_N, R_N, TH_STEP, TH_BASE, R_STEP, R_BASE, dr, dt)
            if c1 < 2 * NTOT:
                Wc[:, c1:] -= Err_t @ U[c0:c1, c1:]
            continue
        Err = torch.zeros((M, c1 - c0), device=device)
        for t in range(t0, t0 + NPL):
            o = orden_l[t]
            p, pl = divmod(o, NPL)
            j, jl = 2 * t, 2 * (t - t0)
            cen = centro_all[:, p]
            g = gring_all[:, p, pl // anillo_planos if sub_blocks else 0]
            a = Wc[:, j] - cen
            b = Wc[:, j + 1] - cen
            u_, v_ = a / g, b / g
            r = torch.sqrt(u_ * u_ + v_ * v_).clamp(max=1.0)
            th = torch.atan2(v_, u_)
            it0 = torch.clamp(torch.round((th - TH_BASE) / TH_STEP), 0, TH_N - 1).long()
            ir0 = torch.clamp(torch.round((r - R_BASE) / R_STEP), 0, R_N - 1).long()
            ir_b, it_b = torch.broadcast_tensors(torch.clamp(ir0.view(1, 1, -1) + offs_dr, 0, R_N - 1),
                                                 (it0.view(1, 1, -1) + offs_dt) % TH_N)
            cr = g * (R_BASE + ir_b.float() * R_STEP)
            e1 = a - cr * cos_t[it_b]
            e2 = b - cr * sin_t[it_b]
            u11, u12, u22 = U[j, j], U[j, j + 1], U[j + 1, j + 1]
            E1 = e1 / u11
            E2 = (e2 - E1 * u12) / u22
            mejor = (E1 * E1 + E2 * E2).view(-1, M).argmin(dim=0)
            sel_r = ir_b.reshape(-1, M)[mejor, ar]
            sel_t = it_b.reshape(-1, M)[mejor, ar]
            idx_r[:, p, pl] = sel_r.to(torch.int32)
            idx_th[:, p, pl] = sel_t.to(torch.int32)
            rq = g * (R_BASE + sel_r.float() * R_STEP)
            Q1 = cen + rq * cos_t[sel_t]
            Q2 = cen + rq * sin_t[sel_t]
            Wq_p[:, j] = Q1
            Wq_p[:, j + 1] = Q2
            if compensar:
                Ea = (Wc[:, j] - Q1) / u11
                Eb = ((Wc[:, j + 1] - Q2) - Ea * u12) / u22
                Err[:, jl] = Ea
                Err[:, jl + 1] = Eb
                if j + 2 < c1:
                    Wc[:, j + 2:c1] -= Ea.unsqueeze(1) * U[j, j + 2:c1] + Eb.unsqueeze(1) * U[j + 1, j + 2:c1]
        if compensar and c1 < 2 * NTOT:
            Wc[:, c1:] -= Err @ U[c0:c1, c1:]

    Wq = torch.empty_like(Wq_p)
    Wq[:, colperm] = Wq_p
    if resto:                                       # fuera el relleno
        Wq, W0, Hd = Wq[:, :K_real], W0[:, :K_real], Hd[:K_real, :K_real]
    info = {}
    if os.environ.get("XEIRON_GPTQ_DEBUG") == "1":   # solo pruebas: reconstruccion (espacio rotado) e indices
        info["_Wq"], info["_W0"], info["_H"], info["_idx"] = Wq, W0, Hd, (idx_r.clone(), idx_th.clone(), orden.clone())
    if refit:
        # vectores unitarios de cada peso (r_norm * cos / sin), en el orden original de columnas
        rn = R_BASE + idx_r.float() * R_STEP
        uu = torch.stack([rn * cos_t[idx_th.long()], rn * sin_t[idx_th.long()]], dim=-1).view(M, K)
        c_n, g_n, nib_n, Q_n = _refit_minimos_cuadrados(W0, Hd, uu, centro_all, gring_all, sub_blocks, block_size, header_fp16)
        l_old = _perdida_filas(W0, Wq, Hd)
        l_new = _perdida_filas(W0, Q_n, Hd)
        mejor = l_new < l_old
        info["refit_filas_mejoradas"] = float(mejor.float().mean())
        info["refit_ganancia_db"] = float(10 * torch.log10(l_old.sum() / torch.where(mejor, l_new, l_old).sum()))
        centro_all = torch.where(mejor.unsqueeze(1), c_n, centro_all)
        grav_all = torch.where(mejor.unsqueeze(1), g_n, grav_all)
        if sub_blocks:
            nib_all = torch.where(mejor.view(M, 1, 1), nib_n, nib_all)
        Wq = torch.where(mejor.unsqueeze(1), Q_n, Wq)

    th_q = idx_th.view(M * P, NQ, 2)
    r_q = idx_r.view(M * P, NQ, 2)
    packed = _empaquetar_indices(th_q[:, :, 0], r_q[:, :, 0], th_q[:, :, 1], r_q[:, :, 1], bits, block_size, block_size * bits // 8,
                                 r_bits, th_bits, generico).cpu()
    if resto:
        packed = packed.view(M, -1)[:, :K_real * bits // 8].contiguous()
    K = K_real
    sub_out = None
    if sub_blocks:
        nib = nib_all.reshape(M * P, sub_blocks).to(torch.uint8)
        sub_out = (nib[:, 0::2] | (nib[:, 1::2] << 4)).cpu()
    sq_diff = (Wq - W0).pow(2).sum().item()
    sq_orig = W0.pow(2).sum().item()
    mem = packed.numel() + (M * P) * 4 + (sub_out.numel() if sub_out is not None else 0)
    return {
        "tipo": f"clifford_polar_w{bits}" + ("a" if generico else "") + (f"_sub{sub_blocks}" if sub_blocks else ""),
        "sub_scales": sub_out, "sub_blocks": sub_blocks, "ponderado": False, "packed_bytes": packed,
        "centers": centro_all.reshape(-1).half().cpu(), "gravity": grav_all.reshape(-1).half().cpu(), "shape": [M, K],
        "block_size": block_size, "pad_len": 0, "bits": bits, "mse_quant": sq_diff / (M * K),
        "sqnr_db": 10.0 * math.log10(max(sq_orig, 1e-12) / max(sq_diff, 1e-12)), "cos_sim": 0.0, "mem_bytes": mem,
        "act_scale": None, "hadamard_group": had, "afinado": info, **({"disposicion": "fila"} if resto else {}),
    }


def _hadamard_para_ancho(K: int, grupo: int) -> int:
    """Mayor grupo de Hadamard (potencia de 2, >= 16 y <= grupo) que divide a K; 0 si no hay."""
    while grupo >= 16:
        if K % grupo == 0:
            return grupo
        grupo //= 2
    return 0


@torch.no_grad()
def transmutar_gptq_polar_flujo(
    W_target: torch.Tensor,
    H: torch.Tensor,
    bits: int = 4,
    block_size: int = 256,
    sub_blocks: int = 8,
    asym: bool = True,
    percdamp: float = 0.01,
    dr: int = 1,
    dt: int = 2,
    compensar: bool = True,
    act_order: bool = True,
    hadamard_group: int = 0,
    device: Optional[str] = None,
    damp_modo: str = "media",
) -> Dict:
    """Como transmutar_gptq_polar, para anchos K que NO son multiplos de block_size (torres de vision: 1152, 4304).

    El formato trocea en bloques el tensor aplanado por filas, asi que aqui un bloque cruza filas: el centro y la escala de anillo
    dependen de (fila, plano) y se leen de un mapa en vez de por panel. Formato y decodificador sin cambios. Los parametros de bloque
    se fijan siempre con los pesos originales (grupos estaticos). `hadamard_group` baja al mayor grupo que divide a K."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    M, K = W_target.shape
    if K % 4 or block_size % 4:
        raise ValueError(f"K={K} y block_size={block_size} deben ser multiplos de 4 (un cuarteto no puede cruzar filas)")
    if sub_blocks not in (0, 2, 4, 8, 16) or (sub_blocks and (block_size // 4) % sub_blocks):
        raise ValueError(f"sub_blocks={sub_blocks} no valido para block_size={block_size}")
    r_bits, th_bits, generico = _repartos(bits, asym)
    TH_N, R_N = 1 << th_bits, 1 << r_bits
    TH_STEP, TH_BASE = _DOS_PI / TH_N, -_PI + _PI / TH_N
    R_STEP, R_BASE = 1.0 / R_N, 0.5 / R_N
    th_tab = TH_BASE + torch.arange(TH_N, device=device, dtype=torch.float32) * TH_STEP
    cos_t, sin_t = torch.cos(th_tab), torch.sin(th_tab)

    W0 = W_target.to(device=device, dtype=torch.float32).clone()
    Hd = H.to(device=device, dtype=torch.float32).clone()
    had = _hadamard_para_ancho(K, hadamard_group)
    if had:
        W0 = _rotar_hadamard_2d(W0, had)
        Hd = _rotar_hadamard_2d(_rotar_hadamard_2d(Hd, had).T.contiguous(), had).T.contiguous()
    muertos = torch.diag(Hd) == 0
    if muertos.any():
        W0[:, muertos] = 0.0

    # parametros por bloque del flujo aplanado -> mapa (fila, plano)
    N, NPL_T = M * K, K // 2
    pad = (block_size - N % block_size) % block_size
    plano = torch.cat([W0.reshape(-1), torch.zeros(pad, device=device)]).view(-1, block_size)
    NB = plano.shape[0]
    centro, grav, g_anillo, nib = _parametros_bloque(plano, sub_blocks, True, 1.0)
    nr = sub_blocks if sub_blocks else 1
    pesos_anillo = block_size // nr
    pos = torch.arange(0, N, 2, device=device)                     # primer peso de cada plano
    cen_m = centro.view(-1)[pos // block_size].view(M, NPL_T)
    g_m = g_anillo.reshape(NB, nr).reshape(-1)[pos // pesos_anillo].view(M, NPL_T)
    del plano, pos

    if act_order:
        dH = torch.diag(Hd)
        orden = torch.argsort(dH[0::2] + dH[1::2], descending=True)
    else:
        orden = torch.arange(NPL_T, device=device)
    colperm = torch.stack([2 * orden, 2 * orden + 1], dim=1).reshape(-1)
    Wc = W0[:, colperm].clone()
    U = cholesky_hinv(Hd[colperm][:, colperm], percdamp, damp_modo)
    orden_l = orden.tolist()
    idx_th = torch.zeros((M, NPL_T), dtype=torch.int32, device=device)
    idx_r = torch.zeros((M, NPL_T), dtype=torch.int32, device=device)
    Wq = torch.empty_like(W0)
    offs_dr = torch.arange(-dr, dr + 1, device=device).view(-1, 1, 1)
    offs_dt = torch.arange(-dt, dt + 1, device=device).view(1, -1, 1)
    ar = torch.arange(M, device=device)
    paso = block_size // 2

    for t0 in range(0, NPL_T, paso):                # lote perezoso; el ultimo puede ser mas corto
        t1 = min(t0 + paso, NPL_T)
        c0, c1 = 2 * t0, 2 * t1
        Err = torch.zeros((M, c1 - c0), device=device)
        for t in range(t0, t1):
            o, j, jl = orden_l[t], 2 * t, 2 * (t - t0)
            cen, g = cen_m[:, o], g_m[:, o]
            a, b = Wc[:, j] - cen, Wc[:, j + 1] - cen
            r = (torch.sqrt(a * a + b * b) / g).clamp(max=1.0)
            it0 = torch.clamp(torch.round((torch.atan2(b, a) - TH_BASE) / TH_STEP), 0, TH_N - 1).long()
            ir0 = torch.clamp(torch.round((r - R_BASE) / R_STEP), 0, R_N - 1).long()
            ir_b, it_b = torch.broadcast_tensors(torch.clamp(ir0.view(1, 1, -1) + offs_dr, 0, R_N - 1),
                                                 (it0.view(1, 1, -1) + offs_dt) % TH_N)
            cr = g * (R_BASE + ir_b.float() * R_STEP)
            u11, u12, u22 = U[j, j], U[j, j + 1], U[j + 1, j + 1]
            E1 = (a - cr * cos_t[it_b]) / u11
            E2 = ((b - cr * sin_t[it_b]) - E1 * u12) / u22
            mejor = (E1 * E1 + E2 * E2).view(-1, M).argmin(dim=0)
            sel_r, sel_t = ir_b.reshape(-1, M)[mejor, ar], it_b.reshape(-1, M)[mejor, ar]
            idx_r[:, o], idx_th[:, o] = sel_r.to(torch.int32), sel_t.to(torch.int32)
            rq = g * (R_BASE + sel_r.float() * R_STEP)
            Q1, Q2 = cen + rq * cos_t[sel_t], cen + rq * sin_t[sel_t]
            Wq[:, 2 * o], Wq[:, 2 * o + 1] = Q1, Q2
            if compensar:
                Ea = (Wc[:, j] - Q1) / u11
                Eb = ((Wc[:, j + 1] - Q2) - Ea * u12) / u22
                Err[:, jl], Err[:, jl + 1] = Ea, Eb
                if j + 2 < c1:
                    Wc[:, j + 2:c1] -= Ea.unsqueeze(1) * U[j, j + 2:c1] + Eb.unsqueeze(1) * U[j + 1, j + 2:c1]
        if compensar and c1 < K:
            Wc[:, c1:] -= Err @ U[c0:c1, c1:]

    info = {}
    if os.environ.get("XEIRON_GPTQ_DEBUG") == "1":
        info["_Wq"], info["_W0"], info["_H"] = Wq, W0, Hd
    relleno = torch.zeros(pad // 2, dtype=torch.int32, device=device)
    th_q = torch.cat([idx_th.view(-1), relleno]).view(NB, block_size // 4, 2)
    r_q = torch.cat([idx_r.view(-1), relleno]).view(NB, block_size // 4, 2)
    packed = _empaquetar_indices(th_q[:, :, 0], r_q[:, :, 0], th_q[:, :, 1], r_q[:, :, 1], bits, block_size, block_size * bits // 8,
                                 r_bits, th_bits, generico).cpu()
    sub_out = None
    if sub_blocks:
        n8 = nib.reshape(NB, sub_blocks).to(torch.uint8)
        sub_out = (n8[:, 0::2] | (n8[:, 1::2] << 4)).cpu()
    sq_diff, sq_orig = (Wq - W0).pow(2).sum().item(), W0.pow(2).sum().item()
    return {
        "tipo": f"clifford_polar_w{bits}" + ("a" if generico else "") + (f"_sub{sub_blocks}" if sub_blocks else ""),
        "sub_scales": sub_out, "sub_blocks": sub_blocks, "ponderado": False, "packed_bytes": packed,
        "centers": centro.reshape(-1).half().cpu(), "gravity": grav.reshape(-1).half().cpu(), "shape": [M, K],
        "block_size": block_size, "pad_len": pad, "bits": bits, "mse_quant": sq_diff / N,
        "sqnr_db": 10.0 * math.log10(max(sq_orig, 1e-12) / max(sq_diff, 1e-12)),
        "cos_sim": torch.nn.functional.cosine_similarity(Wq.reshape(-1), W0.reshape(-1), dim=0).item(),
        "mem_bytes": packed.numel() + NB * 4 + (sub_out.numel() if sub_out is not None else 0),
        "act_scale": None, "hadamard_group": had, "afinado": info,
    }
