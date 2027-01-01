# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
compiler.py
===================================================================
XEIRON: Compilador Maestro Clifford Torus R^4 (.XEIRON)
===================================================================
Motor analítico: Toroide de Clifford R^4 Polar Simétrico y Cascada Armónica
Reconstrucción analítica pura de alta fidelidad (4b, 6b y 8b).
"""

from __future__ import annotations
import os
import sys
import re
import math
import time
import json
import glob
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import torch
import torch.nn.functional as F
from safetensors import safe_open

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from nucleo.common.writer import XeironWriter
except ImportError:
    from nucleo.transformer.writer import XeironWriter


_HADAMARD_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def _hadamard_matrix(n: int, device) -> torch.Tensor:
    """Walsh-Hadamard normalizada H_n (simetrica, H@H=I), cacheada por (n, device).
    Debe coincidir bit a bit con la de dequantizer.py::_hadamard_matrix -- misma
    rotacion en forja y en inferencia es lo que hace que el producto se preserve."""
    clave = (n, str(device))
    if clave in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[clave]
    assert n > 0 and (n & (n - 1)) == 0, f"hadamard_group debe ser potencia de 2, recibido {n}"
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(n)
    _HADAMARD_CACHE[clave] = H
    return H


def _rotar_hadamard_2d(W: torch.Tensor, group: int) -> torch.Tensor:
    """Rota cada fila de W (shape [M, K]) en bloques de `group` a lo largo de K
    (canales de entrada). Debe llamarse ANTES de aplanar el tensor a flujo 1D."""
    M, K = W.shape
    if K % group != 0:
        return W
    H = _hadamard_matrix(group, W.device)
    W_g = W.view(M, K // group, group)
    return (W_g @ H).view(M, K)


def _cargar_calibracion(calib_path: Optional[str]) -> Dict[str, torch.Tensor]:
    """Carga el .pt de calibracion (calibrar_activaciones.py) -> {nombre_capa: act_mean_abs[K]}.

    Si NO se pasa ruta, forja sin calibrar (silencioso, es una opcion valida).
    Si se pasa una ruta que no existe, ABORTA: antes se devolvia {} en silencio, y
    eso produjo una forja completa de Krea-2-Turbo (3 variantes, ~11 min) sin
    calibracion mientras el banner del .bat anunciaba "Calibracion AWQ: ACTIVADA"
    con la ruta impresa. El .xeiron resultante era correcto pero NO era la config
    que el operador creia estar forjando -- un fallo silencioso caro de detectar
    (solo se nota mirando si las capas dicen [had64] o [calib+had64]).
    """
    if not calib_path:
        return {}
    if not os.path.exists(calib_path):
        raise FileNotFoundError(
            f"Se declaro --calib pero el archivo NO existe: {calib_path}\n"
            f"    Genera la calibracion con calibrar.bat (modelos de imagen),\n"
            f"    o deja CALIB_PATH vacio en el .bat para forjar sin calibrar a proposito."
        )
    data = torch.load(calib_path, map_location="cpu", weights_only=True)
    stats = data.get("act_mean_abs", {})
    print(f"[*] Calibracion cargada: {len(stats)} capas con estadisticas de activacion.")
    return stats


def _clave_calibracion(tensor_key: str) -> str:
    """El .pt de calibracion indexa por nombre de MODULO (sin '.weight'); los
    tensores del safetensors terminan en '.weight'."""
    return tensor_key[:-len(".weight")] if tensor_key.endswith(".weight") else tensor_key


# -----------------------------------------------------------------------------
# FORJADOR POLAR SIMÉTRICO DIRECTO DE ALTA FIDELIDAD (4b, 6b, 8b)
# -----------------------------------------------------------------------------
@torch.no_grad()
def _refinar_ponderado(a, b, ha, hb, it0, ir0, TH_N, R_N, TH_BASE, TH_STEP, R_BASE, R_STEP, dr: int = 1, dt: int = 2):
    """CODIFICADOR PONDERADO (nivel 1): para cada plano (a, b) normalizado, entre los codigos vecinos del redondeo simple
    (radio +-dr, angulo +-dt, angulo ciclico) elige el que minimiza  ha*(a-qa)^2 + hb*(b-qb)^2,  con ha/hb la importancia
    (energia de activacion E[x^2], normalizada/regularizada) de los canales de entrada de esos dos pesos. El candidato
    (0,0) es el redondeo simple, asi que el error ponderado nunca empeora. Formato, kernel y tamano no cambian."""
    th_tab = TH_BASE + torch.arange(TH_N, device=a.device, dtype=torch.float32) * TH_STEP
    cos_t, sin_t = torch.cos(th_tab), torch.sin(th_tab)
    it0l, ir0l = it0.long(), ir0.long()
    best = torch.full_like(a, float("inf"))
    bi_t, bi_r = it0l.clone(), ir0l.clone()
    for ddr in range(-dr, dr + 1):
        ir = torch.clamp(ir0l + ddr, 0, R_N - 1)
        cr = R_BASE + ir.float() * R_STEP
        for ddt in range(-dt, dt + 1):
            it = (it0l + ddt) % TH_N
            e = ha * (a - cr * cos_t[it]) ** 2 + hb * (b - cr * sin_t[it]) ** 2
            m = e < best
            best = torch.where(m, e, best)
            bi_t = torch.where(m, it, bi_t)
            bi_r = torch.where(m, ir, bi_r)
    return bi_t.to(torch.int32), bi_r.to(torch.int32)


def _empaquetar_generico(idx_th1, idx_r1, idx_th2, idx_r2, r_bits: int, th_bits: int, bits: int) -> torch.Tensor:
    """Empaquetado del reparto ASIMETRICO r<th en 2/3/5/7 bits (opt-in, quant_fmt "clifford_polar_w{bits}a").

    Cada quarteto es una palabra de 4*bits bits [th1 | r1 | th2 | r2] (MSB -> LSB, con th_bits y r_bits de
    ancho: th_bits + r_bits = 2*bits) y las palabras de los quartetos se concatenan MSB-first en el flujo de
    bytes del bloque (block_size*bits/8 bytes). El kernel extrae cada campo con una ventana de 2 bytes."""
    w = ((idx_th1.to(torch.int32) << r_bits | idx_r1.to(torch.int32)) << (th_bits + r_bits)) \
        | (idx_th2.to(torch.int32) << r_bits | idx_r2.to(torch.int32))
    nb, nq = w.shape
    nbits = 4 * bits
    shifts = torch.arange(nbits - 1, -1, -1, device=w.device, dtype=torch.int32)
    flujo = ((w.unsqueeze(-1) >> shifts) & 1).to(torch.uint8).reshape(nb, nq * nbits // 8, 8)
    pesos = (128 >> torch.arange(8, device=w.device)).to(torch.uint8)
    return (flujo * pesos).sum(dim=2).to(torch.uint8)


def _empaquetar_indices(idx_th1, idx_r1, idx_th2, idx_r2, bits: int, block_size: int, bytes_per_block: int,
                        r_bits: int, th_bits: int, empaquetado_generico: bool) -> torch.Tensor:
    """Empaqueta los indices (th1, r1, th2, r2) de `n` bloques en bytes: (n, bytes_per_block). Extraido de
    transmutar_capa_clifford_polar sin cambiar su comportamiento (comprobado bit a bit) para que el codificador afinado
    (codec_afinado.py) use exactamente el mismo formato."""
    chunk_packed = torch.empty((idx_th1.shape[0], bytes_per_block), dtype=torch.uint8, device=idx_th1.device)

    if empaquetado_generico:
        chunk_packed = _empaquetar_generico(idx_th1, idx_r1, idx_th2, idx_r2, r_bits, th_bits, bits)
    elif bits == 2:
        b = (idx_th1 << 6) | (idx_r1 << 4) | (idx_th2 << 2) | idx_r2
        chunk_packed[:, :block_size // 4] = b.to(torch.uint8)
    elif bits == 4:
        # Asimetrico: r=3 bits, th=5 bits (verificado round-trip exacto, 200k muestras)
        b0 = (idx_th1 << 3) | idx_r1
        b1 = (idx_th2 << 3) | idx_r2
        chunk_packed[:, 0::2] = b0.to(torch.uint8)
        chunk_packed[:, 1::2] = b1.to(torch.uint8)
    elif bits == 6:
        # Asimetrico: r=5 bits, th=7 bits (verificado round-trip exacto, 200k muestras)
        b0 = (idx_th1 << 1) | (idx_r1 >> 4)
        b1 = ((idx_r1 & 0x0F) << 4) | (idx_th2 >> 3)
        b2 = ((idx_th2 & 0x07) << 5) | idx_r2
        chunk_packed[:, 0::3] = b0.to(torch.uint8)
        chunk_packed[:, 1::3] = b1.to(torch.uint8)
        chunk_packed[:, 2::3] = b2.to(torch.uint8)
    elif bits == 8:
        chunk_packed[:, 0::4] = idx_th1.to(torch.uint8)
        chunk_packed[:, 1::4] = idx_r1.to(torch.uint8)
        chunk_packed[:, 2::4] = idx_th2.to(torch.uint8)
        chunk_packed[:, 3::4] = idx_r2.to(torch.uint8)
    else:
        # range(8) generalizado a n_quartets/2 pares (8 = 16/2 para el
        # block_size=64 original; ver comentario junto a bytes_per_block).
        for j in range(block_size // 8):
            th1_A, r1_A = idx_th1[:, 2*j], idx_r1[:, 2*j]
            th2_A, r2_A = idx_th2[:, 2*j], idx_r2[:, 2*j]
            th1_B, r1_B = idx_th1[:, 2*j+1], idx_r1[:, 2*j+1]
            th2_B, r2_B = idx_th2[:, 2*j+1], idx_r2[:, 2*j+1]

            if bits == 3:
                b0 = (th1_A << 5) | (r1_A << 2) | (th2_A >> 1)
                b1 = ((th2_A & 0x01) << 7) | (r2_A << 4) | (th1_B << 1) | (r1_B >> 2)
                b2 = ((r1_B & 0x03) << 6) | (th2_B << 3) | r2_B
                chunk_packed[:, 3*j] = b0.to(torch.uint8)
                chunk_packed[:, 3*j+1] = b1.to(torch.uint8)
                chunk_packed[:, 3*j+2] = b2.to(torch.uint8)
            elif bits == 5:
                b0 = (th1_A << 3) | (r1_A >> 2)
                b1 = ((r1_A & 0x03) << 6) | (th2_A << 1) | (r2_A >> 4)
                b2 = ((r2_A & 0x0F) << 4) | (th1_B >> 1)
                b3 = ((th1_B & 0x01) << 7) | (r1_B << 2) | (th2_B >> 3)
                b4 = ((th2_B & 0x07) << 5) | r2_B
                chunk_packed[:, 5*j] = b0.to(torch.uint8)
                chunk_packed[:, 5*j+1] = b1.to(torch.uint8)
                chunk_packed[:, 5*j+2] = b2.to(torch.uint8)
                chunk_packed[:, 5*j+3] = b3.to(torch.uint8)
                chunk_packed[:, 5*j+4] = b4.to(torch.uint8)
            elif bits == 7:
                b0 = (th1_A << 1) | (r1_A >> 6)
                b1 = ((r1_A & 0x3F) << 2) | (th2_A >> 5)
                b2 = ((th2_A & 0x1F) << 3) | (r2_A >> 4)
                b3 = ((r2_A & 0x0F) << 4) | (th1_B >> 3)
                b4 = ((th1_B & 0x07) << 5) | (r1_B >> 2)
                b5 = ((r1_B & 0x03) << 6) | (th2_B >> 1)
                b6 = ((th2_B & 0x01) << 7) | r2_B
                chunk_packed[:, 7*j] = b0.to(torch.uint8)
                chunk_packed[:, 7*j+1] = b1.to(torch.uint8)
                chunk_packed[:, 7*j+2] = b2.to(torch.uint8)
                chunk_packed[:, 7*j+3] = b3.to(torch.uint8)
                chunk_packed[:, 7*j+4] = b4.to(torch.uint8)
                chunk_packed[:, 7*j+5] = b5.to(torch.uint8)
                chunk_packed[:, 7*j+6] = b6.to(torch.uint8)
    return chunk_packed


def transmutar_capa_clifford_polar(
    W_target: torch.Tensor,
    bits: int = 4,
    block_size: int = 64,
    layer_name: str = "",
    act_scale: Optional[torch.Tensor] = None,
    chunk_clusters: int = 32768,
    hadamard_group: int = 0,
    sub_blocks: int = 0,
    asym: bool = False,
    h_canal: Optional[torch.Tensor] = None,
    h_rotado: bool = False,
) -> Dict[str, Any]:
    """
    Forja Polar Simétrica en R^4 (Sin LUTs):
      - 4b (16 bits / 2B): th1(4b) + r1(4b) + th2(4b) + r2(4b) -> 16 niveles de ángulo y radio (SQNR ~18 dB)
      - 6b (24 bits / 3B): th1(6b) + r1(6b) + th2(6b) + r2(6b) -> 64 niveles de ángulo y radio (SQNR ~26 dB)
      - 8b (32 bits / 4B): th1(8b) + r1(8b) + th2(8b) + r2(8b) -> 256 niveles de ángulo y radio (SQNR ~28 dB)

    ANILLOS ANIDADOS (`sub_blocks` = 2, 4, 8 o 16; 0 = desactivado): el bloque conserva su radio
    exterior (`gravity` = radio maximo real del bloque) y cada sub-bloque de block_size/sub_blocks
    pesos lleva ademas una escala relativa s en (0,1] de 4 bits, s = (nib+1)/16, redondeada hacia
    ARRIBA (nunca recorta): el radio efectivo del sub-bloque es gravity*s y sus niveles de radio
    cubren SU rango real, no el del bloque entero. Coste: 4*sub_blocks bits por bloque. Medido
    offline (17 capas de Z-Image-Turbo/Krea2/MiniMax-H3, 4b, bloque 256): 8 anillos de 32 dan
    +1.3..+2.0 dB de SQNR de peso por +0.125 bits/peso, ~2.3x lo que daria gastar esos bits en
    profundidad uniforme. Decodificacion: r = gravity*s_sub*r_norm, sin tablas. quant_fmt del
    resultado: "clifford_polar_w{bits}_sub{sub_blocks}"; las escalas van en "sub_scales".
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if W_target.ndim < 2:
        W_target = W_target.unsqueeze(0)
        
    M, K_dim = W_target.shape
    N = M * K_dim
    pad_len = (block_size - N % block_size) % block_size
    total_len = N + pad_len
    total_clusters = total_len // block_size

    # bytes_per_block generico para cualquier block_size (antes hardcodeado a
    # los valores exactos de block_size=64: {2:16,3:24,4:32,5:40,6:48,7:56,8:64}).
    # block_size*bits/8 da esos mismos valores para block_size=64 y generaliza
    # correctamente para cualquier otro (validado: block_size=256 ahorra 0.375
    # bits/peso a un coste de fidelidad en render indetectable, ver paper §9.4).
    bytes_per_block = block_size * bits // 8
    if sub_blocks not in (0, 1):
        if sub_blocks not in (2, 4, 8, 16) or (block_size // 4) % sub_blocks != 0:
            raise ValueError(f"sub_blocks={sub_blocks} no valido para block_size={block_size} "
                             f"(admitidos 2/4/8/16 y (block_size/4) divisible entre sub_blocks)")
    else:
        sub_blocks = 0

    packed_bytes = torch.empty((total_clusters, bytes_per_block), dtype=torch.uint8, device="cpu")
    centers_out = torch.empty(total_clusters, dtype=torch.float16, device="cpu")
    gravity_out = torch.empty(total_clusters, dtype=torch.float16, device="cpu")
    sub_out = torch.empty((total_clusters, sub_blocks // 2), dtype=torch.uint8, device="cpu") if sub_blocks else None

    W_2d = W_target.float()
    if act_scale is not None:
        s_col = act_scale.view(1, -1).to(dtype=torch.float32, device="cpu").clamp(min=1e-8)
        W_2d = W_2d * s_col
    else:
        s_col = None

    hadamard_aplicado = 0
    if hadamard_group and hadamard_group > 0 and K_dim % hadamard_group == 0:
        W_2d = _rotar_hadamard_2d(W_2d.to(device=device), hadamard_group).cpu()
        hadamard_aplicado = hadamard_group

    # Codificador ponderado: h_canal (K,) = importancia de cada canal de ENTRADA (ya normalizada). Solo tiene sentido si los pesos se
    # guardan sin transformar (con calibracion AWQ o Hadamard el canal j de W ya no es el canal j de la activacion).
    h_pesos = None
    if h_canal is not None:
        # h_rotado=True: la importancia ya esta medida sobre la entrada ROTADA por Hadamard (capturar_activaciones_llm_h.py), que es la que ve
        # el peso guardado; entonces SI es aplicable con Hadamard (con h sin rotar no: el canal j de W' ya no es el canal j de x).
        if act_scale is None and (not hadamard_aplicado or h_rotado) and W_target.ndim == 2 and h_canal.numel() == K_dim:
            h_pesos = h_canal.to(device=device, dtype=torch.float32)
        else:
            print(f"    [pond] {layer_name or 'tensor'}: codificador ponderado NO aplicable (act_scale/Hadamard/forma); se usa redondeo simple")

    W_flat_cpu = W_2d.flatten()

    if pad_len > 0:
        W_flat_cpu = torch.cat([W_flat_cpu, torch.zeros(pad_len, dtype=torch.float32, device="cpu")])

    # Reparto asimetrico r/theta: a bit-depth total igual, dar mas bits al angulo
    # que al radio gana fidelidad real (medido en 40 tensores, 100% consistente):
    # +1.51 dB a 4b (r=3,th=5), +0.67 dB a 6b (r=5,th=7). A 8b la ganancia es
    # despreciable (+0.06 dB) y no compensa la complejidad de empaquetado, asi
    # que 8b y el resto de bit-depths (2,3,5,7) se quedan simetricos. Este split
    # NO es "gratis": el empaquetado de bits deja de ser uniforme por sub-plano y
    # exige patrones de bit-shift especificos (ver mas abajo) replicados
    # exactamente en el kernel Triton (dequantizer.py).
    _ASIMETRIA_R_TH = {4: (3, 5), 6: (5, 7)}
    # Reparto asimetrico (r = th - 2) tambien en 2/3/5/7 bits, OPT-IN (`asym=True`): medido en Z-Image, es el optimo
    # a TODOS los bits <= 7 (+0.85..+1.5 dB de SQNR de peso sin gastar un solo bit, y hace que los anillos ganen ~1.6 dB
    # en vez de ~0.3). No cambia 4b/6b (ya lo eran) y NO cambia el formato por defecto: un .xeiron con `w5a` usa el
    # empaquetado nuevo (_empaquetar_generico); los sin `a` se decodifican como siempre.
    _GENERICO_ASIM = {2: (1, 3), 3: (2, 4), 5: (4, 6), 7: (6, 8)}
    empaquetado_generico = bool(asym) and bits in _GENERICO_ASIM
    if empaquetado_generico:
        _ASIMETRIA_R_TH = {**_ASIMETRIA_R_TH, **_GENERICO_ASIM}
    if bits in _ASIMETRIA_R_TH:
        r_bits, th_bits = _ASIMETRIA_R_TH[bits]
    else:
        r_bits, th_bits = bits, bits
    TH_N = 1 << th_bits
    R_N = 1 << r_bits
    TH_STEP = 6.283185307179586 / TH_N
    TH_BASE = -3.141592653589793 + (3.141592653589793 / TH_N)
    R_STEP  = 1.0 / R_N
    R_BASE  = 0.5 / R_N

    total_sq_diff = 0.0
    total_sq_orig = 0.0
    total_dot = 0.0
    total_sq_rec = 0.0

    for c_start in range(0, total_clusters, chunk_clusters):
        c_end = min(c_start + chunk_clusters, total_clusters)
        w_start = c_start * block_size
        w_end = c_end * block_size
        n_blocks_chunk = c_end - c_start

        chunk_w = W_flat_cpu[w_start:w_end].to(device=device, dtype=torch.float32)
        clusters = chunk_w.view(-1, block_size)

        centers = clusters.mean(dim=1, keepdim=True)
        centered = clusters - centers

        # gravity = radio MAXIMO REAL entre los 32 subplanos del bloque, no el
        # componente individual maximo. r=sqrt(w1^2+w2^2) de DOS componentes
        # emparejados casi nunca alcanza el limite teorico sqrt(2)*max_abs (exige
        # que ambos caigan en el mismo subplano), asi que normalizar por el
        # componente maximo desperdicia sistematicamente la parte alta del rango
        # de radio en todos los bloques. Normalizar por el radio real alcanzado
        # es geometricamente exacto (cero clipping por construccion) y usa el
        # 100% del rango [0,1]. Medido en 40 tensores reales, 100% consistente:
        # +0.56 dB (4b), +4.74 dB (6b), +14.86 dB (8b) frente al max-abs anterior.
        V_bruto = centered.view(-1, block_size // 4, 4)
        w1b, w2b, w3b, w4b = V_bruto[:, :, 0], V_bruto[:, :, 1], V_bruto[:, :, 2], V_bruto[:, :, 3]
        r1_bruto = torch.sqrt(w1b**2 + w2b**2)
        r2_bruto = torch.sqrt(w3b**2 + w4b**2)
        if sub_blocks:
            nq = block_size // 4
            rmax_q = torch.maximum(r1_bruto, r2_bruto)                       # (bloques, quartetos)
            g_sub = rmax_q.view(-1, sub_blocks, nq // sub_blocks).amax(dim=2)  # radio maximo por anillo
            gravity = g_sub.amax(dim=1, keepdim=True).clamp(min=1e-6)
            sidx = torch.clamp(torch.ceil((g_sub / gravity).clamp(min=1e-6) * 16.0), 1, 16)  # 1..16
            g_eff = (gravity * (sidx / 16.0)).repeat_interleave(block_size // sub_blocks, dim=1)
            nib = (sidx - 1).to(torch.uint8)                                   # 0..15
            sub_out[c_start:c_end, :] = (nib[:, 0::2] | (nib[:, 1::2] << 4)).cpu()
        else:
            gravity = torch.maximum(r1_bruto.amax(dim=1), r2_bruto.amax(dim=1)).clamp(min=1e-6).unsqueeze(1)
            g_eff = gravity

        norm_w = (centered / g_eff).clamp(-1.0, 1.0)

        V = norm_w.view(-1, block_size // 4, 4)
        w1, w2, w3, w4 = V[:, :, 0], V[:, :, 1], V[:, :, 2], V[:, :, 3]

        r1 = torch.sqrt(w1**2 + w2**2).clamp(0.0, 1.0)
        r2 = torch.sqrt(w3**2 + w4**2).clamp(0.0, 1.0)
        th1 = torch.atan2(w2, w1)
        th2 = torch.atan2(w4, w3)

        # Cuantización de vecino más cercano exacto (sin sesgo)
        idx_th1 = torch.clamp(torch.round((th1 - TH_BASE) / TH_STEP), 0, TH_N - 1).to(torch.int32)
        idx_th2 = torch.clamp(torch.round((th2 - TH_BASE) / TH_STEP), 0, TH_N - 1).to(torch.int32)
        idx_r1  = torch.clamp(torch.round((r1 - R_BASE) / R_STEP), 0, R_N - 1).to(torch.int32)
        idx_r2  = torch.clamp(torch.round((r2 - R_BASE) / R_STEP), 0, R_N - 1).to(torch.int32)

        if h_pesos is not None:
            # canal de entrada de cada elemento aplanado (fila-mayor): posicion % K_dim
            cols = torch.arange(w_start, w_start + n_blocks_chunk * block_size, device=device) % K_dim
            hv = h_pesos[cols].view(-1, block_size // 4, 4)
            idx_th1, idx_r1 = _refinar_ponderado(w1, w2, hv[:, :, 0], hv[:, :, 1], idx_th1, idx_r1, TH_N, R_N, TH_BASE, TH_STEP, R_BASE, R_STEP)
            idx_th2, idx_r2 = _refinar_ponderado(w3, w4, hv[:, :, 2], hv[:, :, 3], idx_th2, idx_r2, TH_N, R_N, TH_BASE, TH_STEP, R_BASE, R_STEP)

        chunk_packed = _empaquetar_indices(idx_th1, idx_r1, idx_th2, idx_r2, bits, block_size, bytes_per_block,
                                           r_bits, th_bits, empaquetado_generico)

        # Reconstrucción analítica exacta
        q_th1 = TH_BASE + idx_th1.float() * TH_STEP
        q_th2 = TH_BASE + idx_th2.float() * TH_STEP
        q_r1  = R_BASE  + idx_r1.float()  * R_STEP
        q_r2  = R_BASE  + idx_r2.float()  * R_STEP

        rec_w1 = q_r1 * torch.cos(q_th1)
        rec_w2 = q_r1 * torch.sin(q_th1)
        rec_w3 = q_r2 * torch.cos(q_th2)
        rec_w4 = q_r2 * torch.sin(q_th2)

        V_rec = torch.stack([rec_w1, rec_w2, rec_w3, rec_w4], dim=2)
        rec_norm = V_rec.view(-1, block_size)
        rec_clusters = centers + (rec_norm * g_eff)
        rec_chunk = rec_clusters.flatten()

        actual_len = min(w_end, N) - w_start
        if actual_len > 0:
            diff = rec_chunk[:actual_len] - chunk_w[:actual_len]
            total_sq_diff += diff.pow(2).sum().item()
            total_sq_orig += chunk_w[:actual_len].pow(2).sum().item()
            total_dot += (rec_chunk[:actual_len] * chunk_w[:actual_len]).sum().item()
            total_sq_rec += rec_chunk[:actual_len].pow(2).sum().item()

        packed_bytes[c_start:c_end, :] = chunk_packed.cpu()
        centers_out[c_start:c_end] = centers.view(-1).to(torch.float16).cpu()
        gravity_out[c_start:c_end] = gravity.view(-1).to(torch.float16).cpu()

        del chunk_w, clusters, centers, centered, gravity, norm_w, V, w1, w2, w3, w4
        del r1, r2, th1, th2, idx_th1, idx_th2, idx_r1, idx_r2
        del q_th1, q_th2, q_r1, q_r2, rec_w1, rec_w2, rec_w3, rec_w4, V_rec, rec_norm, rec_clusters, rec_chunk

    mse = total_sq_diff / max(N, 1)
    sqnr_db = 10.0 * math.log10(total_sq_orig / max(total_sq_diff, 1e-12)) if total_sq_orig > 1e-12 else 99.99
    cos_sim = total_dot / (math.sqrt(max(total_sq_orig, 1e-12)) * math.sqrt(max(total_sq_rec, 1e-12)))

    mem_bytes = packed_bytes.numel() + (centers_out.numel() + gravity_out.numel()) * 2
    if sub_out is not None:
        mem_bytes += sub_out.numel()
    act_scale_out = s_col.cpu().to(torch.float32) if s_col is not None else None

    return {
        "tipo": f"clifford_polar_w{bits}" + ("a" if empaquetado_generico else "") + (f"_sub{sub_blocks}" if sub_blocks else ""),
        "sub_scales": sub_out,
        "sub_blocks": sub_blocks,
        "ponderado": h_pesos is not None,
        "packed_bytes": packed_bytes,
        "centers": centers_out,
        "gravity": gravity_out,
        "shape": [M, K_dim],
        "block_size": block_size,
        "pad_len": pad_len,
        "bits": bits,
        "mse_quant": mse,
        "sqnr_db": sqnr_db,
        "cos_sim": cos_sim,
        "mem_bytes": mem_bytes,
        "act_scale": act_scale_out,
        "hadamard_group": hadamard_aplicado,
    }


def transmutar_capa_hexagonal_a2(
    W_target: torch.Tensor,
    bits: int = 4,
    block_size: int = 64,
    layer_name: str = "",
    act_scale: Optional[torch.Tensor] = None,
    chunk_clusters: int = 32768,
    hadamard_group: int = 0,
) -> Dict[str, Any]:
    """
    Forja Reticulo Hexagonal A_2 (base oblicua 60 grados), sin LUTs, a 4 bits:
      - Descompone el bloque en PARES 2D (w1,w2) -- no cuartetos R^4 como Clifford.
      - gravity = radio maximo real (norma L2) entre los pares del bloque, mismo
        principio de "sin clipping por construccion" que Clifford (ver comentario
        de mas arriba sobre el fix de gravity por radio real vs componente maximo).
      - Cambio de base a coordenadas oblicuas u,v de la red hexagonal A_2:
            v = w2 * (2/sqrt(3)),  u = w1 - 0.5*v
        (inversa: w1=u+0.5v, w2=v*sqrt(3)/2)
      - u,v se cuantizan a 4 bits con signo cada uno ([-8,7], 16 niveles), 1 byte
        por par (nibble alto=u, nibble bajo=v) -> 32 bytes/bloque de 64 pesos,
        EXACTAMENTE el mismo tamano que clifford_polar_w4 (paridad de bits).

    ESTADO [2026-09-04]: DISPONIBLE PERO NO COMPETITIVO -- no usar en produccion.
    Medido con ESTA funcion y transmutar_capa_clifford_polar (ambas con resta de
    centro, el codigo real) sobre 41 tensores de Z-Image-Turbo a 4b: hexagonal
    PIERDE -2.1..-2.8 dB en 41/41 tensores (18.2 vs 20.45 dB global). El "+0.79 dB"
    de test_hexagonal_a2_vs_clifford.py era un artefacto: comparaba contra un
    Clifford SIN resta de centro (ablacion), y restar el centro vale +3.09 dB para
    Clifford pero solo +0.2 dB para hexagonal. Causa geometrica: la celda polar
    tiene area proporcional a r (angulo absoluto = r*dtheta), asi que concentra
    resolucion en r~0.2-0.5 donde esta la masa; el reticulo uniforme no, y ademas
    ~30% de sus 256 codigos caen fuera del disco unidad. Rescates refutados con
    datos: ajustar scale (7 ya era el mejor; 8..12 empeoran) y compandir el radio
    de Clifford (gamma 1.25..2.0, todos peores). Solo bits=4 implementado; otros
    bit-depths lanzan NotImplementedError a proposito.
    """
    if bits != 4:
        raise NotImplementedError(
            f"hexagonal_a2 solo esta validado a 4 bits (medido en 41 tensores reales); "
            f"bits={bits} no tiene reparto u/v medido -- no se adivina sin datos."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if W_target.ndim < 2:
        W_target = W_target.unsqueeze(0)

    M, K_dim = W_target.shape
    N = M * K_dim
    pad_len = (block_size - N % block_size) % block_size
    total_len = N + pad_len
    total_clusters = total_len // block_size
    n_pares = block_size // 2
    bytes_per_block = n_pares  # 1 byte/par (u:4b + v:4b), 32 bytes para block_size=64

    packed_bytes = torch.empty((total_clusters, bytes_per_block), dtype=torch.uint8, device="cpu")
    centers_out = torch.empty(total_clusters, dtype=torch.float16, device="cpu")
    gravity_out = torch.empty(total_clusters, dtype=torch.float16, device="cpu")

    W_2d = W_target.float()
    if act_scale is not None:
        s_col = act_scale.view(1, -1).to(dtype=torch.float32, device="cpu").clamp(min=1e-8)
        W_2d = W_2d * s_col
    else:
        s_col = None

    hadamard_aplicado = 0
    if hadamard_group and hadamard_group > 0 and K_dim % hadamard_group == 0:
        W_2d = _rotar_hadamard_2d(W_2d.to(device=device), hadamard_group).cpu()
        hadamard_aplicado = hadamard_group

    W_flat_cpu = W_2d.flatten()
    if pad_len > 0:
        W_flat_cpu = torch.cat([W_flat_cpu, torch.zeros(pad_len, dtype=torch.float32, device="cpu")])

    SCALE = 7.0
    INV_SQRT3_2 = 2.0 / math.sqrt(3.0)
    SQRT3_2 = math.sqrt(3.0) / 2.0

    total_sq_diff = 0.0
    total_sq_orig = 0.0
    total_dot = 0.0
    total_sq_rec = 0.0

    for c_start in range(0, total_clusters, chunk_clusters):
        c_end = min(c_start + chunk_clusters, total_clusters)
        w_start = c_start * block_size
        w_end = c_end * block_size
        n_blocks_chunk = c_end - c_start

        chunk_w = W_flat_cpu[w_start:w_end].to(device=device, dtype=torch.float32)
        clusters = chunk_w.view(-1, block_size)

        centers = clusters.mean(dim=1, keepdim=True)
        centered = clusters - centers

        P_bruto = centered.view(-1, n_pares, 2)
        radios_bruto = torch.norm(P_bruto, p=2, dim=-1)
        gravity = radios_bruto.amax(dim=1).clamp(min=1e-6).unsqueeze(1)

        norm_w = (centered / gravity).clamp(-1.0, 1.0)
        P = norm_w.view(-1, n_pares, 2)
        w1, w2 = P[..., 0], P[..., 1]

        v_cont = w2 * INV_SQRT3_2
        u_cont = w1 - 0.5 * v_cont

        idx_u = torch.clamp(torch.round(u_cont * SCALE), -8, 7).to(torch.int32)
        idx_v = torch.clamp(torch.round(v_cont * SCALE), -8, 7).to(torch.int32)

        u_nib = (idx_u & 0x0F).to(torch.uint8)
        v_nib = (idx_v & 0x0F).to(torch.uint8)
        chunk_packed = (u_nib << 4) | v_nib

        rec_w1 = (idx_u.float() + 0.5 * idx_v.float()) / SCALE
        rec_w2 = (idx_v.float() * SQRT3_2) / SCALE

        V_rec = torch.stack([rec_w1, rec_w2], dim=2)
        rec_norm = V_rec.view(-1, block_size)
        rec_clusters = centers + (rec_norm * gravity)
        rec_chunk = rec_clusters.flatten()

        actual_len = min(w_end, N) - w_start
        if actual_len > 0:
            diff = rec_chunk[:actual_len] - chunk_w[:actual_len]
            total_sq_diff += diff.pow(2).sum().item()
            total_sq_orig += chunk_w[:actual_len].pow(2).sum().item()
            total_dot += (rec_chunk[:actual_len] * chunk_w[:actual_len]).sum().item()
            total_sq_rec += rec_chunk[:actual_len].pow(2).sum().item()

        packed_bytes[c_start:c_end, :] = chunk_packed.cpu()
        centers_out[c_start:c_end] = centers.view(-1).to(torch.float16).cpu()
        gravity_out[c_start:c_end] = gravity.view(-1).to(torch.float16).cpu()

        del chunk_w, clusters, centers, centered, P_bruto, radios_bruto, gravity, norm_w, P, w1, w2
        del v_cont, u_cont, idx_u, idx_v, u_nib, v_nib, chunk_packed
        del rec_w1, rec_w2, V_rec, rec_norm, rec_clusters, rec_chunk

    mse = total_sq_diff / max(N, 1)
    sqnr_db = 10.0 * math.log10(total_sq_orig / max(total_sq_diff, 1e-12)) if total_sq_orig > 1e-12 else 99.99
    cos_sim = total_dot / (math.sqrt(max(total_sq_orig, 1e-12)) * math.sqrt(max(total_sq_rec, 1e-12)))

    mem_bytes = packed_bytes.numel() + (centers_out.numel() + gravity_out.numel()) * 2
    act_scale_out = s_col.cpu().to(torch.float32) if s_col is not None else None

    return {
        "tipo": f"hexagonal_a2_w{bits}",
        "packed_bytes": packed_bytes,
        "centers": centers_out,
        "gravity": gravity_out,
        "shape": [M, K_dim],
        "block_size": block_size,
        "pad_len": pad_len,
        "bits": bits,
        "mse_quant": mse,
        "sqnr_db": sqnr_db,
        "cos_sim": cos_sim,
        "mem_bytes": mem_bytes,
        "act_scale": act_scale_out,
        "hadamard_group": hadamard_aplicado,
    }


# -----------------------------------------------------------------------------
# COMPILADOR PRINCIPAL DE MODELO CLIFFORD MULTI-BIT
# -----------------------------------------------------------------------------
def compilar_modelo_clifford_variante(
    input_path: str,
    output_path: str,
    bits: Any = 4,
    block_size: int = 64,
    profile_path: Optional[str] = None,
    calib_path: Optional[str] = None,
    calib_alpha: float = 0.5,
    hadamard: bool = False,
    hadamard_group_bajo: int = 64,
    hadamard_group_alto: int = 64,
    hadamard_umbral_bits: int = 4,
    formato: str = "clifford_polar",
    sub_blocks: int = 0,
    asimetrico: bool = False,
    calib_h_path: Optional[str] = None,
    pond_p: float = 1.0,
    pond_lam: float = 0.1,
    pond_lam_ffn_hid: float = 0.3,
    embed_config: Optional[str] = None,
    meta_xeiron: Optional[Dict[str, Any]] = None,
    gptq: Optional[Dict[str, Any]] = None,
):
    print("=" * 80)
    print(f" XEIRON: COMPILADOR ANALÍTICO {'TOROIDE DE CLIFFORD R^4' if formato == 'clifford_polar' else 'RETICULO HEXAGONAL A_2'} (W{bits} / CERO LUTS)")
    print("=" * 80)
    print(f" [*] Entrada  : {input_path}")
    print(f" [*] Salida   : {output_path}")
    print(f" [*] Precisión: {bits} bits por peso (Polar Simétrico)")
    if profile_path:
        print(f" [*] Perfil   : {profile_path}")
    print()

    archivos_base = sorted(glob.glob(os.path.join(input_path, "*.safetensors"))) if os.path.isdir(input_path) else [input_path]
    if not archivos_base:
        print(f"[!] Error: No se encontraron archivos en {input_path}")
        return

    profile_rules = {}
    depth_overrides_raw = []
    tensor_bits_paths_raw = {}
    if profile_path and os.path.exists(profile_path):
        with open(profile_path, "r", encoding="utf-8") as pf:
            pdata = json.load(pf)
            profile_rules = pdata.get("layers", {})
            depth_overrides_raw = pdata.get("depth_overrides", [])
            tensor_bits_paths_raw = pdata.get("tensor_bits_paths", {})

    # Asignacion de bits EXACTA por nombre de tensor (salida de un optimizador tipo
    # sc_optimize.py: greedy convexo sobre sensibilidad medida + curva real de error
    # de cuantizacion). Maxima prioridad -- si un tensor aparece aqui, gana sobre
    # depth_overrides y sobre el bit-depth global de la variante. Valor ABSOLUTO,
    # no delta (el optimizador ya calcula el bit-depth final para un presupuesto
    # concreto, no un ajuste relativo que escale entre variantes).
    #
    # "tensor_bits_paths" es un dict {variante_nominal: ruta.json} -- p.ej.
    # {"4b": ".../tensor_bits_4b.json", "6b": ".../tensor_bits_6b.json"} -- porque
    # forge.bat compila 4b/6b/8b en una sola pasada y la asignacion optimizada para
    # un presupuesto de 4.0 bits/peso NO es valida para el pase de 6b u 8b: solo se
    # activa la ruta que corresponde a la variante `bits` que se esta compilando
    # AHORA MISMO (bits_int_global, calculado justo debajo). Si la variante actual
    # no tiene entrada aqui, simplemente no hay asignacion exacta y se cae a
    # depth_overrides / bit-depth global como siempre.
    tensor_bits_exacto: Dict[str, int] = {}
    tensor_sub_exacto: Dict[str, int] = {}   # anillos anidados POR TENSOR (VBR con anillos); vacio = --sub-blocks global

    # Asignacion de bits por profundidad (estilo GGUF: proteger bloques concretos por
    # indice, o familias enteras, con mas bits que el resto). Cada regla: {pattern,
    # indices, bits_delta}. "pattern" debe tener un grupo de captura con el indice del
    # bloque salvo que "indices" sea el literal "all" (protege TODA la familia sin mirar
    # indice). "bits_delta" es relativo al bit-depth de la variante actual (no absoluto)
    # para que la proteccion escale igual en 4b/6b/8b: p.ej. +2 en variante 4b da 6b real
    # para esa capa, y +2 en variante 6b da 8b real.
    _reglas_profundidad = []
    for regla in depth_overrides_raw:
        patron = re.compile(regla["pattern"])
        indices = regla.get("indices", "all")
        if indices != "all":
            indices = set(int(i) for i in indices)
        _reglas_profundidad.append((patron, indices, int(regla["bits_delta"])))

    _BITS_MIN, _BITS_MAX = 2, 8  # unicos bit-depths que transmutar_capa_clifford_polar soporta (bytes_per_block)

    def _bits_por_profundidad(nombre_tensor: str, bits_por_defecto: int) -> int:
        for patron, indices, delta in _reglas_profundidad:
            m = patron.search(nombre_tensor)
            if not m:
                continue
            if indices == "all" or (m.groups() and int(m.group(1)) in indices):
                # Clamp: un delta que empuje fuera de [2,8] (p.ej. +2 en la variante 8b
                # dando 10b) rompe transmutar_capa_clifford_polar con KeyError -- pasado
                # en produccion en la variante 8b de Krea-2-Turbo antes de este fix.
                return max(_BITS_MIN, min(_BITS_MAX, bits_por_defecto + delta))
        return bits_por_defecto

    calib_stats = _cargar_calibracion(calib_path)

    # CODIFICADOR PONDERADO (--calib-h): importancia por canal de entrada E[x^2] capturada por capturar_activaciones_z_image.py.
    # El tensor `<bloque>.attention.to_{q,k,v}` usa el grupo `<bloque>.attn_in`, `to_out.0` -> attn_out_in, `feed_forward.w1/w3` ->
    # ffn_in y `w2` -> ffn_hid_in. Se normaliza h^p a media 1 y se mezcla con (1-lam)*h + lam para que un canal "muerto" en la
    # calibracion no quede totalmente libre (la entrada de w2 depende mucho del prompt y sobreajusta: lam mayor).
    h_calib: Dict[str, torch.Tensor] = {}
    h_tensor: Dict[str, Dict[str, Any]] = {}
    if calib_h_path:
        _dat = torch.load(calib_h_path, map_location="cpu", weights_only=False)
        if "tensores" in _dat:   # LLM: importancia POR TENSOR, medida sobre la entrada rotada (capturar_activaciones_llm_h.py)
            h_tensor = {k: v for k, v in _dat["tensores"].items()}
            print(f" [*] Codificador PONDERADO por tensor: {len(h_tensor)} tensores ({calib_h_path}); p={pond_p} lam={pond_lam}")
        else:
            h_calib = {g: v["h_diag"].float() for g, v in _dat["grupos"].items()}
            print(f" [*] Codificador PONDERADO: {len(h_calib)} grupos de importancia ({calib_h_path}); p={pond_p} lam={pond_lam} "
                  f"(ffn_hid_in lam={pond_lam_ffn_hid})")
    # Z-Image: attention.to_{q,k,v}/to_out.0, feed_forward.w{1,2,3}.  Krea2: attn.to_{q,k,v,gate}/to_out.0, ff.{gate,up,down}
    # (q/k/v/to_gate comparten x; ff.gate/ff.up comparten x; to_out.0 recibe la atencion con puerta; ff.down recibe silu(gate)*up).
    _GRUPO_DE = {"attention.to_q": "attn_in", "attention.to_k": "attn_in", "attention.to_v": "attn_in", "attention.to_out.0": "attn_out_in",
                 "feed_forward.w1": "ffn_in", "feed_forward.w3": "ffn_in", "feed_forward.w2": "ffn_hid_in",
                 "attn.to_q": "attn_in", "attn.to_k": "attn_in", "attn.to_v": "attn_in", "attn.to_gate": "attn_in", "attn.to_out.0": "attn_out_in",
                 "ff.gate": "ffn_in", "ff.up": "ffn_in", "ff.down": "ffn_hid_in"}
    _RE_GRUPO = re.compile(r"^((?:layers|context_refiner|noise_refiner|transformer_blocks)\.\d+)\.(attention\.to_[qkv]|attention\.to_out\.0|feed_forward\.w[123]|attn\.to_(?:q|k|v|gate)|attn\.to_out\.0|ff\.(?:gate|up|down))\.weight$")
    _RE_GRUPO_LLM = re.compile(r"^((?:model\.language_model|model|language_model)\.layers\.\d+)\.(self_attn\.(?:[qkvo]|gate)_proj|mlp\.(?:gate|up|down)_proj|linear_attn\.in_proj_(?:qkv|z|a|b)|linear_attn\.out_proj)\.weight$")
    _GRUPO_LLM = {"self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.v_proj": "attn_in", "self_attn.gate_proj": "attn_in", "self_attn.o_proj": "attn_out_in",
                  "mlp.gate_proj": "ffn_in", "mlp.up_proj": "ffn_in", "mlp.down_proj": "ffn_hid_in",
                  # Qwen3.5/3.8 hibrido (atencion lineal Gated DeltaNet): las 4 entradas comparten x; out_proj recibe la salida de la recurrencia
                  "linear_attn.in_proj_qkv": "attn_in", "linear_attn.in_proj_z": "attn_in", "linear_attn.in_proj_a": "attn_in",
                  "linear_attn.in_proj_b": "attn_in", "linear_attn.out_proj": "attn_out_in"}

    # Torre de vision de un Qwen3-VL completo (capturar_h_vision.py): un fichero por bloque con los mismos grupos; los mergers tienen dos entradas.
    _RE_GRUPO_VIS = re.compile(r"^(?:model\.)?(visual\.(?:blocks\.\d+|deepstack_merger_list\.\d+|merger))\.(attn\.qkv|attn\.proj|mlp\.linear_fc[12]|linear_fc[12])\.weight$")
    _GRUPO_VIS = {"attn.qkv": "attn_in", "attn.proj": "attn_out_in", "mlp.linear_fc1": "ffn_in", "mlp.linear_fc2": "ffn_hid_in",
                  "linear_fc1": "merger_fc1_in", "linear_fc2": "merger_fc2_in"}
    # Torre de vision de Muse-Glimmer (vision_muse.py): q/k/v comparten la entrada; adaptador y proyeccion llevan su propio grupo.
    _RE_GRUPO_VISM = re.compile(r"^(visual\.(?:layers\.\d+|adapter|head))\.(attn\.[qkv]_proj|attn\.proj|mlp\.fc[12]|fc[12]|projection)\.weight$")
    _GRUPO_VISM = {"attn.q_proj": "attn_in", "attn.k_proj": "attn_in", "attn.v_proj": "attn_in", "attn.proj": "attn_out_in",
                   "mlp.fc1": "ffn_in", "mlp.fc2": "ffn_hid_in", "fc1": "fc1_in", "fc2": "fc2_in", "projection": "projection_in"}

    # Codificador AFINADO GPTQ por planos (codec_afinado.py): H completa por bloque, un fichero <bloque>.pt por bloque
    # (capturar_activaciones_z_image.py --por-bloque). Se cachea el ultimo bloque leido (los tensores de un bloque van seguidos).
    _gptq_cache: Dict[str, Any] = {"bloque": None, "datos": None}
    _gptq_avisados = set()
    if gptq:
        print(f" [*] Codificador GPTQ por planos: H de {gptq['h_dir']} | Hadamard {gptq['hadamard']} | act-order "
              f"{'si' if gptq['act_order'] else 'no'} | amortiguacion {gptq['damp']}")

    def _gptq_h_de(bloque: str, grupo: str) -> Optional[torch.Tensor]:
        if _gptq_cache["bloque"] != bloque:
            ruta = os.path.join(gptq["h_dir"], f"{bloque}.pt")
            if not os.path.exists(ruta):
                if bloque not in _gptq_avisados:
                    print(f"  [!] GPTQ: sin captura de H para {bloque} ({ruta}); ese bloque se forja con el codificador normal")
                    _gptq_avisados.add(bloque)
                return None
            _gptq_cache["datos"] = torch.load(ruta, map_location="cpu", weights_only=False)["grupos"]
            _gptq_cache["bloque"] = bloque
        v = _gptq_cache["datos"].get(grupo)
        return None if v is None or "H" not in v else v["H"]

    def _h_para_tensor(nombre: str, K: int, hadamard_actual: int = 0) -> Optional[torch.Tensor]:
        if h_tensor:
            v = h_tensor.get(nombre)
            if v is None or v["h_diag"].numel() != K or int(v.get("hadamard_group", 0)) != int(hadamard_actual):
                return None   # sin captura, o capturada con otro grupo de Hadamard (el canal no coincidiria)
            hh = v["h_diag"].float().clamp(min=1e-20) ** pond_p
            hh = hh / hh.mean()
            lam_t = pond_lam_ffn_hid if nombre.endswith("down_proj.weight") else pond_lam   # entrada de down_proj: muy dependiente del texto
            return (1.0 - lam_t) * hh + lam_t
        m = _RE_GRUPO.match(nombre)
        if not h_calib or not m:
            return None
        grupo = f"{m.group(1)}.{_GRUPO_DE[m.group(2)]}"
        h = h_calib.get(grupo)
        if h is None or h.numel() != K:
            return None
        lam = pond_lam_ffn_hid if grupo.endswith("ffn_hid_in") else pond_lam
        hh = h.clamp(min=1e-20) ** pond_p
        hh = hh / hh.mean()
        return (1.0 - lam) * hh + lam

    bits_int_global = int(str(bits).replace("b", "").replace("polar_w", "").replace("w", "")) if str(bits).replace("b", "").replace("polar_w", "").replace("w", "").isdigit() else 4

    tensor_bits_path = tensor_bits_paths_raw.get(f"{bits_int_global}b")
    if tensor_bits_path:
        ruta_tb = tensor_bits_path
        if not os.path.isabs(ruta_tb) and profile_path:
            ruta_tb = os.path.join(os.path.dirname(profile_path), ruta_tb)
        if os.path.exists(ruta_tb):
            with open(ruta_tb, "r", encoding="utf-8") as ftb:
                _datos_tb = json.load(ftb)
                tensor_bits_exacto = _datos_tb.get("tensor_bits", {})
                tensor_sub_exacto = {k: int(v) for k, v in _datos_tb.get("tensor_sub_blocks", {}).items()}
            print(f" [*] Bits por tensor (optimizador, variante '{bits}'): {len(tensor_bits_exacto)} tensores con asignacion exacta ({ruta_tb})")
            if tensor_sub_exacto:
                print(f" [*] Anillos anidados por tensor (optimizador): {sum(1 for v in tensor_sub_exacto.values() if v)} de "
                      f"{len(tensor_sub_exacto)} tensores llevan anillos")
        else:
            print(f" [!] tensor_bits_paths['{bits}'] declarado pero no encontrado: {ruta_tb}")
    # Hadamard se decide POR TENSOR segun los bits que ese tensor recibe realmente
    # (VBR), no segun el bit-depth nominal de la variante. Medido en espacio de
    # SALIDA con activaciones reales (delta al QUITAR Hadamard, por bits del tensor):
    #     2b: -4.37 dB   3b: -1.57 dB   4b: -0.26/+10.61   5b: +20.61/+11.32
    # Es decir: Hadamard AYUDA por debajo de 4 bits (homogeneizar el rango dinamico
    # del bloque es critico con 4-8 niveles) y ESTORBA por encima (solo queda el dano
    # a la alineacion de AWQ, ver XEIRON_Clifford_Torus_Paper.md §8). Con umbral=3 y
    # grupo_alto=0 se obtiene "Hadamard solo donde ayuda".
    def _hadamard_group_para(bits_tensor: int) -> int:
        if not hadamard:
            return 0
        return hadamard_group_bajo if bits_tensor <= hadamard_umbral_bits else hadamard_group_alto

    if hadamard:
        print(f" [*] Hadamard : POR TENSOR (<= {hadamard_umbral_bits}b -> grupo {hadamard_group_bajo}, "
              f"> {hadamard_umbral_bits}b -> {'desactivada' if hadamard_group_alto == 0 else f'grupo {hadamard_group_alto}'})")
    if calib_stats:
        print(f" [*] Calibracion: ACTIVADA (alpha={calib_alpha}, {len(calib_stats)} capas)")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    writer = XeironWriter(output_path)
    capas_prohibidas = [
        'embed_tokens', 'embedder', 'embedding', 'lm_head', 
        'norm', 'layernorm', 'rotary_emb', 'bias', 
        'time_in', 'txt_in', 'final_layer', 'adaln'
    ]

    total_capas = sum(len(safe_open(f, framework="pt", device="cpu").keys()) for f in archivos_base)
    capas_forjadas = 0

    t_start = time.time()

    for shard_idx, f_path in enumerate(archivos_base):
        print(f"[*] Procesando shard [{shard_idx+1}/{len(archivos_base)}]: {os.path.basename(f_path)}")
        with safe_open(f_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                tensor_base = f.get_tensor(k)
                shape = list(tensor_base.shape)
                
                is_bypass = False
                is_excluido = False
                es_forzado_cuantizar = False
                if profile_rules:
                    # Gana el patron que empieza MAS A LA IZQUIERDA en el nombre del tensor
                    # (empate: el mas largo), no el primero en orden de diccionario. Una
                    # regla de familia como "context_refiner"/"noise_refiner" siempre ancla
                    # en la posicion 0 del nombre; una regla de tipo de operacion generica
                    # como "attention.to_k" o "feed_forward.w2" aparece mas adentro -- con
                    # "primero en el JSON gana" (o incluso "el mas largo gana", que probamos
                    # y tambien falla: "feed_forward.w2" es mas largo que "noise_refiner"),
                    # la regla generica se comia silenciosamente el bypass de familia.
                    mejor_pat, mejor_pos = None, None
                    for pat, cfg in profile_rules.items():
                        pos = k.find(pat)
                        if pos < 0:
                            continue
                        if mejor_pat is None or pos < mejor_pos or (pos == mejor_pos and len(pat) > len(mejor_pat)):
                            mejor_pat, mejor_pos, mejor_cfg = pat, pos, cfg
                    if mejor_pat is not None:
                        modo = mejor_cfg.get("mode")
                        if modo in ("bf16", "bypass"):
                            # "bypass" lo usan varios perfiles (Qwen3.8-27B, Gemma-4) con la
                            # misma intencion que "bf16"; antes caia al camino generico y se cuantizaba.
                            is_bypass = True
                        elif modo == "excluir":
                            is_excluido = True
                        elif modo == "cuantizar":
                            # Fuerza la cuantizacion pasando por alto la lista
                            # generica capas_prohibidas (p.ej. "embedding" atrapando por
                            # accidente a "embeddings_connector" en LTX-2.5 nativo, que es
                            # un stack de atencion/FF normal, no una tabla de embeddings).
                            # Las protecciones de forma (norm/bias de verdad, 1D) se
                            # mantienen intactas via el chequeo len(shape) < 2 de abajo.
                            es_forzado_cuantizar = True
                if is_excluido:
                    print(f"  -> [Excluido]    {k[:45]:<45} | Shape: {shape} (no se escribe en el .xeiron)")
                    continue
                if not is_bypass:
                    if es_forzado_cuantizar:
                        is_bypass = len(shape) != 2 or tensor_base.numel() < 65536
                    else:
                        is_bypass = any(p in k.lower() for p in capas_prohibidas) or len(shape) != 2 or tensor_base.numel() < 65536

                if is_bypass:
                    writer.add_passthrough(k, tensor_base)
                    print(f"  -> [Passthrough] {k[:45]:<45} | Shape: {shape}")
                else:
                    if k in tensor_bits_exacto:
                        bits_int = max(_BITS_MIN, min(_BITS_MAX, int(tensor_bits_exacto[k])))
                        print(f"  -> [Optimizador] {k[:45]:<45} | -> {bits_int}b (asignacion exacta por tensor)")
                    else:
                        bits_int = _bits_por_profundidad(k, bits_int_global)
                        if bits_int != bits_int_global:
                            print(f"  -> [Profundidad] {k[:45]:<45} | {bits_int_global}b -> {bits_int}b (regla de profundidad)")
                    act_scale = None
                    calib_key = _clave_calibracion(k)
                    if calib_key in calib_stats:
                        stat = calib_stats[calib_key].to(dtype=torch.float32)
                        if stat.numel() == shape[-1]:
                            act_scale = stat.clamp(min=1e-8).pow(calib_alpha)
                    # hexagonal_a2 solo esta validado a 4 bits exactos -- si ESTE tensor
                    # recibe otro bit-depth (VBR por tensor_bits_exacto/depth_overrides, o
                    # una variante 6b/8b) cae automaticamente a clifford_polar en vez de
                    # reventar con NotImplementedError. Asi "--formato hexagonal_a2 --bits
                    # 4b,6b,8b" en una sola pasada funciona: 4b usa hexagonal donde aplique,
                    # el resto usa Clifford sin que haga falta separar la invocacion.
                    usar_hexagonal = formato == "hexagonal_a2" and bits_int == 4
                    _fn_transmutar = transmutar_capa_hexagonal_a2 if usar_hexagonal else transmutar_capa_clifford_polar
                    # Anillos: el JSON del optimizador manda por tensor (0 = sin anillos); si el tensor no esta
                    # en el JSON, se usa el --sub-blocks global.
                    _sub_t = tensor_sub_exacto.get(k, sub_blocks)
                    _kw_anillos = {"sub_blocks": _sub_t} if (_sub_t and not usar_hexagonal) else {}
                    if asimetrico and not usar_hexagonal:
                        _kw_anillos["asym"] = True
                    if (h_calib or h_tensor) and not usar_hexagonal and len(shape) == 2:
                        _h_t = _h_para_tensor(k, shape[1], _hadamard_group_para(bits_int))
                        if _h_t is not None:
                            _kw_anillos["h_canal"] = _h_t
                            _kw_anillos["h_rotado"] = bool(h_tensor)
                    _H_gptq = None
                    _alineado = len(shape) == 2 and shape[1] % block_size == 0   # si no, solo la vision: transmutar_gptq_polar_flujo
                    if gptq and not usar_hexagonal and act_scale is None and len(shape) == 2 and shape[1] % 4 == 0:
                        _mg = _RE_GRUPO.match(k) if _alineado else None
                        _ml = None if (_mg or not _alineado) else _RE_GRUPO_LLM.match(k)
                        _mv = None if (_mg or _ml) else _RE_GRUPO_VIS.match(k)
                        if _mg:
                            _H_gptq = _gptq_h_de(_mg.group(1), _GRUPO_DE[_mg.group(2)])
                        elif _ml:   # LLM (Qwen3...): H de capturar_h_llm_completa.py, un fichero model.layers.N.pt por capa
                            _H_gptq = _gptq_h_de(_ml.group(1), _GRUPO_LLM[_ml.group(2)])
                        elif _mv:   # torre de vision de Qwen3-VL (capturar_h_vision.py)
                            _H_gptq = _gptq_h_de(_mv.group(1), _GRUPO_VIS[_mv.group(2)])
                        elif _mvm := _RE_GRUPO_VISM.match(k):   # torre de vision de Muse-Glimmer
                            _H_gptq = _gptq_h_de(_mvm.group(1), _GRUPO_VISM[_mvm.group(2)])
                        if _H_gptq is not None and _H_gptq.shape[0] != shape[1]:
                            _H_gptq = None
                    if _H_gptq is not None:
                        from nucleo.transformer.tools.codec_afinado import transmutar_gptq_polar, transmutar_gptq_polar_flujo
                        _t_g = time.time()
                        res = (transmutar_gptq_polar if _alineado else transmutar_gptq_polar_flujo)(
                            tensor_base, _H_gptq, bits=bits_int, block_size=block_size, sub_blocks=_sub_t or 0,
                            asym=bool(asimetrico), hadamard_group=gptq["hadamard"], act_order=gptq["act_order"],
                            percdamp=gptq["damp"], damp_modo=gptq.get("damp_modo", "media"),
                        )
                        _gptq_n = _gptq_cache.setdefault("n", 0) + 1
                        _gptq_cache["n"] = _gptq_n
                        _gptq_cache["t"] = _gptq_cache.get("t", 0.0) + (time.time() - _t_g)
                        print(f"    [gptq] {k[:45]:<45} | {bits_int}b | {time.time() - _t_g:5.1f} s | tensores GPTQ: {_gptq_n} "
                              f"({_gptq_cache['t'] / 60:.1f} min acumulados)")
                    else:
                        res = _fn_transmutar(
                            tensor_base, bits=bits_int, block_size=block_size, layer_name=k,
                            act_scale=act_scale, hadamard_group=_hadamard_group_para(bits_int), **_kw_anillos,
                        )

                    writer.add_clifford_layer(
                        k,
                        packed_bytes=res["packed_bytes"],
                        centers=res["centers"],
                        gravity=res["gravity"],
                        shape=shape,
                        block_size=block_size,
                        pad_len=res["pad_len"],
                        sqnr_db=res["sqnr_db"],
                        cos_sim=res["cos_sim"],
                        act_scale=res.get("act_scale"),
                        sub_scales=res.get("sub_scales"),
                        encoder=(f"pond(p={pond_p},lam={pond_lam_ffn_hid if k.endswith('feed_forward.w2.weight') else pond_lam})" if res.get("ponderado")
                                 else (f"gptq(had{res.get('hadamard_group', 0)},{'act' if gptq and gptq['act_order'] else 'seq'},damp{gptq['damp']})"
                                       if "afinado" in res else "")),
                        quant_fmt=res["tipo"],
                        bits=res.get("bits", bits_int),
                        hadamard_group=res.get("hadamard_group", 0),
                    )
                    capas_forjadas += 1
                    etiquetas = []
                    if act_scale is not None:
                        etiquetas.append("calib")
                    if res.get("hadamard_group"):
                        etiquetas.append(f"had{res['hadamard_group']}")
                    sufijo = f" [{'+'.join(etiquetas)}]" if etiquetas else ""
                    print(f"  -> [{res['tipo']}] {k[:45]:<45} | SQNR: {res['sqnr_db']:6.2f} dB | Cos: {res['cos_sim']:.6f}{sufijo}")
                
                del tensor_base
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    metadata_dict: Dict[str, Any] = {}
    if calib_h_path:
        metadata_dict["encoder_ponderado"] = {
            "calib_h": os.path.basename(calib_h_path),
            "p": pond_p,
            "lam": pond_lam,
            "lam_ffn_hid": pond_lam_ffn_hid,
        }

    if gptq:
        metadata_dict["encoder_gptq"] = {"h_dir": os.path.basename(os.path.normpath(gptq["h_dir"])), "hadamard": gptq["hadamard"],
                                         "act_order": gptq["act_order"], "damp": gptq["damp"],
                                         "damp_modo": gptq.get("damp_modo", "media"), "tensores": _gptq_cache.get("n", 0)}

    arch_payload: Optional[Dict[str, Any]] = None
    # Configuracion y tokenizer embebidos (contenedor autocontenido, como GGUF). Origen: --embed-config, o por defecto la carpeta del
    # modelo (la del pipeline si la entrada es su subcarpeta "transformer", con model_index.json; si no, la propia entrada).
    # Recursivo, solo ficheros de texto (json/txt/jinja/py), sin pesos. XEIRON_SIN_CONFIG=1 lo desactiva.
    from nucleo.transformer.tools.xeiron import recoger_config
    cfg_dir = Path(embed_config) if embed_config else None
    if cfg_dir is None and os.environ.get("XEIRON_SIN_CONFIG") != "1" and os.path.isdir(input_path):
        ent = Path(input_path)
        cfg_dir = ent.parent if (ent.parent / "model_index.json").exists() else ent
    if cfg_dir is not None:
        if cfg_dir.is_dir():
            cfg_files = recoger_config(cfg_dir)
            arch_payload = {"custom": {"config_files": cfg_files}}
            print(f" [*] Configuracion embebida en el TOC (arch.custom.config_files): {len(cfg_files)} ficheros desde {cfg_dir}")
        else:
            print(f" [!] Aviso: Directorio de configuracion no encontrado: {cfg_dir}")

    # Procedencia (v3.1, cubierta por el SHA del TOC): de que modelo y con que receta sale este fichero
    import datetime, subprocess
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=os.path.dirname(os.path.abspath(__file__)), timeout=10).stdout.strip() or None
    except Exception:
        commit = None
    procedencia = {
        "herramienta": "nucleo/transformer/tools/compiler.py",
        "commit": commit,
        "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
        "argv": sys.argv[1:],
        "fuente": [{"fichero": os.path.basename(a), "bytes": os.path.getsize(a)} for a in archivos_base],
        "variante_bits": bits,
        "block_size": block_size,
    }

    # Formato 1.0.0: receta, modelo y autoria (bpw_medio y variante A5-S los calcula el escritor desde el TOC)
    mk = meta_xeiron or {}
    cuantizacion = {"receta": mk.get("receta"), "objetivo_forja": f"{bits}b", "block_size": block_size,
                    "formato": formato, **({"detalles": metadata_dict} if metadata_dict else {})}
    modelo = {k: v for k, v in {"nombre": mk.get("modelo_nombre"), "arquitectura": mk.get("arquitectura"),
                                "rol": mk.get("rol")}.items() if v}
    fuente = {k: v for k, v in {"repo": mk.get("fuente_repo"), "revision": mk.get("fuente_revision"),
                                "licencia": mk.get("licencia_base")}.items() if v}
    if fuente:
        modelo["fuente"] = fuente
    from nucleo.common.xeiron_formato import CAMPOS_AUTORIA
    autoria = {k: mk.get(k) for k in CAMPOS_AUTORIA}

    writer.save(
        arch=arch_payload,
        procedencia=procedencia,
        modelo=modelo,
        cuantizacion=cuantizacion,
        autoria=autoria,
    )
    print("\n" + "=" * 80)
    print(f"[OK] Compilación W{bits} completada con éxito en {time.time() - t_start:.2f} s ({capas_forjadas} capas forjadas).")
    print(f"     Archivo destino: {output_path}")
    print("=" * 80 + "\n")


def compilar_modelo_clifford(
    input_path: str,
    output_path: str,
    bits: str = "4b,6b,8b",
    block_size: int = 64,
    profile_path: Optional[str] = None,
    calib_path: Optional[str] = None,
    calib_alpha: float = 0.5,
    hadamard: bool = False,
    hadamard_group_bajo: int = 64,
    hadamard_group_alto: int = 64,
    hadamard_umbral_bits: int = 4,
    formato: str = "clifford_polar",
    sub_blocks: int = 0,
    asimetrico: bool = False,
    calib_h_path: Optional[str] = None,
    pond_p: float = 1.0,
    pond_lam: float = 0.1,
    pond_lam_ffn_hid: float = 0.3,
    embed_config: Optional[str] = None,
    meta_xeiron: Optional[Dict[str, Any]] = None,
    gptq: Optional[Dict[str, Any]] = None,
):
    raw_bits_list = [b.strip().lower() for b in str(bits).split(",") if b.strip()]
    bit_values = []
    for b in raw_bits_list:
        clean_b = b.replace("b", "")
        if clean_b.isdigit():
            bit_values.append(int(clean_b))

    if not bit_values:
        bit_values = [4, 6, 8]

    out_base, out_ext = os.path.splitext(output_path)
    if not out_ext:
        out_ext = ".xeiron"

    for b_val in bit_values:
        if len(bit_values) > 1 or (not out_base.endswith(f"_{b_val}") and not out_base.endswith(f"_{b_val}b")):
            base_clean = re.sub(r'_\d+b$', '', out_base)
            dest_file = f"{base_clean}_{b_val}b{out_ext}"
        else:
            dest_file = output_path

        compilar_modelo_clifford_variante(
            input_path=input_path,
            output_path=dest_file,
            bits=b_val,
            block_size=block_size,
            profile_path=profile_path,
            calib_path=calib_path,
            calib_alpha=calib_alpha,
            hadamard=hadamard,
            hadamard_group_bajo=hadamard_group_bajo,
            hadamard_group_alto=hadamard_group_alto,
            hadamard_umbral_bits=hadamard_umbral_bits,
            formato=formato,
            sub_blocks=sub_blocks,
            asimetrico=asimetrico,
            calib_h_path=calib_h_path,
            pond_p=pond_p,
            pond_lam=pond_lam,
            pond_lam_ffn_hid=pond_lam_ffn_hid,
            embed_config=embed_config,
            meta_xeiron=meta_xeiron,
            gptq=gptq,
        )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Compilador XEIRON Clifford Torus R^4")
    parser.add_argument("input", type=str, help="Ruta al modelo base .safetensors")
    parser.add_argument("output", type=str, help="Ruta del archivo de salida .xeiron")
    parser.add_argument("--bits", type=str, default="4b,6b,8b", help="Variantes de bits")
    parser.add_argument("--block-size", type=int, default=64, help="Tamaño de bloque")
    parser.add_argument("--profile", type=str, default=None, help="Ruta opcional al layer_profile JSON")
    parser.add_argument("--aaft-epochs", type=int, default=0, help="Reservado compatibilidad")
    parser.add_argument("--parallel-workers", type=int, default=1, help="Workers")
    parser.add_argument("--calib", type=str, default=None, help="Calibracion")
    parser.add_argument("--calib-alpha", type=float, default=0.5, help="Alpha calibracion")
    parser.add_argument("--hadamard", action="store_true", help="Rotacion Hadamard")
    parser.add_argument("--hadamard-group-bajo", type=int, default=64, help="Grupo Hadamard bajo")
    parser.add_argument("--hadamard-group-alto", type=int, default=64, help="Grupo Hadamard alto")
    parser.add_argument("--hadamard-umbral-bits", type=int, default=4, help="Umbral bits Hadamard")
    parser.add_argument("--formato", type=str, default="clifford_polar",
                         choices=["clifford_polar", "hexagonal_a2"],
                         help="Esquema de cuantizacion de los subplanos 2D/4D. hexagonal_a2 solo "
                              "soporta bits=4 y es experimental: con la cuantizacion polar de produccion gana la polar, "
                              "asi que usa clifford_polar salvo que quieras comparar.")
    parser.add_argument("--sub-blocks", type=int, default=0, choices=[0, 2, 4, 8, 16],
                        help="Anillos anidados: escala de 4 bits por sub-bloque de block_size/N pesos "
                             "(0 = desactivado). 8 con --block-size 256 = +0.125 bits/peso, +1.3..2.0 dB "
                             "de SQNR de peso medido offline. Solo clifford_polar.")
    parser.add_argument("--calib-h", type=str, default=None,
                        help="Codificador PONDERADO por importancia de canal: .pt de capturar_activaciones_z_image.py --modo calib. "
                             "No cambia formato, kernel ni tamano; baja algo el SQNR de peso y sube el de SALIDA (~+1.8 dB medido).")
    parser.add_argument("--pond-p", type=float, default=1.0, help="exponente de la importancia (h^p)")
    parser.add_argument("--pond-lam", type=float, default=0.1, help="mezcla con importancia uniforme (regularizacion)")
    parser.add_argument("--pond-lam-ffn-hid", type=float, default=0.3, help="idem para la entrada de w2 (sobreajusta mas)")
    parser.add_argument("--asimetrico", action="store_true",
                        help="Reparto asimetrico r=th-2 tambien en 2/3/5/7 bits (formato clifford_polar_w{N}a). "
                             "Sin bits extra: +0.85..+1.5 dB de SQNR de peso; con --sub-blocks, los anillos ganan ~1.6 dB a todos los bits <= 7.")
    parser.add_argument("--gptq-h-dir", type=str, default=None,
                        help="Codificador AFINADO GPTQ por planos (codec_afinado.py) con la H completa por bloque de este directorio "
                             "(capturar_activaciones_z_image.py --por-bloque). Mismo formato y kernel. Sin el, forja como siempre.")
    parser.add_argument("--gptq-hadamard", type=int, default=64, help="grupo de Hadamard del codificador GPTQ (0 = sin rotacion)")
    parser.add_argument("--gptq-act-order", action="store_true", help="GPTQ: cuantizar los planos por energia de entrada descendente")
    parser.add_argument("--gptq-damp", type=float, default=0.01, help="GPTQ: amortiguacion de H (fraccion de la diagonal media)")
    parser.add_argument("--gptq-damp-modo", type=str, default="media", choices=["media", "mediana", "relativa"],
                        help="GPTQ: referencia de la amortiguacion (media de diag H; mediana; o relativa por canal). LLM: mediana/relativa")
    parser.add_argument("--embed-config", type=str, default=None,
                        help="Directorio con archivos de configuracion y tokenizer a embeber en arch.custom.config_files")
    # Formato .xeiron 1.0.0 (todo va al indice firmado)
    parser.add_argument("--receta", type=str, default=None, help="Version de la receta de forja (v2, v4...): cuantizacion.receta")
    parser.add_argument("--modelo-nombre", type=str, default=None, help="Nombre del modelo base (p. ej. Z-Image-Turbo)")
    parser.add_argument("--arquitectura", type=str, default=None, help="Arquitectura del modelo base")
    parser.add_argument("--rol", type=str, default=None, help="Rol del modelo en su pipeline (p. ej. text_encoder): modelo.rol")
    parser.add_argument("--fuente-repo", type=str, default=None, help="Repositorio del modelo base (p. ej. org/modelo)")
    parser.add_argument("--fuente-revision", type=str, default=None, help="Revision/commit del modelo base")
    parser.add_argument("--licencia-base", type=str, default=None, help="Licencia del modelo base (obligatoria para publicar)")
    parser.add_argument("--autor", type=str, default=None, help="Autor de la forja (por defecto xeiron)")
    parser.add_argument("--contacto", type=str, default=None, help="Contacto publico (por defecto xeiron.forge@gmail.com)")
    parser.add_argument("--version-publicacion", type=str, default=None, help="Version publicada de este fichero (1.0, 1.1...)")
    parser.add_argument("--descripcion", type=str, default=None, help="Descripcion libre")
    parser.add_argument("--licencia", type=str, default=None, help="Licencia de la forja (por defecto la del modelo base)")
    parser.add_argument("--url", type=str, action="append", default=None,
                        help="URL de referencia; repetible (por defecto HuggingFace y GitHub de xeiron)")
    parser.add_argument("--nota", type=str, default=None, help="Nota libre")
    args, unknown = parser.parse_known_args()
    meta_xeiron = {"receta": args.receta, "modelo_nombre": args.modelo_nombre, "arquitectura": args.arquitectura, "rol": args.rol,
                  "fuente_repo": args.fuente_repo, "fuente_revision": args.fuente_revision,
                  "licencia_base": args.licencia_base, "autor": args.autor, "contacto": args.contacto,
                  "descripcion": args.descripcion, "licencia": args.licencia, "url": args.url,
                  "version_publicacion": args.version_publicacion, "nota": args.nota}

    compilar_modelo_clifford(
        input_path=args.input,
        output_path=args.output,
        bits=args.bits,
        block_size=args.block_size,
        profile_path=args.profile,
        calib_path=args.calib,
        calib_alpha=args.calib_alpha,
        hadamard=args.hadamard,
        hadamard_group_bajo=args.hadamard_group_bajo,
        hadamard_group_alto=args.hadamard_group_alto,
        hadamard_umbral_bits=args.hadamard_umbral_bits,
        formato=args.formato,
        sub_blocks=args.sub_blocks,
        asimetrico=args.asimetrico,
        calib_h_path=args.calib_h,
        pond_p=args.pond_p,
        pond_lam=args.pond_lam,
        pond_lam_ffn_hid=args.pond_lam_ffn_hid,
        embed_config=args.embed_config,
        meta_xeiron=meta_xeiron,
        gptq=({"h_dir": args.gptq_h_dir, "hadamard": args.gptq_hadamard, "act_order": args.gptq_act_order,
               "damp": args.gptq_damp, "damp_modo": args.gptq_damp_modo} if args.gptq_h_dir else None),
    )