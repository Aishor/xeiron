# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
import gguf
import torch
from tqdm import tqdm


TORCH_COMPATIBLE_QTYPES = (None, gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)

def is_torch_compatible(tensor):
    return tensor is None or getattr(tensor, "tensor_type", None) in TORCH_COMPATIBLE_QTYPES

def is_quantized(tensor):
    return not is_torch_compatible(tensor)

def dequantize_tensor(tensor, dtype=None, dequant_dtype=None):
    qtype = getattr(tensor, "tensor_type", None)
    oshape = getattr(tensor, "tensor_shape", tensor.shape)

    if qtype in TORCH_COMPATIBLE_QTYPES:
        return tensor.to(dtype)
    elif qtype in dequantize_functions:
        dequant_dtype = dtype if dequant_dtype == "target" else dequant_dtype
        return dequantize(tensor.data, qtype, oshape, dtype=dequant_dtype).to(dtype)
    else:
        # this is incredibly slow
        tqdm.write(f"Falling back to numpy dequant for qtype: {getattr(qtype, 'name', repr(qtype))}")
        new = gguf.quants.dequantize(tensor.cpu().numpy(), qtype)
        return torch.from_numpy(new).to(tensor.device, dtype=dtype)

def dequantize(data, qtype, oshape, dtype=None):
    """
    Dequantize tensor back to usable shape/dtype
    """
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    dequantize_blocks = dequantize_functions[qtype]

    rows = data.reshape(
        (-1, data.shape[-1])
    ).view(torch.uint8)

    n_blocks = rows.numel() // type_size
    blocks = rows.reshape((n_blocks, type_size))
    blocks = dequantize_blocks(blocks, block_size, type_size, dtype)
    return blocks.reshape(oshape)

def to_uint32(x):
    # no uint32 :(
    x = x.view(torch.uint8).to(torch.int32)
    return (x[:, 0] | x[:, 1] << 8 | x[:, 2] << 16 | x[:, 3] << 24).unsqueeze(1)

def to_uint16(x):
    x = x.view(torch.uint8).to(torch.int32)
    return (x[:, 0] | x[:, 1] << 8).unsqueeze(1)

def to_uint16_arr(x):
    """[n, 2m] uint8 -> [n, m] int64, combinando pares de bytes little-endian. A diferencia de
    `.view(torch.uint16)`, no exige que el storage_offset de x (una porcion recortada de `blocks`)
    sea multiplo de 2 -- las porciones de split_block_dims no lo son en general."""
    x = x.to(torch.int64).reshape(x.shape[0], -1, 2)
    return x[..., 0] | (x[..., 1] << 8)


def to_uint32_arr(x):
    """[n, 4m] uint8 -> [n, m] int64, mismo motivo que to_uint16_arr pero en grupos de 4 bytes."""
    x = x.to(torch.int64).reshape(x.shape[0], -1, 4)
    return x[..., 0] | (x[..., 1] << 8) | (x[..., 2] << 16) | (x[..., 3] << 24)


def split_block_dims(blocks, *args):
    n_max = blocks.shape[1]
    dims = list(args) + [n_max - sum(args)]
    return torch.split(blocks, dims, dim=1)

# Full weights #
def dequantize_blocks_BF16(blocks, block_size, type_size, dtype=None):
    return (blocks.view(torch.int16).to(torch.int32) << 16).view(torch.float32)

# Legacy Quants #
def dequantize_blocks_Q8_0(blocks, block_size, type_size, dtype=None):
    d, x = split_block_dims(blocks, 2)
    d = d.view(torch.float16).to(dtype)
    x = x.view(torch.int8)
    return (d * x)

def dequantize_blocks_Q5_1(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, m, qh, qs = split_block_dims(blocks, 2, 2, 4)
    d = d.view(torch.float16).to(dtype)
    m = m.view(torch.float16).to(dtype)
    qh = to_uint32(qh)

    qh = qh.reshape((n_blocks, 1)) >> torch.arange(32, device=d.device, dtype=torch.int32).reshape(1, 32)
    ql = qs.reshape((n_blocks, -1, 1, block_size // 2)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape(1, 1, 2, 1)
    qh = (qh & 1).to(torch.uint8)
    ql = (ql & 0x0F).reshape((n_blocks, -1))

    qs = (ql | (qh << 4))
    return (d * qs) + m

def dequantize_blocks_Q5_0(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, qh, qs = split_block_dims(blocks, 2, 4)
    d  = d.view(torch.float16).to(dtype)
    qh = to_uint32(qh)

    qh = qh.reshape(n_blocks, 1) >> torch.arange(32, device=d.device, dtype=torch.int32).reshape(1, 32)
    ql = qs.reshape(n_blocks, -1, 1, block_size // 2) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape(1, 1, 2, 1)

    qh = (qh & 1).to(torch.uint8)
    ql = (ql & 0x0F).reshape(n_blocks, -1)

    qs = (ql | (qh << 4)).to(torch.int8) - 16
    return (d * qs)

def dequantize_blocks_Q4_1(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, m, qs = split_block_dims(blocks, 2, 2)
    d = d.view(torch.float16).to(dtype)
    m = m.view(torch.float16).to(dtype)

    qs = qs.reshape((n_blocks, -1, 1, block_size // 2)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape(1, 1, 2, 1)
    qs = (qs & 0x0F).reshape(n_blocks, -1)

    return (d * qs) + m

def dequantize_blocks_Q4_0(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, qs = split_block_dims(blocks, 2)
    d  = d.view(torch.float16).to(dtype)

    qs = qs.reshape((n_blocks, -1, 1, block_size // 2)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    qs = (qs & 0x0F).reshape((n_blocks, -1)).to(torch.int8) - 8
    return (d * qs)

# K Quants #
QK_K = 256
K_SCALE_SIZE = 12

def get_scale_min(scales):
    n_blocks = scales.shape[0]
    scales = scales.view(torch.uint8)
    scales = scales.reshape((n_blocks, 3, 4))

    d, m, m_d = torch.split(scales, scales.shape[-2] // 3, dim=-2)

    sc = torch.cat([d & 0x3F, (m_d & 0x0F) | ((d >> 2) & 0x30)], dim=-1)
    min = torch.cat([m & 0x3F, (m_d >> 4) | ((m >> 2) & 0x30)], dim=-1)

    return (sc.reshape((n_blocks, 8)), min.reshape((n_blocks, 8)))

def dequantize_blocks_Q6_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    ql, qh, scales, d, = split_block_dims(blocks, QK_K // 2, QK_K // 4, QK_K // 16)

    scales = scales.view(torch.int8).to(dtype)
    d = d.view(torch.float16).to(dtype)
    d = (d * scales).reshape((n_blocks, QK_K // 16, 1))

    ql = ql.reshape((n_blocks, -1, 1, 64)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    ql = (ql & 0x0F).reshape((n_blocks, -1, 32))
    qh = qh.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape((1, 1, 4, 1))
    qh = (qh & 0x03).reshape((n_blocks, -1, 32))
    q = (ql | (qh << 4)).to(torch.int8) - 32
    q = q.reshape((n_blocks, QK_K // 16, -1))

    return (d * q).reshape((n_blocks, QK_K))

def dequantize_blocks_Q5_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, dmin, scales, qh, qs = split_block_dims(blocks, 2, 2, K_SCALE_SIZE, QK_K // 8)

    d = d.view(torch.float16).to(dtype)
    dmin = dmin.view(torch.float16).to(dtype)

    sc, m = get_scale_min(scales)

    d = (d * sc).reshape((n_blocks, -1, 1))
    dm = (dmin * m).reshape((n_blocks, -1, 1))

    ql = qs.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    qh = qh.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([i for i in range(8)], device=d.device, dtype=torch.uint8).reshape((1, 1, 8, 1))
    ql = (ql & 0x0F).reshape((n_blocks, -1, 32))
    qh = (qh & 0x01).reshape((n_blocks, -1, 32))
    q = (ql | (qh << 4))

    return (d * q - dm).reshape((n_blocks, QK_K))

def dequantize_blocks_Q4_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, dmin, scales, qs = split_block_dims(blocks, 2, 2, K_SCALE_SIZE)
    d = d.view(torch.float16).to(dtype)
    dmin = dmin.view(torch.float16).to(dtype)

    sc, m = get_scale_min(scales)

    d = (d * sc).reshape((n_blocks, -1, 1))
    dm = (dmin * m).reshape((n_blocks, -1, 1))

    qs = qs.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    qs = (qs & 0x0F).reshape((n_blocks, -1, 32))

    return (d * qs - dm).reshape((n_blocks, QK_K))

def dequantize_blocks_Q3_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    hmask, qs, scales, d = split_block_dims(blocks, QK_K // 8, QK_K // 4, 12)
    d = d.view(torch.float16).to(dtype)

    lscales, hscales = scales[:, :8], scales[:, 8:]
    lscales = lscales.reshape((n_blocks, 1, 8)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 2, 1))
    lscales = lscales.reshape((n_blocks, 16))
    hscales = hscales.reshape((n_blocks, 1, 4)) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape((1, 4, 1))
    hscales = hscales.reshape((n_blocks, 16))
    scales = (lscales & 0x0F) | ((hscales & 0x03) << 4)
    scales = (scales.to(torch.int8) - 32)

    dl = (d * scales).reshape((n_blocks, 16, 1))

    ql = qs.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape((1, 1, 4, 1))
    qh = hmask.reshape(n_blocks, -1, 1, 32) >> torch.tensor([i for i in range(8)], device=d.device, dtype=torch.uint8).reshape((1, 1, 8, 1))
    ql = ql.reshape((n_blocks, 16, QK_K // 16)) & 3
    qh = (qh.reshape((n_blocks, 16, QK_K // 16)) & 1) ^ 1
    q = (ql.to(torch.int8) - (qh << 2).to(torch.int8))

    return (dl * q).reshape((n_blocks, QK_K))

def dequantize_blocks_Q2_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    scales, qs, d, dmin = split_block_dims(blocks, QK_K // 16, QK_K // 4, 2)
    d = d.view(torch.float16).to(dtype)
    dmin = dmin.view(torch.float16).to(dtype)

    # (n_blocks, 16, 1)
    dl = (d * (scales & 0xF)).reshape((n_blocks, QK_K // 16, 1))
    ml = (dmin * (scales >> 4)).reshape((n_blocks, QK_K // 16, 1))

    shift = torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape((1, 1, 4, 1))

    qs = (qs.reshape((n_blocks, -1, 1, 32)) >> shift) & 3
    qs = qs.reshape((n_blocks, QK_K // 16, 16))
    qs = dl * qs - ml

    return qs.reshape((n_blocks, -1))

# IQ quants
KVALUES = torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=torch.int8)

def dequantize_blocks_IQ4_NL(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]

    d, qs = split_block_dims(blocks, 2)
    d = d.view(torch.float16).to(dtype)

    qs = qs.reshape((n_blocks, -1, 1, block_size//2)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    qs = (qs & 0x0F).reshape((n_blocks, -1, 1)).to(torch.int64)

    kvalues = KVALUES.to(qs.device).expand(*qs.shape[:-1], 16)
    qs = torch.gather(kvalues, dim=-1, index=qs).reshape((n_blocks, -1))
    del kvalues # should still be view, but just to be safe

    return (d * qs)

def dequantize_blocks_IQ4_XS(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    d, scales_h, scales_l, qs = split_block_dims(blocks, 2, 2, QK_K // 64)
    d = d.view(torch.float16).to(dtype)
    scales_h = to_uint16(scales_h)

    shift_a = torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2))
    shift_b = torch.tensor([2 * i for i in range(QK_K // 32)], device=d.device, dtype=torch.uint8).reshape((1, -1, 1))

    scales_l = scales_l.reshape((n_blocks, -1, 1)) >> shift_a.reshape((1, 1, 2))
    scales_h = scales_h.reshape((n_blocks, -1, 1)) >> shift_b.reshape((1, -1, 1))

    scales_l = scales_l.reshape((n_blocks, -1)) & 0x0F
    scales_h = scales_h.reshape((n_blocks, -1)).to(torch.uint8) & 0x03

    scales = (scales_l | (scales_h << 4)).to(torch.int8) - 32
    dl = (d * scales.to(dtype)).reshape((n_blocks, -1, 1))

    qs = qs.reshape((n_blocks, -1, 1, 16)) >> shift_a.reshape((1, 1, 2, 1))
    qs = qs.reshape((n_blocks, -1, 32, 1)) & 0x0F

    kvalues = KVALUES.to(qs.device).expand(*qs.shape[:-1], 16)
    qs = torch.gather(kvalues, dim=-1, index=qs.to(torch.int64)).reshape((n_blocks, -1, 32))
    del kvalues # see IQ4_NL
    del shift_a
    del shift_b

    return (dl * qs).reshape((n_blocks, -1))

# IQ1/IQ2/IQ3: cuantizacion por retícula (codebook) + signos, en vez de escalar+offset como los
# Q_K de arriba. Reutilizamos el DECODIFICADOR de retícula de la propia libreria `gguf`
# (gguf.quants.<Tipo>.init_grid(), construye `grid` a partir de `grid_hex`/`grid_map` -- la misma
# tabla que usa la referencia oficial) en vez de retranscribir a mano las tablas hex, que son
# demasiado grandes para verificar visualmente y un solo byte mal copiado seria silencioso.
# La logica bit a bit de cada tipo SI esta reescrita en Torch (gguf.quants usa numpy), verificada
# bit-exacta contra la referencia numpy en test_dequant_iq.py.
import numpy as _np

_GRID_CACHE = {}
_KSIGNS_CACHE = {}


def _grid_table(cls, device):
    """[N, K] float32: la retícula de puntos de este tipo, ya decodificada, como tabla plana
    para indexar con gather en vez del broadcasting de take_along_axis de numpy."""
    key = (cls.__name__, str(device))
    if key not in _GRID_CACHE:
        cls.init_grid()
        g = _np.ascontiguousarray(cls.grid).reshape(cls.grid_shape)
        _GRID_CACHE[key] = torch.from_numpy(g.copy()).to(device=device, dtype=torch.float32)
    return _GRID_CACHE[key]


def _ksigns_table(device):
    """[128] uint8: tabla de paridad de signos (iq2xxs_grid) de gguf.quants.IQ2_XXS, compartida
    por IQ2_XXS/IQ2_XS/IQ3_XXS (todas import esta misma tabla en la referencia oficial)."""
    key = str(device)
    if key not in _KSIGNS_CACHE:
        raw = _np.frombuffer(gguf.quants.IQ2_XXS.ksigns, dtype=_np.uint8).copy()
        _KSIGNS_CACHE[key] = torch.from_numpy(raw).to(device=device)
    return _KSIGNS_CACHE[key]


def _unpack_signs(byte_codes, dev):
    """[..., n_groups] uint8 (cada valor = 1 byte de ksigns, paridad de 8 signos) -> [..., n_groups, 8]
    uint8 de 0/1, DESEMPAQUETADO A TAMAÑO DE SALIDA -- el paso que domina la memoria en estos
    kernels. En uint8 (1B/elem) en vez de int64 (8B/elem): mismo resultado, 8x menos VRAM en el
    unico tensor que necesariamente iguala el tamaño de la salida."""
    bit_shifts = torch.arange(8, device=dev, dtype=torch.uint8).reshape(*([1] * byte_codes.dim()), 8)
    bits = (byte_codes.unsqueeze(-1) >> bit_shifts) & 1
    return bits


def dequantize_blocks_IQ2_XXS(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    dev = blocks.device
    d, qs = split_block_dims(blocks, 2)
    d = d.view(torch.float16).to(torch.float32)
    # qs: QK_K//4=64 bytes = 8 grupos de [4 bytes indice-de-reticula | 4 bytes aux (signo+escala)].
    # Los 4 bytes de indice se usan TAL CUAL (un byte = un indice a la tabla de 256 entradas);
    # los 4 de aux se combinan en un entero de 32 bits (referencia: `qs[...,0].view(np.uint8)`
    # tras haber empaquetado y desempaquetado por uint32 -- aqui se toman directos, sin ese rodeo).
    # int32 (no int64) para los indices: caben de sobra (grid tiene 256 entradas) y son la mitad
    # de bytes en los tensores grandes (tamaño de bloques, no de elementos de salida).
    qs_groups = qs.reshape(n_blocks, -1, 8)  # [nb, 8, 8]
    idx_bytes = qs_groups[:, :, :4].reshape(n_blocks, -1).to(torch.int32)  # [nb, 32]
    aux = to_uint32_arr(qs_groups[:, :, 4:].reshape(n_blocks, -1))  # [nb, 8], int64 (valor real de 32b sin signo)

    db = (0.5 + (aux >> 28).to(torch.float32)) * 0.25
    db = (d * db).reshape(n_blocks, -1, 1, 1)

    ksigns = _ksigns_table(dev)
    shifts = torch.tensor([0, 7, 14, 21], device=dev, dtype=torch.int64)
    signs_idx = (aux.reshape(n_blocks, -1, 1) >> shifts.reshape(1, 1, 4)) & 0x7F
    del aux
    signs_bytes = ksigns[signs_idx.reshape(-1)].reshape(n_blocks, -1, 4)  # [nb, 8, 4] uint8
    del signs_idx
    signs = _unpack_signs(signs_bytes, dev)  # [nb, 8, 4, 8] uint8 -- tamano de salida
    del signs_bytes
    signs = torch.where(signs == 0, 1.0, -1.0).reshape(n_blocks, -1, 4, 8)

    grid = _grid_table(gguf.quants.IQ2_XXS, dev)  # [256, 8]
    g = grid[idx_bytes.reshape(-1)].reshape(n_blocks, -1, 4, 8)
    del idx_bytes

    out = (db * g * signs).reshape(n_blocks, -1).to(dtype)
    return out


def dequantize_blocks_IQ2_XS(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    dev = blocks.device
    d, rest = split_block_dims(blocks, 2)
    qs, scales = split_block_dims(rest, 2 * QK_K // 8)
    d = d.view(torch.float16).to(torch.float32)
    qs = to_uint16_arr(qs).to(torch.int32)  # [nb, QK_K//8]

    sh = torch.tensor([0, 4], device=dev, dtype=torch.uint8)
    scales = (scales.reshape(n_blocks, -1, 1) >> sh.reshape(1, 1, 2)) & 0x0F
    scales = scales.reshape(n_blocks, -1).to(torch.int32)
    db = (d * (0.5 + scales.to(torch.float32)) * 0.25).reshape(n_blocks, -1, 1, 1)
    del scales

    ksigns = _ksigns_table(dev)
    signs_idx = (qs >> 9) & 0x7F
    signs_bytes = ksigns[signs_idx.reshape(-1)].reshape(n_blocks, -1)  # [nb, QK_K//8] uint8
    del signs_idx
    signs = _unpack_signs(signs_bytes, dev)  # [nb, QK_K//8, 8]
    del signs_bytes
    signs = torch.where(signs == 0, 1.0, -1.0).reshape(n_blocks, -1, 2, 8)

    grid = _grid_table(gguf.quants.IQ2_XS, dev)  # [512, 8]
    idx = qs & 511
    g = grid[idx.reshape(-1)].reshape(n_blocks, -1, 2, 8)
    del idx, qs

    return (db * g * signs).reshape(n_blocks, -1).to(dtype)


def dequantize_blocks_IQ2_S(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    dev = blocks.device
    d, rest = split_block_dims(blocks, 2)
    qs, rest = split_block_dims(rest, QK_K // 8)
    signs, rest = split_block_dims(rest, QK_K // 8)
    qh, scales = split_block_dims(rest, QK_K // 32)
    d = d.view(torch.float16).to(torch.float32)

    sh = torch.tensor([0, 4], device=dev, dtype=torch.uint8)
    scales = (scales.reshape(n_blocks, -1, 1) >> sh.reshape(1, 1, 2)) & 0x0F
    scales = scales.reshape(n_blocks, -1).to(torch.int32)
    db = (d * (0.5 + scales.to(torch.float32)) * 0.25).reshape(n_blocks, -1, 1, 1)
    del scales

    signs = _unpack_signs(signs, dev)  # raw ya son los bits de signo, sin tabla de por medio
    signs = torch.where(signs == 0, 1.0, -1.0).reshape(n_blocks, -1, 2, 8)

    sh4 = torch.tensor([0, 2, 4, 6], device=dev, dtype=torch.uint8)
    qh4 = (qh.reshape(n_blocks, -1, 1) >> sh4.reshape(1, 1, 4)) & 0x03
    qh4 = qh4.reshape(n_blocks, -1).to(torch.int32)
    idx = qs.to(torch.int32) | (qh4 << 8)
    del qh4

    grid = _grid_table(gguf.quants.IQ2_S, dev)  # [1024, 8]
    g = grid[idx.reshape(-1)].reshape(n_blocks, -1, 2, 8)
    del idx

    return (db * g * signs).reshape(n_blocks, -1).to(dtype)


def dequantize_blocks_IQ3_XXS(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    dev = blocks.device
    d, rest = split_block_dims(blocks, 2)
    qs, scales = split_block_dims(rest, QK_K // 4)
    d = d.view(torch.float16).to(torch.float32)
    scales_u32 = to_uint32_arr(scales)  # [nb, QK_K//32]

    db = (d * (0.5 + (scales_u32 >> 28).to(torch.float32)) * 0.5).reshape(n_blocks, -1, 1, 1)

    ksigns = _ksigns_table(dev)
    shifts = torch.tensor([0, 7, 14, 21], device=dev, dtype=torch.int64)
    signs_idx = (scales_u32.reshape(n_blocks, -1, 1) >> shifts.reshape(1, 1, 4)) & 0x7F
    del scales_u32
    signs_bytes = ksigns[signs_idx.reshape(-1)].reshape(n_blocks, -1, 4)  # uint8
    del signs_idx
    signs = _unpack_signs(signs_bytes, dev)
    del signs_bytes
    signs = torch.where(signs == 0, 1.0, -1.0).reshape(n_blocks, -1, 4, 8)

    grid = _grid_table(gguf.quants.IQ3_XXS, dev)  # [256, 4]
    idx = qs.to(torch.int32)  # un byte = un indice de reticula, QK_K//4 indices
    g = grid[idx.reshape(-1)].reshape(n_blocks, -1, 4, 8)
    del idx

    return (db * g * signs).reshape(n_blocks, -1).to(dtype)


def dequantize_blocks_IQ3_S(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    dev = blocks.device
    d, rest = split_block_dims(blocks, 2)
    qs, rest = split_block_dims(rest, QK_K // 4)
    qh, rest = split_block_dims(rest, QK_K // 32)
    signs, scales = split_block_dims(rest, QK_K // 8)
    d = d.view(torch.float16).to(torch.float32)

    sh = torch.tensor([0, 4], device=dev, dtype=torch.uint8)
    scales4 = (scales.reshape(n_blocks, -1, 1) >> sh.reshape(1, 1, 2)) & 0x0F
    scales4 = scales4.reshape(n_blocks, -1).to(torch.int32)
    db = (d * (1 + 2 * scales4.to(torch.float32))).reshape(n_blocks, -1, 1, 1)
    del scales4

    signs = _unpack_signs(signs, dev)
    signs = torch.where(signs == 0, 1.0, -1.0).reshape(n_blocks, -1, 4, 8)

    bit_shifts_qh = torch.arange(8, device=dev, dtype=torch.uint8).reshape(1, 1, 8)
    qh8 = (qh.reshape(n_blocks, -1, 1) >> bit_shifts_qh) & 0x01
    qh8 = qh8.reshape(n_blocks, -1).to(torch.int32)
    idx = qs.to(torch.int32) | (qh8 << 8)
    del qh8

    grid = _grid_table(gguf.quants.IQ3_S, dev)  # [512, 4]
    g = grid[idx.reshape(-1)].reshape(n_blocks, -1, 4, 8)
    del idx

    return (db * g * signs).reshape(n_blocks, -1).to(dtype)


def dequantize_blocks_IQ1_S(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    dev = blocks.device
    d, rest = split_block_dims(blocks, 2)
    qs, qh = split_block_dims(rest, QK_K // 8)
    d = d.view(torch.float16).to(torch.float32)
    qh = to_uint16_arr(qh)  # [nb, QK_K//32]

    dl = d * (2 * ((qh >> 12) & 7).to(torch.float32) + 1)
    dl = dl.reshape(n_blocks, -1, 1, 1)
    delta_val = 0.125
    delta = torch.where((qh & 0x8000) == 0, delta_val, -delta_val).reshape(n_blocks, -1, 1, 1)

    sh = torch.tensor([0, 3, 6, 9], device=dev, dtype=torch.int64)
    qh4 = (qh.reshape(n_blocks, -1, 1) >> sh.reshape(1, 1, 4)) & 7
    qh4 = qh4.reshape(n_blocks, -1).to(torch.int32)
    idx = qs.to(torch.int32) | (qh4 << 8)
    del qh4

    grid = _grid_table(gguf.quants.IQ1_S, dev)  # [2048, 8]
    g = grid[idx.reshape(-1)].reshape(n_blocks, -1, 4, 8)
    del idx

    return (dl * (g + delta)).reshape(n_blocks, -1).to(dtype)


def dequantize_blocks_IQ1_M(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    dev = blocks.device
    qs, rest = split_block_dims(blocks, QK_K // 8)
    qh, scales = split_block_dims(rest, QK_K // 16)

    scales_u16 = to_uint16_arr(scales).reshape(n_blocks, 4)
    sh_d = torch.tensor([12, 8, 4, 0], device=dev, dtype=torch.int64)
    d_parts = (scales_u16 & 0xF000) >> sh_d.reshape(1, 4)
    d_bits = (d_parts[:, 0] | d_parts[:, 1] | d_parts[:, 2] | d_parts[:, 3]).to(torch.int32)
    d = d_bits.to(torch.int16).view(torch.float16).to(torch.float32).reshape(n_blocks, 1)

    sh_s = torch.tensor([0, 3, 6, 9], device=dev, dtype=torch.int64)
    scales4 = (scales_u16.reshape(n_blocks, -1, 1) >> sh_s.reshape(1, 1, 4)) & 7
    scales4 = scales4.reshape(n_blocks, -1)
    dl = (d * (2 * scales4.to(torch.float32) + 1)).reshape(n_blocks, -1, 2, 1, 1)

    sh_qh = torch.tensor([0, 4], device=dev, dtype=torch.uint8)
    qh2 = (qh.reshape(n_blocks, -1, 1) >> sh_qh.reshape(1, 1, 2))
    qh2_i = qh2.to(torch.int32).reshape(n_blocks, -1)
    idx = qs.to(torch.int32) | ((qh2_i & 7) << 8)

    delta_val = 0.125
    delta = torch.where((qh2 & 0x08) == 0, delta_val, -delta_val)
    delta = delta.reshape(n_blocks, -1, 2, 2, 1)

    grid = _grid_table(gguf.quants.IQ1_S, dev)  # comparte tabla con IQ1_S
    g = grid[idx.reshape(-1)].reshape(n_blocks, -1, 2, 2, 8)

    return (dl * (g + delta)).reshape(n_blocks, -1).to(dtype)


dequantize_functions = {
    gguf.GGMLQuantizationType.BF16: dequantize_blocks_BF16,
    gguf.GGMLQuantizationType.Q8_0: dequantize_blocks_Q8_0,
    gguf.GGMLQuantizationType.Q5_1: dequantize_blocks_Q5_1,
    gguf.GGMLQuantizationType.Q5_0: dequantize_blocks_Q5_0,
    gguf.GGMLQuantizationType.Q4_1: dequantize_blocks_Q4_1,
    gguf.GGMLQuantizationType.Q4_0: dequantize_blocks_Q4_0,
    gguf.GGMLQuantizationType.Q6_K: dequantize_blocks_Q6_K,
    gguf.GGMLQuantizationType.Q5_K: dequantize_blocks_Q5_K,
    gguf.GGMLQuantizationType.Q4_K: dequantize_blocks_Q4_K,
    gguf.GGMLQuantizationType.Q3_K: dequantize_blocks_Q3_K,
    gguf.GGMLQuantizationType.Q2_K: dequantize_blocks_Q2_K,
    gguf.GGMLQuantizationType.IQ4_NL: dequantize_blocks_IQ4_NL,
    gguf.GGMLQuantizationType.IQ4_XS: dequantize_blocks_IQ4_XS,
    gguf.GGMLQuantizationType.IQ2_XXS: dequantize_blocks_IQ2_XXS,
    gguf.GGMLQuantizationType.IQ2_XS: dequantize_blocks_IQ2_XS,
    gguf.GGMLQuantizationType.IQ2_S: dequantize_blocks_IQ2_S,
    gguf.GGMLQuantizationType.IQ3_XXS: dequantize_blocks_IQ3_XXS,
    gguf.GGMLQuantizationType.IQ3_S: dequantize_blocks_IQ3_S,
    gguf.GGMLQuantizationType.IQ1_S: dequantize_blocks_IQ1_S,
    gguf.GGMLQuantizationType.IQ1_M: dequantize_blocks_IQ1_M,
}
