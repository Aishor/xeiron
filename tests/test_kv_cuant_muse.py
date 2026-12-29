# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Cache KV cuantizada de las capas globales de Muse: la atencion lee los codigos directamente y debe dar lo mismo que con la cache descuantizada. Necesita GPU."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
MODOS = ["int8", "k8v4", "int4"]
HQ, HKV, D, L = 32, 2, 128, 1000


def datos(n, T):
    torch.manual_seed(n)
    k, v = (torch.randn(1, HKV, n + T, D, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    k[:, :, ::37] *= 3                                           # alguna clave que atraiga la atencion
    return k, v, torch.randn(T, HQ, D, device="cuda", dtype=torch.bfloat16)


def referencia(q, k, v, n, T, escala):
    """Softmax explicito en fp32, causal por fila."""
    G = HQ // HKV
    K, V = (x[0].float().repeat_interleave(G, 0) for x in (k, v))
    s = torch.einsum("thd,hld->thl", q.float(), K) * escala
    s = s.masked_fill(torch.arange(n + T, device="cuda")[None, None] > (n + torch.arange(T, device="cuda"))[:, None, None], float("-inf"))
    return torch.einsum("thl,hld->thd", s.softmax(-1), V)


@pytest.mark.parametrize("modo", MODOS)
@pytest.mark.parametrize("n,T", [(700, 16), (129, 8), (3, 4), (640, 1)])
def test_verificar(modo, n, T):
    from nucleo.transformer.Code_Triton.atencion_multi import atencion_multi
    from nucleo.transformer.tools.cache_kv_cuant import CapaGlobalPosCuant, _descuantizar
    k, v, q = datos(n, T)
    c = CapaGlobalPosCuant(L, modo=modo)
    pasado = c.update(k[:, :, :n], v[:, :, :n]) if n > 1 else None
    assert pasado[0].shape[2] == n and int(c.cumulative_length) == n
    c.pos_ext, c.verificando = torch.tensor([n], device="cuda"), True
    for ruido in (True, False):                                  # primero un borrador que se rechaza: la segunda escritura lo pisa
        c.escribir(*(torch.randn_like(x) if ruido else x for x in (k[:, :, n:], v[:, :, n:])))
    kd, vd = _descuantizar(c.k_q, c.k_s, torch.bfloat16)[:, :, :n + T], _descuantizar(c.v_q, c.v_s, torch.bfloat16)[:, :, :n + T]
    for a, b, peor in ((kd, k, 0.01 if c.modo_k == "int8" else 0.09), (vd, v, 0.01 if c.modo_v == "int8" else 0.09)):
        assert (a.float() - b.float()).norm() / b.float().norm() < peor
    o = atencion_multi(q, c.k_q, c.v_q, c.pos_ext.to(torch.int32), D ** -0.5, k_s=c.k_s, v_s=c.v_s).float()
    r = referencia(q, kd, vd, n, T, D ** -0.5)
    assert (o - r).norm() / r.norm() < 1e-2


@pytest.mark.parametrize("modo", MODOS)
def test_un_token(modo):
    from nucleo.transformer.Code_Triton.atencion_decode import atencion_decode
    from nucleo.transformer.tools.cache_kv_cuant import StaticLayerCuant, _descuantizar
    k, v, q = datos(500, 1)
    c = StaticLayerCuant(L, modo=modo)
    c.update(k, v)
    o = atencion_decode(q.transpose(0, 1)[None], c.k_q, c.v_q, c.cumulative_length.to(torch.int32).reshape(1), D ** -0.5, c.k_s, c.v_s)
    r = referencia(q, _descuantizar(c.k_q, c.k_s, torch.bfloat16)[:, :, :501], _descuantizar(c.v_q, c.v_s, torch.bfloat16)[:, :, :501], 500, 1, D ** -0.5)
    assert (o[0, :, 0].float() - r[0]).norm() / r.norm() < 1e-2


def test_memoria():
    from nucleo.transformer.tools.cache_kv_cuant import StaticLayerCuant
    x = torch.zeros(1, HKV, 2, D, device="cuda", dtype=torch.bfloat16)
    b = {}
    for modo in MODOS:
        c = StaticLayerCuant(L, modo=modo)
        c.update(x, x)
        b[modo] = c.bytes_kv() / (2 * HKV * L * D * 2)            # respecto a bf16
    assert b["int8"] < 0.51 and b["k8v4"] < 0.42 and b["int4"] < 0.32
