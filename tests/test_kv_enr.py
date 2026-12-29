# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Cache KV de Muse con el codec polar con enrejado (kv_enr.cuh), a 4 y 5 bits, con y sin transformada: compresor, expansion y atencion frente a una version en PyTorch
escrita desde la definicion. Necesita GPU."""
import math

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8, reason="necesita una RTX 30 o posterior")
HQ, H, D = 32, 2, 128


def tabla(bits):
    from nucleo.transformer.Code_Cpp import kv_enr
    return kv_enr._tabla("cuda", bits).float() * kv_enr.ESCALA_TABLA[bits]


def transf(con):
    """'muse': la de la capa 23 del modelo; True: matrices al azar, invertibles y nada ortogonales, y medias"""
    if not con:
        return None
    if con == "muse":
        from nucleo.transformer.Code_Cpp.kv_enr import transformadas
        return transformadas("muse_glimmer", 52)[23]
    g = torch.Generator().manual_seed(3)
    m = lambda: torch.stack([torch.linalg.qr(torch.randn(D, D, generator=g, dtype=torch.float64))[0] * torch.exp(torch.randn(D, generator=g, dtype=torch.float64) * .7) for _ in range(H)])
    return m(), torch.randn(H, D, generator=g, dtype=torch.float64) * .8, m(), torch.randn(H, D, generator=g, dtype=torch.float64) * .8


def indices(cod, bits):
    c = cod.long()
    ant = torch.cat([torch.zeros_like(c[:, :1]), c[:, :63]], 1)
    if bits == 4:
        return (ant & 15) << 8 | c
    t = torch.arange(64, device=c.device)
    return (ant & 3) << 10 | (c[:, 64 + (t >> 2)] >> 2 * (t & 3) & 3) << 8 | c[:, :64]


def anillos(cab):
    return ((cab.int() & 0xFFFF)[:, None] >> torch.tensor([0, 4, 8, 12], device="cuda") & 15).float() + 1


def leer(cod, cab, bits):
    """codigos + [N, 2] (gravity fp16, anillos) -> [N, 128] en el espacio transformado, segun la definicion"""
    e = cab[:, :1].contiguous().view(torch.float16).float() * anillos(cab[:, 1]) / 16
    return (tabla(bits)[indices(cod, bits)] * e.repeat_interleave(16, 1)[..., None]).flatten(1)


def viterbi(X, bits):
    """error minimo posible de cada vector (N, 64, 2)"""
    C, k = tabla(bits).double(), 2 * bits
    S = 4096 >> k
    J = torch.full((len(X), S), 1e30, device="cuda", dtype=torch.float64)
    J[:, 0] = 0
    ps = torch.arange(4096, device="cuda") >> k
    for t in range(64):
        J = (torch.cdist(X[:, t:t + 1].double(), C[None]).square()[:, 0] + J[:, ps]).view(-1, 1 << k, S).min(1).values
    return J.min(1).values


def matrices(c):
    return [x.double() for x in (c.tk, c.mk, c.tv, c.mv)]


def exactas(c, n):
    """K y V [2, n, 128] fp64 que representan los codigos"""
    tk, mk, tv, mv = matrices(c)
    f = lambda cod, j, t, m: torch.stack([torch.linalg.solve(t[h], leer(cod[h, :n], c.cab[h, :n, j:j + 2], c.bits).double().T).T + m[h] for h in range(H)])
    return f(c.kc, 0, tk, mk), f(c.vc, 2, tv, mv)


def capa(n, T, bits=4, con=False, L=700):
    from nucleo.transformer.Code_Cpp.kv_enr import CapaGlobalEnr
    torch.manual_seed(n)
    k, v = (torch.randn(1, H, n + T, D, device="cuda", dtype=torch.bfloat16) * (torch.rand(1, H, n + T, 1, device="cuda", dtype=torch.bfloat16) + .1) for _ in range(2))
    c = CapaGlobalEnr(L, bits=bits, transf=transf(con))
    if con == "muse":                                                # como en el modelo: es en el espacio transformado donde los valores son parecidos entre si
        c.lazy_initialization(k, v)
        tk, mk, tv, mv = matrices(c)
        k, v = (torch.stack([torch.linalg.solve(t[h], x[0, h].double().T).T + m[h] for h in range(H)])[None].to(torch.bfloat16) for x, t, m in ((k, tk, mk), (v, tv, mv)))
    kd = vd = None
    for a in range(0, n, 200):
        kd, vd = c.update(k[:, :, a:min(a + 200, n)], v[:, :, a:min(a + 200, n)])
    return c, k, v, kd, vd


@pytest.mark.parametrize("bits", [4, 5])
@pytest.mark.parametrize("con", [False, True, "muse"])
def test_compresor_optimo(bits, con):
    """El camino elegido es el de menor error (el de un Viterbi en fp64 con los mismos anillos) y la gravity guardada es la de minimos cuadrados."""
    c, k, v, kd, vd = capa(330, 0, bits, con)
    tk, mk, tv, mv = matrices(c)
    ek, ev = exactas(c, 330)
    for x, cod, j, t, m, bf, ex in ((k, c.kc, 0, tk, mk, kd, ek), (v, c.vc, 2, tv, mv, vd, ev)):
        y = torch.stack([(x[0, h].double() - m[h]) @ t[h].T for h in range(H)]).reshape(-1, D)
        cod, cab = cod[:, :330].reshape(-1, 16 * bits), c.cab[:, :330, j:j + 2].reshape(-1, 2)
        r = y.view(-1, 4, 16, 2).norm(dim=3).amax(2)
        an = (r / r.amax(1, True) * 16).ceil().clamp(1, 16)
        assert (an == anillos(cab[:, 1])).float().mean() > .999                         # algun empate de redondeo
        f = (r.amax(1, True) * anillos(cab[:, 1]) / 16).repeat_interleave(16, 1)[..., None]
        p = tabla(bits)[indices(cod, bits)].double()
        nuestro, mejor = (p - y.view(-1, 64, 2) / f).square().sum((1, 2)), viterbi(y.view(-1, 64, 2) / f, bits)
        assert (nuestro <= mejor * (1 + 2e-3) + 1e-6).all() and nuestro.sum() <= mejor.sum() * (1 + 1e-4)      # distancias enteras, en 1/32
        q = p * f / r.amax(1)[:, None, None]
        g = (q * y.view(-1, 64, 2)).sum((1, 2)) / q.square().sum((1, 2))
        assert ((cab[:, 0].contiguous().view(torch.float16).double() - g).abs() / g).max() < 2e-3
        db = -10 * math.log10(((leer(cod, cab, bits) - y).square().sum() / y.square().sum()).item())
        assert db > (22.6 if bits == 4 else 28.0), db
        assert (bf[0].double() - ex).norm() / ex.norm() < 4e-3                            # expandir = definicion, salvo bf16


@pytest.mark.parametrize("bits,con", [(4, False), (4, True), (4, "muse"), (5, "muse")])
@pytest.mark.parametrize("n,T", [(500, 16), (64, 16), (63, 9), (129, 8), (3, 4), (640, 1), (0, 5)])
def test_atencion(n, T, bits, con):
    c, k, v, _, _ = capa(n, T, bits, con)
    q = torch.randn(1, HQ, T, D, device="cuda", dtype=torch.bfloat16) * 3
    if con == "muse":
        q = torch.stack([q[0, f].double() @ matrices(c)[0][f // 16] for f in range(HQ)])[None].to(torch.bfloat16)      # q' = Tk^-T q = los valores al azar
    pos = torch.tensor([n], device="cuda")
    for ruido in (True, False):                                      # un borrador rechazado y despues el bueno: se pisa
        c.escribir(*(torch.randn_like(x[:, :, n:]) if ruido else x[:, :, n:] for x in (k, v)), pos)
    y = c.atender(q, pos, D ** -0.5).double()
    kd, vd = (x.repeat_interleave(16, 0) for x in exactas(c, n + T))
    s = torch.einsum("htd,hld->thl", q[0].double(), kd) * D ** -0.5
    s = s.masked_fill(torch.arange(n + T, device="cuda") > (n + torch.arange(T, device="cuda"))[:, None, None], float("-inf"))
    ref = torch.einsum("thl,hld->thd", s.softmax(-1), vd)
    assert torch.isfinite(y).all() and (y - ref).norm() / ref.norm() < (4e-2 if con is True else 2e-2)      # con matrices al azar, q en int8 pierde mas


@pytest.mark.parametrize("bits", [4, 5])
def test_grafo_y_memoria(bits):
    """Un solo grafo sirve para cualquier posicion; y la capa ocupa bits + 0,25 por valor."""
    c, k, v, _, _ = capa(400, 40, bits, True)
    pos, q = torch.tensor([400], device="cuda"), torch.randn(1, HQ, 8, D, device="cuda", dtype=torch.bfloat16)
    ek, ev = k[:, :, 400:408].clone(), v[:, :, 400:408].clone()
    for _ in range(2):
        c.escribir(ek, ev, pos), c.atender(q, pos, .1)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        c.escribir(ek, ev, pos)
        y = c.atender(q, pos, .1)
    for p in (400, 408, 300):
        pos.fill_(p)
        ek.copy_(k[:, :, p:p + 8]), ev.copy_(v[:, :, p:p + 8])
        g.replay()
        a = y.clone()
        assert torch.equal(a, c.atender(q, pos, .1))
    assert c.bytes_kv() * 8 / (2 * 704 * 2 * D) == bits + .25


def test_fichero_de_muse():
    """La transformada que trae el motor: capas globales, bien condicionada y solo para ese modelo."""
    from nucleo.transformer.Code_Cpp.kv_enr import transformadas
    t = transformadas("muse_glimmer", 52)
    assert sorted(t) == list(range(3, 52, 4)) and not transformadas("muse_glimmer", 40) and not transformadas("otro", 52)
    for tk, mk, tv, mv in t.values():
        assert tk.shape == tv.shape == (2, D, D) and mk.shape == mv.shape == (2, D)
        assert torch.linalg.cond(tk).max() < 100 and torch.linalg.cond(tv).max() < 100
