# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Polar con enrejado: lectores de produccion (denso, int8 del GEMM, GEMV de 1..16 tokens) frente a una lectura bit a bit en PyTorch. Necesita GPU."""
import base64

import pytest
import torch

from nucleo.common.reader import TensorEntryDescriptor, XeironReader
from nucleo.common.xeiron_formato import CARACTERISTICAS_SOPORTADAS, caracteristicas

FMT = {(2, 8): "clifford_polar_w2_enr8_sub8", (3, 12): "clifford_polar_w3a_enr12_sub8", (4, 12): "clifford_polar_w4_enr12_sub8"}
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")


def capa(b, L, OUT, IN, had=0, sc=False):
    from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar
    from nucleo.common.reader import ceros_centro
    n = OUT * IN // 256
    g = torch.Generator("cuda").manual_seed(b * 100 + L)
    r = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8, device="cuda", generator=g)
    t = torch.randint(-127, 128, (1 << L, 2), dtype=torch.int8, device="cuda", generator=g)
    return LinearCliffordPolar(IN, OUT, r(n * 32 * b), ceros_centro(n, "cuda") if sc else (torch.randn(n, device="cuda", generator=g) * .002).half(), (.06 + .02 * torch.rand(n, device="cuda", generator=g)).half(),
                               sub_scales=r(n * 4), block_size=256, bits=b, quant_fmt=FMT[b, L].replace("_sub8", "_sc_sub8" if sc else "_sub8"), hadamard_group=had, tabla_enr=t)


def leer(c):
    """(peso fp32, peso int8 por planos) segun la definicion: punto = tabla[ultimos L bits], historial 0 al empezar cada bloque."""
    b, L, k = c.bits, c.enr, 2 * c.bits
    bits = ((c.packed_bytes.view(-1, 32 * b)[..., None].int() >> torch.arange(7, -1, -1, device="cuda")) & 1).flatten(1).long()
    w = (torch.nn.functional.pad(bits, (L - k, 0)).unfold(1, L, k) * (1 << torch.arange(L - 1, -1, -1, device="cuda"))).sum(2)
    t = c.tabla_enr[w].float()                                                       # (bloques, 128, 2)
    s = c.sub_scales.view(-1, 4)
    esc = ((torch.stack([s & 15, s >> 4], 2).flatten(1).float() + 1) / 16).repeat_interleave(16, 1)[..., None]
    W = c.centers.float()[:, None, None] + c.gravity.float()[:, None, None] * esc * t / 127
    e = t * esc
    e = torch.where(e >= 0, e + .5, e - .5).trunc().to(torch.int8).flatten(1).view(-1, 64, 4).transpose(1, 2).flatten(1)
    return W.reshape(c.out_features, c.in_features), e.flatten()


@gpu
@pytest.mark.parametrize("b,L", list(FMT))
@pytest.mark.parametrize("OUT,IN", [(64, 1536), (100, 1792), (516, 256)])           # 6, 7 y 1 bloques por fila: grupos incompletos
@pytest.mark.parametrize("sc", [False, True])                                        # sc: sin centro
def test_expandir(b, L, OUT, IN, sc):
    from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import expandir_enrejado
    c = capa(b, L, OUT, IN, sc=sc)
    W, e = leer(c)
    assert (c.reconstruir_peso().float() - W).abs().max() <= W.abs().max() * 2 ** -8   # redondeo bf16
    q = torch.full((OUT * IN,), 99, dtype=torch.int8, device="cuda")
    expandir_enrejado(c, q, denso=False)
    assert torch.equal(q, e)


@gpu
@pytest.mark.parametrize("b,L", list(FMT))
@pytest.mark.parametrize("had", [0, 64])
@pytest.mark.parametrize("sc", [False, True])
def test_multiplicar(b, L, had, sc, monkeypatch):
    from nucleo.transformer.Code_Cpp import gemv_int8_dispatch as gd
    from nucleo.transformer.Code_Triton import dequantizer as dq
    c = capa(b, L, 256, 1792, had, sc)
    W = leer(c)[0]
    for T in (1, 2, 3, 4, 5, 8, 13, 16, 40, 200):
        for int8 in (False, True):
            monkeypatch.setattr(dq, "_GEMM_INT8", int8)
            for ancho in (False, True):
                monkeypatch.setattr(gd, "ANCHO", ancho)
                x = torch.randn(1, T, 1792, device="cuda").bfloat16()
                xr = dq._rotar_hadamard(x[0].float(), 64) if had else x[0].float()
                ref = xr @ W.T
                y = c(x)[0].float()
                assert (y - ref).norm() / ref.norm() < .02, (T, int8, ancho)


@gpu
def test_4b_actual_por_filas(monkeypatch):
    """El kernel nuevo de 4 filas para los 4 bits de siempre da lo mismo que el ancho."""
    from nucleo.transformer.Code_Cpp import gemv_int8_dispatch as gd
    from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar
    n = 256 * 7
    r = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8, device="cuda")
    c = LinearCliffordPolar(1792, 256, r(n * 128), (torch.randn(n, device="cuda") * .002).half(), (.06 + .02 * torch.rand(n, device="cuda")).half(),
                            sub_scales=r(n * 4), block_size=256, bits=4, quant_fmt="clifford_polar_w4_sub8")
    monkeypatch.setattr(gd, "ANCHO", True)
    for T in (8, 16):
        x, y = torch.randn(T, 1792, device="cuda").bfloat16(), {}
        for v in ("0", "1"):
            monkeypatch.setenv("XEIRON_GEMV_FILAS", v)
            y[v] = c(x).float().clone()
        assert (y["0"] - y["1"]).norm() / y["0"].norm() < 1e-2


def test_formato():
    e = {"quant_fmt": FMT[3, 12], "bits": 3}
    assert "enrejado" in caracteristicas({"a": e}) and "asimetrico" in caracteristicas({"a": e}) and "enrejado" in CARACTERISTICAS_SOPORTADAS
    f = caracteristicas({"a": {"quant_fmt": "clifford_polar_w3a_enr12_sc_sub8"}})
    assert {"sin_centro", "enrejado", "asimetrico", "anillos"} <= set(f) <= CARACTERISTICAS_SOPORTADAS and "sin_centro" not in caracteristicas({"a": e})
    assert "enrejado" not in caracteristicas({"a": {"quant_fmt": "clifford_polar_w3a_sub8"}})
    r = XeironReader.__new__(XeironReader)
    t = torch.randint(-127, 128, (4096, 2), dtype=torch.int8)
    r._toc = {"enrejado": {"3": {"L": 12, "escala": .01, "puntos_int8_base64": base64.b64encode(t.numpy().tobytes()).decode()}}}
    p, s = r._tabla_enrejado(TensorEntryDescriptor("a", e), "cpu")
    assert torch.equal(p, t) and s == .01


def test_sin_tabla_falla():
    from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar
    z = torch.zeros(1)
    with pytest.raises(ValueError):
        LinearCliffordPolar(256, 1, z, z, z, sub_scales=z, block_size=256, bits=3, quant_fmt=FMT[3, 12])


@gpu
@pytest.mark.parametrize("b,L", [(3, 12), (4, 12), (3, 13), (4, 13), (3, 0), (4, 0)])                  # L = 0: codec sin enrejado; 13: enrejado sin centro
@pytest.mark.parametrize("juntas", [False, True])                                    # con las escalas ya seguidas (unificar_escalas) o sin ellas
def test_filas_unidas(b, L, juntas, monkeypatch):
    from nucleo.transformer.Code_Cpp import gemv_int8_dispatch as gd
    from nucleo.transformer.Code_Triton import gemm_xeiron as gk
    from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar
    cs = [capa(b, 12, o, 1792, 64, L == 13) for o in (512, 32, 64)]
    if L:
        for c in cs[1:]:
            c._buffers["tabla_enr"] = cs[0].tabla_enr
    else:
        cs = [LinearCliffordPolar(1792, c.out_features, c.packed_bytes, c.centers, c.gravity, sub_scales=c.sub_scales, block_size=256, bits=b,
                                  quant_fmt={3: "clifford_polar_w3a_sub8", 4: "clifford_polar_w4_sub8"}[b], hadamard_group=64) for c in cs]
    for ancho in (False, True):
        monkeypatch.setattr(gd, "ANCHO", ancho)
        xs = {T: torch.randn(1, T, 1792, device="cuda").bfloat16() for T in (1, 2, 3, 4, 7, 8, 16)}
        ref = {T: torch.cat([c(x).clone() for c in cs], -1) for T, x in xs.items()}
        if not ancho:
            assert gd.gemv_unidas(cs, xs[1]) is None                                 # sin unir no se aplica
            if juntas:
                assert gk.unificar_escalas(tuple(cs))
            assert gd.unir_filas(cs)
            if L == 13:                                                              # los ceros se comparten: unir no gasta VRAM en centros
                assert len({c.centers.data_ptr() for c in (*cs, cs[0]._filas_unidas)}) == 1 or juntas
        for T, x in xs.items():
            y, tams = gd.gemv_unidas(cs, x)
            assert tams == [512, 32, 64] and torch.equal(y, ref[T]), T
            assert torch.equal(torch.cat([c(x).clone() for c in cs], -1), ref[T])    # las capas sueltas siguen bien sobre sus vistas
    assert gd.gemv_unidas(cs, torch.randn(1, 17, 1792, device="cuda").bfloat16()) is None
    cs[0]._buffers["packed_bytes"] = cs[0].packed_bytes.clone()                       # alguien movio los pesos: no se usa la vista vieja
    assert gd.gemv_unidas(cs, xs[1]) is None


@gpu
def test_sin_centro_igual_que_centro_cero(monkeypatch):
    from nucleo.transformer.Code_Cpp import gemv_int8_dispatch as gd
    monkeypatch.setattr(gd, "ANCHO", True)
    monkeypatch.setenv("XEIRON_TENSOR", "0")                                          # las tensor cores solo van sin centro: ver test_tensor_cores
    for b in (3, 4):
        a, z = capa(b, 12, 256, 1792, 64, True), capa(b, 12, 256, 1792, 64)
        z._buffers.update(packed_bytes=a.packed_bytes, sub_scales=a.sub_scales, gravity=a.gravity, tabla_enr=a.tabla_enr, centers=torch.zeros_like(z.centers))
        for T in (1, 2, 3, 4, 8, 16):
            x = torch.randn(1, T, 1792, device="cuda").bfloat16()
            assert torch.equal(a(x), z(x)), (b, T)


def capa_polar(b, OUT, IN, had=0, anillos=8, asym=None):
    """Polar sin enrejado, con centro"""
    from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar
    n = OUT * IN // 256
    r = lambda *z: torch.randint(0, 256, z, dtype=torch.uint8, device="cuda")
    asym = b in (2, 3, 5) if asym is None else asym
    return LinearCliffordPolar(IN, OUT, r(n * 32 * b), (torch.randn(n, device="cuda") * .01).half(), (.06 + .02 * torch.rand(n, device="cuda")).half(),
                               sub_scales=r(n * 4) if anillos else None, block_size=256, bits=b, quant_fmt=f"clifford_polar_w{b}{'a' if asym else ''}" + "_sub8" * bool(anillos), hadamard_group=had)


TENSOR = [("enrejado sc", 2), ("enrejado sc", 3), ("enrejado sc", 4), ("enrejado", 2), ("enrejado", 3), ("enrejado", 4), ("polar", 2), ("polar", 3), ("polar", 4), ("polar", 5), ("polar", 6),
          ("sin anillos", 3), ("sin anillos", 4), ("asim", 4), ("asim", 6)]


@gpu
@pytest.mark.parametrize("tipo,b", TENSOR)
@pytest.mark.parametrize("IN,had", [(256, 0), (768, 64), (1792, 64), (6656, 0)])       # con menos de 4 bloques hay cuartos vacios
def test_tensor_cores(tipo, b, IN, had, monkeypatch):
    """gemm_tc da lo mismo que el kernel con dp4a salvo redondeo, y exactamente lo mismo con cualquier reparto y cualquier relleno."""
    from nucleo.transformer.Code_Cpp import gemv_int8_dispatch as gd
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("sin mma m16n8k32")
    enr = tipo.startswith("enr")
    c = capa(b, 8 if b == 2 else 12, 208, IN, had, tipo.endswith("sc")) if enr else capa_polar(b, 208, IN, had, 0 if tipo == "sin anillos" else 8, tipo == "asim" or None)
    lanzar, de_verdad, veces = gd.launch_kernel, gd._reparto, []
    monkeypatch.setattr(gd, "launch_kernel", lambda k, *a: (veces.append(k), lanzar(k, *a)))
    monkeypatch.setattr(gd, "ANCHO", True)
    es_tc = lambda: any(n.startswith("gemm_tc") and any(k is v for v in veces) for n, k in gd._KERNELS.items())  # noqa: E731
    for T in (5, 8, 11, 16):
        x = torch.randn(T, IN, device="cuda").bfloat16() * torch.logspace(-2, 1, T, device="cuda", dtype=torch.bfloat16)[:, None]
        for dt in (torch.float32, torch.bfloat16):
            monkeypatch.setenv("XEIRON_TENSOR", "0")
            monkeypatch.setattr(gd, "_reparto", de_verdad)
            veces.clear()
            ref = gd.intentar_gemv_int8(c, x, dt, rotar_hadamard=had == 64).clone()
            assert not es_tc()
            monkeypatch.setenv("XEIRON_TENSOR", "1")
            sal = []
            for r in [k for k in gd.CAND_TENSOR if k[0] < 4 or b < 4]:
                monkeypatch.setattr(gd, "_reparto", lambda *a, r=r: r)
                veces.clear()
                sal.append(gd.intentar_gemv_int8(c, x, dt, rotar_hadamard=had == 64).clone())
                assert es_tc()
            assert all(torch.equal(s, sal[0]) for s in sal), (T, dt)
            d = (sal[0].float() - ref.float()).norm(dim=1) / ref.float().norm(dim=1)
            assert d.max() < (1e-5 if dt is torch.float32 else 3e-3), (T, dt, d.max())
    assert not gd._con_tensor(c, b, 4) and not gd._con_tensor(c, b, 17)
    monkeypatch.setattr(gd, "ANCHO", False)
    assert gd._con_tensor(c, b, 16) == enr                                            # MTP: el polar de siempre sigue con los kernels exactos
    c.out_features = 200
    assert not gd._con_tensor(c, b, 16)


@gpu
def test_filas_unidas_rechaza_mezclas():
    from nucleo.transformer.Code_Cpp import gemv_int8_dispatch as gd
    a, b, c = capa(4, 12, 64, 1536), capa(3, 12, 64, 1536), capa(4, 12, 64, 1792)
    assert not gd.unir_filas((a, b)) and not gd.unir_filas((a, c)) and not gd.unir_filas((a,))
    s = capa(4, 12, 64, 1536, sc=True)
    s._buffers["tabla_enr"] = a.tabla_enr
    assert not gd.unir_filas((a, s))                                                  # con centro y sin el
    assert not gd.unir_filas((a, capa(4, 12, 64, 1536)))                              # cada una con su tabla


@gpu
def test_reparto_por_tarjeta(monkeypatch, tmp_path):
    """Se mide una vez, se guarda por tarjeta y el siguiente arranque lo lee sin medir; el reparto no cambia el resultado."""
    import json
    import weakref
    from nucleo.transformer.Code_Cpp import gemv_int8_dispatch as gd
    monkeypatch.setenv("XEIRON_AUTOTUNE_DIR", str(tmp_path))
    ruta = tmp_path / "gemv_cuda.json"
    nuevo = lambda: (monkeypatch.setattr(gd, "_GRIDS", {}), monkeypatch.setattr(gd, "_LEIDO", set()))
    medidas, de_verdad = [], gd._hermanas
    monkeypatch.setattr(gd, "_hermanas", lambda c: medidas.append(1) or de_verdad(c))
    monkeypatch.setattr(gd, "_CAPAS", weakref.WeakSet())
    cs = [capa(3, 12, 4096, 1536, 64, True) for _ in range(3)]
    xs = {T: torch.randn(1, T, 1536, device="cuda").bfloat16() for T in (1, 4, 16)}

    nuevo()
    ref = {T: cs[0](x).clone() for T, x in xs.items()}
    assert len(medidas) == 3 and not ruta.exists()                                   # una capa suelta: vale para ahora, no se guarda
    ruta.write_text("{roto", encoding="utf-8")                                        # un fichero estropeado no impide arrancar
    gd.registrar_capas(cs)
    nuevo()
    assert all(torch.equal(cs[1](x), cs[1](x)) and torch.equal(cs[0](x), ref[T]) for T, x in xs.items())
    d = json.loads(ruta.read_text(encoding="utf-8"))
    assert len(medidas) == 6 and list(d) == [gd._tarjeta()] and len(d[gd._tarjeta()]) == 3

    clave = next(k for k in d[gd._tarjeta()] if json.loads(k)[1] == 1)
    d[gd._tarjeta()][clave] = [256, 3]
    d["Otra tarjeta"] = {clave: [256, 8]}
    ruta.write_text(json.dumps(d), encoding="utf-8")
    nuevo()
    assert all(torch.equal(cs[0](x), ref[T]) for T, x in xs.items()) and len(medidas) == 6      # segundo arranque: nada que medir
    assert gd._GRIDS[tuple(json.loads(clave))] == (256, 3)

    d[gd._tarjeta()][clave] = [192, 99]                                               # valor imposible: se descarta y se mide otra vez
    ruta.write_text(json.dumps(d), encoding="utf-8")
    nuevo()
    assert torch.equal(cs[0](xs[1]), ref[1]) and len(medidas) == 7
    assert "Otra tarjeta" in json.loads(ruta.read_text(encoding="utf-8"))

    for T, cands in ((1, gd.CAND_UNA), (4, gd.CAND_FILAS), (16, gd.CAND_TENSOR)):       # todos los candidatos dan lo mismo
        for v in cands:
            monkeypatch.setattr(gd, "_reparto", lambda *a, v=v: v)
            assert torch.equal(cs[0](xs[T]), ref[T]), (v, T)
