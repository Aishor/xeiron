# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
calibrar_kv_enr.py - aprende la transformada de la cache KV con enrejado (Code_Cpp/kv_enr.py) para un modelo de la familia Muse-Glimmer.

Por capa global y cabeza KV:
  - medias de K y de V. En K restan un termino igual para todas las posiciones (el softmax no cambia); en V se vuelve a sumar a la salida.
  - Tk, Tv [128, 128]: reparten el error del codec donde menos se nota. Con S = covarianza de lo que se guarda y M = metrica de su error, R^T R = M y
    R S R^T = U L U^T, la mejor con los mismos bits en todas las direcciones es  T = Hadamard . diag(L^-1/4) . U^T . R.
      K: M = suma de q q^T, mitad pesando cada consulta por lo que un error en sus puntuaciones cambia la salida, mitad sin pesar.
      V: M = suma de la metrica de salida de cada cabeza (puerta sigmoide y o_proj), mitad pesada por la concentracion de su atencion, mitad sin pesar.
Solo cambia cuanto error se ahorra, nunca el resultado exacto: cualquier matriz invertible vale. Una vez por modelo base; sirve para todas sus variantes.

Uso: python -m nucleo.transformer.tools.calibrar_kv_enr modelo.xeiron --base carpeta_hf --texto tokens_int32.bin [--secuencias 20] [--salida kv_enr_<model_type>.npz]
El texto debe ser variado (codigo, chat, prosa, idiomas) y no el que se use para medir. Unos 80.000 tokens bastan (~100 s en una RTX 5070 Ti).
"""
from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

EPS = 0.05                      # suelo de la metrica (fraccion de su media): que ninguna direccion quede sin precision


def transformada(S: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    from nucleo.transformer.Code_Cpp.kv_enr import hadamard
    n = len(S)
    eye = torch.eye(n, dtype=torch.float64, device=S.device)
    R = torch.linalg.cholesky(M + EPS * M.trace() / n * eye).T
    lam, U = torch.linalg.eigh(R @ (S + 1e-6 * S.trace() / n * eye) @ R.T)
    T = hadamard(n).to(S) @ (lam.clamp(min=1e-12 * lam.max())[:, None] ** -0.25 * (U.T @ R))
    return T * (n / T.square().sum()).sqrt()                                              # filas de norma media 1: cabe en fp16


@torch.no_grad()
def estadisticas(modelo, ids: torch.Tensor, trozo: int = 512) -> dict:
    """ids [secuencias, tokens]. (capa, cabeza KV) -> sumas para las medias, las covarianzas y las metricas."""
    from nucleo.transformer import fusion_muse_glimmer as fm
    from nucleo.transformer.Code_Triton.dequantizer import _rotar_hadamard
    from nucleo.transformer.tools.decode_grafo_cuda import DecodificadorGrafo
    N, G, D, dev = ids.shape[1], 16, 128, "cuda"
    Q, puertas, salida, ultima, E = {}, {}, {}, [None], {}
    atencion, sigmoide = fm._atencion_flex, fm.mul_sigmoid_fusionado

    def espia(mod, q, k, v, capa, T):
        ultima[0] = None
        if not getattr(capa, "anillo", False):
            i = ultima[0] = mod.layer_idx
            Q.setdefault(i, []).append(q[0, :, 7::8].half())                              # 1 de cada 8 consultas
            if i not in salida:
                W = mod.o_proj.reconstruir_peso().clone()
                h = mod.o_proj.hadamard_group
                W = torch.cat([_rotar_hadamard(w.float(), h) if h else w.float() for w in W.split(1024)])
                salida[i] = (torch.stack([w.T @ w for w in W.split(D, 1)]), float(mod.scaling))
        return atencion(mod, q, k, v, capa, T)

    def espia_puerta(o, g):
        if ultima[0] is not None:
            s = g.reshape(-1, o.shape[-1] // D, D).float().sigmoid()
            puertas[ultima[0]] = puertas.get(ultima[0], 0) + torch.einsum("thi,thj->hij", s, s) / N
            ultima[0] = None
        return sigmoide(o, g)

    dec = DecodificadorGrafo(modelo, max_len=N + 8)
    tapa = torch.arange(N, device=dev)[None] > (8 * torch.arange(N // 8, device=dev) + 7)[:, None]
    fm._atencion_flex, fm.mul_sigmoid_fusionado = espia, espia_puerta
    try:
        for x in ids:
            Q.clear(), puertas.clear(), dec.cache.reset()
            for s in range(0, N, trozo):
                modelo.model(inputs_embeds=dec.emb(x[None, s:s + trozo].to(dec.emb.weight.device)).to(dev), cache=dec.cache, position_ids=torch.arange(s, s + trozo, device=dev)[None],
                             attention_mask={"full_attention": None, "sliding_attention": None}, use_cache=True)
            for i in Q:
                q, c, (OO, esc) = torch.cat(Q[i], 1).float(), dec.cache.layers[i], salida[i]
                M = OO * puertas[i]
                for h in range(c.keys.shape[1]):
                    k, v = c.keys[0, h, :N].float(), c.values[0, h, :N].float()
                    e = E.setdefault((i, h), dict(n=0, sk=0, kk=0, sv=0, vv=0, qp=0, q=0, mp=0, m=0))
                    for clave, y in (("sk", k.double().sum(0)), ("sv", v.double().sum(0)), ("kk", (k.T @ k).double()), ("vv", (v.T @ v).double()), ("n", N)):
                        e[clave] = e[clave] + y
                    for f in range(G * h, G * h + G):
                        p = (q[f] @ k.T * esc).masked_fill(tapa, -math.inf).softmax(-1)
                        w, o, vm = p.square(), p @ v, v @ M[f]
                        s2 = w.sum(1)
                        peso = (w @ (vm * v).sum(1) - 2 * ((w @ v) @ M[f] * o).sum(1) + s2 * ((o @ M[f]) * o).sum(1)).clamp(min=0)      # suma p^2 |v - o|^2
                        for clave, y in (("qp", (q[f] * peso[:, None]).T @ q[f]), ("q", q[f].T @ q[f]), ("mp", M[f] * s2.mean()), ("m", M[f])):
                            e[clave] = e[clave] + y.double()
    finally:
        fm._atencion_flex, fm.mul_sigmoid_fusionado = atencion, sigmoide
    return E


def calibrar(modelo, ids: torch.Tensor) -> dict:
    E = estadisticas(modelo, ids)
    capas = sorted({i for i, _ in E})
    u, r = (lambda M: M / M.trace()), {n: [] for n in ("tk", "mk", "tv", "mv")}
    for i in capas:
        for h in sorted(h for j, h in E if j == i):
            e = E[i, h]
            mk, mv = e["sk"] / e["n"], e["sv"] / e["n"]
            r["mk"].append(mk), r["mv"].append(mv)
            r["tk"].append(transformada(e["kk"] / e["n"] - torch.outer(mk, mk), u(e["qp"]) + u(e["q"])))
            r["tv"].append(transformada(e["vv"] / e["n"] - torch.outer(mv, mv), u(e["mp"]) + u(e["m"])))
    f = {n: torch.stack(x).unflatten(0, (len(capas), -1)).cpu().numpy().astype("float16" if n[0] == "t" else "float32") for n, x in r.items()}
    return dict(capas=np.array(capas), capas_modelo=np.array(len(modelo.config.get_text_config().layer_types)), **f)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("modelo"), a.add_argument("--base", required=True), a.add_argument("--texto", required=True), a.add_argument("--secuencias", type=int, default=20), a.add_argument("--salida")
    a = a.parse_args()
    os.environ.update(XEIRON_KV_DTYPE="bf16", XEIRON_PREFILL_GRAFO="0")
    from nucleo.transformer.tools import generate_qwen_xeiron as g
    t0, N = time.time(), 4096
    _, m = g.cargar_modelo_xeiron(a.modelo, a.base, device="cuda")
    x = torch.from_numpy(np.fromfile(a.texto, dtype=np.int32)).long()
    v = x[:len(x) // 1024 * 1024].view(-1, 1024)
    v = v[torch.randperm(len(v), generator=torch.Generator().manual_seed(7))[:a.secuencias * N // 1024]].reshape(-1, N)      # ventanas al azar, de cuatro en cuatro
    d = calibrar(m, v)
    f = Path(a.salida) if a.salida else Path(__file__).resolve().parents[1] / f"Code_Cpp/kv_enr_{m.config.model_type}.npz"
    np.savez_compressed(f, **d)
    print(f"[OK] {f} ({f.stat().st_size / 2**20:.1f} MB): {len(d['capas'])} capas, {v.numel()} tokens, {time.time() - t0:.0f} s; condicion maxima {max(float(np.linalg.cond(d[n].astype('float64')).max()) for n in ('tk', 'tv')):.0f}")


if __name__ == "__main__":
    main()
