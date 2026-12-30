# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Forja un Muse-Glimmer con enrejado (trellis) sin centro: parte de un .xeiron ya completo, que no se modifica, y recomprime

- las matrices de texto de 2, 3 y 4 bits ("clifford_polar_w3a_enr12_sc_sub8"...): sin centro, por eso ocupan algo menos;
- la torre de vision de 3 y 4 bits ("..._enr12_sub8"): conserva el centro.

Las de 5 y 6 bits, el borrador, el embedding, lm_head y las normas se copian byte a byte. Mismos bits, misma H y misma amortiguacion que el
fichero de partida. Reanudable por capas (.parcial y .estado.json). El fichero sale SIN firmar.

El metodo es cuantizacion con enrejado, una tecnica publicada (Ungerboeck 1982; Marcellin y Fischer 1990; QTIP 2024) aplicada a la rejilla
polar de XEIRON: cada pareja de pesos elige un punto de una tabla de 2^L, y los L - 2b bits altos del indice salen de las parejas anteriores.
Un Viterbi por bloque de 256 busca el camino en la metrica de GPTQ. Tras elegirlo se reajustan las escalas por minimos cuadrados y se vuelve
a elegir (--vueltas). Las tablas (enrejado_tablas.json) son int8 x escala y viajan dentro del fichero.

Uso: python -m nucleo.transformer.tools.forjar_enrejado_muse <completo.xeiron> <salida.xeiron> --base models/Muse-Glimmer-1.5-30B
         --h-dir <H del texto> [--vision-base <torre bf16> --vision-h <H de la vision>] [--vueltas 2] [--capas N]
Sin --vision-base la vision se copia igual. --capas N convierte solo las N primeras capas (prueba)."""
import argparse
import base64
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch

from nucleo.common import xeiron_formato as XF
from nucleo.transformer.tools.codec_afinado import _parametros_bloque, cholesky_hinv
from nucleo.transformer.tools.compiler import _rotar_hadamard_2d as rot

PRE = "model.language_model.layers."
N_CAPAS, HOLGURA, VRAM_GB = 52, 1 << 20, 11
GRUPO = {"self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.v_proj": "attn_in", "self_attn.gate_proj": "attn_in",
         "self_attn.o_proj": "attn_out_in", "mlp.gate_proj": "ffn_in", "mlp.up_proj": "ffn_in", "mlp.down_proj": "ffn_hid_in"}
FORMATOS = tuple(f"clifford_polar_{w}_sub8" for w in ("w2a", "w3a", "w4"))


def cargar_tablas(fichero=None):
    """{bits: (puntos int8 [2^L, 2], escala, L)}. Se comprime con la misma tabla int8 que va en el fichero y leen los kernels."""
    d = json.loads(Path(fichero or Path(__file__).with_name("enrejado_tablas.json")).read_text(encoding="utf-8"))
    t = {}
    for b, v in d.items():
        p = torch.frombuffer(bytearray(base64.b64decode(v["puntos_int8_base64"])), dtype=torch.int8).view(-1, 2)
        if len(p) != 1 << v["L"]:
            raise ValueError(f"tabla de {b} bits: {len(p)} puntos, se esperaban {1 << v['L']}")
        t[int(b)] = (p, float(v["escala"]), int(v["L"]))
    return t


def bloque_toc(tablas):
    return {str(b): {"L": L, "escala": s, "puntos_int8_base64": base64.b64encode(p.numpy().tobytes()).decode()} for b, (p, s, L) in tablas.items()}


class Factor:
    """Lo que solo depende de H: orden de los bloques de 256 (el de mas energia, primero) y U. Lo comparten las matrices con la misma entrada."""

    def __init__(self, H, damp):
        if H.shape[0] % 256:
            raise ValueError(f"ancho {H.shape[0]}: no es multiplo de 256")
        H = rot(rot(H, 64).T.contiguous(), 64).T.contiguous()
        d = torch.diag(H)
        self.muertos = d == 0
        self.orden = d.view(-1, 256).sum(1).argsort(descending=True)
        self.perm = (self.orden[:, None] * 256 + torch.arange(256, device=H.device)).flatten()
        H = H[self.perm][:, self.perm]
        self.U = cholesky_hinv(H, damp, "media").contiguous()


# ---- Viterbi y reajuste de escalas ------------------------------------------------------------------------------------------------------

def viterbi(P, U, c, g, C, k):
    """P (M, 256) pesos del bloque; c y g (M, 128) centro y escala de cada pareja; C (2^L, 2) tabla; k = 2 x bits.
    Devuelve el indice de tabla de cada pareja (M, 128). El camino empieza en el estado cero, como el lector."""
    M, N, dev = len(P), len(C), P.device
    R = 1 << k
    S = N // R                                                                       # estados
    X = P[:, None].expand(M, S, 256).reshape(M * S, 256)
    J = torch.full((M, S), 1e30, device=dev)
    J[:, 0] = 0
    atras, fila = [], torch.arange(M, device=dev)[:, None] * S
    u, v = U.diagonal().tolist(), U.diagonal(1).tolist()
    q = torch.ones(S, 4, R, device=dev)
    m, h = max(1, S // R), max(1, R // S)                                            # estado nuevo = im * R + ir
    im = torch.arange(m, device=dev)[:, None].expand(m, min(R, S)).reshape(-1)
    ir = torch.arange(min(R, S), device=dev).repeat(m)
    for t in range(128):
        j = 2 * t
        q1 = C[:, 0] / u[j]
        q2 = (C[:, 1] - q1 * v[j]) / u[j + 1]
        q[:, 0], q[:, 1], q[:, 2] = q1.view(S, R), q2.view(S, R), (q1 * q1 + q2 * q2).view(S, R)
        cc, gg = c[:, t, None], g[:, t, None]
        y1 = (X[:, 0].view(M, S) - cc) / u[j]
        y2 = (X[:, 1].view(M, S) - cc - y1 * v[j]) / u[j + 1]
        f = torch.stack([-2 * gg * y1, -2 * gg * y2, (gg * gg).expand(M, S), J + y1 * y1 + y2 * y2], 2)
        a = torch.bmm(f.transpose(0, 1), q)                                          # (S antes, M, R): coste de los 2^L puntos en un producto
        if m == 1:
            a, ih = a.view(S, M, h, S).min(2)
            J, p = a.min(0)
            r = ih.gather(0, p[None])[0] * S + ir
        else:
            J, i = a.view(S // m, m, M, R).min(0)
            J, i = (z.transpose(0, 1).reshape(M, S) for z in (J, i))
            p, r = i * m + im, ir.expand(M, S)
        J = J - J.min(1, keepdim=True).values
        w = p * R + r
        atras.append(w.to(torch.int32))
        if t == 127:
            break
        e1 = y1.gather(1, p) - gg * q1[w]
        e2 = y2.gather(1, p) - gg * q2[w]
        X = X[:, 2:].index_select(0, (fila + p).view(-1)).addmm_(torch.stack([e1, e2], 2).view(-1, 2), U[j:j + 2, j + 2:], alpha=-1)
    s = J.argmin(1, keepdim=True)
    out = torch.empty(M, 128, dtype=torch.long, device=dev)
    for t in range(127, -1, -1):
        w = atras[t].gather(1, s).long()
        out[:, t:t + 1] = w
        s = w >> k
    if bool(s.any()):
        raise RuntimeError("el camino no empieza en el estado cero")
    return out


def _escalas(gv, nib):
    return (gv * (nib.float() + 1) / 16).repeat_interleave(16, 1)


def _pesos(c, gv, nib, C, w):
    return (c[..., None] + _escalas(gv, nib)[..., None] * C[w]).flatten(1)


def reajustar(X, Ui, C, w, gv0, centro):
    """Minimos cuadrados en la metrica del bloque con el camino fijo: escalas de los 8 anillos (y centro, si lo hay). Las escalas se llevan a
    gravity (fp16) x anillo de 4 bits y despues se recalculan gravity (y centro) con los anillos ya redondeados."""
    M, n0 = len(X), int(centro)
    pt = C[w].flatten(1).view(M, 8, 32)
    B = torch.zeros(M, 8 + n0, 256, device=X.device)
    if centro:
        B[:, 0] = 1
    for i in range(8):
        B[:, i + n0, 32 * i:32 * i + 32] = pt[:, i]

    def mc(A):
        T = A @ Ui
        H = T @ T.transpose(1, 2)
        d = H.diagonal(dim1=1, dim2=2)
        H = H + torch.diag_embed(d.mean(1, keepdim=True).expand_as(d) * 1e-6 + 1e-30)
        return torch.linalg.solve(H, T @ (X @ Ui)[..., None])[..., 0]

    s = mc(B)[:, n0:].clamp(min=1e-12)
    gv = s.max(1, keepdim=True).values
    nib = (s / gv * 16).round().clamp(1, 16) - 1
    A = (B[:, n0:] * ((nib + 1) / 16)[..., None]).sum(1, keepdim=True)
    z = mc(torch.cat([B[:, :1], A], 1) if centro else A)
    g2 = z[:, n0:]
    c = z[:, :1].half().float() if centro else torch.zeros(M, 1, device=X.device)
    return c, torch.where(g2 > 0, g2, gv0).half().float(), nib.long()


def _bloque(x, u, c, gv, nib, C, k, vueltas, centro):
    """Camino y escalas de un bloque. Por fila se queda la mejor combinacion de todas las probadas."""
    Ui = torch.linalg.solve_triangular(u, torch.eye(256, device=x.device), upper=True)
    mejor = None

    def anotar():
        nonlocal mejor
        e = ((x - _pesos(c, gv, nib, C, w)) @ Ui).square().sum(1)
        if mejor is None:
            mejor = [e, w.clone(), c.clone(), gv.clone(), nib.clone()]
            return
        s = e < mejor[0]
        for d, o in zip(mejor, (e, w, c, gv, nib)):
            d[s] = o[s]

    w = viterbi(x, u, c.expand(-1, 128), _escalas(gv, nib), C, k)
    anotar()
    for v in range(vueltas):
        c, gv, nib = reajustar(x, Ui, C, w, gv, centro)
        anotar()
        if v < vueltas - 1:
            w = viterbi(x, u, c.expand(-1, 128), _escalas(gv, nib), C, k)
            anotar()
    return mejor[1:]


# ---- Bytes del fichero ------------------------------------------------------------------------------------------------------------------

def empaquetar(r, k):
    """indices (.., 128) de k bits -> bytes, el bit mas alto primero"""
    if k == 8:
        return r.to(torch.uint8)
    if k == 4:
        r = r.view(*r.shape[:-1], -1, 2)
        return ((r[..., 0] << 4) | r[..., 1]).to(torch.uint8)
    r = r.view(*r.shape[:-1], -1, 4)
    v = (r[..., 0] << 18) | (r[..., 1] << 12) | (r[..., 2] << 6) | r[..., 3]
    return torch.stack([v >> 16, (v >> 8) & 255, v & 255], -1).flatten(-2).to(torch.uint8)


def leer(by, su, ce, gr, C, b, L, ancho):
    """Lector independiente del compresor: de los bytes del fichero a pesos (rotados)."""
    bits = ((by[..., None].int() >> torch.arange(7, -1, -1, device=by.device, dtype=torch.int32)) & 1).flatten(1).long()
    bits = torch.nn.functional.pad(bits, (L - 2 * b, 0)).unfold(1, L, 2 * b)
    w = (bits * (1 << torch.arange(L - 1, -1, -1, device=by.device))).sum(2)
    nib = torch.stack([su & 15, su >> 4], 2).flatten(1).float() + 1
    g = (gr.float()[:, None] * nib / 16).repeat_interleave(16, 1)
    return (ce.float()[:, None, None] + g[..., None] * C[w]).reshape(-1, ancho)


@torch.no_grad()
def comprimir(W, F, C, b, vueltas=2, centro=False):
    """GPTQ por bloques de 256 con enrejado. Devuelve bytes, anillos, centros, gravity (bloques por filas) y los pesos leidos, aun rotados."""
    k, U, sal = 2 * b, F.U, []
    for W1 in W.split(max(256, (1 << 19) // (len(C) >> k))):                         # como mucho ~0,5 GB de residuos por copia
        W0 = rot(W1.float(), 64)
        M, K = W0.shape
        P, dev = K // 256, W0.device
        if F.muertos.any():
            W0[:, F.muertos] = 0.
        X = W0[:, F.perm]
        Q = torch.empty_like(X)
        by = torch.empty((M, P, 32 * b), dtype=torch.uint8, device=dev)
        su = torch.empty((M, P, 4), dtype=torch.uint8, device=dev)
        ce, gr = (torch.empty((M, P), dtype=torch.float16, device=dev) for _ in range(2))
        for n, p in enumerate(F.orden.tolist()):
            a, z = n * 256, n * 256 + 256
            u = U[a:z, a:z]
            c, gv, _, nib = _parametros_bloque(W0[:, p * 256:p * 256 + 256], 8, True, 1.)
            if not centro:
                c = torch.zeros_like(c)
            w, c, gv, nib = _bloque(X[:, a:z], u, c, gv, nib, C, k, vueltas, centro)
            ce[:, p], gr[:, p] = c[:, 0].half(), gv[:, 0].half()
            su[:, p] = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8)
            by[:, p] = empaquetar(w & ((1 << k) - 1), k)
            q = _pesos(c, gv, nib, C, w)
            Q[:, a:z] = q
            if z < K:
                X[:, z:].addmm_(torch.linalg.solve_triangular(u, X[:, a:z] - q, upper=True, left=False), U[a:z, z:], alpha=-1)
        X[:, F.perm] = Q
        sal.append((by.flatten(0, 1), su.flatten(0, 1), ce.flatten(), gr.flatten(), X))
    return [torch.cat(x) for x in zip(*sal)]


def comprimir_grupo(claves, Ws, H, damp, tabla, b, vueltas, centro):
    """Matrices de los mismos bits y la misma entrada. Relee lo escrito y mide. {clave: (bytes, sqnr_db, cos_sim)}"""
    p, s, L = tabla
    dev = Ws[0].device
    C, ancho = p.to(dev).float() * s, Ws[0].shape[1]
    F = H if isinstance(H, Factor) else Factor(H, damp)
    by, su, ce, gr, Q = comprimir(torch.cat(Ws), F, C, b, vueltas, centro)
    if not all(torch.isfinite(z).all() for z in (Q, ce, gr)):
        raise RuntimeError(f"{claves}: valores no finitos")
    sal, f0, nb = {}, 0, ancho // 256
    for k, w in zip(claves, Ws):
        a = slice(f0 * nb, (f0 + len(w)) * nb)
        q = Q[f0:f0 + len(w)]
        f0 += len(w)
        B, SU, CE, GR = by[a], su[a], ce[a], gr[a]
        m = min(256, len(w))
        dif = (leer(B[:m * nb], SU[:m * nb], CE[:m * nb], GR[:m * nb], C, b, L, ancho) - q[:m]).abs().max().item()
        if dif > 1e-5 * max(1., q.abs().max().item()):
            raise RuntimeError(f"{k}: lo escrito no se lee igual ({dif:.1e})")
        q = rot(q, 64)
        sqnr = 10 * torch.log10(w.square().sum(dtype=torch.float64) / (w - q).square().sum(dtype=torch.float64)).item()
        partes = (B, SU, CE, GR) if centro else (B, SU, GR)
        sal[k] = (b"".join(z.contiguous().flatten().cpu().numpy().tobytes() for z in partes), sqnr,
                  torch.nn.functional.cosine_similarity(w.flatten(), q.flatten(), 0).item())
    return sal


# ---- Fichero ----------------------------------------------------------------------------------------------------------------------------

def elegir_texto(entradas, capas, tablas):
    """Claves de texto que se convierten y la amortiguacion con la que se forjaron. Exige la receta que se imita."""
    ks, damps = [], set()
    for k, e in entradas.items():
        if not (k.startswith(PRE) and k.endswith("proj.weight") and int(k[len(PRE):].split(".")[0]) < capas and e["quant_fmt"] in FORMATOS):
            continue
        r = re.fullmatch(r"gptq\(had64,act,damp([\d.]+)\)", str(e.get("encoder")))
        if not r or e.get("block_size") != 256 or e.get("hadamard_group") != 64 or e.get("act_scale_len") or e["bits"] not in tablas:
            raise RuntimeError(f"{k}: receta inesperada ({e.get('encoder')}, {e['quant_fmt']}, bloque {e.get('block_size')})")
        ks.append(k)
        damps.add(float(r.group(1)))
    if len(damps) != 1:
        raise RuntimeError(f"se esperaba una sola amortiguacion en el texto: {sorted(damps)}")
    return ks, damps.pop()


def colocar(entradas, texto, tablas, vueltas):
    """Entradas nuevas: las de texto pierden los centros, asi que cambian todas las posiciones. Mismo orden y mismo alineado (4096)."""
    sal, p, texto = {}, 0, set(texto)
    for k, e in entradas.items():
        n = dict(e)
        p = XF.alinear(p)
        n["offset"] = p
        if k in texto:
            L = tablas[e["bits"]][2]
            n.update(quant_fmt=e["quant_fmt"].replace("_sub8", f"_enr{L}_sc_sub8"), len_centers=0, length=e["length"] - e["len_centers"],
                     encoder=e["encoder"].replace("act", "act256") + f"+enrejado{L}+sincentro+reajuste{vueltas}")
        elif e.get("act_scale_offset") is not None:
            n["act_scale_offset"] = p + e["act_scale_offset"] - e["offset"]
        sal[k] = n
        p += n["length"]
    return sal, p


def grupos_vision(claves):
    """{(fichero de H, grupo): [claves]} de la torre, el adaptador y la proyeccion"""
    g = {}
    for k in claves:
        n = k.removesuffix(".weight")
        if n.startswith("visual.layers."):
            f, m = ".".join(n.split(".")[:3]), n.split(".", 3)[3]
            h = {"attn.q_proj": "attn_in", "attn.k_proj": "attn_in", "attn.v_proj": "attn_in", "attn.proj": "attn_out_in",
                 "mlp.fc1": "ffn_in", "mlp.fc2": "ffn_hid_in"}[m]
        else:
            f, h = {"visual.adapter.fc1": ("visual.adapter", "fc1_in"), "visual.adapter.fc2": ("visual.adapter", "fc2_in"),
                    "visual.head.projection": ("visual.head", "projection_in")}[n]
        g.setdefault((f, h), []).append(k)
    return g


def _cargar_h(fichero, grupo, dev):
    return torch.load(fichero, map_location="cpu", weights_only=False, mmap=True)["grupos"][grupo]["H"].to(dev, torch.float32)


def vision(entradas, claves, tablas, base, h_dir, vueltas, dev):
    from safetensors import safe_open
    sal, gs, t0 = {}, grupos_vision(claves), time.time()
    with safe_open(str(Path(base) / "model.safetensors"), "pt") as s:
        for i, ((f, h), ks) in enumerate(gs.items()):
            b, = {entradas[k]["bits"] for k in ks}
            Ws = [s.get_tensor(k).to(dev, torch.float32) for k in ks]
            sal.update(comprimir_grupo(ks, Ws, _cargar_h(Path(h_dir) / f"{f}.pt", h, dev), .01, tablas[b], b, vueltas, True))
            if i % 12 == 0 or i == len(gs) - 1:
                print(f"  vision {i + 1}/{len(gs)} | {time.time() - t0:.0f} s", flush=True)
    return sal


def capa_texto(i, claves, entradas, lector, h_dir, damp, tablas, vueltas, dev):
    pre, por_grupo, sal = f"{PRE}{i}.", {}, {}
    for k in sorted(claves):
        if k.startswith(pre):
            g = GRUPO[k[len(pre):].removesuffix(".weight")]
            por_grupo.setdefault(g, {}).setdefault(entradas[k]["bits"], []).append(k)
    for g, por_bits in por_grupo.items():
        F = Factor(_cargar_h(Path(h_dir) / f"{pre[:-1]}.pt", g, dev), damp)
        for b, ks in por_bits.items():
            Ws = [lector.get_tensor(k, dev, torch.float32) for k in ks]
            sal.update(comprimir_grupo(ks, Ws, F, damp, tablas[b], b, vueltas, False))
        del F
        torch.cuda.empty_cache()
    return sal


def forjar(origen, destino, base, h_dir, vision_base=None, vision_h=None, vueltas=2, capas=N_CAPAS, dev="cuda", tablas=None):
    origen, destino, t0 = Path(origen), Path(destino), time.time()
    T = tablas or cargar_tablas()
    if destino.exists():
        sys.exit(f"[ERROR] Ya existe {destino}; no se sobrescribe")
    with open(origen, "rb") as f:
        cab = XF.leer_cabecera(f)
    toc, viejo = cab.toc, cab.toc["entries"]
    if "enrejado" in toc:
        sys.exit("[ERROR] El fichero de partida ya lleva enrejado")
    if list(viejo) != sorted(viejo, key=lambda k: viejo[k]["offset"]):
        sys.exit("[ERROR] Las entradas del fichero no estan en orden de posicion")
    texto, damp = elegir_texto(viejo, capas, T)
    ks_vision = [k for k, e in viejo.items() if k.startswith("visual.") and e["quant_fmt"] in FORMATOS[1:]] if vision_base else []
    faltan = [f for f in [Path(h_dir) / f"{PRE}{i}.pt" for i in sorted({int(k[len(PRE):].split('.')[0]) for k in texto})]
              + [Path(vision_h) / f"{f}.pt" for f, _ in grupos_vision(ks_vision)] if not f.exists()]
    if faltan:
        sys.exit(f"[ERROR] Faltan {len(faltan)} ficheros de H, el primero {faltan[0]}")
    ent, total = colocar(viejo, texto, T, vueltas)
    inicio = XF.alinear(XF.CABECERA_V31 + cab.toc_len + HOLGURA)
    receta = json.dumps([toc["integridad"]["payload_sha256"], vueltas, capas, bool(ks_vision), bloque_toc(T)], sort_keys=True)
    huella = hashlib.sha256(receta.encode()).hexdigest()
    parcial, estado = destino.with_suffix(".parcial"), destino.with_suffix(".estado.json")
    st = json.loads(estado.read_text(encoding="utf-8")) if estado.exists() else None
    if st and (st["huella"] != huella or not parcial.exists()):
        sys.exit(f"[ERROR] El avance guardado es de otra receta: borra {estado} y {parcial} para empezar de nuevo")
    destino.parent.mkdir(parents=True, exist_ok=True)
    if not st:
        print(f"[*] {len(texto)} matrices de texto y {len(ks_vision)} de vision; {total / 1e9:.2f} GB (antes "
              f"{toc['integridad']['payload_bytes'] / 1e9:.2f}). Copio el resto", flush=True)
        fijas = set(texto)
        with open(origen, "rb") as f, open(parcial, "wb") as g:
            g.truncate(inicio + total)
            for k, e in ent.items():
                if k not in fijas:
                    f.seek(cab.data_offset + viejo[k]["offset"])
                    g.seek(inicio + e["offset"])
                    g.write(f.read(e["length"]))
        st = {"huella": huella, "vision": not ks_vision, "capas": 0, "medidas": {}}
    elif st["capas"]:
        print(f"[*] Reanudo en la capa {st['capas']}", flush=True)

    def guardar(g, nuevos):
        for k, (d, sqnr, cos) in nuevos.items():
            if len(d) != ent[k]["length"]:
                raise RuntimeError(f"{k}: {len(d)} bytes, se esperaban {ent[k]['length']}")
            g.seek(inicio + ent[k]["offset"])
            g.write(d)
            st["medidas"][k] = (sqnr, cos)
        g.flush()

    def anotar_avance():
        tmp = estado.with_suffix(".tmp")
        tmp.write_text(json.dumps(st), encoding="utf-8")
        tmp.replace(estado)

    with open(parcial, "r+b") as g:
        if not st["vision"]:
            guardar(g, vision(viejo, ks_vision, T, vision_base, vision_h, vueltas, dev))
            st["vision"] = True
            anotar_avance()
        if st["capas"] < capas:
            from nucleo.transformer.tools.muse_glimmer_capas import _LectorPesosBase
            lector = _LectorPesosBase(Path(base))
            for i in range(st["capas"], capas):
                t = time.time()
                s = capa_texto(i, texto, viejo, lector, h_dir, damp, T, vueltas, dev)
                guardar(g, s)
                st["capas"] = i + 1
                anotar_avance()
                n = max(1, len(s))
                print(f"  capa {i:02d}/{capas - 1} | {time.time() - t:.0f} s | SQNR medio {sum(v[1] for v in s.values()) / n:.2f} dB "
                      f"(antes {sum(viejo[k].get('sqnr_db') or 0 for k in s) / n:.2f})", flush=True)
            lector.close()
        for k in ks_vision:
            e, L = ent[k], T[ent[k]["bits"]][2]
            e.update(quant_fmt=e["quant_fmt"].replace("_sub8", f"_enr{L}_sub8"),
                     encoder=(e.get("encoder") or "").replace("act", "act256") + f"+enrejado{L}+reajuste{vueltas}")
        for k, (sqnr, cos) in st["medidas"].items():
            ent[k].update(sqnr_db=sqnr, cos_sim=cos)
        print("[*] Sellando", flush=True)
        g.seek(inicio)
        h, n = hashlib.sha256(), 0
        while z := g.read(64 << 20):
            h.update(z)
            n += len(z)
        if n != total:
            raise RuntimeError(f"datos de {n} bytes, se esperaban {total}")
        toc["entries"] = ent
        toc["integridad"].update(payload_sha256=h.hexdigest(), payload_bytes=total)
        toc["formato"]["required_features"] = sorted({*XF.caracteristicas(ent), "enrejado", "sin_centro"})
        toc["enrejado"] = bloque_toc(T)
        q = toc["cuantizacion"]
        q["receta"] = f"{q.get('receta', '')} + enrejado sin centro ({vueltas} reajustes)"
        q["bpw_fichero"] = XF.bpw_medio(ent)
        q["bpw_medio"] = XF.bpw_medio({k: v for k, v in ent.items() if not k.startswith(("visual.", "mtp.", "dflash."))})
        if (v := XF.nombre_variante(q["bpw_medio"])) != q.get("variante"):
            print(f"[AVISO] Por bits medios la variante seria {v}, no {q.get('variante')}")
        toc.pop("firma", None)
        tb = json.dumps(toc, indent=1, ensure_ascii=False).encode("utf-8")
        if XF.CABECERA_V31 + len(tb) > inicio:
            raise RuntimeError("el indice no cabe en el hueco reservado")
        g.seek(0)
        g.write(XF.empaquetar_cabecera(len(tb), inicio, hashlib.sha256(tb).hexdigest()))
        g.write(tb)
        g.write(b"\0" * (inicio - XF.CABECERA_V31 - len(tb)))
    parcial.replace(destino)
    estado.unlink(missing_ok=True)
    print(f"[OK] {destino} ({destino.stat().st_size / 1e9:.2f} GB, {time.time() - t0:.0f} s). Sin firmar")


def main():
    ap = argparse.ArgumentParser(description="Muse-Glimmer con enrejado sin centro, a partir de un .xeiron completo")
    ap.add_argument("origen")
    ap.add_argument("destino")
    ap.add_argument("--base", required=True, help="modelo original en safetensors")
    ap.add_argument("--h-dir", required=True, help="H del texto (muse_glimmer_capas.py capturar-h)")
    ap.add_argument("--vision-base", help="torre bf16 extraida por vision_muse.py")
    ap.add_argument("--vision-h", help="H de la vision (vision_muse.py capturar)")
    ap.add_argument("--vueltas", type=int, default=2)
    ap.add_argument("--capas", type=int, default=N_CAPAS)
    a = ap.parse_args()
    if bool(a.vision_base) != bool(a.vision_h):
        ap.error("--vision-base y --vision-h van juntos")
    if not torch.cuda.is_available():
        sys.exit("[ERROR] Hace falta una GPU NVIDIA")
    libre = torch.cuda.mem_get_info()[0] / 2 ** 30
    if libre < VRAM_GB:
        sys.exit(f"[ERROR] La GPU tiene {libre:.1f} GB libres y hacen falta {VRAM_GB}: cierra lo que la este usando")
    forjar(a.origen, a.destino, a.base, a.h_dir, a.vision_base, a.vision_h, a.vueltas, a.capas)


if __name__ == "__main__":
    main()
