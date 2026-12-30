# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Textos y H de calibracion de Muse-Glimmer.

textos   Dos tandas disjuntas (A y B) de 1024 ventanas de 1024 tokens con la misma mezcla: codigo de las librerias instaladas y
         eaddario/imatrix-calibration (MIT; Hugging Face, ficheros .parquet). Con --excluir se descarta toda ventana que comparta 12 tokens
         seguidos con los textos con los que luego vas a medir.
fusionar Suma ponderada de dos capturas de H: H = (nA HA + nB HB) / (nA + nB). Reanudable.

La mezcla es la de los ficheros publicados salvo un 5 % de texto propio que no se distribuye: la H sale muy parecida, no identica.

Uso: calibracion_muse.py textos --modelo models/Muse-Glimmer-1.5-30B --parquet <carpeta> --out <carpeta> [--excluir texto.txt ...]
     calibracion_muse.py fusionar <H_A> <H_B> <salida>"""
import argparse
import json
import random
import sysconfig
from pathlib import Path

import numpy as np

CTX, N, K = 1024, 1024, 12
BOS, INI, MSG, EOT = 200000, 200022, 200023, 200008
LIBRERIAS = (("torch", ("*.py", "*.h")), ("numpy", ("*.py", "*.h")), ("transformers", ("*.py",)), ("fastapi", ("*.py",)), ("triton", ("*.py",)),
             ("pandas", ("*.py",)), ("scipy", ("*.py",)), ("sympy", ("*.py",)), ("PIL", ("*.py",)), ("matplotlib", ("*.py", "*.js")),
             ("aiohttp", ("*.py",)))
IDIOMAS = ("fr", "de", "pt", "it", "cn", "jp", "ru")


def ventanas(docs, prohibido):
    """ventanas de CTX tokens con BOS delante; devuelve (ventanas, descartadas por parecerse a los textos de medida)"""
    ids, vs, malas = [t for d in docs for t in d], [], 0
    for i in range(0, len(ids) - CTX + 2, CTX - 1):
        w = ids[i:i + CTX - 1]
        if len(w) < CTX - 1:
            break
        if prohibido and any(tuple(w[j:j + K]) in prohibido and len(set(w[j:j + K])) > 4 for j in range(CTX - K)):
            malas += 1
            continue
        vs.append([BOS, *w])
    return vs, malas


def textos(a):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(Path(a.modelo) / "tokenizer.json"))
    for i, t in ((INI, "<|start|>"), (MSG, "<|message|>"), (EOT, "<|eot|>")):
        if tk.token_to_id(t) != i:
            raise SystemExit(f"[ERROR] {t} no es el token {i}: el tokenizador no es el de Muse-Glimmer")
    rnd, sp = random.Random(20261221), Path(sysconfig.get_paths()["purelib"])

    def enc(s):
        return tk.encode(s, add_special_tokens=False).ids

    def lineas(n):
        v = [x for x in pq.read_table(Path(a.parquet) / f"{n}.parquet").column(0).to_pylist()[0].split("\n") if x.strip()]
        rnd.shuffle(v)
        return v

    def llano(n):
        return [enc(v + "\n\n") for v in lineas(n)]

    def mitad_chat(n):
        return [[INI, *enc("user"), MSG, *enc(x.strip()), EOT, INI, *enc("assistant")] if i % 2 else enc(x + "\n\n") for i, x in enumerate(lineas(n))]

    def codigo():
        r = []
        for lib, ext in LIBRERIAS:
            fs = [f for e in ext for f in sorted((sp / lib).rglob(e)) if 3000 < f.stat().st_size < 80000]
            rnd.shuffle(fs)
            r += fs[:90]
        rnd.shuffle(r)
        return [enc(f.read_text(encoding="utf-8", errors="ignore")[:16000] + "\n\n") for f in r]

    prohibido = set()
    for f in a.excluir:
        e = enc(Path(f).read_text(encoding="utf-8", errors="ignore"))
        prohibido |= {tuple(e[i:i + K]) for i in range(len(e) - K + 1)}
    mezcla = {"codigo_real": (0.30, codigo()), "code": (0.08, mitad_chat("code_micro")), "tools": (0.12, mitad_chat("tools_micro")),
              "math": (0.08, mitad_chat("math_micro")), "en": (0.17, llano("text_en_medium")), "es": (0.12, llano("text_es_medium")),
              **{x: (0.13 / len(IDIOMAS), llano(f"text_{x}_micro")) for x in IDIOMAS}}
    A, B, info = [], [], {}
    for n, (p, docs) in mezcla.items():
        vs, malas = ventanas(docs, prohibido)
        q = min(round(p * N), len(vs) // 2)
        rnd.shuffle(vs)
        A += vs[:q]
        B += vs[q:2 * q]
        info[n] = {"pedidas": round(p * N), "por_tanda": q, "disponibles": len(vs), "descartadas": malas}
        print(f"{n:12s}", info[n], flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for n, v in (("A", A), ("B", B)):
        rnd.shuffle(v)
        x = np.array(v, dtype=np.int32)
        x.tofile(out / f"calib_muse_{n}.bin")
        info[n] = {"ventanas": len(v), "tokens_distintos": int(len(np.unique(x)))}
        print(n, info[n])
    (out / "calib_muse.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def fusionar(a):
    import torch
    A, B, S = Path(a.a), Path(a.b), Path(a.salida)
    S.mkdir(parents=True, exist_ok=True)
    capas = sorted(A.glob("model.language_model.layers.*.pt"), key=lambda f: int(f.stem.rsplit(".", 1)[1]))
    if not capas or [f.name for f in capas if not (B / f.name).exists()]:
        raise SystemExit("[ERROR] Las dos carpetas no tienen las mismas capas")
    for f in capas:
        if (S / f.name).exists():
            continue
        x, y = (torch.load(d / f.name, map_location="cpu", weights_only=False) for d in (A, B))
        g = {}
        for k, u in x["grupos"].items():
            v = y["grupos"][k]
            n = u["n"] + v["n"]
            g[k] = {"H": u["H"].mul_(u["n"] / n).add_(v["H"], alpha=v["n"] / n), "n": n}
            if not torch.isfinite(g[k]["H"]).all():
                raise SystemExit(f"[ERROR] {f.name}, {k}: valores no finitos")
        tmp = S / (f.name + ".tmp")
        torch.save({"grupos": g, "meta": {**x["meta"], "tokens": g["attn_in"]["n"], "fusion": [A.name, B.name]}}, tmp)
        tmp.replace(S / f.name)
        print(f"  {f.stem}: {g['attn_in']['n']} tokens", flush=True)
    print("[OK] fusion en", S)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="orden", required=True)
    p = sub.add_parser("textos")
    p.add_argument("--modelo", required=True)
    p.add_argument("--parquet", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--excluir", nargs="*", default=[])
    p.set_defaults(f=textos)
    p = sub.add_parser("fusionar")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("salida")
    p.set_defaults(f=fusionar)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
