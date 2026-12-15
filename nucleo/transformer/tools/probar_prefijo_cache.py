# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
probar_prefijo_cache.py - valida la reutilizacion del prefijo del prompt (prefijo_cache.py) en GPU con el 27B real.

Simula un agente: turno 1 = [system largo, user], turno 2 = turno 1 + respuesta del modelo + otro user (el prompt 2
empieza exactamente por el prompt 1). Para cada decodificador (kv4 normal y MTP+kv4) comprueba:
  1. el turno 2 CON prefijo reutilizado genera EXACTAMENTE los mismos tokens que el turno 2 en frio (greedy);
  2. cuanto tiempo se ahorra hasta el primer token;
  3. los casos limite: mismo prompt otra vez, prompt sin relacion, prompt que cambia cerca del final.

Uso: python -m nucleo.transformer.tools.probar_prefijo_cache [--xeiron X] [--tokens-sistema 8000] [--ctx 16384]
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from nucleo.transformer.tools import generate_qwen_xeiron as gq


def texto_largo(tok, objetivo_tokens: int) -> str:
    """Documentacion real del repo hasta ~objetivo_tokens tokens (contexto de agente realista, no relleno repetido)."""
    trozos, total = [], 0
    for ruta in sorted((_ROOT / "docs").rglob("*.md")) + [_ROOT / "README.md"]:
        try:
            t = ruta.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        n = len(tok(t).input_ids)
        if n > 6000:                      # los documentos enormes se recortan
            t = t[:len(t) * 6000 // n]
            n = 6000
        trozos.append(f"### {ruta.name}\n{t}")
        total += n
        if total >= objetivo_tokens:
            break
    return "\n\n".join(trozos)


def ids_de(tok, msgs, dev):
    txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(txt, return_tensors="pt").input_ids.to(dev)


def gen(dec, ids, n_tok, reutilizar):
    """(tokens, segundos hasta el primer token, segundos totales)."""
    t0 = time.perf_counter()
    marca = {}

    def on_token(_t):
        marca.setdefault("t1", time.perf_counter())

    torch.cuda.synchronize()
    sal = dec.generar(ids, n_tok, eos_token_id=None, temperature=0.0, on_token=on_token, reutilizar=reutilizar)
    torch.cuda.synchronize()
    return sal.tolist(), marca["t1"] - t0, time.perf_counter() - t0


def igual(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def crear(modelo, ctx, con_mtp):
    gq.CONFIG_DEC.update(kv4=True, ctx=ctx, mtp_k="2", mtp_ks=None, mtp_bits=None)
    ruta = gq.resolver_ruta_mtp(str(_ROOT / "models" / "Qwen3.8-27B-text"), "bf16") if con_mtp else None
    return gq.crear_decodificador(modelo, ctx, ruta)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xeiron", default=str(_ROOT / "models-export/qwen3.8_27b/qwen3.8_27b_vbr3p0_3b.xeiron"))
    ap.add_argument("--base", default=str(_ROOT / "models/Qwen3.8-27B-text"))
    ap.add_argument("--tokens-sistema", type=int, default=8000)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()

    tok, modelo = gq.cargar_modelo_xeiron(a.xeiron, a.base, device="cuda")
    dev = "cuda"
    sistema = "Eres un agente de programacion. Contexto del proyecto:\n\n" + texto_largo(tok, a.tokens_sistema)
    q1 = "Resume en tres frases que es XEIRON y como se usa."
    q2 = "Ahora dime en dos frases cual es la ventaja principal de reutilizar el prefijo."
    fallos = 0

    for nombre, con_mtp in (("kv4", False), ("mtp-kv4", True)):
        print(f"\n{'=' * 78}\n DECODIFICADOR {nombre}\n{'=' * 78}")
        dec = crear(modelo, a.ctx, con_mtp)
        assert dec.soporta_prefijo
        m1 = [{"role": "system", "content": sistema}, {"role": "user", "content": q1}]
        ids1 = ids_de(tok, m1, dev)
        # calentamiento (captura de grafos), sin reutilizacion
        gen(dec, ids1, 4, False)

        r1, ttft1, tt1 = gen(dec, ids1, a.n, True)                 # turno 1 (frio, deja instantaneas)
        resp1 = tok.decode(r1, skip_special_tokens=True)
        m2 = m1 + [{"role": "assistant", "content": resp1}, {"role": "user", "content": q2}]
        ids2 = ids_de(tok, m2, dev)
        lcp = next((i for i in range(min(ids1.shape[1], ids2.shape[1])) if ids1[0, i] != ids2[0, i]), min(ids1.shape[1], ids2.shape[1]))
        print(f" prompt1 {ids1.shape[1]} tok | prompt2 {ids2.shape[1]} tok | prefijo comun {lcp} tok")
        print(f" turno 1 (frio):                TTFT {ttft1:6.2f}s")

        w2, ttftw, _ = gen(dec, ids2, a.n, True)                   # turno 2 con prefijo reutilizado
        c2, ttftc, _ = gen(dec, ids2, a.n, False)                  # turno 2 en frio (referencia)
        d = igual(w2, c2)
        print(f" turno 2 CON prefijo:           TTFT {ttftw:6.2f}s   | {dec._prefijo.resumen()}")
        print(f" turno 2 en frio (referencia):  TTFT {ttftc:6.2f}s   | aceleracion {ttftc / ttftw:.1f}x")
        print(f" tokens identicos a la referencia: {'SI (' + str(len(w2)) + '/' + str(len(w2)) + ')' if d is None else 'NO, primer fallo en el token ' + str(d)}")
        if d is not None:
            fallos += 1
            print("   caliente:", repr(tok.decode(w2[max(0, d - 3):d + 6])), "\n   frio:    ", repr(tok.decode(c2[max(0, d - 3):d + 6])))

        # casos limite --------------------------------------------------------------------------
        gen(dec, ids2, 4, True)                                    # deja el registro en ids2
        w3, t3, _ = gen(dec, ids2, a.n, True)                      # EXACTAMENTE el mismo prompt otra vez
        d = igual(w3, c2)
        print(f" mismo prompt otra vez:         TTFT {t3:6.2f}s   | identico a la referencia: {'SI' if d is None else 'NO (token ' + str(d) + ')'}")
        fallos += d is not None

        ids3 = ids_de(tok, [{"role": "user", "content": "Escribe un haiku sobre el mar."}], dev)
        w4, t4, _ = gen(dec, ids3, 24, True)                       # prompt sin relacion: nada que reutilizar
        c4, _, _ = gen(dec, ids3, 24, False)
        d = igual(w4, c4)
        print(f" prompt sin relacion:           TTFT {t4:6.2f}s   | identico: {'SI' if d is None else 'NO (token ' + str(d) + ')'}")
        fallos += d is not None

        # el final del prompt cambia (p. ej. el cliente recorta o reescribe la ultima parte del historial)
        gen(dec, ids2, 4, True)
        cola = ids2.clone()
        cola[0, -40:-30] = (cola[0, -40:-30] + 7) % 200000        # altera 10 tokens a ~35 del final
        w5, t5, _ = gen(dec, cola, a.n, True)
        c5, tc5, _ = gen(dec, cola, a.n, False)
        d = igual(w5, c5)
        print(f" final modificado (usa la instantanea intermedia): TTFT {t5:6.2f}s vs {tc5:6.2f}s frio | identico: {'SI' if d is None else 'NO (token ' + str(d) + ')'}")
        fallos += d is not None

        del dec
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n{'RESULTADO: TODO IDENTICO A LA REFERENCIA' if fallos == 0 else f'RESULTADO: {fallos} caso(s) con diferencias'}")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
