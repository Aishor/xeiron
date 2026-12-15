# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
medir_vision_servidor.py
===============================================================================
Prueba y mide la vision y el MTP conmutables del servidor XEIRON con los ficheros unicos del 27B. Por cada combinacion modelo x
variante x vision arranca un servidor limpio (recargar en el mismo proceso deja ~160 MiB por recarga), lo cierra al terminar y anota: VRAM cargado, VRAM pico (muestreo de nvidia-smi
cada 50 ms, TODA la GPU), respuesta a texto, descripcion de imagenes y tok/s. Comprueba ademas que el texto greedy sin imagenes es
identico con la vision apagada y encendida.

Uso: python -m nucleo.transformer.tools.medir_vision_servidor --modelos Qwen3.8-27B-A3-S --variantes mtp-kv4 --visiones off demanda residente
       --ctx 65536 --imagenes a.png b.png [--largo 60000] --json-out salida.json
===============================================================================
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def post(url: str, cuerpo: dict, t: float = 1800):
    r = urllib.request.Request(url, json.dumps(cuerpo).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=t) as f:
            return f.status, json.loads(f.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


class Vram:
    """Maximo de memory.used (GPU 0) mientras esta abierto."""

    def __enter__(self):
        self.max = 0
        self.p = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "50"],
                                  stdout=subprocess.PIPE, text=True)
        self.h = threading.Thread(target=self._leer, daemon=True)
        self.h.start()
        time.sleep(0.4)
        return self

    def _leer(self):
        for l in self.p.stdout:
            if l.strip().isdigit():
                self.max = max(self.max, int(l))

    def __exit__(self, *a):
        time.sleep(0.15)
        self.p.terminate()
        self.h.join(2)


def chat(base: str, modelo: str, contenido, n: int):
    t0 = time.perf_counter()
    with Vram() as v:
        st, r = post(f"{base}/v1/chat/completions", {"model": modelo, "messages": [{"role": "user", "content": contenido}], "max_tokens": n,
                                                     "temperature": 0})
    dt = time.perf_counter() - t0 - 0.55
    if st != 200:
        return {"error": r, "http": st, "pico_mib": v.max}
    return {"texto": r["choices"][0]["message"]["content"], "tokens_prompt": r["usage"]["prompt_tokens"],
            "tokens": r["usage"]["completion_tokens"], "s": round(dt, 2), "pico_mib": v.max}


def arrancar(base: str, ctx):
    puerto = base.rsplit(":", 1)[1]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "XEIRON_AUTO_LOAD": "", "PYTHONUTF8": "1", "TRITON_DEFAULT_FP_FUSION": "1",
           "XEIRON_DEFAULT_MAX_TOKENS": "512"}
    log = open(Path("logs") / f"medir_vision_{time.strftime('%y%m%d_%H%M%S')}.txt", "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, "-m", "nucleo.transformer.server.main", "--port", puerto, "--no-panel"],
                         stdout=log, stderr=subprocess.STDOUT, env=env)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"{base}/health", timeout=2).read()
            return p
        except OSError:
            if p.poll() is not None:
                break
            time.sleep(1)
    p.kill()
    sys.exit(f"[ERROR] el servidor no arranco: ver {log.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="http://127.0.0.1:8099")
    ap.add_argument("--modelos", nargs="+", required=True)
    ap.add_argument("--variantes", nargs="+", default=["mtp-kv4"])
    ap.add_argument("--visiones", nargs="+", default=["off", "demanda", "residente"])
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--imagenes", nargs="+", required=True)
    ap.add_argument("--largo", type=int, default=0, help="prompt de relleno de ~N tokens: pico con el contexto lleno (con imagen si hay vision)")
    ap.add_argument("--json-out", required=True)
    a = ap.parse_args()
    urls = ["data:image/png;base64," + base64.b64encode(Path(f).read_bytes()).decode() for f in a.imagenes]
    res, textos = [], {}
    for m in a.modelos:
        for var in a.variantes:
            for vis in a.visiones:
                srv = arrancar(a.base, a.ctx)
                with Vram() as v:
                    st, c = post(f"{a.base}/xeiron/load", {"model_id": m, "variant": var, "vision": vis, "ctx": a.ctx})
                f = {"modelo": m, "variante": var, "vision": vis, "ctx": a.ctx, "carga": c, "pico_carga_mib": v.max}
                print(f"\n=== {m} | {var} | vision {vis} | {c}", flush=True)
                if st == 200:
                    f["texto"] = chat(a.base, m, "Explica en un parrafo que es la fotosintesis.", 200)
                    ref = textos.setdefault((m, var), f["texto"].get("texto"))
                    f["texto_identico_a_vision_off"] = f["texto"].get("texto") == ref
                    f["imagenes"] = [{"fichero": Path(i).name, **chat(a.base, m, [{"type": "image_url", "image_url": {"url": u}},
                                      {"type": "text", "text": "Describe esta imagen en dos frases."}], 160)} for i, u in zip(a.imagenes, urls)]
                    if len(urls) > 1:
                        f["varias"] = chat(a.base, m, [{"type": "image_url", "image_url": {"url": u}} for u in urls[:4]]
                                           + [{"type": "text", "text": "Di en una frase por imagen que aparece en cada una, en orden."}], 250)
                    f["texto_despues"] = chat(a.base, m, "Explica en un parrafo que es la fotosintesis.", 200).get("texto") == f["texto"].get("texto")
                    if a.largo:
                        rell = " ".join(f"Dato {i}: el valor es {i * 37 % 1000}." for i in range(a.largo // 14))
                        cont = [{"type": "text", "text": rell}] + ([{"type": "image_url", "image_url": {"url": urls[0]}}] if vis != "off" else [])
                        f["largo"] = chat(a.base, m, cont + [{"type": "text", "text": "Cual es el valor del dato 100? Y, si hay imagen, que muestra?"}], 80)
                    print(json.dumps({k: v for k, v in f.items() if k != "carga"}, ensure_ascii=False, indent=1), flush=True)
                srv.kill()
                srv.wait()
                time.sleep(2)
                res.append(f)
                Path(a.json_out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
