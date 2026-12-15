# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
medir_limites_servidor.py - limites reales de memoria del decodificador del servidor XEIRON (kv4 / mtp-kv4).

Un proceso NUEVO por configuracion (asignador limpio). Cada uno carga el modelo y crea el decodificador con las
mismas funciones que el servidor, calienta, hace un prefill de (contexto - reserva) tokens y genera una salida larga.
En Windows pasarse de VRAM no da error: WDDM desborda a RAM y todo va 10-30x mas lento. Se vigila por dos vias:
  - tiempo por trozo de prefill (> FACTOR x la mediana de los primeros trozos) y velocidad de generacion;
  - memoria compartida de GPU del proceso (contador de Windows), que crece al desbordar.
El primer tamano que desborda corta la serie de su variante. Limite duro de tiempo por configuracion.

  python medir_limites_servidor.py                      # lanza la serie completa (usa la GPU)
  python medir_limites_servidor.py --ensayo             # solo comprueba rutas, prompts y estimacion; NO usa la GPU
  python medir_limites_servidor.py --configs mtp-kv4:65536,kv4:98304 --nuevos 2048
  python medir_limites_servidor.py --configs mtp-kv4:81920:2048,mtp-kv4:81920:1024   # 3er campo: trozo de prefill
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

CONFIGS = "mtp-kv4:65536,mtp-kv4:73728,mtp-kv4:81920,mtp-kv4:90112,kv4:98304"
GB = 1024 ** 3


def argumentos():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xeiron", default="models-export/qwen3.8_27b/Qwen3.8-27B-A3-G16.xeiron")
    ap.add_argument("--base", default="models-work/xeiron_runtime_Qwen3.8-27B-A3-G16")
    ap.add_argument("--configs", default=CONFIGS, help="variante:contexto[:trozo_prefill] separados por comas")
    ap.add_argument("--reserva", type=int, default=8192, help="el prompt mide contexto - reserva")
    ap.add_argument("--nuevos", type=int, default=2048, help="tokens a generar (maximo reserva - 8)")
    ap.add_argument("--mtp-k", default="2")
    ap.add_argument("--factor-lento", type=float, default=4.0, help="un trozo de prefill > factor x mediana inicial = desborde")
    ap.add_argument("--min-trozo-s", type=float, default=20.0, help="... y ademas dura al menos esto")
    ap.add_argument("--tok-s-minimo", type=float, default=8.0, help="por debajo, la generacion se da por desbordada")
    ap.add_argument("--max-compartida-gb", type=float, default=0.75, help="crecimiento de memoria compartida tras cargar que se da por desborde")
    ap.add_argument("--limite-s", type=int, default=1200, help="limite duro por configuracion (carga incluida)")
    ap.add_argument("--vram-libre-gb", type=float, default=14.5, help="VRAM libre exigida antes de empezar")
    ap.add_argument("--salida", default=None, help="carpeta de resultados (defecto logs/limites_<fecha>)")
    ap.add_argument("--ensayo", action="store_true", help="no usa la GPU")
    ap.add_argument("--hijo", default=None, help=argparse.SUPPRESS)
    return ap.parse_args()


# ---- memoria ---------------------------------------------------------------------------------------
def handle_5070():
    import pynvml
    pynvml.nvmlInit()
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        if "5070" in str(pynvml.nvmlDeviceGetName(h)):
            return pynvml, h
    return pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)


def memoria_proceso(pid: int):
    """(dedicada, compartida) en bytes del proceso segun los contadores GPU de Windows; None si no se pueden leer.
    Con dos GPU hay una instancia por adaptador: se queda la de mas memoria dedicada."""
    orden = ("Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | "
             f"Where-Object {{ $_.Name -like 'pid_{pid}_*' }} | "
             "ForEach-Object { '{0} {1}' -f $_.DedicatedUsage, $_.SharedUsage }")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", orden], capture_output=True, text=True, timeout=30)
        filas = [tuple(int(x) for x in l.split()) for l in r.stdout.splitlines() if l.strip()]
        return max(filas) if filas else None
    except Exception:
        return None


class Vigilante(threading.Thread):
    """Muestrea la VRAM del adaptador (NVML, 0.2 s) y la memoria del proceso (contador de Windows, ~3 s)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.nv, self.h = handle_5070()
        self.fin = threading.Event()
        self.reiniciar()
        self.ultima = None
        self.start()

    def reiniciar(self):
        self.pico_nvml = self.pico_dedicada = self.pico_compartida = 0

    def usada(self):
        return self.nv.nvmlDeviceGetMemoryInfo(self.h).used

    def run(self):
        threading.Thread(target=self._contadores, daemon=True).start()
        while not self.fin.wait(0.2):
            self.pico_nvml = max(self.pico_nvml, self.usada())

    def _contadores(self):
        while not self.fin.wait(1.0):
            m = memoria_proceso(os.getpid())
            if m:
                self.ultima = m
                self.pico_dedicada = max(self.pico_dedicada, m[0])
                self.pico_compartida = max(self.pico_compartida, m[1])

    def foto(self):
        return {"vram_adaptador_gb": self.pico_nvml / GB, "dedicada_proceso_gb": self.pico_dedicada / GB,
                "compartida_proceso_gb": self.pico_compartida / GB}


def texto_largo(tok, n: int) -> list:
    # Texto de relleno: la documentacion del repositorio, repetida las veces que haga falta (solo importa la longitud).
    ids, fuentes = [], sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"]
    while True:
        for f in fuentes:
            ids += tok(f.read_text(encoding="utf-8", errors="replace"), add_special_tokens=False).input_ids
            if len(ids) >= n:
                return ids[:n]



def construir_prompt(tok, n: int):
    """Documento largo + peticion de respuesta extensa, con la plantilla de chat (razonamiento apagado)."""
    pet = ("\n\nEscribe un informe muy extenso y detallado del documento anterior, seccion por seccion, "
           "sin omitir cifras ni nombres.")
    aguja = " Dato importante: el codigo de acceso del laboratorio es 7419-ZETA. "
    final = "\nEmpieza el informe diciendo el codigo de acceso del laboratorio."

    def montar(cuerpo):
        doc = tok.decode(cuerpo[:len(cuerpo) // 5]) + aguja + tok.decode(cuerpo[len(cuerpo) // 5:])
        s = tok.apply_chat_template([{"role": "user", "content": doc + pet + final}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        return tok(s, add_special_tokens=False).input_ids

    base = texto_largo(tok, n)
    largo = n - 200
    for _ in range(4):
        ids = montar(base[:largo])
        largo += n - len(ids)
        if abs(n - len(ids)) <= 4:
            break
    return ids


# ---- una configuracion (proceso hijo) --------------------------------------------------------------
def partir(c: str):
    """'variante:contexto[:trozo]' -> (variante, contexto, trozo o None = el del decodificador)."""
    p = c.split(":")
    return p[0], int(p[1]), int(p[2]) if len(p) > 2 else None


def nombre_json(variante, ctx, trozo):
    return f"{variante}_{ctx}{f'_t{trozo}' if trozo else ''}.json"


def medir(a):
    variante, ctx, trozo = partir(a.hijo)
    fichero = Path(a.salida) / nombre_json(variante, ctx, trozo)
    r = {"variante": variante, "ctx": ctx, "estado": "iniciado"}

    def guardar(estado=None):
        if estado:
            r["estado"] = estado
        fichero.write_text(json.dumps(r, indent=1), encoding="utf-8")

    guardar()
    import torch
    from nucleo.transformer.tools import generate_qwen_xeiron as g

    v = Vigilante()
    r["vram_antes_gb"] = v.usada() / GB
    xeiron, base = str(ROOT / a.xeiron), str(ROOT / a.base)
    t0 = time.perf_counter()
    tok, modelo = g.cargar_modelo_xeiron(xeiron, base, device="cuda")
    r["carga_s"] = time.perf_counter() - t0
    mtp = variante.startswith("mtp")
    g.CONFIG_DEC.update(kv4=True, ctx=ctx, mtp_k=a.mtp_k, mtp_ks=None, mtp_bits=None)
    dec = g.crear_decodificador(modelo, ctx, g.resolver_ruta_mtp(base, None, xeiron) if mtp else None)
    if trozo:
        dec.trozo = trozo                                   # solo lo lee el prefill (aqui no se reutiliza prefijo)
    r["trozo"] = dec.trozo
    r["kv_gb"] = dec.rt.bytes_cache() / GB
    r["kv_bytes_por_token"] = dec.rt.bytes_cache() / ctx

    dec.generar(tok("Hola, ¿qué tal?", return_tensors="pt").input_ids, 8, temperature=0.0)      # captura de grafos
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    time.sleep(6)
    cargada = v.usada()
    base_comp = v.ultima[1] if v.ultima else None
    r["vram_cargado_gb"] = cargada / GB
    r["torch_reservado_cargado_gb"] = torch.cuda.memory_reserved() / GB
    r["compartida_cargado_gb"] = None if base_comp is None else base_comp / GB
    r["libre_tras_cargar_gb"] = (v.nv.nvmlDeviceGetMemoryInfo(v.h).total - cargada) / GB
    guardar("cargado")

    ids = construir_prompt(tok, ctx - a.reserva)
    nuevos = min(a.nuevos, a.reserva - 8)
    r["tokens_prompt"], r["nuevos_pedidos"] = len(ids), nuevos

    # tiempo por trozo de prefill: un gancho en el tronco mide cada pasada larga
    trozos, marca, motivo = [], [0.0], []
    dec.abortar = threading.Event()

    def antes(mod, args, kwargs):
        marca[0] = time.perf_counter()

    def despues(mod, args, kwargs, salida):
        x = kwargs.get("inputs_embeds")
        if x is None or x.shape[1] <= 16:
            return
        torch.cuda.synchronize()
        dt = time.perf_counter() - marca[0]
        trozos.append(dt)
        r["trozos_prefill_s"] = [round(t, 3) for t in trozos]
        comp = v.pico_compartida
        print(f"    trozo {len(trozos):3d}: {dt:6.2f} s | VRAM {v.usada() / GB:5.2f} GB | compartida {comp / GB:4.2f} GB", flush=True)
        if len(trozos) > 5:
            med = statistics.median(trozos[1:6])
            if dt > max(a.factor_lento * med, a.min_trozo_s):
                motivo.append(f"trozo {len(trozos)} tardo {dt:.1f} s frente a {med:.1f} s iniciales")
        if base_comp is not None and comp - base_comp > a.max_compartida_gb * GB:
            motivo.append(f"memoria compartida +{(comp - base_comp) / GB:.2f} GB")
        guardar()
        if motivo:
            dec.abortar.set()

    ganchos = [dec.m.model.register_forward_pre_hook(antes, with_kwargs=True),
               dec.m.model.register_forward_hook(despues, with_kwargs=True)]

    ts = []
    pico = {}

    class Lento(Exception):
        pass

    def al_token(_):
        ts.append(time.perf_counter())
        if len(ts) == 1:                                    # fin del prefill
            pico.update(v.foto(), torch_reservado_gb=torch.cuda.max_memory_reserved() / GB,
                        torch_asignado_gb=torch.cuda.max_memory_allocated() / GB)
            r["prefill"] = dict(pico)
            r["prefill_s"] = ts[0] - t_ini
            r["prefill_tok_s"] = len(ids) / r["prefill_s"]
            guardar("prefill terminado")
            v.reiniciar()
            torch.cuda.reset_peak_memory_stats()
        elif len(ts) % 64 < 3 and len(ts) > 64:
            ritmo = 64 / max(1e-9, ts[-1] - ts[-min(len(ts), 65)])
            if ritmo < a.tok_s_minimo:
                motivo.append(f"generacion a {ritmo:.1f} tok/s")
                raise Lento()

    v.reiniciar()
    torch.cuda.reset_peak_memory_stats()
    if hasattr(dec, "stats"):
        dec.stats.update(ciclos=0, aceptados=0, emitidos=0)
    torch.cuda.synchronize()
    t_ini = time.perf_counter()
    salida = None
    try:
        salida = dec.generar(torch.tensor([ids]), nuevos, eos_token_id=None, temperature=0.0, on_token=al_token)
    except Lento:
        pass
    except Exception as e:                                  # incluye PrefillInterrumpido y OutOfMemoryError
        r["excepcion"] = f"{type(e).__name__}: {str(e)[:300]}"
    for h in ganchos:
        h.remove()
    if len(ts) > 1:
        r["gen_tokens"] = len(ts)
        r["gen_tok_s"] = (len(ts) - 1) / (ts[-1] - ts[0])
        n = min(256, len(ts) - 1)
        r["gen_tok_s_primeros"] = n / (ts[n] - ts[0])
        r["gen_tok_s_ultimos"] = n / (ts[-1] - ts[-1 - n])
        r["generacion"] = dict(v.foto(), torch_reservado_gb=torch.cuda.max_memory_reserved() / GB)
        if getattr(dec, "stats", {}).get("ciclos"):
            r["mtp_tokens_por_ciclo"] = dec.stats["emitidos"] / dec.stats["ciclos"]
        if r["gen_tok_s"] < a.tok_s_minimo:
            motivo.append(f"generacion a {r['gen_tok_s']:.1f} tok/s")
    if salida is not None:
        t = tok.decode(salida, skip_special_tokens=True)
        r["aguja"], r["inicio_respuesta"], r["final_respuesta"] = "7419" in t, t[:200], t[-200:]
    comp_pico = max(r.get(k, {}).get("compartida_proceso_gb", 0) for k in ("prefill", "generacion"))
    if base_comp is not None and comp_pico - base_comp / GB > a.max_compartida_gb:
        motivo.append(f"memoria compartida +{comp_pico - base_comp / GB:.2f} GB")
    if motivo or "excepcion" in r:
        r["motivo"] = sorted(set(motivo)) or [r["excepcion"]]
        guardar("DESBORDA" if motivo or "OutOfMemory" in r.get("excepcion", "") else "ERROR")
    else:
        guardar("OK")
    v.fin.set()


# ---- serie -----------------------------------------------------------------------------------------
def tabla(res: list) -> str:
    cab = ("| Variante | ctx | Trozo | KV GB | VRAM cargado | Pico prefill | Pico torch | Compartida pico | Prefill s "
           "| tok/s prefill | tok/s salida | Estado |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
    for r in res:
        p = r.get("prefill", {})
        cab += (f"| {r['variante']} | {r['ctx']} | {r.get('trozo', '-')} | {f(r.get('kv_gb'))} | {f(r.get('vram_cargado_gb'))} | "
                f"{f(p.get('vram_adaptador_gb'))} | {f(p.get('torch_reservado_gb'))} | {f(p.get('compartida_proceso_gb'))} | {f(r.get('prefill_s'), 1)} | "
                f"{f(r.get('prefill_tok_s'), 0)} | {f(r.get('gen_tok_s'), 1)} | {r.get('estado')} "
                f"{'; '.join(r.get('motivo', []))} |\n")
    return cab


def main():
    a = argumentos()
    if a.hijo:
        return medir(a)
    configs = [c.strip() for c in a.configs.split(",") if c.strip()]
    for ruta in (a.xeiron, a.base):
        if not (ROOT / ruta).exists():
            sys.exit(f"[ERROR] no existe {ROOT / ruta}")
    if a.ensayo:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(ROOT / a.base))
        for c in configs:
            variante, ctx, trozo = partir(c)
            n = ctx - a.reserva
            ids = construir_prompt(tok, n)
            capas = 16 + (1 if variante.startswith("mtp") else 0)
            kv = capas * 4 * 2 * 132 * ctx / GB
            print(f"{variante:8s} ctx {ctx}: prompt {len(ids)} tokens (objetivo {n}), salida {min(a.nuevos, a.reserva - 8)}, "
                  f"trozo {trozo or 'por defecto'}, KV estimada {kv:.2f} GB")
        print(f"memoria del proceso (contador de Windows) de este PID: {memoria_proceso(os.getpid())}")
        print("[ENSAYO] sin GPU: correcto.")
        return
    nv, h = handle_5070()
    libre = nv.nvmlDeviceGetMemoryInfo(h).free / GB
    if libre < a.vram_libre_gb:
        sys.exit(f"[ERROR] solo hay {libre:.1f} GB libres en la 5070 Ti (hacen falta {a.vram_libre_gb}). "
                 "Cierra la ventana del servidor XEIRON, ComfyUI y cualquier forja, y repite.")
    carpeta = Path(a.salida) if a.salida else ROOT / "logs" / f"limites_{datetime.datetime.now():%y%m%d_%H%M}"
    carpeta.mkdir(parents=True, exist_ok=True)
    res, cortadas = [], set()
    for c in configs:
        variante, ctx, trozo = partir(c)
        if (variante, trozo) in cortadas:
            print(f"\n=== {c}: OMITIDA (un contexto menor de {variante} ya desbordo)", flush=True)
            continue
        print(f"\n=== {c} === ({datetime.datetime.now():%H:%M:%S})", flush=True)
        fichero = carpeta / nombre_json(variante, ctx, trozo)
        orden = [sys.executable, "-u", __file__, "--hijo", c, "--salida", str(carpeta), "--xeiron", a.xeiron,
                 "--base", a.base, "--reserva", str(a.reserva), "--nuevos", str(a.nuevos), "--mtp-k", a.mtp_k,
                 "--factor-lento", str(a.factor_lento), "--min-trozo-s", str(a.min_trozo_s),
                 "--tok-s-minimo", str(a.tok_s_minimo), "--max-compartida-gb", str(a.max_compartida_gb)]
        p = subprocess.Popen(orden, cwd=str(ROOT))
        expirado = False
        try:
            p.wait(timeout=a.limite_s)
        except subprocess.TimeoutExpired:
            expirado = True
        finally:
            if p.poll() is None:                    # solo el arbol de ESTE proceso (el python del venv lanza un hijo)
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
                p.wait()
        r = json.loads(fichero.read_text(encoding="utf-8")) if fichero.exists() else {"variante": variante, "ctx": ctx}
        if expirado:
            r["estado"], r["motivo"] = "DESBORDA", [f"limite de {a.limite_s} s superado (ultimo estado: {r.get('estado')})"]
        elif p.returncode != 0:
            r["estado"], r["motivo"] = "ERROR", [f"el proceso salio con codigo {p.returncode}"]
        fichero.write_text(json.dumps(r, indent=1), encoding="utf-8")
        res.append(r)
        (carpeta / "tabla.md").write_text(tabla(res), encoding="utf-8")
        print(tabla(res), flush=True)
        if r["estado"] == "ERROR":
            sys.exit("[ERROR] fallo que no es de memoria: se para la serie.")
        if r["estado"] != "OK":
            cortadas.add((variante, trozo))
        time.sleep(15)                              # que el driver libere la VRAM antes de la siguiente
    print(f"\nResultados en {carpeta}")


if __name__ == "__main__":
    main()
