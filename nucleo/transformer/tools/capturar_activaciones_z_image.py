# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
capturar_activaciones_z_image.py
===============================================================================
XEIRON: captura de activaciones de ENTRADA de las capas lineales de Z-Image-Turbo (modelo denso BF16, bucle de
difusion real de 8 pasos) para el experimento del CODIFICADOR PONDERADO (error de la SALIDA `W.x`, no del peso).

Dos modos, con prompts DISJUNTOS entre si y de los del tribunal (para no evaluar sobre lo que se calibro):

  --modo calib : acumula, por grupo de entrada, E[x^2] por canal, media de |x| y la matriz de Gram H = E[x x^T]
                 (para ponderacion diagonal, "nivel 1", y compensacion tipo GPTQ, "nivel 2").
  --modo valid : guarda una submuestra aleatoria de vectores de activacion x (fp16) para MEDIR el error de salida
                 ||(W-Q) x||^2 / ||W x||^2 de cada codificador sobre datos que el codificador no vio.

Grupos de entrada por capa N (los que comparten el mismo x):
    layers.N.attn_in     entrada de to_q / to_k / to_v
    layers.N.attn_out_in entrada de to_out.0
    layers.N.ffn_in      entrada de feed_forward.w1 / w3
    layers.N.ffn_hid_in  entrada de feed_forward.w2

Uso:
    python -m nucleo.transformer.tools.capturar_activaciones_z_image --modo calib \\
        --embeds-dir "models-work/embeddings Z-Image-calib" --out models-work/calibracion/z_image_calib.pt
    python -m nucleo.transformer.tools.capturar_activaciones_z_image --modo valid \\
        --embeds-dir "models-work/embeddings Z-Image-valid" --out models-work/calibracion/z_image_valid.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nucleo.transformer.tools.calibrar_activaciones import cargar_scheduler, cargar_transformer_denso  # noqa: E402

# modulo Linear cuya ENTRADA representa al grupo (to_k/to_v y w3 comparten x con to_q y w1)
# Por arquitectura: sufijos de modulo por grupo y prefijos de los bloques a enganchar.
#   z_image : layers.N (30) + context_refiner.N (2) + noise_refiner.N (2); w1/w3 comparten x, q/k/v comparten x
#   krea2   : transformer_blocks.N (28); q/k/v/to_gate comparten x (hidden_states normalizado), ff.gate/ff.up comparten x,
#             to_out.0 recibe la atencion ya multiplicada por sigmoid(gate), ff.down recibe silu(gate)*up
ARQUITECTURAS = {
    "z_image": {
        "grupos": {"attn_in": "attention.to_q", "attn_out_in": "attention.to_out.0",
                   "ffn_in": "feed_forward.w1", "ffn_hid_in": "feed_forward.w2"},
        "todas": [f"layers.{i}" for i in range(30)] + [f"context_refiner.{i}" for i in range(2)] + [f"noise_refiner.{i}" for i in range(2)],
        "prefijo_numerico": "layers",
    },
    "krea2": {
        "grupos": {"attn_in": "attn.to_q", "attn_out_in": "attn.to_out.0",
                   "ffn_in": "ff.gate", "ffn_hid_in": "ff.down"},
        "todas": [f"transformer_blocks.{i}" for i in range(28)],
        "prefijo_numerico": "transformer_blocks",
    },
}
GRUPOS = ARQUITECTURAS["z_image"]["grupos"]


def cargar_transformer_xeiron(model_dir: Path, xeiron_path: Path, device: str):
    """Transformer con los pesos de un .xeiron (p.ej. el 8b: error ~ -50 dB, indistinguible del denso para medir E[x^2]) cargado con
    el cargador de PRODUCCION (LinearCliffordPolar + kernel Triton). Sirve para modelos que no caben densos en la GPU (Krea2, 25.6 GB)."""
    import json
    import diffusers
    from accelerate import init_empty_weights
    from nucleo.transformer.Code_Triton import cargar_modelo

    cfg = json.load(open(model_dir / "transformer" / "config.json", encoding="utf-8"))
    cls = getattr(diffusers, cfg["_class_name"])
    with init_empty_weights():
        modelo = cls.from_config(cls.load_config(str(model_dir / "transformer"))).to(torch.bfloat16)
    cargar_modelo(modelo, str(xeiron_path), device=device)
    return modelo.eval()


class Captura:
    def __init__(self, modo: str, tokens_por_llamada: int, semilla_muestra: int = 0, sin_gram: bool = False, grupos=None):
        self.grupos = grupos or GRUPOS
        self.modo = modo
        self.sin_gram = sin_gram
        self.tpl = tokens_por_llamada
        self.gen = torch.Generator("cpu").manual_seed(semilla_muestra)
        self.suma_x2: Dict[str, torch.Tensor] = {}
        self.suma_abs: Dict[str, torch.Tensor] = {}
        self.gram: Dict[str, torch.Tensor] = {}
        self.n: Dict[str, int] = {}
        self.muestras: Dict[str, list] = {}
        self.handles = []

    def _hook(self, clave: str):
        def fn(module, args):
            x = args[0].detach()
            xf = x.reshape(-1, x.shape[-1])
            if self.modo == "calib":
                if clave not in self.suma_x2:
                    K = xf.shape[1]
                    if not self.sin_gram:
                        self.gram[clave] = torch.zeros(K, K, dtype=torch.float32, device=xf.device)
                    self.suma_x2[clave] = torch.zeros(K, dtype=torch.float64, device=xf.device)
                    self.suma_abs[clave] = torch.zeros(K, dtype=torch.float64, device=xf.device)
                    self.n[clave] = 0
                # Por trozos de filas: sin trozos, ff.down de Krea2 (5120 x 16384) creaba ~1.5 GB de temporales fp32/fp64 por llamada y,
                # con el 8b (13.4 GB) en una GPU de 16 GB, desbordaba la VRAM (WDDM -> memoria compartida, ~6x mas lento).
                # Suma parcial en fp32 por trozo (<=1024 filas) y acumulado en fp64: misma precision practica.
                for i in range(0, xf.shape[0], 1024):
                    xg = xf[i:i + 1024].float()
                    if not self.sin_gram:
                        self.gram[clave].addmm_(xg.T, xg)
                    self.suma_x2[clave] += (xg * xg).sum(dim=0).double()
                    self.suma_abs[clave] += xg.abs().sum(dim=0).double()
                    del xg
                self.n[clave] += xf.shape[0]
            else:
                sel = torch.randperm(xf.shape[0], generator=self.gen)[: self.tpl].to(xf.device)
                self.muestras.setdefault(clave, []).append(xf[sel].to(torch.float16).cpu())
        return fn

    def enganchar(self, transformer, prefijos):
        n = 0
        mods = dict(transformer.named_modules())
        for pre in prefijos:
            for grupo, sufijo in self.grupos.items():
                self.handles.append(mods[f"{pre}.{sufijo}"].register_forward_pre_hook(self._hook(f"{pre}.{grupo}")))
                n += 1
        print(f"  [*] {n} grupos de entrada enganchados en {len(prefijos)} bloques (modo {self.modo}{', sin Gram' if self.sin_gram else ''}).")

    def soltar(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


@torch.no_grad()
def capturar(args) -> None:
    from nucleo.transformer.tools.sondas_pipeline import crear_pipeline, generar

    device = "cuda"
    arq = ARQUITECTURAS[args.arch]
    if args.xeiron:
        print(f"  [*] Transformer desde {args.xeiron} (cargador de produccion)")
        transformer = cargar_transformer_xeiron(Path(args.model_dir), Path(args.xeiron), device)
    else:
        transformer = cargar_transformer_denso(Path(args.model_dir), device, cpu_offload=args.cpu_offload,
                                               profile_path=Path(args.profile) if args.profile else None)
    # Trayectoria con el pipeline real de diffusers (mismo calendario y CFG que produccion; con fusion y GEMM int8), no con MDL
    pipe = crear_pipeline(Path(args.model_dir), transformer, device)

    if args.capas == "todas":
        capas = list(arq["todas"])
    else:
        capas = [c if not c.isdigit() else f"{arq['prefijo_numerico']}.{c}" for c in args.capas.split(",")]

    embeds = sorted(Path(args.embeds_dir).glob("*_embeds.pt"))
    if args.limite > 0:
        embeds = embeds[: args.limite]
    if not embeds:
        raise SystemExit(f"No hay *_embeds.pt en {args.embeds_dir}")

    if args.por_bloque:
        _capturar_por_bloque(args, pipe, transformer, capas, embeds, arq, device)
        return

    cap = Captura(args.modo, args.tokens_por_llamada, sin_gram=args.sin_gram, grupos=arq["grupos"])
    cap.enganchar(transformer, capas)
    print(f"  [*] {len(embeds)} prompts x {args.steps} pasos, CFG {args.cfg}, semilla base {args.seed}")
    t0 = time.time()
    for i, ruta in enumerate(embeds, 1):
        data = torch.load(str(ruta), map_location="cpu", weights_only=False)
        generar(pipe, data, args.steps, args.cfg, args.seed + i, args.width, args.height, device)
        print(f"    [{i}/{len(embeds)}] {ruta.stem}  ({time.time() - t0:.0f}s)")
    cap.soltar()

    salida: Dict[str, dict] = {}
    if args.modo == "calib":
        for k in cap.suma_x2:
            n = cap.n[k]
            salida[k] = {"n": n, "h_diag": (cap.suma_x2[k] / n).float().cpu(), "mean_abs": (cap.suma_abs[k] / n).float().cpu()}
            if k in cap.gram:
                salida[k]["H"] = (cap.gram[k] / n).cpu()
        print("\n  Importancia por canal (h_j = E[x_j^2]); pares consecutivos (2j,2j+1) = los dos pesos de un plano polar:")
        print(f"  {'grupo':<26} {'K':>6} {'max/mediana':>12} {'%energia top1%':>15} {'razon par mediana':>18} {'razon par p90':>14}")
        for k, v in list(salida.items())[:16]:
            h = v["h_diag"]
            hs, _ = torch.sort(h, descending=True)
            top = hs[: max(1, len(h) // 100)].sum() / h.sum()
            par = h.view(-1, 2)
            razon = par.max(dim=1).values / par.min(dim=1).values.clamp(min=1e-20)
            print(f"  {k:<26} {len(h):>6} {(h.max() / h.median().clamp(min=1e-20)).item():12.1f} {100 * top.item():14.1f}% "
                  f"{razon.median().item():18.2f} {razon.quantile(0.9).item():14.2f}")
    else:
        for k, lst in cap.muestras.items():
            salida[k] = {"X": torch.cat(lst, dim=0)}
        print("  Muestras:", {k: tuple(v["X"].shape) for k, v in salida.items()})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"grupos": salida, "meta": {"modo": args.modo, "capas": capas, "steps": args.steps, "seed": args.seed,
                                           "embeds_dir": str(args.embeds_dir), "n_prompts": len(embeds)}}, str(out))
    print(f"\n  [OK] Guardado en {out}  ({out.stat().st_size / 1e6:.0f} MB)")


@torch.no_grad()
def _capturar_por_bloque(args, pipe, transformer, capas, embeds, arq, device) -> None:
    """Modo calib con la Gram COMPLETA de todos los bloques sin que quepan a la vez en la GPU: pasadas de `--bloques-por-pasada`
    bloques (el modelo se carga una sola vez; cada pasada repite los prompts), y un fichero por bloque en `--por-bloque`
    (<bloque>.pt = {grupo: {H, h_diag, mean_abs, n}}). Los bloques que ya tienen fichero se saltan: se puede interrumpir y reanudar."""
    from nucleo.transformer.tools.sondas_pipeline import generar

    out_dir = Path(args.por_bloque)
    out_dir.mkdir(parents=True, exist_ok=True)
    pendientes = [c for c in capas if not (out_dir / f"{c}.pt").exists()]
    print(f"  [*] {len(capas)} bloques, {len(capas) - len(pendientes)} ya capturados en {out_dir}; faltan {len(pendientes)}")
    if not pendientes:
        print("  [OK] Nada que capturar.")
        return
    n = max(1, args.bloques_por_pasada)
    pasadas = [pendientes[i:i + n] for i in range(0, len(pendientes), n)]
    t_ini = time.time()
    for ip, grupo_bloques in enumerate(pasadas, 1):
        print()
        print(f"  === PASADA {ip}/{len(pasadas)}: {', '.join(grupo_bloques)} ===")
        cap = Captura("calib", args.tokens_por_llamada, sin_gram=False, grupos=arq["grupos"])
        cap.enganchar(transformer, grupo_bloques)
        t0 = time.time()
        for i, ruta in enumerate(embeds, 1):
            data = torch.load(str(ruta), map_location="cpu", weights_only=False)
            generar(pipe, data, args.steps, args.cfg, args.seed + i, args.width, args.height, device)
            print(f"    [pasada {ip}/{len(pasadas)}] prompt {i}/{len(embeds)}  {ruta.stem[:40]:<40}  ({time.time() - t0:.0f}s, "
                  f"VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)")
        cap.soltar()
        for b in grupo_bloques:
            datos = {}
            for g in arq["grupos"]:
                k = f"{b}.{g}"
                nn_ = cap.n[k]
                datos[g] = {"n": nn_, "h_diag": (cap.suma_x2[k] / nn_).float().cpu(), "mean_abs": (cap.suma_abs[k] / nn_).float().cpu(),
                            "H": (cap.gram[k] / nn_).cpu()}
            tmp = out_dir / f"{b}.pt.tmp"
            torch.save({"grupos": datos, "meta": {"bloque": b, "steps": args.steps, "seed": args.seed, "embeds_dir": str(args.embeds_dir),
                                                  "n_prompts": len(embeds), "xeiron": args.xeiron}}, str(tmp))
            tmp.replace(out_dir / f"{b}.pt")
            print(f"    [OK] {b}.pt guardado")
        del cap
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        hechas = ip / len(pasadas)
        trans = time.time() - t_ini
        print(f"  [*] Pasada {ip}/{len(pasadas)} terminada en {time.time() - t0:.0f}s; total {trans / 60:.1f} min, "
              f"quedan ~{trans / hechas * (1 - hechas) / 60:.0f} min")
    print()
    print(f"  [OK] Captura completa en {out_dir} ({(time.time() - t_ini) / 60:.1f} min)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modo", choices=["calib", "valid"], required=True)
    ap.add_argument("--arch", choices=sorted(ARQUITECTURAS), default="z_image", help="arquitectura (grupos de entrada y bloques)")
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "Z-Image-Turbo"))
    ap.add_argument("--xeiron", default=None, help="capturar con este .xeiron (recomendado 8b) en vez del modelo denso")
    ap.add_argument("--cpu-offload", action="store_true", help="modelo denso en RAM con streaming por bloque (Krea2 no cabe en 16 GB)")
    ap.add_argument("--profile", default=None, help="layer_profile (para derivar los bloques grandes del offload)")
    ap.add_argument("--limite", type=int, default=0, help="usar solo los N primeros prompts (0 = todos)")
    ap.add_argument("--embeds-dir", required=True)
    ap.add_argument("--capas", default="3,15,28", help="lista (3,15,28 | layers.3,noise_refiner.0) o 'todas' (30 capas + 4 refiners)")
    ap.add_argument("--sin-gram", action="store_true", help="modo calib: no acumular la matriz de Gram (solo diagonal; mucho mas ligero)")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--cfg", type=float, default=0.0, help="guidance de la trayectoria (modelos base: Z-Image-Base 4, Krea-2-Raw 3.5; 0 = Turbo)")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1000, help="semilla base del ruido (calib 1000, valid 2000)")
    ap.add_argument("--tokens-por-llamada", type=int, default=64, help="modo valid: tokens muestreados por forward")
    ap.add_argument("--out", default=None, help="fichero de salida (modos normales)")
    ap.add_argument("--por-bloque", default=None, help="modo calib: un fichero por bloque en este directorio, en varias pasadas")
    ap.add_argument("--bloques-por-pasada", type=int, default=8, help="con --por-bloque: bloques (~0,6 GB de H cada uno) por pasada")
    capturar(ap.parse_args())


if __name__ == "__main__":
    main()
