# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
calibrar_activaciones.py
===============================================================================
XEIRON: Calibracion de sensibilidad por canal (estilo AWQ) para CEQ v11
===============================================================================
Mide, sobre el modelo DENSO BF16 original (nunca sobre uno ya cuantizado), la
magnitud media de activacion de entrada por canal en cada capa lineal.

Motivacion (§20.1 de la tesis): Lloyd-Max ajusta hoy la LUT minimizando el error
de reconstruccion del PESO EN BRUTO, tratando todos los pesos como igual de
importantes. Pero un peso que multiplica un canal de activacion tipicamente
grande pesa mucho mas en la salida que uno que multiplica un canal pequeno.
GPTQ/AWQ/k-quants cierran esa brecha con datos de calibracion; CEQ v11 no lo
hace todavia.

Este script produce SOLO la medicion (el equivalente a la "imatrix" de
llama.cpp). No modifica pesos ni cuantiza nada.

Metodologia:
  - Se ejecuta el bucle de difusion REAL, no latentes intermedios sinteticos:
    un latente del paso 6 solo es valido si viene de haber desruidado los pasos
    0-5 de verdad. Se capturan activaciones en TODOS los pasos (coste cero
    adicional, ya que el bucle se ejecuta igualmente) para cubrir la trayectoria
    completa de ruido puro -> imagen definida.
  - La estadistica por canal es la media de |x| sobre todos los tokens y todos
    los pasos, acumulada en fp64 para evitar deriva en sumas largas.

Uso:
    python -m nucleo.transformer.tools.calibrar_activaciones \\
        --model-dir models/Z-Image-Turbo \\
        --embeds-dir "models-work/embeddings Z-Image-Turbo" \\
        --out models-work/calibracion/z_image_turbo_act.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# =============================================================================
# OFFLOAD MANUAL POR BLOQUE (streaming CPU<->GPU sin tensores 'meta')
# =============================================================================

def _bloques_grandes_desde_perfil(transformer: "nn.Module", profile_path: Optional["Path"]):
    """Deriva las rutas de atributo de los ModuleList grandes (los que hay que
    hacer streaming) a partir de `global.block_depth_families` del
    layer_profile -- el mismo campo que ya usa compiler.py para las familias
    de profundidad, asi que no hace falta hardcodear nombres por modelo.
    Ej.: pattern "transformer_blocks\\.(\\d+)" -> atributo "transformer_blocks"."""
    import json as _json
    import re as _re

    rutas = []
    if profile_path and Path(profile_path).exists():
        with open(profile_path, "r", encoding="utf-8") as f:
            perfil = _json.load(f)
        familias = perfil.get("global", {}).get("block_depth_families", [])
        for fam in familias:
            patron = fam.get("pattern", "")
            ruta = _re.sub(r"\\\.\(\\d\+\)$", "", patron).replace("\\.", ".").replace("\\\\", "\\")
            if ruta and _submodulo_existe(transformer, ruta):
                rutas.append(ruta)

    if not rutas:
        # Fallback generico: cualquier nn.ModuleList de nivel superior con >=2
        # elementos es, casi con seguridad, la familia de bloques repetidos.
        for name, mod in transformer.named_modules():
            if isinstance(mod, nn.ModuleList) and len(mod) >= 2:
                rutas.append(name)
    return rutas


def _submodulo_existe(root: "nn.Module", ruta: str) -> bool:
    try:
        obj = root
        for parte in ruta.split("."):
            obj = getattr(obj, parte)
        return True
    except AttributeError:
        return False


def habilitar_offload_manual(transformer: "nn.Module", device: str, profile_path: Optional["Path"] = None):
    """Streaming CPU<->GPU por bloque para modelos que no caben enteros en
    VRAM. A diferencia de accelerate.cpu_offload(), NUNCA convierte parametros
    en tensores 'meta' -- cada bloque grande se mueve fisicamente a `device`
    justo antes de su forward (hook pre-forward) y vuelve a CPU justo despues
    (hook forward), siempre como tensores reales. Esto es imprescindible para
    sc_measure_z_image.py, que inyecta ruido escribiendo directamente en
    param.data entre forwards -- con accelerate.cpu_offload() esa escritura no
    llegaba al valor realmente usado (vive en un weights_map interno aparte,
    y ademas dejaba .device de otros tensores en 'meta' en cascada, rompiendo
    la inferencia de dispositivo de MDL.LiquidDiffusionEngine).

    Todo lo que NO este dentro de un bloque grande (embedders, normas finales,
    etc. -- tipicamente ya en bf16 por el layer_profile) se mueve a `device` de
    forma permanente, ya que pesa poco."""
    rutas_grandes = _bloques_grandes_desde_perfil(transformer, profile_path)
    if not rutas_grandes:
        raise RuntimeError(
            "No se pudo identificar ningun ModuleList grande para hacer streaming "
            "(ni via block_depth_families del perfil, ni por heuristica). "
            "cpu_offload no puede continuar de forma segura."
        )
    print(f"  [*] Bloques en streaming CPU<->GPU: {rutas_grandes}")

    def _mover_in_place(module, destino):
        # NUNCA usar module.to(destino): Module._apply() reemplaza cada
        # nn.Parameter por un OBJETO NUEVO (no reasigna .data en el mismo
        # objeto) -- eso deja huerfano cualquier `param` capturado antes
        # (p.ej. via transformer.named_parameters() en el bucle de inyeccion
        # de ruido de sc_measure): la escritura de ruido va al objeto viejo,
        # que ya no es el que usa el forward real (silencioso, sin error), y
        # el objeto viejo se queda flotando en GPU sin nada que lo libere --
        # fuga de memoria que crece bloque a bloque hasta el OOM. Reasignar
        # SOLO .data conserva la identidad del objeto Parameter.
        # Sincrono a proposito (sin non_blocking): con memoria CPU no fijada
        # (pageable), un GPU->CPU asincrono puede dejar copias en cola que
        # retienen el tensor origen en GPU mas tiempo del esperado -- picos de
        # memoria que el liberador no puede reciclar a tiempo entre bloques.
        for p in module.parameters(recurse=True):
            p.data = p.data.to(destino)
        for b in module.buffers(recurse=True):
            b.data = b.data.to(destino)

    def _pre(module, args):
        _mover_in_place(module, device)

    def _post(module, args, output):
        _mover_in_place(module, "cpu")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return output

    nombres_streaming = set()
    for ruta in rutas_grandes:
        contenedor = transformer
        for parte in ruta.split("."):
            contenedor = getattr(contenedor, parte)
        for i, bloque in enumerate(contenedor):
            bloque.register_forward_pre_hook(_pre)
            bloque.register_forward_hook(_post)
            nombres_streaming.add(f"{ruta}.{i}")

    # El resto del modelo (pequeño: embedders, normas, capa final...) se queda
    # permanentemente en `device` -- solo excluimos los prefijos en streaming.
    for name, param in transformer.named_parameters():
        en_streaming = any(name == n or name.startswith(n + ".") for n in nombres_streaming)
        if not en_streaming:
            param.data = param.data.to(device)
    for name, buf in transformer.named_buffers():
        en_streaming = any(name == n or name.startswith(n + ".") for n in nombres_streaming)
        if not en_streaming:
            buf.data = buf.data.to(device)


# =============================================================================
# CAPTURA DE ACTIVACIONES
# =============================================================================

class ColectorActivaciones:
    """Acumula |x| medio por canal de entrada en cada capa lineal.

    Se engancha con forward_pre_hook: nos interesa la ENTRADA de la capa (lo que
    multiplica a W), no su salida.

    El acumulador vive en fp64 en GPU: son ~1 valor por canal de entrada y capa
    (unos pocos miles de floats en total), coste despreciable, y evita la deriva
    numerica de sumar cientos de miles de tokens en fp32.
    """

    def __init__(self):
        self.suma_abs: Dict[str, torch.Tensor] = {}   # [in_features] fp64
        self.n_tokens: Dict[str, int] = {}
        self.handles = []

    def _hook(self, nombre: str):
        def fn(module, args):
            if not args:
                return
            x = args[0]
            if not isinstance(x, torch.Tensor) or x.ndim < 2:
                return
            # Aplanar todo menos la ultima dimension (canales de entrada)
            xf = x.detach().reshape(-1, x.shape[-1])
            acc = xf.abs().sum(dim=0, dtype=torch.float64)
            if nombre in self.suma_abs:
                self.suma_abs[nombre] += acc
                self.n_tokens[nombre] += xf.shape[0]
            else:
                self.suma_abs[nombre] = acc
                self.n_tokens[nombre] = xf.shape[0]
        return fn

    def enganchar(self, model: nn.Module, verbose: bool = True) -> int:
        n = 0
        for nombre, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                self.handles.append(mod.register_forward_pre_hook(self._hook(nombre)))
                n += 1
        if verbose:
            print(f"  [*] {n} capas lineales enganchadas para calibracion.")
        return n

    def soltar(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def resultado(self) -> Dict[str, torch.Tensor]:
        """Media de |x| por canal de entrada, en fp32 y en CPU."""
        return {
            k: (v / max(self.n_tokens[k], 1)).to(torch.float32).cpu()
            for k, v in self.suma_abs.items()
        }


# =============================================================================
# CARGA DEL MODELO DENSO
# =============================================================================

def cargar_transformer_denso(model_dir: Path, device: str = "cuda", cpu_offload: bool = False,
                              profile_path: Optional[Path] = None):
    """Carga SOLO el transformer denso BF16 (sin VAE ni text encoder: la
    calibracion usa embeddings ya precalculados y no decodifica imagenes).

    cpu_offload=True: para modelos que no caben enteros en VRAM (p.ej. Krea2,
    25.6GB en bf16 en una tarjeta de 16GB) -- deja el modelo residente en RAM
    y hace streaming manual por bloque (ver habilitar_offload_manual): cada
    bloque grande se mueve fisicamente a `device` justo antes de su forward y
    vuelve a CPU justo despues, siempre como tensores reales (nunca 'meta',
    a diferencia de accelerate.cpu_offload() -- ver docstring de esa funcion
    para el porque). Mucho mas lento (transferencia CPU<->GPU en cada
    forward) pero es la unica forma de correrlo en esta GPU. `profile_path`
    (opcional) permite derivar los bloques grandes del layer_profile en vez
    de la heuristica generica de "cualquier ModuleList >=2 elementos"."""
    import diffusers
    import json

    cfg_path = model_dir / "transformer" / "config.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cls_name = cfg.get("_class_name", "ZImageTransformer2DModel")
    cls = getattr(diffusers, cls_name, None)
    if cls is None:
        raise RuntimeError(f"Clase de transformer no encontrada en diffusers: {cls_name}")

    # NOTA sobre exports bf16 de terceros (Tongyi-MAI/Comfy-Org para Z-Image-
    # Turbo, en <models>/<slug>_bf16/): tienen una arquitectura de tensores
    # distinta (QKV fusionado "attention.qkv"/"attention.out"/"q_norm"/"k_norm"
    # en vez de to_q/to_k/to_v/to_out.0/norm_q/norm_k separados) -- son el
    # checkpoint nativo original, no el port a diffusers, y NO son cargables
    # aqui sin fusionar/dividir tensores QKV. Solo sirven como referencia de
    # tamaño en get_model_size_gb().
    #
    # Preferimos en su lugar nuestro propio export (build_bf16_diffusers_export.py,
    # <models>/<slug>_diffusers_bf16/<slug>_diffusers_bf16.safetensors): mismo
    # layout EXACTO que el checkpoint fragmentado de abajo (mismas claves, misma
    # clase), solo casteado a bf16 y fusionado a 1 fichero -- verificado
    # bit-exacto (torch.equal) contra from_pretrained(torch_dtype=bfloat16), y
    # ~3x mas rapido de cargar (no lee ni descarta bytes FP32 de mas).
    slug = model_dir.name.lower().replace("-", "_")
    bf16_diffusers = model_dir.parent / f"{slug}_diffusers_bf16" / f"{slug}_diffusers_bf16.safetensors"

    print(f"  [*] Cargando transformer denso ({cls_name}) desde {model_dir.name}...")
    t0 = time.time()
    if bf16_diffusers.exists():
        from safetensors.torch import load_file
        print(f"  [*] Export bf16 propio localizado ({bf16_diffusers.stat().st_size/1e9:.2f} GB): {bf16_diffusers.name}")
        with torch.device("meta"):
            transformer = cls.from_config(cfg)
        sd = load_file(str(bf16_diffusers), device="cpu")
        transformer.load_state_dict(sd, strict=True, assign=True)
        transformer = transformer.to(dtype=torch.bfloat16) if cpu_offload else transformer.to(device=device, dtype=torch.bfloat16)
        del sd
    else:
        transformer = cls.from_pretrained(str(model_dir), subfolder="transformer", torch_dtype=torch.bfloat16)
        if not cpu_offload:
            transformer = transformer.to(device)
    transformer.eval()

    if cpu_offload:
        print(f"  [*] CPU offload manual activo: streaming por bloque, cada uno se mueve a "
              f"{device} solo durante su forward -- mucho mas lento, pero cabe en VRAM.")
        habilitar_offload_manual(transformer, device, profile_path=profile_path)

    print(f"  [OK] Transformer cargado en {time.time() - t0:.1f}s")
    return transformer


def cargar_scheduler(model_dir: Path):
    from diffusers import FlowMatchEulerDiscreteScheduler
    return FlowMatchEulerDiscreteScheduler.from_pretrained(str(model_dir), subfolder="scheduler")


# =============================================================================
# BUCLE DE CALIBRACION
# =============================================================================

@torch.no_grad()
def calibrar(
    model_dir: Path,
    embeds_dir: Path,
    steps: int = 8,
    width: int = 1024,
    height: int = 1024,
    seed: int = 42,
    limite: int = 0,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    from nucleo.transformer.MDL import LiquidDiffusionEngine

    transformer = cargar_transformer_denso(model_dir, device)
    scheduler = cargar_scheduler(model_dir)

    embeds = sorted(embeds_dir.glob("*_embeds.pt"))
    if limite > 0:
        embeds = embeds[:limite]
    if not embeds:
        raise RuntimeError(f"No se encontraron embeddings en {embeds_dir}")

    print(f"  [*] {len(embeds)} prompts de calibracion, {steps} pasos cada uno "
          f"-> {len(embeds) * steps} forward passes.")

    colector = ColectorActivaciones()
    colector.enganchar(transformer)

    engine = LiquidDiffusionEngine(transformer, scheduler)

    lat_h = (height // 16) * 2
    lat_w = (width // 16) * 2

    t_ini = time.time()
    for i, ruta in enumerate(embeds, 1):
        data = torch.load(str(ruta), map_location="cpu", weights_only=False)
        p_embeds = data["prompt_embeds"].to(device=device, dtype=transformer.dtype)
        if p_embeds.ndim == 2:
            p_embeds = p_embeds.unsqueeze(0)

        gen = torch.Generator("cpu").manual_seed(seed + i)
        latents = torch.randn(
            (1, 16, lat_h, lat_w), generator=gen, device="cpu", dtype=transformer.dtype
        ).to(device)

        engine.generate(
            latents=latents,
            prompt_embeds=p_embeds,
            num_inference_steps=steps,
            guidance_scale=0.0,
            show_telemetry=False,
        )
        print(f"    [{i}/{len(embeds)}] {ruta.stem}  ({time.time() - t_ini:.0f}s acumulados)")

    colector.soltar()
    stats = colector.resultado()
    print(f"  [OK] Calibracion completada en {time.time() - t_ini:.1f}s "
          f"sobre {len(stats)} capas.")
    return stats


# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="Calibracion de activaciones por canal para CEQ v11")
    ap.add_argument("--model-dir", type=str, required=True, help="Directorio del modelo denso (baseline BF16)")
    ap.add_argument("--embeds-dir", type=str, required=True, help="Directorio de embeddings precalculados (.pt)")
    ap.add_argument("--out", type=str, required=True, help="Ruta del archivo .pt de salida")
    ap.add_argument("--steps", type=int, default=8, help="Pasos de difusion por prompt (default: 8)")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="Limitar numero de prompts (0 = todos)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 90)
    print("  CALIBRACION DE ACTIVACIONES POR CANAL (modelo denso BF16)")
    print("=" * 90)

    stats = calibrar(
        model_dir=Path(args.model_dir),
        embeds_dir=Path(args.embeds_dir),
        steps=args.steps,
        width=args.width,
        height=args.height,
        seed=args.seed,
        limite=args.limit,
        device=device,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "act_mean_abs": stats,
            "meta": {
                "model_dir": str(args.model_dir),
                "n_prompts": args.limit if args.limit > 0 else len(list(Path(args.embeds_dir).glob("*_embeds.pt"))),
                "steps": args.steps,
                "width": args.width,
                "height": args.height,
                "seed": args.seed,
            },
        },
        str(out_path),
    )
    print(f"\n  [OK] Estadisticas guardadas en: {out_path}")

    # Resumen rapido: dispersion por capa (cuanto varia la importancia entre canales)
    print("\n" + "-" * 90)
    print("  Muestra (ratio max/mediana por canal -- cuanto mas alto, mas desigual la importancia):")
    for k in list(stats.keys())[:8]:
        v = stats[k]
        ratio = (v.max() / v.median().clamp(min=1e-12)).item()
        print(f"    {k:<58} in={v.numel():>6}  ratio={ratio:8.2f}")
    print("-" * 90)


if __name__ == "__main__":
    main()
