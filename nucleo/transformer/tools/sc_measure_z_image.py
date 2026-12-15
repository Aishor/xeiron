# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
sc_measure_z_image.py
===============================================================================
XEIRON: Medicion de sensibilidad por tensor (estilo EXL3 sc_measure.py)
para Z-Image-Turbo -- adaptado de LLM (KL de logits) a DiT de difusion.
===============================================================================
Idea (ver exllamav3/sc_measure.py + sc_optimize.py, "science" de EXL3): para
cada tensor cuantizable, inyectar ruido gaussiano isotropo de una norma de
Frobenius relativa (rfn) conocida en el peso, correr el modelo, y medir cuanto
se degrada la salida. El tensor cuya salida se degrada mas por unidad de ruido
es el mas "sensible" -> necesita mas bits.

Diferencia clave frente a un LLM: un LLM mide barato (1 forward pass desde un
estado cacheado -> logits -> KL). Un DiT de difusion normalmente necesita
muchos pasos de denoising encadenados para producir una imagen, lo que haria
inviable sondear miles de tensores con una generacion completa cada vez.

Solucion aplicada aqui (proxy de un solo paso, igual de barato que el caso LLM):
se fija un prompt, una semilla y UN paso de denoising concreto (--probe-step),
se captura la llamada real a transformer.forward() en ese paso exacto
(monkeypatch + excepcion de control, sin tocar el bucle de difusion real del
pipeline de diffusers -- sondas_pipeline.py; con CFG, las llamadas cond y uncond del paso), y esa misma llamada se repite tal cual para cada
sondeo de ruido: 1 forward pass por (tensor, nivel de rfn), nunca una
generacion completa. No hay VAE ni text encoder involucrados: se reutilizan
embeddings ya precalculados (mismo directorio que calibrar_activaciones.py).

Salida: JSON con el mismo esqueleto conceptual que sc_measure.py de EXL3
(key, numel, levels:[{rfn_objetivo, rfn_real, mse, cos_sim}]), pensado para
alimentar una adaptacion de sc_optimize.py (greedy convexo) que traduzca esto
en un depth_overrides/bits por tensor para compiler.py.

Uso:
    python -m nucleo.transformer.tools.sc_measure_z_image \\
        --model-dir models/Z-Image-Turbo \\
        --embeds-dir "models-work/embeddings Z-Image-Turbo" \\
        --profile models-work/Setup_files/layer_profile_z_image_turbo.json \\
        --out models-work/sensibilidad/z_image_turbo_sensibilidad.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nucleo.transformer.tools.calibrar_activaciones import cargar_transformer_denso, cargar_scheduler


# =============================================================================
# SELECCION DE TENSORES CANDIDATOS (misma logica de bypass que compiler.py)
# =============================================================================

_CAPAS_PROHIBIDAS = [
    'embed_tokens', 'embedder', 'embedding', 'lm_head',
    'norm', 'layernorm', 'rotary_emb', 'bias',
    'time_in', 'txt_in', 'final_layer', 'adaln'
]


def _cargar_reglas_bypass(profile_path: Optional[str]) -> Dict[str, Any]:
    if not profile_path or not Path(profile_path).exists():
        return {}
    with open(profile_path, "r", encoding="utf-8") as f:
        return json.load(f).get("layers", {})


def _es_candidato(nombre: str, tensor: torch.Tensor, profile_rules: Dict[str, Any]) -> bool:
    # Mismo criterio de "gana el patron que empieza mas a la izquierda" que compiler.py
    # (ver comentario alli): ni "primero en el JSON" ni "el mas largo" bastan.
    mejor_pat, mejor_pos = None, None
    for pat, cfg in profile_rules.items():
        pos = nombre.find(pat)
        if pos < 0:
            continue
        if mejor_pat is None or pos < mejor_pos or (pos == mejor_pos and len(pat) > len(mejor_pat)):
            mejor_pat, mejor_pos, mejor_cfg = pat, pos, cfg
    if mejor_pat is not None and mejor_cfg.get("mode") in ("bf16", "excluir"):
        return False
    if any(p in nombre.lower() for p in _CAPAS_PROHIBIDAS):
        return False
    if tensor.dim() < 2 or tensor.numel() < 65536:
        return False
    return True


# =============================================================================
# CAPTURA DE UNA LLAMADA REAL A transformer.forward EN UN PASO CONCRETO
# =============================================================================

class _SondaCapturada(Exception):
    """Se lanza para abortar el bucle de difusion en cuanto se captura el paso objetivo."""
    pass


# =============================================================================
# TENSOR SONDEADO: PARAMETRO DENSO O CAPA DENSA DENTRO DE UN .xeiron
# =============================================================================

class _LinealDenso(torch.nn.Module):
    """Sustituye un momento a una capa cuantizada: el mismo y = x W^T + b, con W denso (el original con ruido)."""
    def __init__(self, peso: torch.Tensor, bias):
        super().__init__()
        self.weight = peso
        self.bias = bias

    def forward(self, x):
        return F.linear(x.to(self.weight.dtype), self.weight, self.bias)


class _SondaParametro:
    """Modelo denso (con o sin offload): el ruido se suma al parametro y se restaura."""
    def __init__(self, nombre, param):
        self.nombre, self.param = nombre, param
        self.shape, self.numel = list(param.shape), param.numel()

    def preparar(self):
        self.original = self.param.data.clone()
        self.norma = self.original.float().norm().clamp(min=1e-12)

    def inyectar(self, rfn, gen) -> float:
        ruido = _inyectar_ruido_rfn(self.param, rfn, gen)
        return (ruido.float().norm() / self.norma).item()

    def restaurar(self):
        self.param.data.copy_(self.original)

    def terminar(self):
        del self.original


class _SondaCapaXeiron:
    """Transformer de un .xeiron: SOLO la capa sondeada pasa a densa (peso original del safetensors + ruido) y las demas siguen
    cuantizadas en la GPU. Permite sondear modelos que no caben densos a la velocidad de la inferencia, sin offload por bloques."""
    def __init__(self, nombre, shape, fichero, transformer, device):
        self.nombre, self.fichero, self.device = nombre, fichero, device
        self.shape, self.numel = list(shape), int(torch.Size(shape).numel())
        ruta = nombre.rsplit(".", 1)[0].split(".")
        self.padre = transformer.get_submodule(".".join(ruta[:-1]))
        self.hoja = ruta[-1]
        self.capa = getattr(self.padre, self.hoja)

    def preparar(self):
        from safetensors import safe_open
        with safe_open(str(self.fichero), framework="pt", device="cpu") as f:
            self.original = f.get_tensor(self.nombre).float()
        self.norma = self.original.norm().clamp(min=1e-12)

    def inyectar(self, rfn, gen) -> float:
        ruido = torch.randn(self.original.shape, generator=gen, dtype=torch.float32)
        ruido *= rfn * self.norma / ruido.norm().clamp(min=1e-12)
        peso = (self.original + ruido).to(torch.bfloat16)
        real = ((peso.float() - self.original).norm() / self.norma).item()
        setattr(self.padre, self.hoja, _LinealDenso(peso.to(self.device), self.capa.bias))
        return real

    def restaurar(self):
        setattr(self.padre, self.hoja, self.capa)

    def terminar(self):
        del self.original


def _sondas_xeiron(transformer, model_dir: Path, profile_rules, device):
    """Candidatos segun los pesos DENSOS del modelo (el mismo criterio y la misma lista que con el transformer denso cargado)."""
    from safetensors import safe_open
    dir_t = Path(model_dir) / "transformer"
    indice = dir_t / "diffusion_pytorch_model.safetensors.index.json"
    if indice.exists():
        mapa = json.load(open(indice, encoding="utf-8"))["weight_map"]
    else:
        unico = "diffusion_pytorch_model.safetensors"
        with safe_open(str(dir_t / unico), framework="pt", device="cpu") as f:
            mapa = {k: unico for k in f.keys()}
    sondas = []
    for fichero in sorted(set(mapa.values())):
        with safe_open(str(dir_t / fichero), framework="pt", device="cpu") as f:
            for k in f.keys():
                if mapa.get(k) != fichero or not k.endswith(".weight"):
                    continue
                forma = f.get_slice(k).get_shape()
                if _es_candidato(k, torch.empty(forma, device="meta"), profile_rules):
                    sondas.append(_SondaCapaXeiron(k, forma, dir_t / fichero, transformer, device))
    return sorted(sondas, key=lambda s: s.nombre)


# =============================================================================
# INYECCION DE RUIDO Y MEDICION
# =============================================================================

@torch.no_grad()
def _salida_limpia(forward_fn, args, kwargs) -> torch.Tensor:
    """Normaliza la salida de transformer.forward a un unico tensor apilado.

    ZImageTransformer2DModel.forward devuelve (x,) donde x es una LISTA de
    tensores (uno por muestra del batch, via unpatchify(list(unified.unbind))),
    no un tensor ya apilado -- de ahi la necesidad de este desenvuelto explicito
    en vez de asumir tupla/tensor simple como en un LLM generico."""
    out = forward_fn(*args, **kwargs)
    if hasattr(out, "sample"):
        out = out.sample
    elif isinstance(out, (tuple, list)):
        out = out[0]
    if isinstance(out, (tuple, list)):
        out = torch.stack(list(out), dim=0)
    return out


@torch.no_grad()
def _inyectar_ruido_rfn(param: torch.nn.Parameter, rfn: float, generador: torch.Generator) -> torch.Tensor:
    """Inyecta ruido gaussiano isotropo en el peso, escalado a una norma de
    Frobenius relativa (rfn) exacta respecto al peso original. Devuelve el
    ruido realmente aplicado (para poder restaurar el peso exacto despues)."""
    original_norm = param.data.float().norm()
    ruido = torch.randn(param.shape, generator=generador, dtype=torch.float32, device="cpu")
    ruido = ruido.to(device=param.device)
    ruido_norm = ruido.norm()
    if ruido_norm > 0:
        ruido = ruido * (rfn * original_norm / ruido_norm)
    ruido = ruido.to(dtype=param.dtype)
    param.data.add_(ruido)
    return ruido


@torch.no_grad()
def medir_sensibilidad(
    model_dir: Path,
    embeds_path: Path,
    profile_path: Optional[str],
    steps: int,
    probe_step: int,
    rfn_levels: List[float],
    width: int,
    height: int,
    seed: int,
    device: str,
    out_path: Path,
    limite_tensores: int = 0,
    draws: int = 1,
    cpu_offload: bool = False,
    cfg: float = 0.0,
    probe_steps: Optional[List[int]] = None,
    xeiron: Optional[str] = None,
    solo: Optional[str] = None,
    sondas_pt: Optional[str] = None,
) -> None:
    from nucleo.transformer.tools.sondas_pipeline import crear_pipeline, kwargs_desde_embeds, es_krea
    from nucleo.transformer.atencion_sdpa import atencion_preferida

    if xeiron:
        from nucleo.transformer.tools.capturar_activaciones_z_image import cargar_transformer_xeiron
        print(f"  [*] Transformer desde {xeiron}: el resto del modelo cuantizado; la capa sondeada, densa con el ruido")
        transformer = cargar_transformer_xeiron(model_dir, Path(xeiron), device)
    else:
        transformer = cargar_transformer_denso(model_dir, device, cpu_offload=cpu_offload,
                                               profile_path=Path(profile_path) if profile_path else None)
    # Trayectoria con el pipeline real de diffusers (mismo calendario y MISMO CFG que produccion), no con MDL: las sondas se toman
    # en el estado real del paso, y la rama negativa es exactamente la llamada que hace el pipeline.
    pipe = crear_pipeline(model_dir, transformer, device)

    profile_rules = _cargar_reglas_bypass(profile_path)
    if xeiron:
        candidatos = _sondas_xeiron(transformer, model_dir, profile_rules, device)
    else:
        candidatos = [_SondaParametro(nombre, param) for nombre, param in transformer.named_parameters()
                      if _es_candidato(nombre, param, profile_rules)]
    if solo:
        candidatos = [c for c in candidatos if re.search(solo, c.nombre)]
    if limite_tensores > 0:
        candidatos = candidatos[:limite_tensores]
    print(f"  [*] Tensores candidatos (mismo criterio que compiler.py): {len(candidatos)}")

    data = torch.load(str(embeds_path), map_location="cpu", weights_only=False)
    krea = es_krea(pipe)
    # Llamadas a transformer.forward por paso: Krea2 hace cond y uncond por separado; Z-Image las junta en un lote [pos, neg].
    por_paso = 2 if (krea and cfg > 0) else 1
    forward_original = transformer.forward

    def _clonar(v):
        return v.clone() if torch.is_tensor(v) else v

    def _capturar_todas(pasos):
        """Una sola trayectoria hasta el ultimo paso de sonda, guardando las llamadas de cada uno (copias: el bucle sigue adelante)."""
        objetivos = {ps * por_paso + j: ps for ps in pasos for j in range(por_paso)}
        ultimo = max(objetivos)
        llamadas = {ps: [] for ps in pasos}
        cont = {"i": -1}

        def interceptor(*args, **kwargs):
            cont["i"] += 1
            if cont["i"] in objetivos:
                llamadas[objetivos[cont["i"]]].append((tuple(_clonar(a) for a in args), {k: _clonar(v) for k, v in kwargs.items()}))
                if cont["i"] == ultimo:
                    raise _SondaCapturada()
            return forward_original(*args, **kwargs)

        transformer.forward = interceptor
        try:
            kw = kwargs_desde_embeds(pipe, data, cfg, device)
            with atencion_preferida():
                pipe(num_inference_steps=steps, guidance_scale=cfg, width=width, height=height,
                     generator=torch.Generator("cpu").manual_seed(seed), output_type="latent", **kw)
            raise RuntimeError(f"Los pasos {pasos} nunca se alcanzaron ({cont['i'] + 1} llamadas a forward)")
        except _SondaCapturada:
            pass
        finally:
            transformer.forward = forward_original
        return llamadas

    pasos_sonda = probe_steps if probe_steps else [probe_step]
    # Las sondas se guardan junto al resultado: reanudar no repite la trayectoria y dos rutas de medida pueden compartir la misma entrada.
    ruta_sondas = Path(sondas_pt) if sondas_pt else None
    if ruta_sondas and ruta_sondas.exists():
        print(f"  [*] Sondas desde {ruta_sondas}")
        guardadas = torch.load(str(ruta_sondas), map_location=device, weights_only=False)
    else:
        print(f"  [*] Capturando forward real en los pasos {pasos_sonda}/{steps} ({embeds_path.stem}, cfg {cfg})...")
        guardadas = _capturar_todas(pasos_sonda)
        if ruta_sondas:
            ruta_sondas.parent.mkdir(parents=True, exist_ok=True)
            torch.save(guardadas, str(ruta_sondas))
    sondas = [{"paso": ps, "llamadas": guardadas[ps]} for ps in pasos_sonda]

    def _salida_sonda(sonda) -> torch.Tensor:
        """Prediccion COMBINADA del paso, la que de verdad usa el scheduler: pos + g*(pos - neg) con CFG (amplifica 1+g el error)."""
        ll = sonda["llamadas"]
        with atencion_preferida():                   # el mismo backend que la trayectoria y que produccion
            out = _salida_limpia(forward_original, *ll[0]).detach().float()
            if cfg <= 0:
                return out
            if krea:
                neg = _salida_limpia(forward_original, *ll[1]).detach().float()
                return out + cfg * (out - neg)
        pos, neg = out.chunk(2, dim=0)               # Z-Image: lote [positivo, negativo]
        return pos + cfg * (pos - neg)

    for sonda in sondas:
        sonda["ref"] = _salida_sonda(sonda)
    print(f"  [OK] Referencias limpias capturadas: pasos {pasos_sonda}, cfg={cfg}. Shape={tuple(sondas[0]['ref'].shape)}")

    resultados = []
    # Reanudacion: si el archivo de salida ya existe, saltar tensores ya medidos
    ya_medidos = set()
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            previo = json.load(f)
        resultados = previo.get("results", [])
        ya_medidos = {r["key"] for r in resultados}
        print(f"  [*] Reanudando: {len(ya_medidos)} tensores ya medidos en {out_path.name}")

    gen_ruido = torch.Generator("cpu")
    t_ini = time.time()
    n_total = len(candidatos)
    n_hecho = 0

    for cand in candidatos:
        nombre = cand.nombre
        n_hecho += 1
        if nombre in ya_medidos:
            continue

        cand.preparar()
        niveles = []
        for rfn_objetivo in rfn_levels:
            mses, coss, rfns_reales = [], [], []
            for draw in range(draws):
                # crc32 y no hash(): hash() de un str cambia en cada proceso y el ruido no se podria repetir
                gen_ruido.manual_seed(zlib.crc32(f"{nombre}|{rfn_objetivo}|{draw}".encode()))
                rfns_reales.append(cand.inyectar(rfn_objetivo, gen_ruido))

                mse_s, cos_s = [], []
                for sonda in sondas:
                    salida_ruidosa = _salida_sonda(sonda)
                    mse_s.append(F.mse_loss(salida_ruidosa, sonda["ref"]).item())
                    cos_s.append(F.cosine_similarity(
                        salida_ruidosa.flatten().unsqueeze(0), sonda["ref"].flatten().unsqueeze(0)
                    ).item())
                mses.append(sum(mse_s) / len(mse_s))
                coss.append(sum(cos_s) / len(cos_s))

                cand.restaurar()  # restaurar exacto antes del siguiente sorteo/nivel

            mse_media = sum(mses) / len(mses)
            mse_std = (sum((m - mse_media) ** 2 for m in mses) / len(mses)) ** 0.5 if draws > 1 else 0.0
            niveles.append({
                "rfn_objetivo": rfn_objetivo,
                "rfn_real": sum(rfns_reales) / len(rfns_reales),
                "mse": mse_media,
                "mse_std": mse_std,
                "cos_sim": sum(coss) / len(coss),
                "draws": draws,
            })

        cand.terminar()
        resultados.append({"key": nombre, "numel": cand.numel, "shape": cand.shape, "levels": niveles})

        if n_hecho % 10 == 0 or n_hecho == n_total:
            transcurrido = time.time() - t_ini
            eta = transcurrido / max(n_hecho, 1) * (n_total - n_hecho)
            print(f"    [{n_hecho}/{n_total}] {nombre[:50]:<50} mse@rfn{rfn_levels[0]}={niveles[0]['mse']:.3e}"
                  f"(+/-{niveles[0]['mse_std']:.1e})  "
                  f"({transcurrido:.0f}s transcurridos, ETA {eta:.0f}s)")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({
                    "modelo": str(model_dir),
                    "embeds": str(embeds_path),
                    "probe_step": probe_step,
                    "probe_steps": pasos_sonda,
                    "cfg": cfg,
                    "steps": steps,
                    "rfn_levels": rfn_levels,
                    "results": resultados,
                }, f, indent=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "modelo": str(model_dir),
            "embeds": str(embeds_path),
            "probe_step": probe_step,
            "probe_steps": pasos_sonda,
            "cfg": cfg,
            "steps": steps,
            "rfn_levels": rfn_levels,
            "results": resultados,
        }, f, indent=2)
    print(f"\n  [OK] Medicion completa: {len(resultados)} tensores -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Medicion de sensibilidad por tensor para DiT de difusion (estilo EXL3)")
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--embeds-dir", type=str, required=True, help="Directorio de embeddings precalculados (.pt)")
    ap.add_argument("--prompt-index", type=int, default=0, help="Indice del prompt de sonda dentro de --embeds-dir (default: el primero)")
    ap.add_argument("--profile", type=str, default=None, help="layer_profile.json (para excluir tensores ya en bypass/excluidos)")
    ap.add_argument("--steps", type=int, default=8, help="Pasos totales del scheduler (default: 8, igual que calibrar_activaciones)")
    ap.add_argument("--probe-step", type=int, default=None, help="Paso a capturar (default: mitad de --steps)")
    ap.add_argument("--rfn", type=str, default="0.29,0.145", help="Niveles de ruido (norma de Frobenius relativa), coma-separados")
    ap.add_argument("--draws", type=int, default=1, help="Sorteos de ruido independientes por nivel, promediados (default: 1)")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="Limitar numero de tensores sondeados (0 = todos, para pruebas rapidas)")
    ap.add_argument("--cpu-offload", action="store_true", help="Para modelos que no caben enteros en VRAM (ver cargar_transformer_denso)")
    ap.add_argument("--cfg", type=float, default=0.0,
                    help="Guidance del modelo BASE (no destilado): mide el error de pos + g*(pos-neg), no solo de la rama condicionada (0 = como el Turbo)")
    ap.add_argument("--probe-steps", type=str, default=None,
                    help="Varios pasos de sonda separados por comas (p. ej. 6,15,24 con 30 pasos); se promedian. Sustituye a --probe-step")
    ap.add_argument("--xeiron", type=str, default=None,
                    help="Sondear con este .xeiron (recomendado 8b): resto del modelo cuantizado en GPU y capa sondeada densa; mucho mas rapido que --cpu-offload")
    ap.add_argument("--solo", type=str, default=None, help="Regex: medir solo los tensores cuyo nombre coincida (pruebas)")
    ap.add_argument("--sondas-pt", type=str, default=None, help="Fichero de las llamadas capturadas: si existe se reutiliza; si no, se crea")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    probe_step = args.probe_step if args.probe_step is not None else args.steps // 2
    rfn_levels = [float(x) for x in args.rfn.split(",")]

    embeds = sorted(Path(args.embeds_dir).glob("*_embeds.pt"))
    if not embeds:
        raise RuntimeError(f"No se encontraron embeddings en {args.embeds_dir}")
    embeds_path = embeds[args.prompt_index]

    print("=" * 90)
    print(f"  MEDICION DE SENSIBILIDAD POR TENSOR -- {Path(args.model_dir).name} (proxy de un paso, estilo EXL3)")
    print("=" * 90)
    print(f"  Prompt de sonda : {embeds_path.name}")
    print(f"  Pasos sondeados : {args.probe_steps or probe_step} / {args.steps}")
    print(f"  Niveles de rfn  : {rfn_levels}")
    print()

    medir_sensibilidad(
        model_dir=Path(args.model_dir),
        embeds_path=embeds_path,
        profile_path=args.profile,
        steps=args.steps,
        probe_step=probe_step,
        probe_steps=[int(x) for x in args.probe_steps.split(",")] if args.probe_steps else None,
        cfg=args.cfg,
        rfn_levels=rfn_levels,
        width=args.width,
        height=args.height,
        seed=args.seed,
        device=device,
        out_path=Path(args.out),
        limite_tensores=args.limit,
        draws=args.draws,
        cpu_offload=args.cpu_offload,
        xeiron=args.xeiron,
        solo=args.solo,
        sondas_pt=args.sondas_pt,
    )


if __name__ == "__main__":
    main()
