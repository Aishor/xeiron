# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Plugin_ComfyUI / nodes.py
===============================================================================
XEIRON: Nodos Oficiales de ComfyUI para inferencia de modelos XEIRON en contenedor .xeiron
===============================================================================
Arquitectura Soberana:
  1. XeironLoader: carga un .xeiron sin requerir el modelo base y devuelve un MODEL nativo
     de ComfyUI (modelo_nativo.py): vale para KSampler, LoRA y demás nodos de MODEL.
  2. XeironSampler: bucle propio con los samplers/schedulers del proyecto y telemetría.
  3. XeironVAEDecode: Decodificación de latentes a tensores de imagen ComfyUI [B, H, W, C]
     con soporte opcional de Tiling para 4K/8K.
===============================================================================
"""

import os
import sys
import json
import math

# Triton 3.9 cambiara este valor por defecto en la 3.10: se fija el actual para que los resultados no varien al actualizar.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
from pathlib import Path
from typing import List, Optional
import torch
import numpy as np
import torch.nn.functional as F

# 1. Inyección de dependencias del núcleo XEIRON
def setup_paths():
    real_path = os.path.realpath(__file__)
    forge_candidates = [
        os.environ.get("XEIRON_ROOT", ""),
        os.path.dirname(os.path.dirname(real_path)),
        os.path.abspath(os.path.join(os.path.dirname(real_path), "..", "..")),
    ]
    for cand in forge_candidates:
        if cand and os.path.isdir(os.path.join(cand, "nucleo")):
            if cand not in sys.path:
                sys.path.insert(0, cand)
            print(f"[XEIRON] Inyectando ruta raíz de dependencias: {cand}")
            return cand
    print("[XEIRON] [WARN] No se encuentra la carpeta 'nucleo'. Define la variable de entorno XEIRON_ROOT con la ruta del repositorio.")

RAIZ = setup_paths() or os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

from nucleo.transformer.xeiron_loader_onthefly import patch_transformer_with_clifford_polar
from .forward_directo import velocidad
from . import gestor_vram
from nucleo.common.reader import XeironReader


def aplicar_int8(int8_gemm=True, int8_group=64, int8_max_bits=6):
    """GEMM XEIRON int8 (nucleo/transformer/Code_Triton/gemm_xeiron.py). Las variables de entorno XEIRON_GEMM_* se leen al importar;
    aqui se fijan en caliente, antes del primer paso (la primera llamada de cada forma compila y elige la tesela). max_bits=6: las capas de 7-8 bits van por bf16
    (con todo en int8 Krea2 6b pierde 1,4 dB y 8b 2,5 dB; ver el documento)."""
    import nucleo.transformer.Code_Triton.dequantizer as dq
    import nucleo.transformer.Code_Triton.gemm_xeiron as gk
    dq._GEMM_INT8 = bool(int8_gemm)
    gk._GX = int(int8_group)
    gk._MAX_BITS = int(int8_max_bits)
    try:                                 # que el próximo modelo vuelva a poner sus ajustes
        from . import modelo_nativo
        modelo_nativo._AJUSTE_ACTIVO = None
    except ImportError:
        pass
    return f"int8={'on' if int8_gemm else 'off'} GX={int(int8_group)} max_bits={int(int8_max_bits)}"

try:
    from server import PromptServer
except ImportError:
    PromptServer = None


def node_status(unique_id, text):
    """Muestra `text` bajo el nodo en el editor de ComfyUI (igual que
    ModelMemoryUseReportPatch de kjnodes) y lo imprime en consola. `unique_id`
    lo inyecta ComfyUI solo si el nodo lo declara en INPUT_TYPES["hidden"]."""
    print(text)
    if unique_id and PromptServer is not None:
        try:
            PromptServer.instance.send_progress_text(text, unique_id)
        except Exception:
            pass


# Formato latente por arquitectura (VAE config: models/Z-Image-Turbo/vae/config.json).
# ComfyUI: el modelo trabaja en espacio normalizado (x-shift)*scale; el KSampler
# devuelve latentes desnormalizados (process_latent_out) y VAE.decode NO escala.
# Krea2 usa el formato Wan21 de ComfyUI (VAE Qwen-Image): por canal, scale=1.0
# (models/Krea-2-Turbo/vae/config.json: latents_mean / latents_std).
_KREA_MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
              0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
_KREA_STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
             3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]
LATENT_FORMATS = {
    "z_image": (0.3611, 0.1159),               # x/scale + shift
    "krea": (_KREA_STD, _KREA_MEAN),            # x*std + mean
}


def latent_process_in(arch, x):
    """Espacio VAE (ComfyUI) -> espacio normalizado del modelo. x: [B,C,H,W] o [B,C,T,H,W]."""
    fmt = LATENT_FORMATS.get(arch)
    if fmt is None:
        return x
    if arch == "krea":
        std, mean = (torch.tensor(v, device=x.device, dtype=x.dtype).view(1, -1, *([1] * (x.ndim - 2))) for v in fmt)
        return (x - mean) / std
    scale, shift = fmt
    return (x - shift) * scale


def latent_process_out(arch, x):
    """Espacio normalizado del modelo -> espacio VAE (equivalente a process_latent_out)."""
    fmt = LATENT_FORMATS.get(arch)
    if fmt is None:
        return x
    if arch == "krea":
        std, mean = (torch.tensor(v, device=x.device, dtype=x.dtype).view(1, -1, *([1] * (x.ndim - 2))) for v in fmt)
        return x * std + mean
    scale, shift = fmt
    return x / scale + shift


SAMPLER_NAMES = ["euler", "euler_ancestral", "heun", "midpoint", "dpm_2", "dpmpp_2m",
                 "dpmpp_2s", "lms", "rk4", "ddim"]
SCHEDULER_NAMES = ["model_default", "linear", "normal", "karras", "exponential",
                   "polyexponential", "beta", "cosine", "quadratic", "sqrt"]


MU_DESTILADO = 1.15                       # Krea2Pipeline: mu fijo en Turbo; en Raw depende de la resolución


def mu_krea(info, lat_h, lat_w):
    """mu del programa de Krea2, igual que Krea2Pipeline: 1.15 si es destilado; si no, lineal con el número de tokens de imagen."""
    if info.get("destilado", True):
        return MU_DESTILADO
    c = info.get("scheduler") or {}
    b0, m0 = c.get("base_image_seq_len", 256), c.get("max_image_seq_len", 6400)
    s0, s1 = c.get("base_shift", 0.5), c.get("max_shift", 1.15)
    return s0 + ((lat_h // 2) * (lat_w // 2) - b0) * (s1 - s0) / (m0 - b0)


def _apply_shift(s, scheduler, arch):
    """Deforma sigmas base (0..1] con el shift del modelo: estatico (Z-Image) o
    exponencial dinamico (Krea2, mu=1.15)."""
    if arch == "krea" or scheduler.config.get("use_dynamic_shifting", False):
        mu = getattr(scheduler, "xeiron_mu", MU_DESTILADO)
        e = math.exp(mu)
        return e / (e + (1.0 / s - 1.0))
    shift = float(scheduler.config.get("shift", 1.0))
    return shift * s / (1.0 + (shift - 1.0) * s)


def build_sigmas(scheduler_name, scheduler, arch, steps, lat_h, lat_w):
    """Devuelve sigmas decrecientes de longitud steps+1 (termina en 0)."""
    if scheduler_name == "model_default":
        kw = {"device": "cpu"}
        if arch == "z_image":
            if scheduler.config.get("use_dynamic_shifting", False):
                seq_len = (lat_h // 2) * (lat_w // 2)
                bs, ms = scheduler.config.get("base_shift", 0.5), scheduler.config.get("max_shift", 1.15)
                b_len, m_len = scheduler.config.get("base_image_seq_len", 256), scheduler.config.get("max_image_seq_len", 4096)
                m = (ms - bs) / (m_len - b_len)
                kw["mu"] = seq_len * m + (bs - m * b_len)
            scheduler.set_timesteps(sigmas=torch.linspace(1.0, 1.0 / steps, steps).tolist(), **kw)
        else:
            import inspect
            if "mu" in inspect.signature(scheduler.set_timesteps).parameters:
                kw["mu"] = getattr(scheduler, "xeiron_mu", MU_DESTILADO)
            scheduler.set_timesteps(steps, **kw)
        return scheduler.sigmas.detach().cpu().double()

    # Espaciado base en (0, 1]; despues se aplica el shift del modelo a todos.
    n = steps
    smin = 0.002
    ramp = torch.linspace(0, 1, n, dtype=torch.float64)
    u = torch.arange(n, dtype=torch.float64) / n  # 0 .. (n-1)/n
    if scheduler_name == "linear":
        base = torch.linspace(1.0, 1.0 / n, n, dtype=torch.float64)
    elif scheduler_name == "normal":
        base = torch.linspace(1.0, smin, n, dtype=torch.float64)
    elif scheduler_name == "karras":
        rho = 7.0
        base = (1.0 + ramp * (smin ** (1 / rho) - 1.0)) ** rho
    elif scheduler_name == "exponential":
        base = torch.exp(ramp * math.log(smin))
    elif scheduler_name == "polyexponential":
        base = torch.exp(ramp ** 1.5 * math.log(smin))
    elif scheduler_name == "beta":
        # cuantiles de Beta(0.6, 0.6) (como el scheduler beta de ComfyUI), sin scipy
        grid = np.linspace(1e-6, 1 - 1e-6, 20001)
        pdf = grid ** -0.4 * (1 - grid) ** -0.4
        cdf = np.cumsum(pdf); cdf = cdf / cdf[-1]
        q = 1.0 - u.numpy()
        base = torch.from_numpy(np.interp(q, cdf, grid)).double().clamp(min=smin)
    elif scheduler_name == "cosine":
        base = torch.cos(u * math.pi / 2)
    elif scheduler_name == "quadratic":
        base = 1.0 - u ** 2
    elif scheduler_name == "sqrt":
        base = 1.0 - u.sqrt()
    else:
        raise ValueError(f"scheduler desconocido: {scheduler_name}")
    sig = _apply_shift(base, scheduler, arch)
    return torch.cat([sig, torch.zeros(1, dtype=torch.float64)])


def _lms_coeffs(sig, i, order):
    """Coeficientes de Adams-Bashforth no uniforme (integral de Lagrange) como k-diffusion."""
    nodes, w = np.polynomial.legendre.leggauss(16)
    a, b = float(sig[i]), float(sig[i + 1])
    tau = 0.5 * (b - a) * nodes + 0.5 * (b + a)
    wt = 0.5 * (b - a) * w
    coeffs = []
    for j in range(order):
        prod = np.ones_like(tau)
        for k in range(order):
            if k == j:
                continue
            prod *= (tau - float(sig[i - k])) / (float(sig[i - j]) - float(sig[i - k]))
        coeffs.append(float((prod * wt).sum()))
    return coeffs


def integrate(sampler_name, f, x, sigmas, generator=None, step_cb=None):
    """Integra dx/dsigma = f(x, sigma) de sigmas[0] a 0. x en float32.

    `step_cb(i)`, si se pasa, se llama tras completar cada paso EXTERNO i (no cada
    evaluación de f) -- así una barra de progreso cuenta pasos de difusión, igual
    que GGUF, y no se infla en samplers de varias evaluaciones por paso
    (heun, dpm_2, dpmpp_2s, rk4)."""
    n = len(sigmas) - 1
    old_den, old_t = None, None
    hist = []  # derivadas previas para lms (la mas reciente primero)
    for i in range(n):
        s, sn = float(sigmas[i]), float(sigmas[i + 1])
        ds = sn - s
        if sampler_name in ("euler", "ddim"):
            x = x + ds * f(x, s)
        elif sampler_name == "euler_ancestral":
            # variante rectified-flow (como ComfyUI en modelos CONST), eta=1
            d = f(x, s)
            ratio = 1.0 + (sn / s - 1.0)
            sd = sn * ratio
            a_next, a_down = 1.0 - sn, 1.0 - sd
            up2 = sn ** 2 - sd ** 2 * a_next ** 2 / a_down ** 2
            su = math.sqrt(max(up2, 0.0))
            x = (a_next / a_down) * (x + d * (sd - s))
            if su > 0:
                x = x + torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype) * su
        elif sampler_name == "heun":
            d1 = f(x, s)
            if sn > 0:
                d2 = f(x + ds * d1, sn)
                x = x + ds * 0.5 * (d1 + d2)
            else:
                x = x + ds * d1
        elif sampler_name == "midpoint":
            d1 = f(x, s)
            x = x + ds * f(x + 0.5 * ds * d1, s + 0.5 * ds)
        elif sampler_name == "dpm_2":
            d1 = f(x, s)
            if sn == 0:
                x = x + ds * d1
            else:
                sm = math.exp(0.5 * (math.log(s) + math.log(sn)))
                x2 = x + d1 * (sm - s)
                x = x + f(x2, sm) * ds
        elif sampler_name == "rk4":
            k1 = f(x, s)
            k2 = f(x + 0.5 * ds * k1, s + 0.5 * ds)
            k3 = f(x + 0.5 * ds * k2, s + 0.5 * ds)
            k4 = f(x + ds * k3, sn)
            x = x + ds / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        elif sampler_name == "lms":
            hist.insert(0, f(x, s))
            hist = hist[:4]
            order = min(4, i + 1)
            cs = _lms_coeffs(sigmas, i, order)
            x = x + sum(c * d for c, d in zip(cs, hist))
        elif sampler_name == "dpmpp_2s":
            # k-diffusion DPM++(2S) determinista; D = x - sigma * f
            den = x - s * f(x, s)
            if sn == 0:
                x = den
            else:
                t, tn = -math.log(s), -math.log(sn)
                h = tn - t
                r = 0.5
                sm = math.exp(-(t + r * h))
                x2 = (sm / s) * x - math.expm1(-h * r) * den
                den2 = x2 - sm * f(x2, sm)
                x = (sn / s) * x - math.expm1(-h) * den2
        elif sampler_name == "dpmpp_2m":
            # k-diffusion DPM++(2M), con D = x - sigma * f (igual que ComfyUI en modelos CONST)
            den = x - s * f(x, s)
            if sn == 0:
                x = den
            else:
                t, tn = -math.log(s), -math.log(sn)
                h = tn - t
                if old_den is None:
                    x = (sn / s) * x - math.expm1(-h) * den
                else:
                    r = (t - old_t) / h
                    den_d = (1 + 1 / (2 * r)) * den - (1 / (2 * r)) * old_den
                    x = (sn / s) * x - math.expm1(-h) * den_d
                old_den, old_t = den, t
        else:
            raise ValueError(f"sampler desconocido: {sampler_name}")
        if step_cb is not None:
            step_cb(i)
    return x


def _dirs_checkpoints():
    """Carpetas de ComfyUI donde se buscan .xeiron (incluye las de extra_model_paths.yaml)."""
    dirs = []
    for tipo in ("checkpoints", "diffusion_models", "text_encoders"):
        try:
            import folder_paths
            dirs += [d for d in folder_paths.get_folder_paths(tipo) if os.path.isdir(d) and d not in dirs]
        except Exception:
            pass
    return dirs


def listar_xeiron_checkpoints():
    """Nombres (relativos a su carpeta) de los .xeiron que hay en 'checkpoints'. ComfyUI no incluye .xeiron entre las
    extensiones de checkpoints, asi que folder_paths.get_filename_list() nunca los devuelve: se buscan aqui."""
    nombres = []
    for d in _dirs_checkpoints():
        for raiz, _, ficheros in os.walk(d, followlinks=True):
            for f in ficheros:
                if f.endswith(".xeiron"):
                    nombres.append(os.path.relpath(os.path.join(raiz, f), d))
    return sorted(set(nombres))


def resolver_xeiron(nombre):
    """Ruta completa de un .xeiron: acepta una ruta absoluta o un nombre relativo a una carpeta de 'checkpoints'."""
    if os.path.isabs(nombre) and os.path.exists(nombre):
        return nombre
    for d in _dirs_checkpoints():
        candidato = os.path.join(d, nombre)
        if os.path.exists(candidato):
            return candidato
    return nombre


def leer_seguido(ruta, trozo=16 * 1024 ** 2, muestra=256 * 1024 ** 2, rapido=600 * 1024 ** 2):
    """Pasa el fichero por la caché del sistema de un tirón. El lector va saltando de tensor en tensor y en un disco duro eso baja a un
    tercio de la velocidad de lectura seguida. Si el disco es rápido o el fichero ya está en caché, lo deja tras `muestra` bytes."""
    import time
    try:
        import psutil
        if psutil.virtual_memory().available < os.path.getsize(ruta) * 2:      # no cabría en caché junto con el modelo
            return
        t0, leido, buf = time.perf_counter(), 0, bytearray(trozo)
        with open(ruta, "rb", buffering=0) as f:
            while n := f.readinto(buf):
                leido += n
                if leido == muestra and leido / (time.perf_counter() - t0) > rapido:
                    return
    except (OSError, ImportError):
        pass


def get_xeiron_models():
    """Localiza todos los archivos de pesos cuantizados .xeiron."""
    xeiron_files = []
    try:
        import folder_paths
        xeiron_files.extend(listar_xeiron_checkpoints())
    except Exception:
        pass

    default_dirs = [Path(RAIZ) / "models-export", Path(RAIZ) / "models"]
    for d in default_dirs:
        if d.exists():
            for p in d.glob("**/*.xeiron"):
                xeiron_files.append(str(p))

    if not xeiron_files:
        return ["Krea-2-Turbo-A4-S.xeiron"]

    return sorted(list(set(xeiron_files)))


def _z_image_static_shift(xeiron_path: str) -> float:
    """Shift estatico real del scheduler de Z-Image, leido de scheduler_config.json
    cuando esta disponible -- Turbo (destilado, 8 pasos) usa shift=3.0, Base (no
    destilado, 28-50 pasos + CFG) usa shift=6.0, pese a ser la MISMA arquitectura
    (521 tensores identicos). El .xeiron
    no trae el scheduler -- se infiere la variante por el nombre del fichero
    ("base"/"turbo") y se lee el valor real de la carpeta HF correspondiente;
    si no esta disponible (modelo no descargado), cae al valor conocido de esa
    variante en vez de asumir siempre Turbo."""
    es_base = "base" in Path(xeiron_path).name.lower()
    nombre_carpeta = "Z-Image-Base" if es_base else "Z-Image-Turbo"
    defecto = 6.0 if es_base else 3.0
    try:
        with open(os.path.join(RAIZ, "models", nombre_carpeta, "scheduler", "scheduler_config.json"), encoding="utf-8") as f:
            return float(json.load(f).get("shift", defecto))
    except (OSError, ValueError):
        return defecto


CONFIG_POR_DEFECTO = {                    # para .xeiron antiguos, sin la configuración embebida
    "krea": dict(in_channels=64, num_layers=28, num_refiner_text_blocks=2, num_attention_heads=48, num_key_value_heads=12,
                 text_hidden_dim=2560, rope_theta=1000.0, axes_dims_rope=[32, 48, 48], attention_head_dim=128, intermediate_size=16384,
                 num_layerwise_text_blocks=2, num_text_layers=12, text_intermediate_size=6912, text_num_attention_heads=20,
                 text_num_key_value_heads=20, timestep_embed_dim=256, norm_eps=1e-05),
    "z_image": dict(all_f_patch_size=[1], all_patch_size=[2], axes_dims=[32, 48, 48], axes_lens=[1536, 512, 512], cap_feat_dim=2560,
                    dim=3840, in_channels=16, n_heads=30, n_kv_heads=30, n_layers=30, n_refiner_layers=2, norm_eps=1e-05, qk_norm=True,
                    rope_theta=256.0, t_scale=1000.0),
}
CLASE_DIT = {"krea": "Krea2Transformer2DModel", "z_image": "ZImageTransformer2DModel"}


def config_de(reader):
    """{ruta: dict} con los JSON de configuración que lleva dentro el .xeiron (vacío en los antiguos)."""
    out = {}
    for ruta, texto in reader.config_embebida().items():
        if ruta.endswith(".json") and "token" not in ruta:
            try:
                out[ruta] = json.loads(texto)
            except ValueError:
                pass
    return out


def build_dit_skeleton_for_xeiron(xeiron_path: str, arch_tag: str = "auto"):
    """(esqueleto en device 'meta', arquitectura, config embebida). No requiere el modelo base.

    El esqueleto se devuelve SIN to_empty: cargar_modelo() sustituye las capas cuantizadas y materializa solo los passthrough que
    siguen en meta. to_empty() reservaba el modelo denso con basura y destruía los buffers no persistentes."""
    import diffusers
    reader = XeironReader(xeiron_path, verify_sha256=False)
    claves = set(reader.keys())
    cfg = config_de(reader)
    raices = {k.split(".")[0] for k in claves}
    if "transformer_blocks" in raices and "text_fusion" in raices:
        arch = "krea"
    elif "cap_embedder" in raices and "noise_refiner" in raices:
        arch = "z_image"
    else:
        raise ValueError(f"{Path(xeiron_path).name} no es un modelo de imagen Z-Image ni Krea2 (contiene: {', '.join(sorted(raices)[:6])}). "
                         "Los text encoders van en XeironCLIPLoader.")
    pedida = {"krea2": "krea", "z-image": "z_image"}.get(arch_tag, arch_tag)
    if pedida not in ("auto", arch):
        print(f"[XEIRON] [WARN] arch_tag={arch_tag}, pero el fichero es {arch}: se usa {arch}.")

    conf = {k: v for k, v in cfg.get("transformer/config.json", {}).items() if not k.startswith("_")} or CONFIG_POR_DEFECTO[arch]
    with torch.device("meta"):
        model = getattr(diffusers, CLASE_DIT[arch])(**conf)
    faltan = [k for k in model.state_dict() if k not in claves]
    if faltan:
        raise ValueError(f"A {Path(xeiron_path).name} le faltan {len(faltan)} pesos (p. ej. {faltan[:3]}): fichero incompleto o de otra versión.")
    return model, arch, cfg


class XeironLoader:
    @classmethod
    def INPUT_TYPES(cls):
        xeiron_models = get_xeiron_models()
        return {
            "required": {
                "xeiron_model": (xeiron_models, {}),
            },
            "optional": {
                "arch_tag": (["auto", "z_image", "krea"], {"default": "auto"}),
                "cpu_offload": ("BOOLEAN", {"default": False, "tooltip": "Igual que low_vram (se mantiene por los workflows guardados)."}),
                "low_vram": ("BOOLEAN", {"default": False, "tooltip": "Deja los bloques en RAM y los sube a la GPU de uno en uno: mínima VRAM, más lento. Desactivado, ComfyUI decide solo cuántos caben."}),
                "compile_dit": ("BOOLEAN", {"default": False, "tooltip": "torch.compile del transformer (experimental, sin validar)."}),
                "int8_gemm": ("BOOLEAN", {"default": True, "tooltip": "GEMM XEIRON int8 en los tensor cores (1,3-1,7x mas rapido). Dejalo activado: los modelos con enrejado tardan un 22 % mas que los normales sin int8. Desactivar = ruta bf16 de siempre."}),
                "int8_group": (["64", "256"], {"default": "64", "tooltip": "Grupo de la escala de la entrada: 64 = mas preciso (recomendado), 256 = algo mas rapido."}),
                "int8_max_bits": (["6", "8"], {"default": "6", "tooltip": "6 = las capas de 7-8 bits van por bf16 (calidad). 8 = todo int8 (maxima velocidad; en 6b/8b pierde 1-2,5 dB)."}),
                "fusion": ("BOOLEAN", {"default": True, "tooltip": "Con fusion: kernels Triton fusionados para Z-Image y Krea2 (en el repo, pasos 31-39 % y 23 % mas rapidos). Sin fusion: forward estandar de diffusers. Se puede alternar sin reiniciar; si falla, se avisa y se sigue sin fusion. XEIRON_FUSION=0 impide activarla."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, xeiron_model="", **kw):
        """Vuelve a cargar si el fichero se ha regenerado con el mismo nombre."""
        try:
            s = os.stat(resolver_xeiron(xeiron_model))
            return f"{s.st_mtime_ns}-{s.st_size}"
        except OSError:
            return ""

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "Xeiron"

    def load_model(
        self,
        xeiron_model,
        arch_tag="auto",
        cpu_offload=False,
        low_vram=False,
        compile_dit=False,
        int8_gemm=True,
        int8_group="64",
        int8_max_bits="6",
        fusion=True,
        unique_id=None,
    ):
        import time
        t0 = time.perf_counter()
        xeiron_path = resolver_xeiron(xeiron_model)
        if not os.path.exists(xeiron_path):
            raise FileNotFoundError(f"No se encuentra el modelo {xeiron_model!r}. Ponlo en models/checkpoints o models/diffusion_models de ComfyUI.")
        print(f"[*] [XEIRON LOADER] {xeiron_path} | arch={arch_tag} low_vram={low_vram or cpu_offload} fusion={fusion}")

        # Se carga en RAM: ComfyUI lo sube a la GPU al muestrear, según la memoria libre en ese momento.
        leer_seguido(xeiron_path)
        dit_skeleton, arch_name, cfg_fichero = build_dit_skeleton_for_xeiron(xeiron_path, arch_tag=arch_tag)
        patch_transformer_with_clifford_polar(dit_skeleton, str(xeiron_path), device="cpu", verbose=False)

        # 2b. Auditoría: buffers que el .xeiron no cubre quedan sin inicializar
        # (torch.empty) al materializar desde meta -- p.ej. buffers no persistentes.
        try:
            xeiron_keys = set(XeironReader(str(xeiron_path), verify_sha256=False).keys())
            huerfanos = []
            for mod_name, mod in dit_skeleton.named_modules():
                if type(mod).__name__ in ("LinearCliffordPolar", "LinearHexagonalA2"):
                    continue  # buffers propios de las capas inyectadas (packed_bytes, centers...)
                for b_name, _ in mod.named_buffers(recurse=False):
                    full = f"{mod_name}.{b_name}" if mod_name else b_name
                    if full not in xeiron_keys:
                        huerfanos.append(full)
            if huerfanos:
                print(f"[XEIRON] [WARN] {len(huerfanos)} buffers no están en el .xeiron "
                      f"(posible basura sin inicializar): {huerfanos[:5]}")
        except Exception as e:
            print(f"[XEIRON] [WARN] No se pudo auditar buffers: {e}")

        # 3. Fused RMSNorm en BF16 para Krea2
        if arch_name == "krea":
            try:
                from diffusers.models.transformers.transformer_krea2 import Krea2RMSNorm
                def fast_krea2_rmsnorm(self, hidden_states: torch.Tensor) -> torch.Tensor:
                    if not hasattr(self, "_eff_weight") or self._eff_weight is None or self._eff_weight.device != hidden_states.device:
                        self._eff_weight = (self.weight + 1.0).to(dtype=hidden_states.dtype, device=hidden_states.device)
                    return F.rms_norm(hidden_states, (self.dim,), weight=self._eff_weight, eps=self.eps)
                Krea2RMSNorm.forward = fast_krea2_rmsnorm
            except Exception:
                pass

        if compile_dit:
            print("[XEIRON] El transformer se compilará con torch.compile en el primer paso.")
            dit_skeleton.compile(mode="reduce-overhead")

        # Z-Image usa shift ESTÁTICO (Turbo 3.0, Base 6.0) y Krea2 shift exponencial (Turbo mu=1.15, Raw según la resolución).
        # Con otro shift el programa de ruido no es el que espera el modelo y queda grano. Se lee del propio .xeiron; los ficheros
        # antiguos no lo llevan y se deduce del nombre.
        sched = cfg_fichero.get("scheduler/scheduler_config.json", {})
        destilado = cfg_fichero.get("model_index.json", {}).get("is_distilled", "raw" not in Path(xeiron_path).stem.lower())
        info = {"path": xeiron_path, "low_vram": bool(low_vram or cpu_offload), "scheduler": sched, "destilado": destilado}
        if arch_name == "krea":
            shift = mu_krea(info, 128, 128)          # KSampler usa un valor fijo: el de 1024x1024. XeironSampler lo ajusta al tamaño.
        else:
            shift = float(sched.get("shift") or _z_image_static_shift(xeiron_path))
        info["shift"] = shift

        from .modelo_nativo import crear_model_patcher
        modelo = crear_model_patcher(
            arch_name, dit_skeleton,
            info, shift=shift, int8=dict(int8_gemm=bool(int8_gemm), int8_group=int(int8_group), int8_max_bits=int(int8_max_bits)),
            fusion=bool(fusion))
        node_status(unique_id, f"[OK] [XEIRON LOADER] {arch_name}, shift {shift:.3g}, {modelo.model_size() / 1024**3:.2f} GiB "
                               f"en RAM en {time.perf_counter() - t0:.1f}s")
        return (modelo,)


def _scheduler_de(arch, shift):
    """`shift`: el estático de Z-Image o el mu de Krea2."""
    from diffusers import FlowMatchEulerDiscreteScheduler
    if arch == "krea":
        s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, use_dynamic_shifting=True, base_shift=0.5, max_shift=1.15,
                                            base_image_seq_len=256, max_image_seq_len=6400, time_shift_type="exponential")
        s.xeiron_mu = shift
        return s
    return FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=shift, use_dynamic_shifting=False)


class XeironSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1,
                                   "tooltip": "<=1: sin CFG (Turbo, 8 pasos). >1: convencion ESTANDAR de ComfyUI/KSampler "
                                              "(pred = uncond + cfg*(cond-uncond)), NO la del pipeline oficial de Z-Image "
                                              "(pred = cond + g*(cond-uncond)). cfg_plugin = g_oficial + 1 -- "
                                              "p.ej. Z-Image-Base recomienda g_oficial 3-5 => cfg_plugin 4-6. "
                                              "Ver README, seccion Z-Image-Base."}),
            },
            "optional": {
                "sampler_name": (SAMPLER_NAMES, {"default": "euler"}),
                "scheduler": (SCHEDULER_NAMES, {"default": "model_default"}),
                "scheduler_shift": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.1,
                                               "tooltip": "0 = el shift del modelo. Solo Z-Image; en Krea2 no tiene efecto."}),
                "show_telemetry": ("BOOLEAN", {"default": True}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.01,
                                      "tooltip": "img2img: por debajo de 1.0 conserva parte del latente de entrada (como en KSampler)."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "sample"
    CATEGORY = "Xeiron"

    def sample(
        self,
        model,
        positive,
        negative,
        latent_image,
        seed,
        steps,
        cfg,
        sampler_name="euler",
        scheduler="model_default",
        scheduler_shift=0.0,
        show_telemetry=True,
        denoise=1.0,
        unique_id=None,
    ):
        import time
        import comfy.model_management as mm
        import comfy.utils
        t0 = time.perf_counter()
        info = getattr(getattr(model, "model", None), "xeiron_info", None)
        if info is None:
            raise RuntimeError("XeironSampler solo acepta el MODEL de XeironLoader (con LoRA o sin ellas). Para otros modelos usa KSampler.")
        arch = info["arch"]
        for nombre, c in (("positive", positive), ("negative", negative)):
            if len(c) > 1 and (nombre == "positive" or cfg > 1.0):
                print(f"[XEIRON SAMPLER] [WARN] `{nombre}` trae {len(c)} condiciones y este nodo solo usa la primera; KSampler las combina todas.")
        if latent_image.get("noise_mask") is not None:
            print("[XEIRON SAMPLER] [WARN] Este nodo ignora la máscara de inpaint; usa KSampler para inpaint.")

        # 1. Latente [B,C,H,W] (Wan21/Krea2 puede traer [B,C,1,H,W])
        muestras = latent_image["samples"]
        was_5d = muestras.ndim == 5
        if was_5d:
            muestras = muestras[:, :, 0]
        if muestras.shape[1] != 16:
            raise RuntimeError(f"El latente tiene {muestras.shape[1]} canales y el modelo usa 16: conecta EmptySD3LatentImage.")
        if muestras.shape[-1] % 2 or muestras.shape[-2] % 2:
            raise RuntimeError("Ancho y alto tienen que ser múltiplos de 16 px.")
        lat_h, lat_w = muestras.shape[-2:]

        # 2. Modelo en la GPU (ComfyUI hace sitio); aquí se activan también las LoRA
        model.hacer_sitio()
        forma = [muestras.shape[0] * (2 if cfg > 1.0 else 1), *muestras.shape[1:]]
        mm.load_models_gpu([model], memory_required=model.memory_required(forma))
        device = model.load_device
        dm = model.model.diffusion_model
        dm.preparar()
        if show_telemetry and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        pos = positive[0][0].to(device=device, dtype=torch.bfloat16)
        neg = negative[0][0].to(device=device, dtype=torch.bfloat16) if cfg > 1.0 else None

        # 3. Sigmas. Con denoise < 1 se calcula un programa más largo y se usa su cola (igual que KSampler).
        # Prioridad del shift: este nodo > un nodo ModelSampling* aplicado al MODEL > el del modelo
        if scheduler_shift > 0 and arch != "krea":
            shift = scheduler_shift
        elif hasattr(model.object_patches.get("model_sampling"), "shift"):
            shift = float(model.object_patches["model_sampling"].shift)
        else:
            shift = mu_krea(info, lat_h, lat_w) if arch == "krea" else info["shift"]
        if any("cfg" in k and "function" in k and v for k, v in model.model_options.items()):
            print("[XEIRON SAMPLER] [WARN] El MODEL lleva un nodo que cambia el CFG (RescaleCFG, PerpNeg...): solo actúa con KSampler.")
        sched = _scheduler_de(arch, shift)
        total = max(steps, int(steps / denoise))
        sigmas = build_sigmas(scheduler, sched, arch, total, lat_h, lat_w)[-(steps + 1):]

        # 4. Ruido inicial: x = sigma*ruido + (1-sigma)*latente
        generator = torch.Generator(device=device).manual_seed(seed)
        ruido = torch.randn(muestras.shape, generator=generator, device=device, dtype=torch.bfloat16).float()
        if torch.count_nonzero(muestras) == 0:
            if denoise < 1.0:
                print("[XEIRON SAMPLER] [WARN] denoise < 1 con un latente vacío: conecta un VAEEncode para hacer img2img.")
            latente = torch.zeros_like(ruido)
        else:
            latente = latent_process_in(arch, muestras.to(device=device, dtype=torch.float32))
        s0 = float(sigmas[0])
        latents = s0 * ruido + (1.0 - s0) * latente

        print(f"[*] [XEIRON SAMPLER] {lat_w * 8}x{lat_h * 8} px | {steps} pasos, CFG={cfg}, denoise={denoise}, sampler={sampler_name}, "
              f"scheduler={scheduler}, seed={seed} | sigmas={[round(float(v), 4) for v in sigmas]}")

        ultimo = {}
        opciones = model.model_options.get("transformer_options", {})          # ControlNet y demás parches puestos al MODEL

        def f(x, sigma):
            mm.throw_exception_if_processing_interrupted()
            v = velocidad(dm, x.to(torch.bfloat16), pos, neg, sigma, cfg, opciones).float()
            ultimo["x0"] = x - sigma * v
            return v

        # Barra por paso de difusión (no por evaluación de f), en consola y en el nodo, con vista previa
        pbar = None
        if show_telemetry:
            from tqdm import tqdm
            pbar = tqdm(total=steps, desc=f"XEIRON {sampler_name}", file=sys.stdout)
        try:
            import latent_preview
            vista = latent_preview.prepare_callback(model, steps)
        except Exception:
            barra = comfy.utils.ProgressBar(steps)
            vista = lambda i, x0, x, n: barra.update_absolute(i + 1, n)

        def step_cb(i):
            if pbar is not None:
                pbar.update(1)
            x0 = ultimo["x0"]
            vista(i, x0.unsqueeze(2) if arch == "krea" else x0, None, steps)

        try:
            with torch.inference_mode():
                out_latents = integrate(sampler_name, f, latents, sigmas, generator=generator, step_cb=step_cb)
        finally:
            if pbar is not None:
                pbar.close()

        elapsed = time.perf_counter() - t0
        vram_txt = ""
        if show_telemetry and device.type == "cuda":
            max_alloc = torch.cuda.max_memory_allocated(device) / 1024**3
            max_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
            vram_txt = f" | VRAM: allocated={max_alloc:.2f} GB reserved={max_reserved:.2f} GB"

        # process_latent_out: mismo contrato que el KSampler nativo (el VAE no escala).
        out_latents = latent_process_out(arch, out_latents.float()).to(mm.intermediate_device())

        if was_5d:
            out_latents = out_latents.unsqueeze(2)

        node_status(unique_id, f"[OK] [XEIRON SAMPLER] {steps} pasos en {elapsed:.1f}s "
                                f"({elapsed / steps:.2f}s/it){vram_txt}")
        return ({"samples": out_latents},)


class XeironVAEDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
            },
            "optional": {
                "tile_size": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 64}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "decode"
    CATEGORY = "Xeiron"

    def decode(self, samples, vae, tile_size=0, unique_id=None):
        import time
        t0 = time.perf_counter()
        device_cuda = torch.cuda.is_available()
        if device_cuda:
            torch.cuda.reset_peak_memory_stats()
        latents = samples["samples"]
        # VAE 3D (Wan / Qwen-Image, Krea2) con latente 4D (EmptySD3LatentImage): añadir T=1.
        if getattr(vae, "latent_dim", 2) == 3 and latents.ndim == 4:
            latents = latents.unsqueeze(2)
        print(f"[*] [XEIRON VAE DECODE] Decodificando latentes {latents.shape} con VAE...")

        # 1. Si es el objeto VAE nativo de ComfyUI (comfy.sd.VAE)
        if hasattr(vae, "decode"):
            with torch.no_grad():
                # comfy.sd.VAE.decode() NO aplica scale/shift del formato latente
                # (verificado en comfy/sd.py: process_output solo mapea la imagen a
                # [0,1]); eso lo hace el sampler (process_latent_out). XeironSampler
                # ya devuelve latentes desnormalizados, así que aquí se pasan tal cual.
                if tile_size > 0 and hasattr(vae, "decode_tiled"):
                    images = vae.decode_tiled(latents, tile_x=tile_size, tile_y=tile_size)
                else:
                    images = vae.decode(latents)
            
            if images.ndim == 5:  # VAE 3D: [B,T,H,W,C] -> [B*T,H,W,C] (igual que el VAEDecode nativo)
                images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
            # Sanitizar posibles NaN o inf y asegurar rango [0.0, 1.0]
            images = torch.nan_to_num(images, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            elapsed = time.perf_counter() - t0
            vram_txt = f" | VRAM pico: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB" if device_cuda else ""
            node_status(unique_id, f"[OK] [XEIRON VAE DECODE] {images.shape[2]}x{images.shape[1]} px "
                                    f"en {elapsed:.1f}s{vram_txt}")
            return (images,)

        # 2. Si es un módulo VAE diffusers / PyTorch raw
        vae_module = getattr(vae, "first_stage_model", vae)
        device = next(vae_module.parameters()).device
        dtype = next(vae_module.parameters()).dtype

        latents = latents.to(device=device, dtype=dtype)

        scaling_factor = getattr(vae_module.config, "scaling_factor", 0.18215) if hasattr(vae_module, "config") else 0.18215
        shift_factor = getattr(vae_module.config, "shift_factor", 0.0) if hasattr(vae_module, "config") else 0.0

        latents = (latents / scaling_factor) + shift_factor

        with torch.no_grad():
            if tile_size > 0 and hasattr(vae_module, "enable_tiling"):
                vae_module.enable_tiling()
            
            if hasattr(vae_module, "decode"):
                decoded = vae_module.decode(latents)
                if hasattr(decoded, "sample"):
                    decoded = decoded.sample
                elif isinstance(decoded, tuple):
                    decoded = decoded[0]
            else:
                decoded = vae_module(latents)

        img = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
        img = img.permute(0, 2, 3, 1).contiguous().cpu().float()
        img = torch.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

        elapsed = time.perf_counter() - t0
        vram_txt = f" | VRAM pico: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB" if device_cuda else ""
        node_status(unique_id, f"[OK] [XEIRON VAE DECODE] {img.shape[2]}x{img.shape[1]} px "
                                f"en {elapsed:.1f}s{vram_txt}")
        return (img,)
