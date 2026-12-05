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
  1. XeironLoader: Carga autónoma desde archivo .xeiron sin requerir modelo base.
     Instancia el esqueleto DiT en memoria (Zero-Base-Model) y acopla los pesos 4-bit
     en SRAM L1.
  2. XeironSampler: Integración 100% nativa con CONDITIONING y LATENT de ComfyUI.
     Muestreo llamando al transformer de diffusers
     con soporte de Scheduler Shift y Telemetría E_L.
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
        os.path.abspath(os.path.join(os.path.dirname(real_path), "..", ".."))
    ]
    for cand in forge_candidates:
        if cand and os.path.exists(os.path.join(cand, "nucleo")):
            if cand not in sys.path:
                sys.path.insert(0, cand)
            print(f"[XEIRON] Inyectando ruta raíz de dependencias: {cand}")
            return cand
    print(f"[XEIRON] [WARN] No se localizó automáticamente la carpeta 'nucleo'.")

_RAIZ_REPO = os.environ.get("XEIRON_ROOT") or os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
setup_paths()

from nucleo.transformer.xeiron_loader_onthefly import patch_transformer_with_clifford_polar
from .forward_directo import forward_directo, detectar_arch
from . import gestor_vram
from nucleo.common.reader import XeironReader


def aplicar_int8(int8_gemm=True, int8_group=64, int8_max_bits=6):
    """GEMM XEIRON int8 (nucleo/transformer/Code_Triton/gemm_xeiron.py, _Docs/produccion/GEMM_XEIRON_int8.md). Las variables de entorno XEIRON_GEMM_* se leen al importar;
    aqui se fijan en caliente, antes del primer paso (la primera llamada de cada forma compila y elige la tesela). max_bits=6: las capas de 7-8 bits van por bf16
    (con todo en int8 Krea2 6b pierde 1,4 dB y 8b 2,5 dB; ver el documento)."""
    import nucleo.transformer.Code_Triton.dequantizer as dq
    import nucleo.transformer.Code_Triton.gemm_xeiron as gk
    dq._GEMM_INT8 = bool(int8_gemm)
    gk._GX = int(int8_group)
    gk._MAX_BITS = int(int8_max_bits)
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


def _apply_shift(s, scheduler, arch):
    """Deforma sigmas base (0..1] con el shift del modelo: estatico (Z-Image) o
    exponencial dinamico (Krea2, mu=1.15)."""
    if arch == "krea" or scheduler.config.get("use_dynamic_shifting", False):
        mu = 1.15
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
                kw["mu"] = 1.15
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
    """Carpetas de 'checkpoints' de ComfyUI (incluye las de extra_model_paths.yaml)."""
    try:
        import folder_paths
        return [d for d in folder_paths.get_folder_paths("checkpoints") if os.path.isdir(d)]
    except Exception:
        return []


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


def get_xeiron_models():
    """Localiza todos los archivos de pesos cuantizados .xeiron."""
    xeiron_files = []
    try:
        import folder_paths
        xeiron_files.extend(listar_xeiron_checkpoints())
    except Exception:
        pass

    default_dirs = [
        Path(_RAIZ_REPO) / "models-export",
        Path(_RAIZ_REPO) / "models",
    ]
    for d in default_dirs:
        if d.exists():
            for p in d.glob("**/*.xeiron"):
                xeiron_files.append(str(p))

    if not xeiron_files:
        return [r"krea-2-turbo-xeiron\Krea-2-Turbo-A4-S.xeiron"]

    return sorted(list(set(xeiron_files)))


from nucleo.transformer.diffusers_loader import _z_image_static_shift, build_dit_skeleton_for_xeiron  # noqa: E402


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
                "cpu_offload": ("BOOLEAN", {"default": False}),
                "low_vram": ("BOOLEAN", {"default": False}),
                "compile_dit": ("BOOLEAN", {"default": False}),
                "int8_gemm": ("BOOLEAN", {"default": True, "tooltip": "GEMM XEIRON int8 en los tensor cores (1,3-1,7x mas rapido). Desactivar = ruta bf16 de siempre."}),
                "int8_group": (["64", "256"], {"default": "64", "tooltip": "Grupo de la escala de la entrada: 64 = mas preciso (recomendado), 256 = algo mas rapido."}),
                "int8_max_bits": (["6", "8"], {"default": "6", "tooltip": "6 = las capas de 7-8 bits van por bf16 (calidad). 8 = todo int8 (maxima velocidad; en 6b/8b pierde 1-2,5 dB)."}),
                "fusion": ("BOOLEAN", {"default": False, "tooltip": "Con fusion: kernels Triton fusionados para Z-Image y Krea2 (en el repo, pasos 31-39 % y 23 % mas rapidos). Sin fusion: forward estandar de diffusers. Se puede alternar sin reiniciar; si falla, se avisa y se sigue sin fusion. XEIRON_FUSION=0 impide activarla."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **kw):
        return gestor_vram.token_de("XeironLoader", kw)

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
        fusion=False,
        unique_id=None,
    ):
        import time
        t0 = time.perf_counter()
        print(f"[XEIRON LOADER] GEMM: {aplicar_int8(int8_gemm, int8_group, int8_max_bits)}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        xeiron_path = xeiron_model

        xeiron_path = resolver_xeiron(xeiron_model)

        print(f"\n================================================================================")
        print(f"[*] [XEIRON LOADER] Carga del modelo XEIRON desde el contenedor .xeiron")
        print(f"[*] Archivo XEIRON: {xeiron_path}")
        print(f"[*] Flags: arch_tag={arch_tag}, cpu_offload={cpu_offload}, low_vram={low_vram}")
        print(f"================================================================================")

        # 0. Hacer sitio en la GPU (libera modelos Xeiron previos si no caben)
        _clave = gestor_vram.clave_de("XeironLoader", dict(xeiron_model=xeiron_model))
        try:
            _est = int(os.path.getsize(xeiron_path) * 1.7)
        except OSError:
            _est = 8 * 1024 ** 3
        gestor_vram.hacer_sitio(_clave, _est)
        _alloc0 = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

        # 1. Instanciar esqueleto DiT en memoria (Zero-Base-Model)
        dit_skeleton, arch_name = build_dit_skeleton_for_xeiron(xeiron_path, arch_tag=arch_tag)
        if arch_name in ("z_image", "krea"):
            _nom, _mod = ("Z-Image", "fusion_z_image") if arch_name == "z_image" else ("Krea2", "fusion_krea2")
            try:
                import importlib
                _modulo = importlib.import_module(f"nucleo.transformer.{_mod}")
                if fusion:
                    print(f"[XEIRON LOADER] Fusion {_nom}: {'activada' if _modulo.activar() else 'no activada (XEIRON_FUSION=0)'}")
                else:
                    _modulo.desactivar()
                    print(f"[XEIRON LOADER] Fusion {_nom}: sin fusion")
            except Exception as e:
                print(f"[XEIRON LOADER] [WARN] Fusion {_nom} no disponible, se sigue sin ella: {e!r}")

        # 2. Carga de las capas cuantizadas desde el .xeiron
        patch_transformer_with_clifford_polar(dit_skeleton, str(xeiron_path), device=device, verbose=True)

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

        # 4. Gestión de Dispositivo y VRAM
        if not cpu_offload and not low_vram:
            for p in dit_skeleton.parameters():
                if p.device.type != device:
                    p.data = p.data.to(device=device, dtype=torch.bfloat16)
            for b in dit_skeleton.buffers():
                if b.device.type != device:
                    b.data = b.data.to(device=device)

        if compile_dit and hasattr(torch, "compile"):
            print("[XEIRON] Compilando DiT con torch.compile (inductor)...")
            try:
                dit_skeleton = torch.compile(dit_skeleton, mode="reduce-overhead")
            except Exception as e:
                print(f"[XEIRON] [WARN] No se pudo compilar: {e}")

        # Valores tomados directamente de <modelo>/scheduler/scheduler_config.json
        # (no se lee el fichero real -- filosofia "Zero-Base-Model" de este loader,
        # sin modelo base -- pero antes ambas arquitecturas usaban el MISMO scheduler
        # hardcodeado con shift=1.0/use_dynamic_shifting=False, que es la calibracion
        # correcta de NINGUNA de las dos: Z-Image-Turbo usa shift ESTATICO 3.0, Krea2
        # usa shift DINAMICO (use_dynamic_shifting=True, base_shift/max_shift/
        # base_image_seq_len/max_image_seq_len propios, ver models/Krea-2-Turbo/
        # scheduler/scheduler_config.json). Con el shift equivocado el programa de
        # ruido no coincide con el que el modelo espera -- ruido residual (grano)
        # visible tras pocos pasos, y ademas invisible desde el nodo XeironSampler
        # porque `scheduler.config.shift = X` no persiste (ver mas abajo).
        from diffusers import FlowMatchEulerDiscreteScheduler
        if arch_name == "krea":
            scheduler = FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=1000,
                use_dynamic_shifting=True,
                base_shift=0.5,
                max_shift=1.15,
                base_image_seq_len=256,
                max_image_seq_len=6400,
                time_shift_type="exponential",
            )
        else:
            z_shift = _z_image_static_shift(xeiron_path)
            scheduler = FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=1000,
                shift=z_shift,
                use_dynamic_shifting=False,
            )
            print(f"[XEIRON] Z-Image shift estatico: {z_shift} ({'Base' if 'base' in Path(xeiron_path).name.lower() else 'Turbo'})")

        model_bundle = {
            "transformer": dit_skeleton,
            "scheduler": scheduler,
            "arch": arch_name,
            "xeiron_path": xeiron_path,
            "cpu_offload": cpu_offload,
            "low_vram": low_vram
        }

        elapsed = time.perf_counter() - t0
        vram_txt = ""
        if device == "cuda":
            alloc = torch.cuda.memory_allocated(device) / 1024**3
            peak = torch.cuda.max_memory_allocated(device) / 1024**3
            vram_txt = f" | VRAM: {alloc:.2f} GB (pico carga {peak:.2f} GB)"
        node_status(unique_id, f"[OK] [XEIRON LOADER] Modelo XEIRON montado en {elapsed:.1f}s{vram_txt}")
        def _soltar(b=model_bundle):
            b["transformer"] = None
        gestor_vram.registrar(_clave, gestor_vram.medir_bytes(_alloc0), _soltar)
        return (model_bundle,)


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
                "scheduler_shift": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "show_telemetry": ("BOOLEAN", {"default": True}),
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
        unique_id=None,
    ):
        import time
        t0 = time.perf_counter()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=device).manual_seed(seed)

        # Telemetría de VRAM pico durante el muestreo (equivalente al nodo
        # ModelMemoryUseReportPatch de kjnodes, que no funciona sobre la salida de
        # XeironLoader -- ver README, "Incompatible con nodos de terceros...").
        # reset aquí, informe al final del método, alrededor del bucle de muestreo.
        if show_telemetry and device == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        transformer = model["transformer"] if isinstance(model, dict) else getattr(model, "transformer", model)
        if transformer is None:
            raise RuntimeError("El modelo Xeiron se liberó de la GPU para hacer sitio a otro. Vuelve a ejecutar el workflow (el cargador se reejecutará solo).")
        model_scheduler = model["scheduler"] if isinstance(model, dict) else getattr(model, "scheduler", None)

        # scheduler_shift=0.0 => usar el shift propio del modelo (Z-Image 3.0, Krea2
        # dinámico); solo se sobrescribe si el usuario pide un valor explícito.
        if model_scheduler is not None and scheduler_shift > 0 and hasattr(model_scheduler.config, "shift"):
            # OJO: `scheduler.config.shift = X` NO funciona -- scheduler.config es un
            # FrozenDict (diffusers.configuration_utils); la asignacion por atributo
            # crea un atributo sombra en la instancia (`scheduler.config.shift` lo
            # devuelve tal cual), pero `.config.get("shift")` -- lo que realmente lee
            # set_timesteps() internamente -- sigue devolviendo el valor
            # original congelado. Verificado experimentalmente: sin esto, cambiar
            # `scheduler_shift` en este nodo no tenia NINGUN efecto en la generacion,
            # por muy distinto que se pusiera. register_to_config() es la API real de
            # diffusers para mutar un ConfigMixin despues de construido.
            model_scheduler.register_to_config(shift=scheduler_shift)

        # 1. Extraer tensores de acondicionamiento ComfyUI estándar
        prompt_embeds = positive[0][0].to(device=device, dtype=torch.bfloat16)

        # Krea2: el CLIPTextEncode nativo aplana las 12 capas del encoder en
        # (B, seq, 12*D); el DiT de diffusers espera (B, seq, 12, D).
        n_text_layers = getattr(getattr(transformer, "config", None), "num_text_layers", None)
        if isinstance(model, dict) and model.get("arch") == "krea" and n_text_layers:
            def _unpack_text_layers(e):
                if e.ndim == 3 and e.shape[-1] % n_text_layers == 0:
                    return e.reshape(e.shape[0], e.shape[1], n_text_layers, e.shape[-1] // n_text_layers)
                return e
            prompt_embeds = _unpack_text_layers(prompt_embeds)
        else:
            _unpack_text_layers = lambda e: e
        # CFG real: solo se activa si el batch de embeddings es 2x el de latentes,
        # con orden [uncond, cond] (chunk(2) -> v_uncond, v_cond).
        if cfg > 1.0:
            neg_embeds = _unpack_text_layers(negative[0][0].to(device=device, dtype=torch.bfloat16))
            if neg_embeds.shape[1] != prompt_embeds.shape[1]:
                # longitudes de texto distintas: rellenar con ceros (dim de secuencia = 1) hasta igualar
                L = max(neg_embeds.shape[1], prompt_embeds.shape[1])
                tail = (0, 0) * (neg_embeds.ndim - 2)
                neg_embeds = F.pad(neg_embeds, tail + (0, L - neg_embeds.shape[1]))
                prompt_embeds = F.pad(prompt_embeds, tail + (0, L - prompt_embeds.shape[1]))
            prompt_embeds = torch.cat([neg_embeds, prompt_embeds], dim=0)

        # 2. Extraer latente inicial y dimensiones espaciales nativas de ComfyUI
        init_latents = latent_image["samples"].to(device=device, dtype=torch.bfloat16)
        was_5d = init_latents.ndim == 5  # Wan21/Krea2 pueden traer [B,C,1,H,W]
        if was_5d:
            init_latents = init_latents[:, :, 0]
        batch_size, channels, lat_h, lat_w = init_latents.shape

        # Si el tensor latente es vacío (todo ceros, proveniente de EmptyLatentImage/EmptySD3LatentImage),
        # inicializar con ruido Gaussiano usando la semilla especificada.
        arch = model.get("arch") if isinstance(model, dict) else None
        if torch.all(init_latents == 0):
            latents = torch.randn(init_latents.shape, generator=generator, device=device, dtype=torch.bfloat16)
        else:
            latents = latent_process_in(arch, init_latents)  # process_latent_in

        print(f"\n[*] [XEIRON SAMPLER] Muestreo: {lat_w * 8}x{lat_h * 8} px ({steps} pasos, CFG={cfg}, shift={scheduler_shift if scheduler_shift > 0 else 'modelo'}, sampler={sampler_name}, scheduler={scheduler}, seed={seed})")

        # 3. Muestreo: bucle propio que llama al transformer de diffusers (forward_directo.py).
        arch_loop = arch if arch in ("z_image", "krea") else detectar_arch(transformer)
        dev_t = next(transformer.parameters()).device
        latents = latents.to(device=dev_t, dtype=transformer.dtype)
        sigmas = build_sigmas(scheduler, model_scheduler, arch_loop, steps, lat_h, lat_w)
        do_cfg = cfg > 1.0 and prompt_embeds.shape[0] == 2 * latents.shape[0]
        # dx/dsigma = sign * v ; z_image predice -v respecto a la convención del scheduler
        sign = -1.0 if arch_loop == "z_image" else 1.0
        print(f"[XEIRON] Muestreo | sampler={sampler_name} scheduler={scheduler} | "
              f"arq={arch_loop} | CFG={do_cfg} | sigmas={[round(float(v), 4) for v in sigmas]}")

        def f(x, sigma):
            t_val = 1.0 - sigma if arch_loop == "z_image" else sigma
            v = forward_directo(transformer, arch_loop, x.to(transformer.dtype), prompt_embeds, t_val,
                                lat_h, lat_w, cfg, do_cfg)
            return sign * v.float()

        # Barra de progreso por paso de difusión (no por evaluación de f) -- comparable
        # a GGUF, que reportan it/s de pasos, no de forwards internos del sampler.
        pbar = None
        if show_telemetry:
            from tqdm import tqdm
            pbar = tqdm(total=len(sigmas) - 1, desc=f"XEIRON {sampler_name}", file=sys.stdout)

        def step_cb(i, _pbar=pbar):
            if _pbar is not None:
                _pbar.update(1)

        with torch.inference_mode():
            out_latents = integrate(sampler_name, f, latents.float(), sigmas, generator=generator,
                                     step_cb=step_cb).to(transformer.dtype)
        if pbar is not None:
            pbar.close()

        elapsed = time.perf_counter() - t0
        vram_txt = ""
        if show_telemetry and device == "cuda":
            max_alloc = torch.cuda.max_memory_allocated(device) / 1024**3
            max_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
            vram_txt = f" | VRAM: allocated={max_alloc:.2f} GB reserved={max_reserved:.2f} GB"

        # process_latent_out: mismo contrato que el KSampler nativo (el VAE no escala).
        out_latents = latent_process_out(arch, out_latents.float())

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
