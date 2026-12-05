#!/usr/bin/env python3
# coding: utf-8
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
XEIRON - STRESS TEST AUTOMÁTICO (Triton)
Ejecuta el Tribunal Supremo en un solo bucle de Python.

Filosofía de flags ADITIVOS:
  - Base (sin flags): inferencia simple del/los modelo(s) proporcionado(s).
  - Los flags añaden tareas opcionales (baseline, mse, trace, quality, ema, mdl).
"""
import os
import re
import sys
import time
import json
import gc
import torch
import traceback
import subprocess
from pathlib import Path

# Acoplar rutas
HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))
BASE_DIR = HERE.parent.parent.parent  # raiz del repositorio
sys.path.append(str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR))  # Prioridad: nucleo debe estar disponible

from image_inference_engine import run_inference_round, purge_vram

# Tribunal Z-Image-Turbo (tribunal.bat con TRIBUNAL_MODO): las rondas CON fusion llevan "-fusion" en el nombre de su
# carpeta (baseline-fusion, <modelo>-fusion, gguf_*-fusion); las SIN fusion no llevan ningun sufijo.
_SUFIJO_FUSION = "-fusion" if os.environ.get("TRIBUNAL_MODO", "") == "fusion" else ""
from precompute_embeddings import get_prompts_by_tier, generate_slug
from diffusers import DiffusionPipeline
from nucleo.transformer.flux_z_image_pipeline import FluxZImagePipeline

try:
    from load_gguf import load_gguf_model
except ImportError:
    load_gguf_model = None

try:
    from quality_metrics import DriftAnalyzer, SVIAnalyzer, PsiMonitor, IntegrityCertifier
except ImportError:
    DriftAnalyzer = SVIAnalyzer = PsiMonitor = IntegrityCertifier = None

from safetensors import safe_open

try:
    from nucleo.transformer.Code_Triton.EMA import patch_model_ema, BETA_DEFAULT, GAMMA_DEFAULT, ETH_DEFAULT
    _EMA_AVAILABLE = True
except ImportError:
    _EMA_AVAILABLE = False

# Arquitecturas soportadas explícitamente vía --model-arch. El tribunal sirve para todos los
# modelos, y el "_class_name" de transformer/config.json NO basta para distinguirlos: SeFi y
# Krea usan clases genéricas o propias ("Flux2Transformer2DModel", "Krea2Transformer2DModel")
# que requieren un pipeline/wrapper distinto al de Z-Image. Autodetectar por config.json es
# frágil (falsos positivos/negativos entre modelos); --model-arch lo hace explícito y evita
# errores cruzados.
ARQUITECTURAS_CLASE_TRANSFORMER = {
    "z_image": "ZImageTransformer2DModel",
    "sefi": "Flux2Transformer2DModel",
    "krea": "Krea2Transformer2DModel",
}


def log_vram(etiqueta):
    """Print de diagnostico puntual: memoria real de GPU en un punto concreto del pipeline,
    para localizar EXACTAMENTE en que paso sube (en vez de adivinar por Task Manager, que
    mezcla memoria compartida y de otros procesos)."""
    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    print(f"  [VRAM] {etiqueta}: allocated={alloc:.2f}GB reserved={reserved:.2f}GB")


def strip_text_encoder_from_pipeline(pipe):
    """
    Desasocia limpiamente el text_encoder y tokenizer de la pipeline
    sin alterar la firma de componentes esperada por Diffusers.
    """
    if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
        pipe.text_encoder = None
    if hasattr(pipe, "text_encoder_2") and pipe.text_encoder_2 is not None:
        pipe.text_encoder_2 = None
    if hasattr(pipe, "tokenizer") and pipe.tokenizer is not None:
        pipe.tokenizer = None
    if hasattr(pipe, "tokenizer_2") and pipe.tokenizer_2 is not None:
        pipe.tokenizer_2 = None

    if hasattr(pipe, "_components"):
        if "text_encoder" in pipe._components:
            pipe._components["text_encoder"] = None
        if "text_encoder_2" in pipe._components:
            pipe._components["text_encoder_2"] = None
        if "tokenizer" in pipe._components:
            pipe._components["tokenizer"] = None
        if "tokenizer_2" in pipe._components:
            pipe._components["tokenizer_2"] = None
            
    purge_vram()


def resolver_class_name_transformer(args, class_name_autodetectado):
    """Nombre de clase del transformer: explícito por --model-arch si se indicó, si no autodetectado."""
    model_arch = getattr(args, "model_arch", None)
    if model_arch:
        return ARQUITECTURAS_CLASE_TRANSFORMER[model_arch]
    print("  [WARN] --model-arch no especificado: usando autodetección por config.json. "
          "Esto puede fallar entre modelos que comparten '_class_name' (SeFi/Krea). "
          "Se recomienda fijar --model-arch {z_image,sefi,krea} explícitamente.")
    return class_name_autodetectado


def es_arquitectura_sefi(args, class_name_transformer):
    """True si debe usarse el wrapper load_sefi_transformer (backbone Flux2 + dual timestep)."""
    model_arch = getattr(args, "model_arch", None)
    if model_arch:
        return model_arch == "sefi"
    return class_name_transformer == "Flux2Transformer2DModel"


def usa_pipeline_flux2(args, class_name_transformer):
    """True si debe usarse el ensamblaje manual FluxZImagePipeline (para SeFi, Krea y arquitecturas Flux2
    que no deben usar el cargador pesado monolítico DiffusionPipeline.from_pretrained)."""
    model_arch = getattr(args, "model_arch", None)
    if model_arch:
        return model_arch in ("sefi", "krea")
    return class_name_transformer in ("Flux2Transformer2DModel", "Krea2Transformer2DModel")


def load_sefi_transformer(model_dir):
    import sys
    from pathlib import Path
    model_dir = Path(model_dir)
    external_path = str(model_dir.resolve().parent.parent.parent / "external" / "SeFi-Image")
    if external_path not in sys.path:
        sys.path.append(external_path)
        
    from sefi.modeling import Flux2SEFITransformer2DModel
    # Monkey-patch para compatibilidad con diffusers Pipeline.to()
    if not hasattr(Flux2SEFITransformer2DModel, "dtype"):
        Flux2SEFITransformer2DModel.dtype = property(lambda self: next(self.parameters()).dtype)
    if not hasattr(Flux2SEFITransformer2DModel, "device"):
        Flux2SEFITransformer2DModel.device = property(lambda self: next(self.parameters()).device)
    if not hasattr(Flux2SEFITransformer2DModel, "in_channels"):
        Flux2SEFITransformer2DModel.in_channels = property(lambda self: self.backbone.config.in_channels)
    if not hasattr(Flux2SEFITransformer2DModel, "config"):
        Flux2SEFITransformer2DModel.config = property(lambda self: self.backbone.config)
        
    from safetensors.torch import load_file
    import json
    
    config_path = model_dir / "transformer" / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # PARCHE DE ROBUSTEZ: Si detectamos que es el modelo 1B, sobreescribimos 
    # dinámicamente el config.json en memoria para evitar el bug de fábrica 
    # donde los autores empaquetaron accidentalmente el config de 4B.
    if "1B" in str(model_dir).upper() or "1B" in config.get("_name_or_path", "").upper():
        print("  -> [ROBUSTEZ] Modelo 1B detectado. Corrigiendo topología (config.json original ignorado).")
        config["in_channels"] = 144
        config["joint_attention_dim"] = 6144
        config["num_attention_heads"] = 16
        config["num_layers"] = 4
        config["num_single_layers"] = 12
        config["out_channels"] = None

    transformer = Flux2SEFITransformer2DModel(backbone_config=config, text_input_dim=config["joint_attention_dim"]).to(torch.bfloat16)
    
    safetensors_path = model_dir / "transformer" / "diffusion_pytorch_model.safetensors"
    index_path = model_dir / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
    
    state_dict = None
    if safetensors_path.exists():
        state_dict = load_file(str(safetensors_path))
    elif index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        weight_map = index.get("weight_map", {})
        state_dict = {}
        for shard_name in sorted(set(weight_map.values())):
            shard_path = model_dir / "transformer" / shard_name
            if shard_path.exists():
                state_dict.update(load_file(str(shard_path)))
                
    if state_dict is not None:
        transformer.load_state_dict(state_dict, strict=False)
    return transformer


_sefi_text_encoder_cache = {}


def build_sefi_text_encoder_if_needed(pipe_dir, necesita_text_encoder_vivo, args):
    """
    Instancia el text encoder generico (AutoModel/AutoTokenizer) de SeFi solo si
    hace falta generacion en vivo (embedding .pt no encontrado o --prompt directo).
    Replica exactamente el mecanismo ya probado en precompute_embeddings.py
    (AutoModel/AutoTokenizer sobre Qwen3-VL-2B-Instruct + pipe.encode_prompt),
    en vez del wrapper especializado sefi.modeling.Qwen3VLTextEncoder, que no es
    compatible con el encode_prompt heredado por FluxZImagePipeline de ZImagePipeline.
    Cachea el resultado para no recargar el modelo de 2B en cada ronda.
    """
    if not (necesita_text_encoder_vivo or args.prompt):
        return None, None

    te_path = str(Path(pipe_dir) / "Qwen3-VL-2B-Instruct")
    if te_path in _sefi_text_encoder_cache:
        return _sefi_text_encoder_cache[te_path]

    print(f"  -> [ROBUSTEZ] Cargando text encoder Qwen3-VL en vivo desde: {te_path}")
    from transformers import AutoModel, AutoTokenizer
    text_encoder = AutoModel.from_pretrained(te_path, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(te_path)

    _sefi_text_encoder_cache[te_path] = (text_encoder, tokenizer)
    return text_encoder, tokenizer


class Tee:
    def __init__(self, log_path: Path):
        self.terminal = sys.stdout
        self.log = open(log_path, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def get_or_generate(model_name, idx, item, p_data, pipe, out_dir, total_prompts,
                    steps=8, seed=4386, cfg=0.0, mode="speed", use_hw_counters=False,
                    width=1024, height=1024, negative_prompt="", use_mdl=False,
                    skip_vae=False, save_vae=False):
    slug = generate_slug(item["prompt"])
    prefix = f"prompt_{item['id']:03d}_{slug}"
    model_out_dir = out_dir / model_name
    model_out_dir.mkdir(parents=True, exist_ok=True)
    img_path = model_out_dir / f"{prefix}_{model_name}.png"
    latent_path = model_out_dir / "latents_pt" / f"{prefix}_{model_name}_latent.pt"
    latent_path.parent.mkdir(parents=True, exist_ok=True)

    if skip_vae:
        should_skip = latent_path.exists() or img_path.exists()
    else:
        should_skip = img_path.exists()

    if should_skip:
        print(f"  -> Saltando {model_name} [{idx+1}/{total_prompts}] (ID:{item['id']}) (Reanudando desde disco)")
        if mode in ("profile", "silicon"):
            print(f"  [TRACE] [WARN] El prompt de perfilado ya existe en disco y se reanuda sin generar: "
                  f"NO se producira ningun Chrome trace. Borra {model_name}/{prefix}_* para forzar el perfilado.")
        return {
            "skipped": True,
            "time_s": 0.0,
            "vram_suelo_gb": 0.0,
            "vram_peak_gb": 0.0,
            "tflops": 0.0,
            "top_kernels": [],
            "avg_power_w": 0.0,
            "avg_gpu_util": 0.0,
            "avg_mem_util": 0.0,
            "status": "ok",
            "is_offloaded": False
        }
    else:
        print(f"  -> Generando {model_name} [{idx+1}/{total_prompts}] (ID:{item['id']})")
        try:
            res = run_inference_round(pipe, item["prompt"], seed, steps, cfg, width, height,
                                      prompt_embeds=p_data["prompt_embeds"],
                                      pooled_prompt_embeds=p_data.get("pooled_prompt_embeds"),
                                      prompt_embeds_mask=p_data.get("prompt_embeds_mask"),
                                      negative_prompt_embeds=p_data.get("negative_prompt_embeds"),
                                      negative_prompt_embeds_mask=p_data.get("negative_prompt_embeds_mask"),
                                      run_name=model_name,
                                      out_dir=model_out_dir,
                                      mode=mode,
                                      use_hw_counters=use_hw_counters,
                                      negative_prompt=negative_prompt,
                                      use_mdl=use_mdl,
                                      skip_vae=skip_vae)
            # Metadatos de generacion en el PNG (prompt, pasos, CFG, semilla, modelo...), como ComfyUI/A1111
            from nucleo.transformer.tools.metadatos_png import construir_meta, guardar_png, guardar_sidecar
            meta = construir_meta(pipe, model_name, item["prompt"], negative_prompt, steps, cfg, seed, width, height, use_mdl, res,
                                  extra={"prompt_id": item["id"]})
            if res["image"] is not None:
                guardar_png(res["image"], img_path, meta)
            if save_vae or skip_vae:
                torch.save(res["latent"], latent_path)
                guardar_sidecar(latent_path, meta)   # el decodificador en lote los mete en el PNG

            time_s = res["time_s"]
            vram = res["vram_peak_gb"]
            vram_suelo = res.get("vram_suelo_gb", 0.0)
            is_offloaded = res.get("is_offloaded", False)
            tflops = res["tflops"]
            mem_details = res.get("mem_details", {})

            if "image" in res:
                del res["image"]
            if "latent" in res:
                del res["latent"]

            return {
                "skipped": False,
                "time_s": time_s,
                "vram_suelo_gb": vram_suelo,
                "vram_peak_gb": vram,
                "tflops": tflops,
                "top_kernels": res.get("top_kernels", []),
                "avg_power_w": res.get("avg_power_w", 0.0),
                "avg_gpu_util": res.get("avg_gpu_util", 0.0),
                "avg_mem_util": res.get("avg_mem_util", 0.0),
                "mem_details": mem_details,
                "is_offloaded": is_offloaded,
                "status": "ok"
            }
        except Exception as e:
            print(f"  [!] ERROR fatal generando {model_name} [{idx+1}/{total_prompts}]: {e}")
            traceback.print_exc()
            return {"skipped": False, "status": "error", "error": str(e)}


def load_custom_vae_from_path(vae_path, model_arch=None, device="cpu"):
    from safetensors.torch import load_file
    import diffusers
    from diffusers.models import AutoencoderKL
    from safetensors import safe_open
    import json
    from pathlib import Path

    if model_arch in ("sefi", "krea"):
        vae_cls = getattr(diffusers.models, "AutoencoderKLFlux2", AutoencoderKL)
    elif model_arch == "z_image":
        vae_cls = AutoencoderKL
    else:
        vae_cls = getattr(diffusers.models, "AutoencoderKLFlux2", AutoencoderKL)

    vae_p = Path(vae_path)
    if not vae_p.is_absolute():
        vae_p = Path(BASE_DIR) / vae_p

    if vae_p.is_dir():
        config_path = vae_p / "config.json"
        vae_class = vae_cls.__name__
        if config_path.exists():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                vae_class = cfg.get("_class_name", vae_cls.__name__)
            except Exception as e:
                print(f"     [WARN] Error leyendo config.json del VAE: {e}")
        vae_cls_pretrained = getattr(diffusers, vae_class, vae_cls)
        return vae_cls_pretrained.from_pretrained(str(vae_p), torch_dtype=torch.bfloat16).to(device)
    else:
        sibling_config = config_hermana_vae(vae_p)
        meta = None
        try:
            with safe_open(str(vae_p), framework="pt", device="cpu") as f:
                meta = f.metadata()
        except Exception:
            pass
        if meta and "config" in meta:
            config_dict = json.loads(meta["config"])
            vae_cls_real = getattr(diffusers, config_dict.get("_class_name", vae_cls.__name__), vae_cls)
            custom_vae = vae_cls_real.from_config(config_dict)
            tensors = load_file(str(vae_p))
            custom_vae.load_state_dict(tensors, strict=False)
            return custom_vae.to(device=device, dtype=torch.bfloat16)
        elif sibling_config.exists():
            with open(sibling_config, "r", encoding="utf-8") as f:
                config_dict = json.load(f)
            vae_cls_real = getattr(diffusers, config_dict.get("_class_name", vae_cls.__name__), vae_cls)
            custom_vae = vae_cls_real.from_config(config_dict)
            tensors = load_file(str(vae_p))
            custom_vae.load_state_dict(tensors, strict=False)
            return custom_vae.to(device=device, dtype=torch.bfloat16)
        else:
            return vae_cls.from_single_file(str(vae_p), torch_dtype=torch.bfloat16).to(device)


def cargar_transformer_bf16_fichero(ruta, torch_dtype=torch.bfloat16):
    """Transformer desde UN .safetensors con la config incrustada en su cabecera (clave "config").

    Es el formato de models/bf16_z-image-turbo/: sin carpeta de diffusers, sin shards.
    Se instancia en 'meta' y se asigna el estado (strict), asi que no hay copia extra en RAM.
    """
    import diffusers
    from safetensors.torch import load_file as _load_file
    with safe_open(str(ruta), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    if "config" not in meta:
        raise ValueError(f"{ruta}: la cabecera no trae la clave 'config'")
    cfg = json.loads(meta["config"])
    cls = getattr(diffusers, cfg.get("_class_name", "ZImageTransformer2DModel"))
    with torch.device("meta"):
        modelo = cls.from_config(cfg)
    modelo.load_state_dict(_load_file(str(ruta)), strict=True, assign=True)
    return modelo.to(dtype=torch_dtype)


def config_hermana_vae(vae_p):
    """config.json del VAE: <nombre>.json junto al fichero (caso models/vae/) o config.json en su carpeta."""
    for c in (vae_p.with_suffix(".json"), vae_p.parent / "config.json"):
        if c.exists():
            return c
    return vae_p.parent / "config.json"


def decode_saved_latents(pipe, model_name, out_dir, prompts_to_run, save_vae, device, base_model_dir=None, custom_vae=None, vae_path=None, model_arch=None, transformer_class_name=None):
    # Pod alquilado: no se paga GPU por decodificar. Los latentes quedan en latents_pt/ (hace falta --save-vae)
    # y se decodifican en local con tools/decodificar_latentes.py.
    if os.environ.get("TRIBUNAL_SOLO_LATENTES", "") == "1":
        print(f"  -> [VAE] TRIBUNAL_SOLO_LATENTES=1: se omite la decodificacion de {model_name} (latentes guardados para decodificar en local).")
        return
    print(f"  -> [VAE] Decodificando latentes en lote desde disco para {model_name}...")

    vae_ready = False
    if hasattr(pipe, "vae") and pipe.vae is not None:
        try:
            es_meta = any(p.device.type == "meta" for p in pipe.vae.parameters())
            if es_meta:
                raise NotImplementedError("Meta tensor detected in VAE parameters")
            pipe.vae.to(device)
            vae_ready = True
        except Exception as e_vae:
            print(f"  -> [VAE] [WARN] Falló la transferencia directa del VAE a GPU ({e_vae}). Reinstanciando VAE limpio en GPU...")

    if not vae_ready or getattr(pipe, "vae", None) is None:
        from diffusers import AutoencoderKL
        import diffusers
        
        vae_class = getattr(diffusers.models, "AutoencoderKLFlux2", AutoencoderKL)
        if model_arch == "krea" or (transformer_class_name and "krea" in transformer_class_name.lower()):
            vae_class = getattr(diffusers.models, "AutoencoderKLQwenImage", AutoencoderKL)
        elif model_arch == "z_image":
            vae_class = AutoencoderKL

        if custom_vae is not None:
            pipe.vae = custom_vae.to(device)
        elif vae_path:
            try:
                pipe.vae = load_custom_vae_from_path(vae_path, model_arch=model_arch, device=device)
            except Exception as e_vp:
                print(f"     [!] Falló rehidratación del VAE desde vae_path ({vae_path}): {e_vp}")

        if getattr(pipe, "vae", None) is None and base_model_dir:
            try:
                pipe.vae = vae_class.from_pretrained(base_model_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(device)
            except Exception as e_load:
                print(f"     [!] Falló rehidratación del VAE desde base_model_dir: {e_load}")

    if getattr(pipe, "vae", None) is None:
        print(f"  [ERROR] No se pudo instanciar ningún VAE para decodificar latentes de {model_name}.")
        return

    if hasattr(pipe, "enable_vae_tiling"):
        try:
            pipe.enable_vae_tiling()
            print("  -> [VAE] Activando VAE Tiling en pipeline.")
        except Exception:
            pass
    if hasattr(pipe, "vae") and pipe.vae is not None:
        if hasattr(pipe.vae, "enable_tiling"):
            try:
                pipe.vae.enable_tiling()
                print("  -> [VAE] Activando VAE Tiling en pipe.vae (previene OOM en 2K/4K/8K).")
            except Exception:
                pass
        if hasattr(pipe.vae, "enable_slicing"):
            try:
                pipe.vae.enable_slicing()
            except Exception:
                pass

    model_out_dir = out_dir / model_name
    is_sefi_transformer = hasattr(pipe, "transformer") and pipe.transformer.__class__.__name__ == "Flux2SEFITransformer2DModel"
    is_krea_vae = (hasattr(pipe, "vae") and pipe.vae is not None and pipe.vae.__class__.__name__ == "AutoencoderKLQwenImage") or model_arch == "krea" or (transformer_class_name and "krea" in str(transformer_class_name).lower())

    for idx, item in enumerate(prompts_to_run):
        slug = generate_slug(item["prompt"])
        prefix = f"prompt_{item['id']:03d}_{slug}"
        img_path = model_out_dir / f"{prefix}_{model_name}.png"
        latent_path = model_out_dir / "latents_pt" / f"{prefix}_{model_name}_latent.pt"
        latent_path.parent.mkdir(parents=True, exist_ok=True)
        
        if latent_path.exists():
            if img_path.exists():
                if not save_vae:
                    try:
                        latent_path.unlink()
                    except OSError as e:
                        # Si el fichero viejo no se puede borrar, la siguiente sesion lo tomara por
                        # un resultado valido ("ya existe -> saltar"): hay que avisar, no tragarlo.
                        print(f"  [WARN] No se pudo borrar {latent_path}: {e}")
                continue
                
            try:
                print(f"     -> [VAE] Decodificando [{idx+1}/{len(prompts_to_run)}] (ID:{item['id']})")
                latent = torch.load(latent_path, map_location="cpu", weights_only=True)
                if torch.cuda.is_available():
                    latent = latent.to(device)
                latent = latent.to(pipe.vae.dtype)
                with torch.no_grad():
                    if is_sefi_transformer and hasattr(pipe.vae, "bn"):
                        decoded = pipe.vae.decode(latent, return_dict=False)[0]
                    elif is_krea_vae:
                        try:
                            if latent.ndim == 4:
                                latents_unpacked = latent.unsqueeze(2).to(pipe.vae.dtype)
                            elif latent.ndim == 3:
                                if hasattr(pipe, "_unpack_latents"):
                                    h_px = int((latent.shape[1] * 4) ** 0.5) * 8
                                    w_px = h_px
                                    latents_unpacked = pipe._unpack_latents(latent, h_px, w_px).to(pipe.vae.dtype)
                                else:
                                    latents_unpacked = latent.unsqueeze(2).to(pipe.vae.dtype)
                            elif latent.ndim == 5:
                                latents_unpacked = latent.to(pipe.vae.dtype)
                            else:
                                latents_unpacked = latent.to(pipe.vae.dtype)

                            z_dim = getattr(pipe.vae.config, "z_dim", 16)
                            lat_mean = getattr(pipe.vae.config, "latents_mean", 0.0)
                            lat_std = getattr(pipe.vae.config, "latents_std", 1.0)
                            latents_mean = torch.tensor(lat_mean).view(1, z_dim, 1, 1, 1).to(latents_unpacked.device, latents_unpacked.dtype)
                            latents_std = torch.tensor(lat_std).view(1, z_dim, 1, 1, 1).to(latents_unpacked.device, latents_unpacked.dtype)
                            latents_normalized = latents_unpacked * latents_std + latents_mean
                            decoded = pipe.vae.decode(latents_normalized, return_dict=False)[0]
                            if decoded.ndim == 5:
                                decoded = decoded[:, :, 0]
                        except Exception as e_krea_dec:
                            print(f"     [WARN] Falló unpacking/decodificación de Krea VAE ({e_krea_dec}). Decodificando VAE directamente...")
                            l_dec = latent.unsqueeze(2) if latent.ndim == 4 else latent
                            decoded = pipe.vae.decode(l_dec, return_dict=False)[0]
                            if decoded.ndim == 5:
                                decoded = decoded[:, :, 0]
                    else:
                        sf = getattr(pipe.vae.config, "scaling_factor", 1.0) or 1.0
                        shf = getattr(pipe.vae.config, "shift_factor", 0.0) or 0.0
                        latent_scaled = (latent / sf) + shf
                        decoded = pipe.vae.decode(latent_scaled, return_dict=False)[0]

                    image = pipe.image_processor.postprocess(decoded, output_type="pil")[0]
                    del decoded
                from nucleo.transformer.tools.metadatos_png import guardar_png, leer_sidecar
                guardar_png(image, img_path, leer_sidecar(latent_path))
                del image
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as e:
                print(f"     [ERROR] Fallo al decodificar latent {latent_path.name}: {e}")
            finally:
                if not save_vae:
                    try:
                        latent_path.unlink()
                    except OSError as e:
                        # Si el fichero viejo no se puede borrar, la siguiente sesion lo tomara por
                        # un resultado valido ("ya existe -> saltar"): hay que avisar, no tragarlo.
                        print(f"  [WARN] No se pudo borrar {latent_path}: {e}")


def run_mse_comparison(model_name, model_path, src_dir, out_dir):
    print(f"\n  -> [*] Iniciando Verificación MSE para {model_name}...")
    log_file = out_dir / model_name / f"compare_mse_{model_name}.txt"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    is_omega = str(model_path).endswith(".xeiron")
    if is_omega:
        script_path = Path(__file__).parent / "omega_compare_mse.py"
        cmd = [
            sys.executable, str(script_path),
            "--src-dir", str(src_dir),
            "--omega-model", str(model_path),
            "--log-file", str(log_file)
        ]
    else:
        script_path = Path(__file__).parent / "compare_mse.py"
        cmd = [
            sys.executable, str(script_path),
            "--src-dir", str(src_dir),
            "--xeiron-model", str(model_path),
            "--log-file", str(log_file)
        ]
    try:
        res = subprocess.run(cmd, check=False)
        if res.returncode == 0:
            print(f"  -> [OK] Verificación MSE completada para {model_name}. Log: {log_file.name}")
        else:
            print(f"  -> [WARN] El script de comparación MSE retornó código {res.returncode}")
    except Exception as e:
        print(f"  -> [FALLO] Error al invocar el script de comparación para {model_name}: {e}")


def run_quality_analysis_if_needed(model_name, pipe, out_dir, args, prompts_to_run):
    if not args.quality or DriftAnalyzer is None:
        return None
    acts_ref_file = out_dir / "baseline_activations.pt"
    if not acts_ref_file.exists():
        return None
    model_out_dir = out_dir / model_name
    cert_file = model_out_dir / "reports" / "integrity_certificate.json"
    cert_file.parent.mkdir(parents=True, exist_ok=True)
    if cert_file.exists():
        return None
    analyzer = DriftAnalyzer()
    t_types = (torch.nn.Linear,)
    try:
        from nucleo.transformer.Code_Triton.dequantizer import LinearCEQ11
        t_types = (torch.nn.Linear, LinearCEQ11)
    except ImportError:
        pass
    analyzer.register_hooks(pipe.transformer, is_reference=False, target_types=t_types)
    print(f"  [QUALITY] Hooks de captura registrados sobre {model_name}.")
    return analyzer


def finalize_quality_analysis(model_name, analyzer, out_dir, pipe, base_model_dir=None):
    if analyzer is None:
        return
    analyzer.remove_hooks()
    acts_quant = analyzer._activations_quant
    acts_ref_file = out_dir / "baseline_activations.pt"
    model_out_dir = out_dir / model_name
    cert_file = model_out_dir / "reports" / "integrity_certificate.json"
    cert_file.parent.mkdir(exist_ok=True)
    try:
        print(f"  [QUALITY] Computando métricas de calidad para {model_name}...")
        acts_ref = torch.load(acts_ref_file, map_location="cpu", weights_only=True)
        quality_analyzer = DriftAnalyzer()
        quality_analyzer._activations_ref = acts_ref
        quality_analyzer._activations_quant = acts_quant
        drift_map = quality_analyzer.compute_drift_map()
        svi_map = SVIAnalyzer.analyze_layers(acts_ref, acts_quant, top_k=16)

        # El mse/sqnr por capa CEQ v11 ya viene calculado en el TOC del .xeiron
        # (compiler.py: add_ceq11_layer(sqnr_db=..., mse_quant=...)) -- no hace
        # falta recalcularlo aqui contra el modelo base (lo que hacia el
        # RVQEffortMonitor retirado para el esquema RVQ anterior).
        cert = IntegrityCertifier.certify(drift_map, svi_map)
        IntegrityCertifier.save(cert, str(cert_file))
        print(f"  [QUALITY] [OK] Certificado de integridad guardado en: {cert_file}")
    except Exception as q_err:
        print(f"  [QUALITY] [WARN] Fallo al calcular métricas de calidad: {q_err}")
        traceback.print_exc()


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Tribunal Supremo - Stress Test. La base hace inferencia simple; "
                    "los flags añaden tareas (aditivos)."
    )
    parser.add_argument("--out-dir", type=str, required=True, help="Directorio de salida para esta sesión")
    parser.add_argument("--tier", choices=["fast", "deep"], default="deep", help="Lote de prompts.")
    parser.add_argument("--embeds-dir", type=str, default="", help="Ruta a los embeddings precomputados (opcional si se usa --prompt o --prompts-file)")
    parser.add_argument("--src-dir", type=str, default="", help="Ruta al modelo base Z-Image-Turbo (opcional para inferencia puramente aislada)")
    parser.add_argument("--model-arch", type=str, choices=["z_image", "sefi", "krea"], default=None,
                         help="Arquitectura del modelo (evita autodetección por config.json; el tribunal sirve para todos los modelos, se recomienda fijarlo siempre)")
    parser.add_argument("--limit", type=int, default=0, help="Límite de prompts a evaluar por modelo (0 = todos)")
    parser.add_argument("--gguf-models", type=str, nargs="+", default=[], help="Lista de rutas a modelos GGUF")
    parser.add_argument("--fallar-si-no-carga", action="store_true",
                        help="Terminar con error si algun .xeiron no llega a cargar")
    parser.add_argument("--xeiron-models", type=str, nargs="+", default=[],
                         help="Lista de rutas a modelos XEIRON. Cada elemento es normalmente UN archivo "
                              "= UNA ronda del tribunal. Para combinar VARIOS archivos de bits distintos "
                              "del MISMO modelo en una sola ronda (eligiendo por capa via --bits-policy, "
                              "sin fusionarlos en disco), une sus rutas con '+' en un solo elemento: "
                              "\"modelo_4b.xeiron+modelo_6b.xeiron\"")
    parser.add_argument("--bits-policy", type=str, default=None,
                         help="Politica de seleccion de bits para elementos de --xeiron-models unidos con "
                              "'+'. Un entero fijo (ej. '6') fuerza esos bits en todas las capas (o el mas "
                              "cercano disponible); 'calib:<umbral>' (ej. 'calib:50') genera la politica por "
                              "capa a partir de --calib-path (ver generar_bits_policy_calibrada en compiler.py: "
                              "protege feed_forward.w2, bloques frontera y outliers de ratio > umbral, con los "
                              "bits mas altos del combo; el resto usa los bits base = primer archivo); se omite "
                              "(None) para usar el primer archivo disponible por capa. Ver "
                              "nucleo.Code_Triton.dequantizer.cargar_modelo_multi_archivo.")
    parser.add_argument("--calib-path", type=str, default=None,
                         help="Ruta al .pt de calibracion de activacion (calibrar_activaciones.py), "
                              "requerido cuando --bits-policy usa 'calib:<umbral>'.")

    # ===== FLAGS ADITIVOS (por defecto False) =====
    parser.add_argument("--baseline", action="store_true",
                        help="Ejecutar ronda Baseline BF16 (referencia). "
                             "Se fuerza automáticamente si se activa --quality.")
    parser.add_argument("--mse", action="store_true",
                        help="Ejecutar comparación matemática de pesos MSE.")
    parser.add_argument("--trace", action="store_true",
                        help="Generar trazas de Chrome de PyTorch Profiler.")
    parser.add_argument("--quality", action="store_true",
                        help="Análisis dinámico de calidad y certificado de integridad "
                             "(implica --baseline si no existen activaciones de referencia).")
    parser.add_argument("--ema", action="store_true",
                        help="Ejecutar ronda EMA (Energy-Modulated Attention).")
    parser.add_argument("--mdl", action="store_true",
                        help="Usar Motor de Difusión Líquida (MDL) en la inferencia.")

    # ===== Modos especiales =====
    parser.add_argument("--mse-only", action="store_true",
                        help="Omitir toda la inferencia y ejecutar SOLO comparativa MSE "
                             "(implica --mse automáticamente).")

    # ===== Otros =====
    parser.add_argument("--log-file", type=str, default="", help="Ruta al archivo de log de auditoría")
    parser.add_argument("--steps", type=int, default=8, help="Número de pasos de inferencia")
    parser.add_argument("--seed", type=int, default=4386, help="Semilla aleatoria para el generador")
    parser.add_argument("--cfg", type=float, default=0.0, help="Escala de guía (guidance_scale)")
    parser.add_argument("--hw-profile", action="store_true", help="Habilitar perfilado de hardware real con CUPTI")
    parser.add_argument("--cpu-offload", action="store_true", help="Habilita CPU offload para minimizar VRAM")
    parser.add_argument("--low-vram", action="store_true", help="Habilita sequential CPU offload para mantener la VRAM al mínimo extremo")
    parser.add_argument("--no-verify-sha", action="store_true", help="Omitir verificación estricta SHA-256")
    parser.add_argument("--torch-compile", action="store_true", default=False,
                        help="Compilar Transformer (y VAE) con torch.compile/Inductor (PyTorch 2.13+). "
                             "ADVERTENCIA: el DiT de Z-Image-Turbo usa operadores complejos (RoPE/FFT) "
                             "que Inductor no soporta nativamente -- puede ser mas lento que eager. "
                             "Usar solo con modelos verificados como compatibles.")
    parser.add_argument("--no-torch-compile", dest="torch_compile", action="store_false",
                        help="Desactivar torch.compile (por defecto ya desactivado).")
    parser.add_argument("--cuda-graphs", action="store_true", default=False,
                        help="Capturar el forward del Transformer en un CUDA Graph. "
                             "Solo activar junto con --torch-compile en modelos compatibles.")
    parser.add_argument("--no-cuda-graphs", dest="cuda_graphs", action="store_false",
                        help="Desactivar CUDA Graphs (por defecto ya desactivado).")
    parser.add_argument("--resume", action="store_true", help="Ignorado (reanudación automática)")
    parser.add_argument("--vae-path", type=str, default="", help="Ruta al VAE (.safetensors) personalizado")
    parser.add_argument("--te-path", type=str, default="", help="Ruta al text_encoder (.safetensors) unificado")
    parser.add_argument("--skip-text-encoder", action="store_true",
                         help="Nunca cargar el text encoder en VRAM, ni siquiera si falta algun embedding "
                              "precomputado. Los prompts sin .pt se omiten (con aviso) en vez de arriesgar "
                              "VRAM cargando el text encoder completo para toda la ronda.")
    parser.add_argument("--width", type=int, default=1024, help="Ancho de la imagen generada")
    parser.add_argument("--height", type=int, default=1024, help="Alto de la imagen generada")
    parser.add_argument("--prompt", type=str, default="", help="Prompt positivo para inferencia directa")
    parser.add_argument("--negative-prompt", type=str, default="", help="Prompt negativo")
    parser.add_argument("--save-vae", action="store_true", help="Guardar tensores latentes (.pt) en disco")
    parser.add_argument("--skip-vae", action="store_true", help="Omitir decodificación VAE durante inferencia y procesar al final")
    parser.add_argument("--render-vae", action="store_true", help="Sólo decodificar archivos latentes .pt existentes a PNG")
    parser.add_argument("--prompts-file", type=str, default="", help="Ruta a un archivo .txt o .json con prompts externos")

    args = parser.parse_args()

    # ===== Coherencia de flags aditivos =====
    # --mse-only implica --mse
    if args.mse_only:
        args.mse = True
    # --quality implica --baseline (necesario para activaciones de referencia)
    if args.quality:
        args.baseline = True
    # --cuda-graphs requiere --torch-compile y CUDA disponible
    if args.cuda_graphs and (not args.torch_compile or not torch.cuda.is_available()):
        args.cuda_graphs = False

    # ===== Helper: aplicar torch.compile + CUDA Graphs a un pipe =====
    def _apply_compile(pipe, label=""):
        """Compila transformer (y VAE) con torch.compile/Inductor de PyTorch 2.13.
        CUDA Graphs se activan a través de mode=reduce-overhead cuando args.cuda_graphs=True.
        La captura real del grafo la realiza Inductor internamente en los primeros
        pasos del warmup (no hay que hacer nada más en Python-land)."""
        if not getattr(args, "torch_compile", False):
            return
        if not torch.cuda.is_available():
            print(f"  [COMPILE] CUDA no disponible -- torch.compile omitido para {label}.")
            return
        ver = tuple(int(x) for x in torch.__version__.split(".")[:2])
        if ver < (2, 0):
            print(f"  [COMPILE] PyTorch {torch.__version__} < 2.0 -- torch.compile omitido.")
            return
        mode = "reduce-overhead" if args.cuda_graphs else "default"
        print(f"  [COMPILE] Aplicando torch.compile(mode='{mode}') al Transformer{' y VAE' if pipe.vae is not None else ''} [{label}]...")
        try:
            pipe.transformer = torch.compile(
                pipe.transformer,
                mode=mode,
                fullgraph=False,  # DiTs tienen control-flow variable; parcial es mas seguro
                dynamic=False,    # Shapes fijas 1024x1024 -> Inductor puede ser maximalista
            )
            if pipe.vae is not None and not getattr(args, "skip_vae", False):
                pipe.vae.decode = torch.compile(
                    pipe.vae.decode,
                    mode="reduce-overhead",
                    fullgraph=False,
                    dynamic=False,
                )
            print(f"  [COMPILE] [OK] Grafo compilado. El primer paso (warmup) compilará Inductor -- es normal que tarde más.")
        except Exception as ce:
            print(f"  [COMPILE] [WARN] torch.compile falló ({ce}) -- continuando sin compilación.")

    if not args.src_dir:
        arch = getattr(args, "model_arch", "z_image")
        if arch == "krea":
            args.src_dir = str(BASE_DIR / "models" / "Krea-2-Turbo" / "transformer")
        elif arch == "sefi":
            args.src_dir = str(BASE_DIR / "models" / "SeFi-Image" / "transformer")
        else:
            args.src_dir = str(BASE_DIR / "models" / "Z-Image-Turbo" / "transformer")
        print(f"  [aislamiento] --src-dir omitido. Apuntando internamente al esqueleto base ({args.src_dir}) para la topología DiT.")

    src_path = Path(args.src_dir)
    if not src_path.is_absolute():
        src_path = BASE_DIR / src_path
    if src_path.name == "transformer" or src_path.is_file():
        base_model_dir = src_path.parent.as_posix()
    else:
        base_model_dir = src_path.as_posix()

    if not os.path.exists(base_model_dir) or not os.path.exists(os.path.join(base_model_dir, "model_index.json")):
        print(f"  [WARN] No se localizo el modelo base (model_index.json) en {base_model_dir}")

    base_model_prefix = Path(base_model_dir).name.lower() + "-"

    custom_vae = None
    if args.vae_path and not args.skip_vae:
        from safetensors.torch import load_file
        import diffusers
        from diffusers.models import AutoencoderKL
        # OJO: NO asumir siempre AutoencoderKLFlux2 -- Z-Image-Turbo usa un AutoencoderKL
        # estandar. Forzar Flux2 aqui (ignorando la arquitectura real) hacia que se cargaran
        # los pesos de un VAE estandar dentro de una topologia Flux2 (con strict=False, que
        # descarta en silencio las claves que no encajan), produciendo un mosaico de bloques
        # 2x2 en vez de detalle por pixel (Flux2 agrupa/despatchifica en bloques 2x2 que
        # AutoencoderKL nunca usa). Se elige por --model-arch si esta indicado.
        if getattr(args, "model_arch", None) in ("sefi", "krea"):
            vae_cls = getattr(diffusers.models, "AutoencoderKLFlux2", AutoencoderKL)
        elif getattr(args, "model_arch", None) == "z_image":
            vae_cls = AutoencoderKL
        else:
            vae_cls = getattr(diffusers.models, "AutoencoderKLFlux2", AutoencoderKL)

        print(f"  -> Preparando VAE personalizado ({vae_cls.__name__}) desde: {args.vae_path}")
        try:
            vae_p = Path(args.vae_path)
            if not vae_p.is_absolute():
                vae_p = Path(BASE_DIR) / vae_p
            if vae_p.is_dir():
                print("     [OK] Ruta es un directorio. Detectando clase VAE...")
                config_path = vae_p / "config.json"
                vae_class = vae_cls.__name__
                if config_path.exists():
                    try:
                        with open(config_path, "r", encoding="utf-8") as f:
                            cfg = json.load(f)
                        vae_class = cfg.get("_class_name", vae_cls.__name__)
                    except Exception as e:
                        print(f"     [WARN] Error leyendo config.json del VAE: {e}")
                
                print(f"     [OK] Usando {vae_class}.from_pretrained.")
                vae_cls_pretrained = getattr(diffusers, vae_class, vae_cls)
                custom_vae = vae_cls_pretrained.from_pretrained(str(vae_p), torch_dtype=torch.bfloat16)
            else:
                sibling_config = config_hermana_vae(vae_p)
                with safe_open(str(vae_p), framework="pt", device="cpu") as f:
                    meta = f.metadata()
                if meta and "config" in meta:
                    print("     [OK] Metadatos de configuracion (ADN) encontrados. Carga nativa estricta.")
                    config_dict = json.loads(meta["config"])
                    vae_cls_real = getattr(diffusers, config_dict.get("_class_name", vae_cls.__name__), vae_cls)
                    custom_vae = vae_cls_real.from_config(config_dict)
                    tensors = load_file(args.vae_path)
                    custom_vae.load_state_dict(tensors, strict=False)
                    custom_vae.to(dtype=torch.bfloat16)
                elif sibling_config.exists():
                    print(f"     [OK] Detectado config.json hermano en: {sibling_config}. Aplicando topologia...")
                    with open(sibling_config, "r", encoding="utf-8") as f:
                        config_dict = json.load(f)
                    # Usar SIEMPRE la clase real declarada en el config.json (ej. "AutoencoderKL"
                    # para Z-Image), no "vae_cls" (que puede ser AutoencoderKLFlux2 por defecto):
                    # cargar pesos de una arquitectura en la topologia de otra produce un VAE
                    # roto (mosaico de bloques 2x2 en vez de detalle por pixel).
                    vae_cls_real = getattr(diffusers, config_dict.get("_class_name", vae_cls.__name__), vae_cls)
                    custom_vae = vae_cls_real.from_config(config_dict)
                    tensors = load_file(args.vae_path)
                    custom_vae.load_state_dict(tensors, strict=False)
                    custom_vae.to(dtype=torch.bfloat16)
                else:
                    print("     [WARN] Sin ADN en safetensors ni config.json hermano. Diffusers from_single_file fallback...")
                    custom_vae = vae_cls.from_single_file(args.vae_path, torch_dtype=torch.bfloat16)
        except Exception as e:
            print(f"     [ERROR] Fallo critico cargando VAE: {e}")
            raise
    elif args.vae_path:
        print("  -> [VAE] --skip-vae activo. Evitando instanciación del VAE en fase de preparación.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.render_vae:
        print("\n" + "="*70)
        print(" 🎨 MODO SÓLO RENDER VAE ACTIVO: Decodificando latentes existentes...")
        print("="*70)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Usamos el base_model_dir ya resuelto que contiene model_index.json
        kwargs_pipe = {
            "torch_dtype": torch.bfloat16,
            "use_safetensors": True,
            "text_encoder": None,
            "transformer": None
        }
        if custom_vae is not None:
            kwargs_pipe["vae"] = custom_vae
            
        print(f"  [CARGANDO] -> Cargando VAE y procesador desde: {base_model_dir}")
        pipe = DiffusionPipeline.from_pretrained(base_model_dir, **kwargs_pipe)
        pipe = pipe.to(device)
        
        import glob
        folders = [Path(p) for p in glob.glob(str(out_dir / "*")) if Path(p).is_dir()]
        
        for folder in folders:
            model_name = folder.name
            pt_files = list((folder / "latents_pt").glob("*_latent.pt"))
            if not pt_files:
                continue
                
            print(f"\n  [*] Decodificando carpeta: {model_name} ({len(pt_files)} latentes encontrados)")
            if getattr(args, "prompts_file", ""):
                p_path = Path(args.prompts_file)
                if p_path.exists():
                    if p_path.suffix.lower() == '.json':
                        with open(p_path, 'r', encoding='utf-8') as f:
                            prompts_to_run = json.load(f)
                    else:
                        prompts_to_run = []
                        with open(p_path, 'r', encoding='utf-8') as f:
                            for line in f:
                                line = line.strip()
                                if line and not line.startswith("#") and not line.startswith("//"):
                                    prompts_to_run.append({"id": len(prompts_to_run) + 1, "dimension": "Custom", "prompt": line})
                else:
                    prompts_to_run = get_prompts_by_tier(args.tier)
            else:
                prompts_to_run = get_prompts_by_tier(args.tier)
            if args.limit > 0:
                prompts_to_run = prompts_to_run[:args.limit]
                
            decode_saved_latents(pipe, model_name, out_dir, prompts_to_run, args.save_vae, device, base_model_dir=args.src_dir, custom_vae=custom_vae, vae_path=args.vae_path, model_arch=getattr(args, "model_arch", None))
            
        print("\n[ÉXITO] Renderizado VAE completado.")
        sys.exit(0)

    if args.te_path:
        print(f"  -> Preparando Text Encoder unificado desde: {args.te_path}")

    if args.log_file:
        p_log = Path(args.log_file)
        if p_log.is_absolute():
            log_path = p_log
        else:
            log_path = BASE_DIR / p_log
        log_path.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = Tee(log_path)
    if not args.prompt and not getattr(args, "prompts_file", "") and not args.embeds_dir:
        print("[ERROR] Se requiere --embeds-dir cuando no se especifica --prompt ni --prompts-file.")
        sys.exit(1)

    # 1. Definir prompts a evaluar
    if args.prompt:
        prompts_to_run = [{"id": 0, "prompt": args.prompt}]
    elif getattr(args, "prompts_file", ""):
        p_path = Path(args.prompts_file)
        if not p_path.exists():
            print(f"[ERROR] Archivo de prompts no encontrado: {args.prompts_file}")
            sys.exit(1)
        if p_path.suffix.lower() == '.json':
            with open(p_path, 'r', encoding='utf-8') as f:
                prompts_to_run = json.load(f)
        else:
            prompts_to_run = []
            with open(p_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and not line.startswith("//"):
                        prompts_to_run.append({"id": len(prompts_to_run) + 1, "dimension": "Custom", "prompt": line})
        if args.limit > 0:
            prompts_to_run = prompts_to_run[:args.limit]
    else:
        prompts_to_run = get_prompts_by_tier(args.tier)
        if args.limit > 0:
            prompts_to_run = prompts_to_run[:args.limit]
    total_prompts = len(prompts_to_run)

    print("="*70)
    print(f" [GO] FASE A: INFERENCIA MASIVA - TRIBUNAL TRITON (TIER: {args.tier.upper()})")
    print(f"    Lote: {out_dir.name} | Prompts: {total_prompts}")
    print(f"    Flags aditivos activos: " +
          ", ".join([f for f, v in [
              ("baseline", args.baseline), ("mse", args.mse),
              ("trace", args.trace), ("quality", args.quality),
              ("ema", args.ema), ("mdl", args.mdl),
              ("hw-profile", args.hw_profile), ("mse-only", args.mse_only)
          ] if v] or ["(ninguno - inferencia simple)"]))
    print("="*70)

    if args.trace and total_prompts < 2:
        print("  [TRACE] [WARN] --trace perfila el prompt #2 de cada ronda (el #1 es warmup): "
              "con menos de 2 prompts NO se generara ningun Chrome trace. Sube --limit a 2+.")

    start_time = time.time()
    xeiron_fallidos = []

    embeds_dir = Path(args.embeds_dir) if args.embeds_dir else None
    embeddings_cache = []
    
    if args.prompt:
        embeddings_cache = [{"prompt_embeds": None, "pooled_prompt_embeds": None}]
        print("  [OK] Modo Prompt Individual Activo. Usando generacion directa (texto crudo).")
    elif embeds_dir and embeds_dir.is_file() and embeds_dir.suffix == '.pt':
        print(f"  [OK] Modo Prompt Individual Activo. Cargando embeddings pre-renderizados desde archivo .pt directo.")
        data = torch.load(embeds_dir, map_location="cpu", weights_only=True)
        embeddings_cache = [data]
    elif args.prompt:
        embeddings_cache = [{"prompt_embeds": None, "pooled_prompt_embeds": None}]
        print("  [OK] Modo Prompt Individual Activo. Usando generacion directa (texto crudo).")
    else:
        prompts_con_embedding = []
        for item in prompts_to_run:
            slug = generate_slug(item["prompt"])
            pt_path = embeds_dir / f"prompt_{item['id']:03d}_{slug}_embeds.pt"
            if not pt_path.exists():
                # Salvaguarda: Buscar por patrón de ID si el slug difiere ligeramente
                candidatos = list(embeds_dir.glob(f"prompt_{item['id']:03d}_*_embeds.pt"))
                if candidatos:
                    pt_path = candidatos[0]
                else:
                    if args.skip_text_encoder:
                        # --skip-text-encoder: nunca cargar el text encoder en VRAM. Se omite
                        # este prompt en vez de arriesgar VRAM cargando el modelo completo
                        # (Qwen3-VL u otro) solo para codificar uno o pocos prompts sueltos.
                        print(f"  [WARN] Sin embedding precomputado para el ID {item['id']} "
                              f"({pt_path.name}) y --skip-text-encoder activo: se omite este prompt.")
                        continue
                    # Sin embedding precomputado: caer a generacion en vivo (texto crudo),
                    # igual que el modo --prompt. run_inference_round ya soporta prompt_embeds=None.
                    print(f"  [WARN] No se encontró el embedding precomputado para el ID {item['id']} "
                          f"({pt_path.name}). Generando en vivo desde el prompt de custom_prompts.txt.")
                    prompts_con_embedding.append(item)
                    embeddings_cache.append({"prompt_embeds": None, "pooled_prompt_embeds": None})
                    continue
            data = torch.load(pt_path, map_location="cpu", weights_only=True)
            prompts_con_embedding.append(item)
            embeddings_cache.append(data)
        prompts_to_run = prompts_con_embedding
        total_prompts = len(prompts_to_run)
        print(f"  [OK] Embeddings cargados en RAM ({len(prompts_to_run)} prompts).")

    # Si algun prompt no tenia .pt precomputado, necesitamos el text_encoder vivo
    # aunque no se haya pasado --prompt (si no, encode_prompt fallaria con text_encoder=None).
    # --skip-text-encoder fuerza esto a False: esos prompts ya se omitieron arriba.
    necesita_text_encoder_vivo = (not args.skip_text_encoder) and any(e.get("prompt_embeds") is None for e in embeddings_cache)
    if necesita_text_encoder_vivo and not args.prompt:
        print("  [WARN] Al menos un embedding requiere generacion en vivo: conservando text_encoder en memoria.")

    render_flags = {
        "width": getattr(args, "width", 1024),
        "height": getattr(args, "height", 1024),
        "steps": getattr(args, "steps", 4),
        "cfg": getattr(args, "cfg", 0.0),
        "seed": getattr(args, "seed", 42),
        "cpu_offload": getattr(args, "cpu_offload", False),
        "low_vram": getattr(args, "low_vram", False),
        "skip_vae": getattr(args, "skip_vae", False),
        "model_arch": getattr(args, "model_arch", "z_image"),
        "limit": getattr(args, "limit", None)
    }

    telemetry_path = out_dir / "telemetry_stats.json"
    telemetry = {
        "metadata": {
            "session_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "tier": args.tier,
            "engine_version": "mQeCa-Triton-v2.6.0",
            "render_flags": render_flags,
            "models_info": {}
        },
        "runs": {}
    }
    if telemetry_path.exists():
        try:
            with open(telemetry_path, "r", encoding="utf-8") as f:
                saved_telemetry = json.load(f)
                telemetry["runs"] = saved_telemetry.get("runs", {})
                if "metadata" in saved_telemetry:
                    telemetry["metadata"]["models_info"] = saved_telemetry["metadata"].get("models_info", {})
        except (OSError, ValueError, AttributeError) as e:
            # telemetry_stats.json ilegible: se arranca de cero, pero avisando -- antes
            # se perdian en silencio los runs de sesiones anteriores.
            print(f"  [WARN] telemetry_stats.json previo ilegible ({e}); se ignora y se regenera.")
            telemetry["runs"] = {}

    def get_model_size_info(model_name, model_path=None):
        info = {
            "file_size_gb": 0.0,
            "file_size_bytes": 0,
            "path": str(model_path) if model_path else ""
        }
        if model_path:
            p = Path(model_path)
            if p.exists():
                if p.is_file():
                    sz = p.stat().st_size
                else:
                    sz = sum(f.stat().st_size for f in p.glob("**/*") if f.is_file())
                info["file_size_bytes"] = sz
                info["file_size_gb"] = round(sz / (1024 ** 3), 3)
        return info

    def update_telemetry(model_name, prompt_id, data, model_path=None):
        if model_name not in telemetry["runs"]:
            telemetry["runs"][model_name] = {}
        
        if "metadata" not in telemetry:
            telemetry["metadata"] = {}
        if "models_info" not in telemetry["metadata"]:
            telemetry["metadata"]["models_info"] = {}

        if model_name not in telemetry["metadata"]["models_info"] or model_path:
            m_info = get_model_size_info(model_name, model_path)
            if m_info["file_size_gb"] > 0 or model_name not in telemetry["metadata"]["models_info"]:
                telemetry["metadata"]["models_info"][model_name] = m_info

        m_info = telemetry["metadata"]["models_info"].get(model_name, {})
        data["file_size_gb"] = m_info.get("file_size_gb", 0.0)
        data["file_size_bytes"] = m_info.get("file_size_bytes", 0)
        data["render_flags"] = render_flags

        if not data.get("skipped", False) or str(prompt_id) not in telemetry["runs"][model_name]:
            telemetry["runs"][model_name][str(prompt_id)] = data
        with open(telemetry_path, "w", encoding="utf-8") as f:
            json.dump(telemetry, f, indent=4, ensure_ascii=False)
        model_out_dir = out_dir / model_name
        model_out_dir.mkdir(parents=True, exist_ok=True)
        model_telemetry_path = model_out_dir / "reports" / "telemetry_stats.json"
        model_telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        model_telemetry = {
            "metadata": telemetry["metadata"],
            "runs": {model_name: telemetry["runs"][model_name]}
        }
        with open(model_telemetry_path, "w", encoding="utf-8") as f:
            json.dump(model_telemetry, f, indent=4, ensure_ascii=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # =================== RONDA 1: BASELINE (sólo si --baseline) ===================
    print("\n" + "-"*70)
    print(f" [*] RONDA 1: BASELINE TRITON (Evaluando {total_prompts} Prompts)")
    print("-"*70)

    if not args.baseline:
        print("  [OK] SALTADO (no se especificó --baseline).")
    elif args.mse_only:
        print("  [OK] SALTADO POR MODO MSE-ONLY.")
    else:
        model_name_base = "baseline"
        if args.mdl:
            model_name_base += "-MDL"
        model_name_base += _SUFIJO_FUSION
        acts_ref_file = out_dir / "baseline_activations.pt"
        skip_baseline = True
        for item in prompts_to_run:
            slug = generate_slug(item["prompt"])
            prefix = f"prompt_{item['id']:03d}_{slug}"
            img_exists = (out_dir / model_name_base / f"{prefix}_{model_name_base}.png").exists()
            latent_exists = (out_dir / model_name_base / "latents_pt" / f"{prefix}_{model_name_base}_latent.pt").exists()
            if args.skip_vae:
                is_done = latent_exists or img_exists
            else:
                is_done = img_exists
            
            if not is_done:
                skip_baseline = False
                break

        # Si quality está activo y no existen acts_ref, forzar rerun del primer prompt
        if args.quality and DriftAnalyzer is not None and not acts_ref_file.exists():
            skip_baseline = False
            if len(prompts_to_run) > 0:
                first_item = prompts_to_run[0]
                first_slug = generate_slug(first_item["prompt"])
                first_prefix = f"prompt_{first_item['id']:03d}_{first_slug}"
                for fn in [
                    out_dir / model_name_base / f"{first_prefix}_{model_name_base}.png",
                    out_dir / model_name_base / "latents_pt" / f"{first_prefix}_{model_name_base}_latent.pt"
                ]:
                    if fn.exists():
                        try:
                            fn.unlink()
                        except OSError as e:
                            # Si el fichero viejo no se puede borrar, la siguiente sesion lo tomara por
                            # un resultado valido ("ya existe -> saltar"): hay que avisar, no tragarlo.
                            print(f"  [WARN] No se pudo borrar {fn}: {e}")

        if skip_baseline:
            print("  [OK] FASE COMPLETADA EN SESIÓN ANTERIOR. Saltando carga de modelo.")
        else:
            kwargs_pipe = {"torch_dtype": torch.bfloat16}
            if custom_vae is not None:
                kwargs_pipe["vae"] = custom_vae
            if not args.prompt and not necesita_text_encoder_vivo:
                kwargs_pipe["text_encoder"] = None
                kwargs_pipe["tokenizer"] = None

            is_single_file = Path(args.src_dir).is_file() and str(args.src_dir).endswith('.safetensors')

            if is_single_file:
                from diffusers import ZImageTransformer2DModel
                print(f"  [CARGANDO] -> Extrayendo config y pesos del Transformer desde archivo único: {Path(args.src_dir).name}")
                _sched_cfg = Path(args.src_dir).parent / "scheduler_config.json"
                with safe_open(str(args.src_dir), framework="pt", device="cpu") as _f:
                    _config_incrustada = "config" in (_f.metadata() or {})
                if _config_incrustada and _sched_cfg.exists():
                    # Modo de tres ficheros: transformer (config incrustada) + scheduler_config.json al lado
                    # + embeddings precalculados. No hace falta carpeta de diffusers ni text encoder.
                    if kwargs_pipe.get("text_encoder", 0) is not None:
                        raise RuntimeError("Modo de fichero unico: requiere embeddings precalculados "
                                           "(--embeds-dir con todos los prompts); no carga text encoder.")
                    transformer_class_name = "ZImageTransformer2DModel"
                    from diffusers import ZImagePipeline, FlowMatchEulerDiscreteScheduler
                    transformer = cargar_transformer_bf16_fichero(args.src_dir)
                    scheduler = FlowMatchEulerDiscreteScheduler.from_config(json.loads(_sched_cfg.read_text(encoding="utf-8")))
                    print(f"  [CARGANDO] -> Pipeline sin carpeta de diffusers (scheduler: {_sched_cfg.name}, VAE: --vae-path)")
                    pipe = ZImagePipeline(scheduler=scheduler, vae=custom_vae, text_encoder=None,
                                          tokenizer=None, transformer=transformer)
                    # Solo el pipeline debe retener el transformer: asi `pipe.transformer = None` libera de verdad
                    # los 12 GB antes de decodificar el VAE (si queda esta variable, la VRAM no baja).
                    del transformer, scheduler
                else:
                    transformer = ZImageTransformer2DModel.from_single_file(args.src_dir, torch_dtype=torch.bfloat16)

                    pipe_dir = base_model_dir
                    if not os.path.exists(os.path.join(pipe_dir, "model_index.json")):
                        pipe_dir = os.path.join(base_model_dir, "Z-Image-Turbo")

                    print(f"  [CARGANDO] -> Cargando resto del Pipeline (VAE/Scheduler) desde: {pipe_dir}")
                    kwargs_pipe["transformer"] = transformer
                    kwargs_pipe["use_safetensors"] = True
                    pipe = DiffusionPipeline.from_pretrained(pipe_dir, **kwargs_pipe)
            else:
                model_dir = base_model_dir
                print(f"  [CARGANDO] -> Cargando arquitectura DiT (Baseline) desde: {model_dir}")
                kwargs_pipe["use_safetensors"] = True

                # Resolver clase del transformer
                transformer_class_name = "ZImageTransformer2DModel"
                trans_config_path = Path(model_dir) / "transformer" / "config.json"
                if trans_config_path.exists():
                    try:
                        with open(trans_config_path, "r", encoding="utf-8") as f:
                            trans_cfg = json.load(f)
                        if "_class_name" in trans_cfg:
                            transformer_class_name = trans_cfg["_class_name"]
                    except Exception:
                        pass
                transformer_class_name = resolver_class_name_transformer(args, transformer_class_name)

                if usa_pipeline_flux2(args, transformer_class_name):
                    from nucleo.transformer.flux_z_image_pipeline import FluxZImagePipeline
                    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
                    import diffusers
                    if getattr(args, "model_arch", None) == "krea" or transformer_class_name in ("Krea2Transformer2DModel", "AutoencoderKLQwenImage"):
                        vae_class = getattr(diffusers.models, "AutoencoderKLQwenImage", AutoencoderKL)
                    else:
                        vae_class = getattr(diffusers.models, "AutoencoderKLFlux2", AutoencoderKL)

                    if es_arquitectura_sefi(args, transformer_class_name):
                        transformer = load_sefi_transformer(model_dir)
                    else:
                        # Krea y otras arquitecturas Flux2 genericas: instanciar la clase real
                        # via diffusers (no requiere el wrapper especial de SeFi).
                        transformer_class = getattr(diffusers, transformer_class_name)
                        transformer = transformer_class.from_pretrained(
                            model_dir, subfolder="transformer", torch_dtype=torch.bfloat16
                        )
                    print(f"  -> [ROBUSTEZ] Instanciando VAE ({vae_class.__name__}) y Scheduler manualmente (Bypass de index)...")
                    if args.skip_vae:
                        vae = None
                    elif custom_vae is not None:
                        vae = custom_vae
                    else:
                        vae = vae_class.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.bfloat16)
                    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler")
                    _te, _tok = build_sefi_text_encoder_if_needed(model_dir, necesita_text_encoder_vivo, args)

                    if getattr(args, "model_arch", None) == "krea" or transformer_class_name in ("Krea2Transformer2DModel", "AutoencoderKLQwenImage"):
                        from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline
                        pipe = Krea2Pipeline(
                            scheduler=scheduler,
                            vae=vae,
                            text_encoder=_te,
                            tokenizer=_tok,
                            transformer=transformer
                        )
                    else:
                        from nucleo.transformer.flux_z_image_pipeline import FluxZImagePipeline
                        pipe = FluxZImagePipeline(
                            scheduler=scheduler,
                            vae=vae,
                            text_encoder=_te,
                            tokenizer=_tok,
                            transformer=transformer
                        )
                else:
                    # Preferir un export bf16 de fichero unico propio (mismo layout de
                    # tensores que el checkpoint fragmentado, generado con
                    # build_bf16_diffusers_export.py) si existe -- evita que
                    # DiffusionPipeline.from_pretrained lea y descarte el checkpoint HF
                    # fragmentado en FP32 (verificado ~4x mas lento, ver
                    # cargar_transformer_denso() en calibrar_activaciones.py, misma logica).
                    slug = Path(model_dir).name.lower().replace("-", "_")
                    bf16_diffusers = Path(model_dir).parent / f"{slug}_diffusers_bf16" / f"{slug}_diffusers_bf16.safetensors"
                    if bf16_diffusers.exists() and "transformer" not in kwargs_pipe:
                        from safetensors.torch import load_file as _load_bf16_file
                        import diffusers as _diffusers_mod  # nombre local propio: mas abajo en
                        # esta misma funcion hay un "import diffusers" condicional (rama flux2)
                        # que convierte "diffusers" en variable local de TODA la funcion en
                        # Python -- usar el nombre global aqui lanza UnboundLocalError si esta
                        # rama (else, no-flux2) se ejecuta sin haber pasado por esa otra rama.
                        print(f"  [CARGANDO] -> Export bf16 propio localizado ({bf16_diffusers.stat().st_size/1e9:.2f} GB): {bf16_diffusers.name}")
                        transformer_class = getattr(_diffusers_mod, transformer_class_name)
                        with torch.device("meta"):
                            transformer_bf16 = transformer_class.from_config(trans_cfg)
                        sd_bf16 = _load_bf16_file(str(bf16_diffusers), device="cpu")
                        transformer_bf16.load_state_dict(sd_bf16, strict=True, assign=True)
                        transformer_bf16 = transformer_bf16.to(dtype=torch.bfloat16)
                        del sd_bf16
                        kwargs_pipe["transformer"] = transformer_bf16
                    try:
                        pipe = DiffusionPipeline.from_pretrained(model_dir, **kwargs_pipe)
                    except Exception as e_load:
                        print(f"  [WARN] Falló la carga por DiffusionPipeline ({e_load}). Forzando ZImagePipeline...")
                        from diffusers import ZImagePipeline
                        pipe = ZImagePipeline.from_pretrained(model_dir, **kwargs_pipe)
            pipe.enable_attention_slicing()
            if not args.prompt and not necesita_text_encoder_vivo:
                strip_text_encoder_from_pipeline(pipe)
            if getattr(args, "low_vram", False):
                pipe.enable_sequential_cpu_offload()
            elif args.cpu_offload:
                pipe.enable_model_cpu_offload()
            else:
                print("  [TRANSFIRIENDO] -> Moviendo componentes activos Baseline a VRAM...")
                if hasattr(pipe, "transformer") and pipe.transformer is not None:
                    es_cuda = any(p.device.type == "cuda" for p in pipe.transformer.parameters())
                    es_meta = any(p.device.type == "meta" for p in pipe.transformer.parameters())
                    if not es_cuda and not es_meta:
                        pipe.transformer.to(device)
                if not args.skip_vae and hasattr(pipe, "vae") and pipe.vae is not None:
                    es_cuda_vae = any(p.device.type == "cuda" for p in pipe.vae.parameters())
                    es_meta_vae = any(p.device.type == "meta" for p in pipe.vae.parameters())
                    if not es_cuda_vae and not es_meta_vae:
                        pipe.vae.to(device)
                purge_vram()
            _apply_compile(pipe, label="Baseline")

            analyzer = None
            if args.quality and DriftAnalyzer is not None and not acts_ref_file.exists():
                analyzer = DriftAnalyzer()
                t_types = (torch.nn.Linear,)
                try:
                    from nucleo.transformer.Code_Triton.dequantizer import LinearCEQ11
                    t_types = (torch.nn.Linear, LinearCEQ11)
                except ImportError:
                    pass
                analyzer.register_hooks(pipe.transformer, is_reference=True, target_types=t_types)
                print("  [QUALITY] Hooks de captura registrados sobre el Baseline.")

            for i, (item, p_data) in enumerate(zip(prompts_to_run, embeddings_cache)):
                if i == 0:
                    mode = "warmup"
                    skip_speed = True
                elif i == 1:
                    mode = "profile" if args.trace else "speed"
                    skip_speed = args.trace
                elif i == 2 and args.hw_profile:
                    mode = "silicon"
                    skip_speed = True
                else:
                    mode = "speed"
                    skip_speed = False

                res = get_or_generate(model_name_base, i, item, p_data, pipe, out_dir, total_prompts,
                                      steps=args.steps, seed=args.seed, cfg=args.cfg,
                                      mode=mode, use_hw_counters=args.hw_profile,
                                      width=args.width, height=args.height,
                                      negative_prompt=args.negative_prompt,
                                      use_mdl=args.mdl,
                                      skip_vae=args.skip_vae,
                                      save_vae=args.save_vae)
                if skip_speed:
                    res["skip_speed_stats"] = True
                update_telemetry(model_name_base, item["id"], res, model_path=args.src_dir)

                if i == 0 and analyzer is not None:
                    analyzer.remove_hooks()
                    torch.save(analyzer._activations_ref, acts_ref_file)
                    print(f"  [QUALITY] [OK] Activaciones de referencia guardadas en: {acts_ref_file}")
                    analyzer = None

            if args.skip_vae:
                pipe.transformer = None
                if hasattr(pipe, "text_encoder"):
                    pipe.text_encoder = None
                purge_vram()
                decode_saved_latents(pipe, model_name_base, out_dir, prompts_to_run, args.save_vae, device, base_model_dir=base_model_dir, custom_vae=custom_vae, vae_path=args.vae_path, model_arch=getattr(args, "model_arch", None), transformer_class_name=transformer_class_name)
            del pipe
            purge_vram()

    # =================== RONDA GGUF ===================
    if args.gguf_models:
        if load_gguf_model is None:
            print("  [WARN] No se encontró 'load_gguf_model'. Saltando pruebas GGUF.")
        else:
            for gguf_path_str in args.gguf_models:
                gguf_path = Path(gguf_path_str)
                if not gguf_path.is_absolute():
                    gguf_path = BASE_DIR / gguf_path
                model_name_gguf = "gguf_" + gguf_path.stem.lower().replace(base_model_prefix, "")
                if args.mdl:
                    model_name_gguf += "-MDL"
                model_name_gguf += _SUFIJO_FUSION

                print("\n" + "-"*70)
                print(f" [*] RONDA GGUF: {model_name_gguf.upper()} (Evaluando {total_prompts} Prompts)")
                print("-"*70)

                if args.mse_only:
                    print("  [OK] INFERENCIA SALTADA POR MODO MSE-ONLY.")
                else:
                    acts_ref_file = out_dir / "baseline_activations.pt"
                    cert_file = out_dir / model_name_gguf / "reports" / "integrity_certificate.json"
                    cert_file.parent.mkdir(parents=True, exist_ok=True)

                    skip_gguf = True
                    for item in prompts_to_run:
                        slug = generate_slug(item["prompt"])
                        prefix = f"prompt_{item['id']:03d}_{slug}"
                        img_exists = (out_dir / model_name_gguf / f"{prefix}_{model_name_gguf}.png").exists()
                        latent_exists = (out_dir / model_name_gguf / "latents_pt" / f"{prefix}_{model_name_gguf}_latent.pt").exists()
                        if args.skip_vae:
                            is_done = latent_exists or img_exists
                        else:
                            is_done = img_exists
                        
                        if not is_done:
                            skip_gguf = False
                            break

                    if args.quality and DriftAnalyzer is not None and acts_ref_file.exists() and not cert_file.exists():
                        skip_gguf = False
                        if len(prompts_to_run) > 0:
                            first_item = prompts_to_run[0]
                            first_slug = generate_slug(first_item["prompt"])
                            first_prefix = f"prompt_{first_item['id']:03d}_{first_slug}"
                            for fn in [
                                out_dir / model_name_gguf / f"{first_prefix}_{model_name_gguf}.png",
                                out_dir / model_name_gguf / "latents_pt" / f"{first_prefix}_{model_name_gguf}_latent.pt"
                            ]:
                                if fn.exists():
                                    try:
                                        fn.unlink()
                                    except OSError as e:
                                        # Si el fichero viejo no se puede borrar, la siguiente sesion lo tomara por
                                        # un resultado valido ("ya existe -> saltar"): hay que avisar, no tragarlo.
                                        print(f"  [WARN] No se pudo borrar {fn}: {e}")

                    if skip_gguf:
                        print("  [OK] FASE COMPLETADA EN SESIÓN ANTERIOR. Saltando carga de modelo.")
                    else:
                        model_dir = base_model_dir
                        kwargs_pipe = {"torch_dtype": torch.bfloat16, "use_safetensors": True}
                        if custom_vae is not None:
                            kwargs_pipe["vae"] = custom_vae
                        if not args.prompt and not necesita_text_encoder_vivo:
                            kwargs_pipe["text_encoder"] = None
                            kwargs_pipe["tokenizer"] = None

                        if "trans_cfg" not in locals():
                            trans_config_path = Path(model_dir) / "transformer" / "config.json"
                            if trans_config_path.exists():
                                try:
                                    with open(trans_config_path, "r", encoding="utf-8") as f:
                                        trans_cfg = json.load(f)
                                except Exception:
                                    trans_cfg = {}
                            else:
                                trans_cfg = {}

                        class_name = resolver_class_name_transformer(args, trans_cfg.get("_class_name", "ZImageTransformer2DModel"))
                        import diffusers
                        transformer_class = getattr(diffusers, class_name, getattr(diffusers, "ZImageTransformer2DModel", None))

                        if usa_pipeline_flux2(args, class_name):
                            from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
                            if getattr(args, "model_arch", None) == "krea" or class_name in ("Krea2Transformer2DModel", "AutoencoderKLQwenImage"):
                                vae_class = getattr(diffusers.models, "AutoencoderKLQwenImage", AutoencoderKL)
                            else:
                                vae_class = getattr(diffusers.models, "AutoencoderKLFlux2", AutoencoderKL)

                            if es_arquitectura_sefi(args, class_name):
                                transformer = load_sefi_transformer(model_dir)
                            else:
                                with torch.device('meta'):
                                    transformer = transformer_class(**trans_cfg)
                                # bf16 como el baseline: sin esto el esqueleto nace en fp32 y
                                # patch_model_with_gguf respeta ese dtype -> GGUF calculaba en
                                # fp32 (salida 32.9 dB vs 40.2 dB en bf16 contra el denso,
                                # VRAM desbordada). Ver memoria krea2_gguf_tribunal_fp32.
                                transformer = transformer.to(torch.bfloat16)

                            if args.skip_vae:
                                vae = None
                            elif custom_vae is not None:
                                vae = custom_vae
                            else:
                                vae = vae_class.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.bfloat16)
                            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(model_dir, subfolder="scheduler")
                            _te, _tok = build_sefi_text_encoder_if_needed(model_dir, necesita_text_encoder_vivo, args)

                            if getattr(args, "model_arch", None) == "krea" or class_name in ("Krea2Transformer2DModel", "AutoencoderKLQwenImage"):
                                from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline
                                pipe = Krea2Pipeline(
                                    scheduler=scheduler,
                                    vae=vae,
                                    text_encoder=_te,
                                    tokenizer=_tok,
                                    transformer=transformer
                                )
                            else:
                                from nucleo.transformer.flux_z_image_pipeline import FluxZImagePipeline
                                pipe = FluxZImagePipeline(
                                    scheduler=scheduler,
                                    vae=vae,
                                    text_encoder=_te,
                                    tokenizer=_tok,
                                    transformer=transformer
                                )
                        else:
                            try:
                                pipe = DiffusionPipeline.from_pretrained(model_dir, **kwargs_pipe)
                            except Exception as e_load:
                                from diffusers import ZImagePipeline
                                pipe = ZImagePipeline.from_pretrained(model_dir, **kwargs_pipe)

                        pipe.enable_attention_slicing()
                        if not args.prompt and not necesita_text_encoder_vivo:
                            strip_text_encoder_from_pipeline(pipe)

                        print(f"  -> Inyectando pesos GGUF (Optimizado VRAM) desde: {gguf_path.name}")
                        try:
                            from nucleo.transformer.tools.load_gguf import patch_model_with_gguf, z_image_gguf_key_map
                            # key_mapper por arquitectura: el mapeo por defecto (_default_gguf_key_map,
                            # dentro de load_gguf.py) esta escrito para la convencion de nombres de
                            # Krea2/Flux2 ("blocks.N.attn.wq"...) y NO reconoce ninguno de los prefijos
                            # reales del .gguf de Z-Image-Turbo ("layers.", "noise_refiner.",
                            # "context_refiner.", "x_embedder.", "final_layer.", QKV fusionado). Sin
                            # esto, ~210 parametros (noise_refiner/context_refiner/embedders enteros)
                            # se quedaban silenciosamente con su peso bf16 original sin comprimir --
                            # no crasheaba porque el transformer de z_image ya viene materializado en
                            # bf16 real (DiffusionPipeline.from_pretrained), asi que el "GGUF" resultante
                            # era en realidad un hibrido sin detectarse (ver load_gguf_key_mapping_bugs
                            # / z_image_gguf_key_mapper en memoria). Verificado con verify_gguf_mapping.py:
                            # 0 parametros huerfanos con este mapper vs 210 con el por defecto.
                            gguf_key_mapper = z_image_gguf_key_map if getattr(args, "model_arch", None) == "z_image" else None
                            patch_model_with_gguf(pipe.transformer, str(gguf_path), device, key_mapper=gguf_key_mapper)
                            print("  [OK] Parche GGUF en VRAM completado.")
                        except Exception as e:
                            print(f"  [!] ERROR cargando GGUF: {e}")
                            del pipe
                            purge_vram()
                            continue

                        analyzer = run_quality_analysis_if_needed(model_name_gguf, pipe, out_dir, args, prompts_to_run)

                        for i, (item, p_data) in enumerate(zip(prompts_to_run, embeddings_cache)):
                            if i == 0:
                                mode = "warmup"; skip_speed = True
                            elif i == 1:
                                mode = "profile" if args.trace else "speed"
                                skip_speed = args.trace
                            elif i == 2 and args.hw_profile:
                                mode = "silicon"; skip_speed = True
                            else:
                                mode = "speed"; skip_speed = False

                            res = get_or_generate(model_name_gguf, i, item, p_data, pipe, out_dir, total_prompts,
                                                  steps=args.steps, seed=args.seed, cfg=args.cfg,
                                                  mode=mode, use_hw_counters=args.hw_profile,
                                                  width=args.width, height=args.height,
                                                  negative_prompt=args.negative_prompt,
                                                  use_mdl=args.mdl,
                                                  skip_vae=args.skip_vae,
                                                  save_vae=args.save_vae)
                            if skip_speed:
                                res["skip_speed_stats"] = True
                            update_telemetry(model_name_gguf, item["id"], res, model_path=gguf_path)

                            if i == 0 and analyzer is not None:
                                finalize_quality_analysis(model_name_gguf, analyzer, out_dir, pipe, base_model_dir=args.src_dir)
                                analyzer = None

                        if args.skip_vae:
                            pipe.transformer = None
                            if hasattr(pipe, "text_encoder"):
                                pipe.text_encoder = None
                            purge_vram()
                            decode_saved_latents(pipe, model_name_gguf, out_dir, prompts_to_run, args.save_vae, device, base_model_dir=base_model_dir, custom_vae=custom_vae, vae_path=args.vae_path, model_arch=getattr(args, "model_arch", None), transformer_class_name=class_name)
                        del pipe
                        purge_vram()

                # MSE deshabilitado
                # if args.mse:
                #     run_mse_comparison(model_name_gguf, gguf_path, args.src_dir, out_dir)

    # =================== RONDA XEIRON ===================
    if args.xeiron_models:
        for xeiron_path_str in args.xeiron_models:
            # Elemento "a.xeiron+b.xeiron": combinar varios archivos de bits distintos del
            # mismo modelo en una sola ronda (ver --bits-policy), sin fusionarlos en disco.
            sub_rutas_str = xeiron_path_str.split("+")
            xeiron_paths_multi = []
            for s in sub_rutas_str:
                p = Path(s)
                if not p.is_absolute():
                    p = BASE_DIR / p
                xeiron_paths_multi.append(p)
            es_multi_archivo = len(xeiron_paths_multi) > 1
            xeiron_path = xeiron_paths_multi[0]

            bits_policy_ronda = args.bits_policy
            model_name_xeiron = xeiron_path.stem if not es_multi_archivo else (
                "+".join(p.stem for p in xeiron_paths_multi)
            )
            # Convencion unica: carpeta sin sufijo = SIN fusion (forward original de diffusers); carpeta "-fusion" =
            # CON fusion (kernels Triton propios). Con TRIBUNAL_MODO=sinfusion|fusion (tribunal.bat) solo la ronda
            # con fusion lleva "-fusion".
            if os.environ.get("TRIBUNAL_MODO", "") in ("sinfusion", "fusion"):
                model_name_xeiron += _SUFIJO_FUSION
            if es_multi_archivo and args.bits_policy and args.bits_policy.startswith("calib:"):
                if not args.calib_path:
                    raise ValueError("--bits-policy calib:<umbral> requiere --calib-path")
                umbral_calib = float(args.bits_policy.split(":", 1)[1])

                def _bits_de_nombre(p: Path) -> int:
                    m = re.search(r"_(\d+)b(?:_|\.|$)", p.stem)
                    return int(m.group(1)) if m else 0

                bits_por_archivo = [_bits_de_nombre(p) for p in xeiron_paths_multi]
                bits_base = bits_por_archivo[0]
                bits_protegidas = max(bits_por_archivo)
                raise SystemExit("--bits-policy calib:<umbral> no esta disponible en esta distribucion (requiere la forja).")
                model_name_xeiron = f"{bits_base}b-c{bits_protegidas}b"
                print(f"  [*] bits_policy calibrada (umbral={umbral_calib}): "
                      f"{len(bits_policy_ronda)} capas -> {bits_protegidas}b, resto -> {bits_base}b")

            if args.mdl:
                model_name_xeiron += "-MDL"

            print("\n" + "-"*70)
            print(f" [*] RONDA XEIRON: {model_name_xeiron.upper()} (Evaluando {total_prompts} Prompts)")
            print("-"*70)

            if args.mse_only:
                print("  [OK] INFERENCIA SALTADA POR MODO MSE-ONLY.")
            else:
                acts_ref_file = out_dir / "baseline_activations.pt"
                cert_file = out_dir / model_name_xeiron / "reports" / "integrity_certificate.json"
                cert_file.parent.mkdir(parents=True, exist_ok=True)

                skip_xeiron = True
                for item in prompts_to_run:
                    slug = generate_slug(item["prompt"])
                    prefix = f"prompt_{item['id']:03d}_{slug}"
                    img_exists = (out_dir / model_name_xeiron / f"{prefix}_{model_name_xeiron}.png").exists()
                    latent_exists = (out_dir / model_name_xeiron / "latents_pt" / f"{prefix}_{model_name_xeiron}_latent.pt").exists()
                    if args.skip_vae:
                        is_done = latent_exists or img_exists
                    else:
                        is_done = img_exists
                    
                    if not is_done:
                        skip_xeiron = False
                        break

                if args.quality and DriftAnalyzer is not None and acts_ref_file.exists() and not cert_file.exists():
                    skip_xeiron = False
                    if len(prompts_to_run) > 0:
                        first_item = prompts_to_run[0]
                        first_slug = generate_slug(first_item["prompt"])
                        first_prefix = f"prompt_{first_item['id']:03d}_{first_slug}"
                        for fn in [
                            out_dir / model_name_xeiron / f"{first_prefix}_{model_name_xeiron}.png",
                            out_dir / model_name_xeiron / "latents_pt" / f"{first_prefix}_{model_name_xeiron}_latent.pt"
                        ]:
                            if fn.exists():
                                try:
                                    fn.unlink()
                                except OSError as e:
                                    # Si el fichero viejo no se puede borrar, la siguiente sesion lo tomara por
                                    # un resultado valido ("ya existe -> saltar"): hay que avisar, no tragarlo.
                                    print(f"  [WARN] No se pudo borrar {fn}: {e}")

                skip_ema = True
                model_name_ema = model_name_xeiron + "-EMA"
                if _EMA_AVAILABLE and args.ema:
                    for item in prompts_to_run:
                        slug = generate_slug(item["prompt"])
                        prefix = f"prompt_{item['id']:03d}_{slug}"
                        img_exists = (out_dir / model_name_ema / f"{prefix}_{model_name_ema}.png").exists()
                        latent_exists = (out_dir / model_name_ema / "latents_pt" / f"{prefix}_{model_name_ema}_latent.pt").exists()
                        if args.skip_vae:
                            is_done = latent_exists or img_exists
                        else:
                            is_done = img_exists
                        
                        if not is_done:
                            skip_ema = False
                            break

                # ── Sub-Ronda XEIRON Estándar (siempre se ejecuta si hay modelos) ──
                if skip_xeiron:
                    print("  [OK] FASE COMPLETADA EN SESIÓN ANTERIOR. Saltando carga de modelo XEIRON normal.")
                else:
                    print(f"  [CARGANDO] -> Levantando arquitectura DiT para XEIRON ({model_name_xeiron})")
                    print(f"  [CARGANDO] -> Preparando inyeccion desde: {xeiron_path.name}")

                    from diffusers import ZImageTransformer2DModel, FlowMatchEulerDiscreteScheduler
                    from transformers import Qwen2TokenizerFast

                    is_single_file = Path(args.src_dir).is_file() and str(args.src_dir).endswith('.safetensors')
                    from diffusers import ZImagePipeline, ZImageTransformer2DModel, FlowMatchEulerDiscreteScheduler
                    
                    if is_single_file:
                        print(f"  [CARGANDO] -> Instanciando Transformer desde JSON incrustado en: {Path(args.src_dir).name}")
                        transformer = ZImageTransformer2DModel.from_single_file(args.src_dir, torch_dtype=torch.bfloat16)
                        pipe_dir = base_model_dir
                        if not os.path.exists(os.path.join(pipe_dir, "model_index.json")):
                            pipe_dir = os.path.join(base_model_dir, "Z-Image-Turbo")
                    else:
                        config_path = os.path.join(base_model_dir, "transformer", "config.json")
                        if os.path.exists(config_path):
                            with open(config_path, "r") as f:
                                transformer_config = json.load(f)
                        else:
                            arch = getattr(args, "model_arch", "z_image")
                            print(f"  [*] Carpeta original 'transformer' no encontrada en {base_model_dir}. Inyectando mapa de arquitectura DiT por defecto ({arch}) en memoria...")
                            if arch == "krea":
                                transformer_config = {
                                    "_class_name": "Krea2Transformer2DModel",
                                    "_diffusers_version": "0.39.0.dev0",
                                    "in_channels": 64,
                                    "num_layers": 28,
                                    "num_refiner_text_blocks": 2,
                                    "num_attention_heads": 48,
                                    "num_key_value_heads": 12,
                                    "text_hidden_dim": 2560,
                                    "rope_theta": 1000.0,
                                    "axes_dims_rope": [32, 48, 48],
                                    "attention_head_dim": 128,
                                    "intermediate_size": 16384,
                                    "num_layerwise_text_blocks": 2,
                                    "num_text_layers": 12,
                                    "text_intermediate_size": 6912,
                                    "text_num_attention_heads": 20,
                                    "text_num_key_value_heads": 20,
                                    "timestep_embed_dim": 256,
                                    "norm_eps": 1e-05
                                }
                            else:
                                transformer_config = {
                                    "_class_name": "ZImageTransformer2DModel",
                                    "_diffusers_version": "0.36.0.dev0",
                                    "all_f_patch_size": [1],
                                    "all_patch_size": [2],
                                    "axes_dims": [32, 48, 48],
                                    "axes_lens": [1536, 512, 512],
                                    "cap_feat_dim": 2560,
                                    "dim": 3840,
                                    "in_channels": 16,
                                    "n_heads": 30,
                                    "n_kv_heads": 30,
                                    "n_layers": 30,
                                    "n_refiner_layers": 2,
                                    "norm_eps": 1e-05,
                                    "qk_norm": True,
                                    "rope_theta": 256.0,
                                    "t_scale": 1000.0
                                }
                            
                        class_name = resolver_class_name_transformer(args, transformer_config.get("_class_name", "ZImageTransformer2DModel"))
                        import diffusers
                        transformer_class = getattr(diffusers, class_name, ZImageTransformer2DModel)
                        with torch.device('meta'):
                            transformer = transformer_class(**transformer_config)
                        pipe_dir = base_model_dir

                    kwargs_pipe = {
                        "torch_dtype": torch.bfloat16,
                        "use_safetensors": True,
                        "low_cpu_mem_usage": True,
                        "transformer": transformer
                    }
                    if custom_vae is not None:
                        kwargs_pipe["vae"] = custom_vae
                    if not args.prompt and not necesita_text_encoder_vivo:
                        kwargs_pipe["text_encoder"] = None
                        kwargs_pipe["tokenizer"] = None
                    if usa_pipeline_flux2(args, transformer_class.__name__):
                        from nucleo.transformer.flux_z_image_pipeline import FluxZImagePipeline
                        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
                        import diffusers
                        if getattr(args, "model_arch", None) == "krea" or transformer_class.__name__ in ("Krea2Transformer2DModel", "AutoencoderKLQwenImage"):
                            vae_class = getattr(diffusers.models, "AutoencoderKLQwenImage", AutoencoderKL)
                        else:
                            vae_class = getattr(diffusers.models, "AutoencoderKLFlux2", AutoencoderKL)

                        if es_arquitectura_sefi(args, transformer_class.__name__):
                            transformer = load_sefi_transformer(pipe_dir)
                        print(f"  -> [ROBUSTEZ] Instanciando VAE ({vae_class.__name__}) y Scheduler manualmente para Xeiron (Bypass de index)...")
                        if args.skip_vae:
                            vae = None
                        elif custom_vae is not None:
                            vae = custom_vae
                        else:
                            vae = vae_class.from_pretrained(pipe_dir, subfolder="vae", torch_dtype=torch.bfloat16)
                        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(pipe_dir, subfolder="scheduler")
                        _te, _tok = build_sefi_text_encoder_if_needed(pipe_dir, necesita_text_encoder_vivo, args)

                        if getattr(args, "model_arch", None) == "krea" or transformer_class.__name__ in ("Krea2Transformer2DModel", "AutoencoderKLQwenImage"):
                            from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline
                            pipe = Krea2Pipeline(
                                scheduler=scheduler,
                                vae=vae,
                                text_encoder=_te,
                                tokenizer=_tok,
                                transformer=transformer
                            )
                        else:
                            from nucleo.transformer.flux_z_image_pipeline import FluxZImagePipeline
                            pipe = FluxZImagePipeline(
                                scheduler=scheduler,
                                vae=vae,
                                text_encoder=_te,
                                tokenizer=_tok,
                                transformer=transformer
                            )
                    else:
                        pipe = ZImagePipeline.from_pretrained(pipe_dir, **kwargs_pipe)
                    pipe.enable_attention_slicing()
                    if not args.prompt and not necesita_text_encoder_vivo:
                        strip_text_encoder_from_pipeline(pipe)
                    if es_arquitectura_sefi(args, transformer_class.__name__):
                        # [ROBUSTEZ] load_sefi_transformer ya materializo los pesos reales via
                        # load_state_dict (no se construyo bajo meta-device). Llamar a to_empty()
                        # aqui destruiria esos pesos reales sustituyendolos por memoria sin inicializar.
                        print("  -> [ROBUSTEZ] Omitiendo to_empty() para SeFi/Flux2: los pesos base ya estan materializados.")
                    else:
                        # [2026-09-09] to_empty(device="cpu") materializaba el modelo DENSO
                        # completo en RAM (25.6GB para Krea2 bf16) justo antes de que
                        # cargar_modelo()/cargar_modelo_multi_archivo() lo sustituyeran capa
                        # a capa por las versiones cuantizadas -- ambas funciones YA soportan
                        # trabajar directamente sobre el esqueleto en 'meta' sin necesitar esto
                        # (ver su docstring: la sustitucion de submodulos ocurre primero, la
                        # materializacion real solo se hace despues para los passthrough, mucho
                        # mas pequenos). Para Z-Image-Turbo (12.3GB denso) el desperdicio pasaba
                        # desapercibido; para Krea2 (25.6GB denso) empujaba los 32GB de RAM del
                        # sistema al limite, degradando el driver de CUDA de forma que se
                        # manifestaba como un aparente OOM de VRAM (~20GB) pese a que el .xeiron
                        # cuantizado real solo pesa 8GB. El transformer se deja en 'meta' y es
                        # cargar_modelo() quien lo materializa correctamente.
                        print("  -> [ROBUSTEZ] Omitiendo to_empty(): cargar_modelo() materializa "
                              "directamente desde 'meta', evita duplicar el modelo denso en RAM.")

                    print(f"  [CARGANDO] -> Desempaquetando y leyendo modelo XEIRON desde: "
                          f"{'+'.join(p.name for p in xeiron_paths_multi) if es_multi_archivo else xeiron_path.name}")
                    try:
                        omega_loaded = False
                        target_load_device = "cpu" if (getattr(args, "low_vram", False) or getattr(args, "cpu_offload", False)) else device
                        if es_multi_archivo:
                            # Combinar varios .xeiron de bits distintos del mismo modelo en una
                            # sola ronda, sin fusionarlos en disco -- ver --bits-policy.
                            from nucleo.transformer.Code_Triton.dequantizer import cargar_modelo_multi_archivo
                            bits_policy = (
                                int(bits_policy_ronda) if (isinstance(bits_policy_ronda, str) and bits_policy_ronda.lstrip("-").isdigit())
                                else bits_policy_ronda
                            )
                            cargar_modelo_multi_archivo(
                                pipe.transformer, [str(p) for p in xeiron_paths_multi],
                                device=target_load_device, bits_policy=bits_policy,
                                verify_sha=not getattr(args, "no_verify_sha", False)
                            )
                            print("  [OK] Carga multi-archivo XEIRON finalizada con éxito.")
                            omega_loaded = True
                        if not omega_loaded:
                            print("  [*] Cargando modelo XEIRON con dequantizer unificado Triton JIT (main)...")
                            from nucleo.transformer.Code_Triton import cargar_modelo
                            cargar_modelo(pipe.transformer, str(xeiron_path), device=target_load_device, verify_sha=not getattr(args, "no_verify_sha", False))
                            print("  [OK] Carga del modelo XEIRON finalizada con éxito.")
                            import gc
                            gc.collect()
                            purge_vram()
                    except Exception as e:
                        print(f"  [!] ERROR cargando XEIRON: {e}")
                        xeiron_fallidos.append(str(xeiron_path))
                        traceback.print_exc()
                        del pipe
                        purge_vram()
                        continue

                    if getattr(args, "low_vram", False):
                        pipe.enable_sequential_cpu_offload()
                    elif args.cpu_offload:
                        pipe.enable_model_cpu_offload()
                    else:
                        print("  [TRANSFIRIENDO] -> Moviendo componentes activos XEIRON a VRAM...")
                        # El dequantizer de Triton ya carga y materializa los pesos directamente en GPU,
                        # llamar a pipe.transformer.to(device) es redundante y puede fragmentar VRAM.
                        # Sólo lo transferimos si por alguna razón no está en GPU.
                        if hasattr(pipe, "transformer") and pipe.transformer is not None:
                            es_cuda = any(p.device.type == "cuda" for p in pipe.transformer.parameters())
                            es_meta = any(p.device.type == "meta" for p in pipe.transformer.parameters())
                            if not es_cuda and not es_meta:
                                pipe.transformer.to(device)
                        if not args.skip_vae and hasattr(pipe, "vae") and pipe.vae is not None:
                            es_cuda_vae = any(p.device.type == "cuda" for p in pipe.vae.parameters())
                            es_meta_vae = any(p.device.type == "meta" for p in pipe.vae.parameters())
                            if not es_cuda_vae and not es_meta_vae:
                                pipe.vae.to(device)
                    purge_vram()
                    _apply_compile(pipe, label=model_name_xeiron)

                    analyzer = run_quality_analysis_if_needed(model_name_xeiron, pipe, out_dir, args, prompts_to_run)

                    for i, (item, p_data) in enumerate(zip(prompts_to_run, embeddings_cache)):
                        if i == 0:
                            mode = "warmup"; skip_speed = True
                        elif i == 1:
                            mode = "profile" if args.trace else "speed"
                            skip_speed = args.trace
                        elif i == 2 and args.hw_profile:
                            mode = "silicon"; skip_speed = True
                        else:
                            mode = "speed"; skip_speed = False

                        res = get_or_generate(model_name_xeiron, i, item, p_data, pipe, out_dir, total_prompts,
                                              steps=args.steps, seed=args.seed, cfg=args.cfg,
                                              mode=mode, use_hw_counters=args.hw_profile,
                                              width=args.width, height=args.height,
                                              negative_prompt=args.negative_prompt,
                                              use_mdl=args.mdl,
                                              skip_vae=args.skip_vae,
                                              save_vae=args.save_vae)
                        if skip_speed:
                            res["skip_speed_stats"] = True
                        update_telemetry(model_name_xeiron, item["id"], res, model_path=xeiron_path)
                        if i == 0:
                            purge_vram()

                        if i == 0 and analyzer is not None:
                            finalize_quality_analysis(model_name_xeiron, analyzer, out_dir, pipe, base_model_dir=args.src_dir)
                            analyzer = None

                    if args.skip_vae:
                        pipe.transformer = None
                        if hasattr(pipe, "text_encoder") and not args.prompt:
                            pipe.text_encoder = None
                        purge_vram()
                        decode_saved_latents(pipe, model_name_xeiron, out_dir, prompts_to_run, args.save_vae, device, base_model_dir=base_model_dir, custom_vae=custom_vae, vae_path=args.vae_path, model_arch=getattr(args, "model_arch", None), transformer_class_name=class_name)
                    del pipe
                    purge_vram()

                # ── Sub-Ronda EMA (sólo si --ema) ──
                if _EMA_AVAILABLE and args.ema:
                    if skip_ema:
                        print("  [OK] FASE EMA COMPLETADA EN SESIÓN ANTERIOR. Saltando carga XEIRON-EMA.")
                    else:
                        print(f"  -> Cargando modelo XEIRON con EMA desde: {xeiron_path.name}")
                        from diffusers import ZImageTransformer2DModel

                        is_single_file = Path(args.src_dir).is_file() and str(args.src_dir).endswith('.safetensors')
                        from diffusers import ZImagePipeline, ZImageTransformer2DModel
                        
                        if is_single_file:
                            print(f"  [CARGANDO] -> Instanciando Transformer desde JSON incrustado en: {Path(args.src_dir).name}")
                            transformer = ZImageTransformer2DModel.from_single_file(args.src_dir, torch_dtype=torch.bfloat16)
                            pipe_dir = base_model_dir
                            if not os.path.exists(os.path.join(pipe_dir, "model_index.json")):
                                pipe_dir = os.path.join(base_model_dir, "Z-Image-Turbo")
                        else:
                            config_path = os.path.join(base_model_dir, "transformer", "config.json")
                            with open(config_path, "r") as f:
                                transformer_config = json.load(f)
                            class_name = resolver_class_name_transformer(args, transformer_config.get("_class_name", "ZImageTransformer2DModel"))
                            import diffusers
                            transformer_class = getattr(diffusers, class_name, ZImageTransformer2DModel)
                            with torch.device('meta'):
                                transformer = transformer_class(**transformer_config)
                            pipe_dir = base_model_dir

                        kwargs_pipe = {
                            "torch_dtype": torch.bfloat16,
                            "use_safetensors": True,
                            "low_cpu_mem_usage": True,
                            "transformer": transformer
                        }
                        if custom_vae is not None:
                            kwargs_pipe["vae"] = custom_vae
                        if not args.prompt and not necesita_text_encoder_vivo:
                            kwargs_pipe["text_encoder"] = None
                            kwargs_pipe["tokenizer"] = None
                        if usa_pipeline_flux2(args, transformer_class.__name__):
                            from nucleo.transformer.flux_z_image_pipeline import FluxZImagePipeline
                            if es_arquitectura_sefi(args, transformer_class.__name__):
                                kwargs_pipe["transformer"] = load_sefi_transformer(pipe_dir)
                            _te, _tok = build_sefi_text_encoder_if_needed(pipe_dir, necesita_text_encoder_vivo, args)
                            if _te is not None:
                                kwargs_pipe["text_encoder"] = _te
                                kwargs_pipe["tokenizer"] = _tok
                            pipe = FluxZImagePipeline.from_pretrained(pipe_dir, **kwargs_pipe)
                        elif getattr(args, "model_arch", None) == "krea":
                            # Ver comentario equivalente en la ronda XEIRON: Krea2Pipeline se
                            # resuelve solo via model_index.json, forzar ZImagePipeline rompe.
                            pipe = DiffusionPipeline.from_pretrained(pipe_dir, **kwargs_pipe)
                        else:
                            pipe = ZImagePipeline.from_pretrained(pipe_dir, **kwargs_pipe)
                        pipe.enable_attention_slicing()
                        if not args.prompt and not necesita_text_encoder_vivo:
                            strip_text_encoder_from_pipeline(pipe)
                        if es_arquitectura_sefi(args, transformer_class.__name__):
                            # [ROBUSTEZ] load_sefi_transformer ya materializo los pesos reales via
                            # load_state_dict (no se construyo bajo meta-device). Llamar a to_empty()
                            # aqui destruiria esos pesos reales sustituyendolos por memoria sin inicializar.
                            print("  -> [ROBUSTEZ] Omitiendo to_empty() para SeFi/Flux2: los pesos base ya estan materializados.")
                        else:
                            pipe.transformer.to_empty(device="cpu").to(torch.bfloat16)

                        try:
                            print("  [*] Cargando modelo XEIRON para EMA con dequantizer unificado Triton JIT...")
                            from nucleo.transformer.Code_Triton import cargar_modelo
                            cargar_modelo(pipe.transformer, str(xeiron_path), device=device)
                            print("  [OK] Carga del modelo XEIRON para EMA finalizada con éxito.")
                            installed = patch_model_ema(
                                model=pipe.transformer, tensors={},
                                beta=BETA_DEFAULT, gamma=GAMMA_DEFAULT, eth=ETH_DEFAULT, verbose=True
                            )
                            print("  [OK] Fusión EMA completada.")
                        except Exception as e:
                            print(f"  [!] ERROR cargando XEIRON-EMA: {e}")
                            traceback.print_exc()
                            del pipe
                            purge_vram()
                            continue

                        if getattr(args, "low_vram", False):
                            pipe.enable_sequential_cpu_offload()
                        elif args.cpu_offload:
                            pipe.enable_model_cpu_offload()
                        else:
                            print("  [TRANSFIRIENDO] -> Moviendo componentes activos XEIRON-EMA a VRAM...")
                            if hasattr(pipe, "transformer") and pipe.transformer is not None:
                                pipe.transformer.to(device)
                            if not args.skip_vae and hasattr(pipe, "vae") and pipe.vae is not None:
                                pipe.vae.to(device)
                        purge_vram()

                        analyzer_ema = run_quality_analysis_if_needed(model_name_ema, pipe, out_dir, args, prompts_to_run)

                        for i, (item, p_data) in enumerate(zip(prompts_to_run, embeddings_cache)):
                            if i == 0:
                                mode = "warmup"; skip_speed = True
                            elif i == 1:
                                mode = "profile" if args.trace else "speed"
                                skip_speed = args.trace
                            elif i == 2 and args.hw_profile:
                                mode = "silicon"; skip_speed = True
                            else:
                                mode = "speed"; skip_speed = False

                            res = get_or_generate(model_name_ema, i, item, p_data, pipe, out_dir, total_prompts,
                                                  steps=args.steps, seed=args.seed, cfg=args.cfg,
                                                  mode=mode, use_hw_counters=args.hw_profile,
                                                  width=args.width, height=args.height,
                                                  negative_prompt=args.negative_prompt,
                                                  use_mdl=args.mdl,
                                                  skip_vae=args.skip_vae,
                                                  save_vae=args.save_vae)
                            if skip_speed:
                                res["skip_speed_stats"] = True
                            update_telemetry(model_name_ema, item["id"], res)

                            if i == 0 and analyzer_ema is not None:
                                finalize_quality_analysis(model_name_ema, analyzer_ema, out_dir, pipe, base_model_dir=args.src_dir)
                                analyzer_ema = None

                        if args.skip_vae:
                            pipe.transformer = None
                            if hasattr(pipe, "text_encoder"):
                                pipe.text_encoder = None
                            purge_vram()
                            decode_saved_latents(pipe, model_name_ema, out_dir, prompts_to_run, args.save_vae, device, base_model_dir=base_model_dir, custom_vae=custom_vae, vae_path=args.vae_path, model_arch=getattr(args, "model_arch", None), transformer_class_name=class_name)
                        del pipe
                        purge_vram()

                # MSE deshabilitado
                # if args.mse:
                #     run_mse_comparison(model_name_xeiron, xeiron_path, args.src_dir, out_dir)

    if args.fallar_si_no_carga and xeiron_fallidos:
        print("[ERROR] No se pudo cargar: " + ", ".join(xeiron_fallidos))
        sys.exit(1)

    total_time = (time.time() - start_time) / 60

    with open(out_dir / "batch_completed.marker", "w") as f:
        f.write(f"COMPLETED: {total_time:.2f} mins\n")

    print("\n" + "="*70)
    print(f" 🎉 INFERENCIA TRIBUNAL TRITON COMPLETADA EN {total_time:.2f} MINUTOS")
    print(f" 📂 Datos brutos y telemetría guardados en: {out_dir}")
    print("="*70)


if __name__ == "__main__":
    main()