#!/usr/bin/env python3
# coding: utf-8
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
TRIBUNAL SUPREMO - Benchmark Forense para A-THQ v2.0
Compara el modelo Baseline (BF16 Original) vs Forjado (A-THQ BF16 Snapped).
Extrae métricas en 5 dimensiones: Latente, Píxel, Hardware, Tiempo, Entropía y FLOPs.

Autor: Axel L. Rocholl Gullón
Fecha: Junio 2026
"""
import argparse
import os
import sys
import time
import json
import gc
import torch
import numpy as np
import psutil
from pathlib import Path
from datetime import datetime
from safetensors.torch import load_file
from PIL import Image

from resource_monitor import ResourceMonitor
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from nucleo.transformer.atencion_sdpa import atencion_preferida
# Normas + adaLN + silu + norma q/k con RoPE de Z-Image fusionadas en kernels Triton (XEIRON_FUSION=0 = forward original de diffusers)
try:
    from nucleo.transformer.fusion_z_image import activar as _activar_fusion_z_image
    _fz = _activar_fusion_z_image()
    from nucleo.transformer.fusion_krea2 import activar as _activar_fusion_krea2
    _fk = _activar_fusion_krea2()
    print(f"  [*] Kernels fusionados propios (estado real): Z-Image {'SI' if _fz else 'NO'} | Krea2 {'SI' if _fk else 'NO'}")
except Exception as _e:
    print(f"  [WARN] fusion de Z-Image no disponible: {_e}")
try:
    from load_gguf import load_gguf_model
except ImportError:
    load_gguf_model = None

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except Exception:
    NVML_AVAILABLE = False


# Forzar UTF-8 en Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def capture_memory_metrics() -> dict:
    """Captura métricas de memoria en el instante actual."""
    metrics = {
        "ram_usage_gb": psutil.Process().memory_info().rss / 1e9,
    }
    if torch.cuda.is_available():
        metrics["vram_allocated_gb"] = torch.cuda.memory_allocated() / 1e9
        metrics["vram_reserved_gb"] = torch.cuda.memory_reserved() / 1e9
        try:
            free, total = torch.cuda.mem_get_info()
            metrics["vram_free_gb"] = free / 1e9
            metrics["vram_total_gb"] = total / 1e9
            metrics["vram_shared_gb"] = max(0.0, (total - free) / 1e9 - metrics["vram_allocated_gb"])
        except Exception:
            metrics["vram_free_gb"] = 0.0
            metrics["vram_total_gb"] = 0.0
            metrics["vram_shared_gb"] = 0.0
    return metrics


def purge_vram():
    """Limpieza agresiva de VRAM entre rondas y tras compilacion JIT."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def run_inference_round(pipeline, prompt: str, seed: int, steps: int,
                        guidance: float, width: int, height: int,
                        prompt_embeds=None, pooled_prompt_embeds=None, prompt_embeds_mask=None,
                        run_name="trace", out_dir=None, mode="speed", use_hw_counters=False,
                        negative_prompt: str = "", use_mdl: bool = True, skip_vae: bool = False,
                        negative_prompt_embeds=None, negative_prompt_embeds_mask=None) -> dict:
    """
    Ejecuta una ronda de inferencia adaptando las sondas según el modo:
    - mode="warmup": inyección de hooks.
    - mode="profile": profiler de software (Top 3 kernels).
    - mode="silicon": profiler físico (CUPTI contadores).
    - mode="speed": velocidad pura + consumo en watts (NVML).
    """
    print(f"  -> Generando imagen en modo [{mode.upper()}] (seed={seed}, steps={steps})...")
    if mode == "warmup":
        print("  [JIT-TRITON] -> Compilando kernels y preparativos en primer paso (warmup, esto puede tardar un poco)...")
    
    # 1. Limpieza absoluta antes de cargar pesos
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
    vram_suelo_gb = 0.0
    is_offloaded = False
    
    # 2. Intento de Carga Nativa en GPU (Estrés de VRAM)
    try:
        if torch.cuda.is_available():
            has_offload = False
            if hasattr(pipeline, "hf_device_map") and pipeline.hf_device_map is not None:
                has_offload = True
            elif hasattr(pipeline, "_components"):
                for comp in pipeline._components.values():
                    if comp is not None and hasattr(comp, "_hf_hook") and comp._hf_hook is not None:
                        has_offload = True
                        break
            
            if not has_offload:
                # [ROBUSTEZ VRAM] No mover la pipeline completa en bloque para evitar re-subir VAE o text_encoder a GPU
                if hasattr(pipeline, "transformer") and pipeline.transformer is not None:
                    es_cuda = any(p.device.type == "cuda" for p in pipeline.transformer.parameters())
                    es_meta = any(p.device.type == "meta" for p in pipeline.transformer.parameters())
                    if not es_cuda and not es_meta:
                        pipeline.transformer.to("cuda")
                if not skip_vae and hasattr(pipeline, "vae") and pipeline.vae is not None:
                    es_cuda_vae = any(p.device.type == "cuda" for p in pipeline.vae.parameters())
                    es_meta_vae = any(p.device.type == "meta" for p in pipeline.vae.parameters())
                    if not es_cuda_vae and not es_meta_vae:
                        pipeline.vae.to("cuda")
                torch.cuda.synchronize()
                vram_suelo_gb = torch.cuda.memory_allocated() / 1e9
            else:
                is_offloaded = True
                vram_suelo_gb = "OOM_Offload"
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\n    [WARN] [ALERTA] OOM Nativo detectado. Aplicando CPU Offload de emergencia...")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            pipeline.enable_model_cpu_offload()
            is_offloaded = True
            vram_suelo_gb = "OOM_Offload"
        else:
            raise e
            
    generator = torch.Generator("cpu").manual_seed(seed)
    start_time = time.time()
    
    # Para speed, monitorizamos pasivamente con ResourceMonitor
    monitor = ResourceMonitor(interval=0.1, verbose=False)
    monitor.capture_sample()
    
    dit_specific_kwargs = {
        "num_inference_steps": steps,
        "guidance_scale": guidance,
    }

    # -- Inicializar NVML para Watts y Utilización si estamos en modo speed --
    nvml_handle = None
    power_samples = []
    gpu_util_samples = []
    mem_util_samples = []
    
    if NVML_AVAILABLE and mode == "speed":
        try:
            nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            pass

    # -- Inferencia con Profiler (solo en profile o silicon) --
    prof = None
    profiler_active = False
    profiled_steps = 2
    
    if mode in ("profile", "silicon"):
        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ] if torch.cuda.is_available() else [torch.profiler.ProfilerActivity.CPU]
        
        experimental_config = None
        if mode == "silicon" and use_hw_counters:
            try:
                # Métricas CUPTI experimentales
                metrics = [
                    "sm__inst_executed.sum",
                    "dram__bytes_read.sum",
                    "dram__bytes_write.sum"
                ]
                experimental_config = torch.profiler._ExperimentalConfig(profiler_metrics=metrics)
                print("  [CUPTI] Inicializando contadores de hardware reales...")
            except Exception as e:
                print(f"  [CUPTI] [WARN] No se pudo inicializar CUPTI Experimental: {e}. Usando profiler básico.")
        
        prof = torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            with_flops=(mode == "profile"), # Solo FLOPs teóricos en software
            experimental_config=experimental_config
        )
        profiler_active = True
        prof.start()
    
    def step_callback(pipe, step_idx, timestep, callback_kwargs):
        nonlocal profiler_active
        if profiler_active and prof is not None and step_idx >= profiled_steps:
            prof.stop()
            profiler_active = False
            
        monitor.capture_sample()
        
        # Muestreo NVML
        if nvml_handle is not None:
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(nvml_handle) / 1000.0
                utils = pynvml.nvmlDeviceGetUtilizationRates(nvml_handle)
                power_samples.append(power)
                gpu_util_samples.append(utils.gpu)
                mem_util_samples.append(utils.memory)
            except Exception:
                pass
                
        return callback_kwargs
    
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"

        if use_mdl and guidance > 1.0:
            # El MDL solo aplica CFG si recibe el batch [uncond, cond] apilado (aqui nunca se construye) y ademas usa la forma estandar
            # uncond + g*(cond-uncond), mientras que Z-Image usa cond + g*(cond-uncond). Antes degradaba SILENCIOSAMENTE a "CFG: False" y el
            # modelo base (no destilado) generaba imagenes deformes. Mejor fallar.
            raise RuntimeError(f"--mdl no soporta CFG (guidance={guidance}); quita --mdl o usa --cfg 0 (modelos destilados).")
        if use_mdl:
            print("  [MDL] -> Usando Motor de Difusion Liquida (MDL) para la generacion.")
            # OJO: no re-importar sys/Path aqui dentro -- un import local convierte el
            # nombre en variable local de TODA la funcion y el finally que exporta el
            # Chrome trace (--trace) moria con UnboundLocalError antes de escribirlo.
            HERE = Path(__file__).resolve().parent
            sys.path.append(str(HERE.parent.parent))
            from nucleo.transformer.MDL import LiquidDiffusionEngine
            engine = LiquidDiffusionEngine(pipeline.transformer, pipeline.scheduler)
            
            if prompt_embeds is None:
                try:
                    if hasattr(pipeline, "text_encoder") and pipeline.text_encoder is not None:
                        pipeline.text_encoder.to(device)
                    if hasattr(pipeline, "text_encoder_2") and pipeline.text_encoder_2 is not None:
                        pipeline.text_encoder_2.to(device)
                    try:
                        res_enc = pipeline.encode_prompt(
                            prompt=prompt,
                            device=device,
                            do_classifier_free_guidance=guidance > 1.0,
                            negative_prompt=negative_prompt,
                        )
                    except TypeError:
                        res_enc = pipeline.encode_prompt(
                            prompt=prompt,
                            prompt_2=prompt,
                            device=device,
                            num_images_per_prompt=1,
                            do_classifier_free_guidance=guidance > 1.0,
                            negative_prompt=negative_prompt,
                        )
                    if isinstance(res_enc, (tuple, list)):
                        p_embeds = res_enc[0]
                        pp_embeds = res_enc[2] if len(res_enc) > 2 else None
                    else:
                        p_embeds = res_enc
                        pp_embeds = None
                    
                    # [VRAM LIBERADA] Descargar text encoders a CPU tras generar embeddings (~12 GB liberados)
                    if hasattr(pipeline, "text_encoder") and pipeline.text_encoder is not None:
                        pipeline.text_encoder.to("cpu")
                    if hasattr(pipeline, "text_encoder_2") and pipeline.text_encoder_2 is not None:
                        pipeline.text_encoder_2.to("cpu")
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except AttributeError:
                    raise RuntimeError("Pipeline missing encode_prompt and prompt_embeds not provided.")
            else:
                target_dtype = getattr(pipeline, "dtype", torch.bfloat16)
                if hasattr(pipeline, "transformer") and pipeline.transformer is not None:
                    target_dtype = getattr(pipeline.transformer, "dtype", target_dtype)
                if target_dtype not in (torch.bfloat16, torch.float16, torch.float32):
                    target_dtype = torch.bfloat16

                p_embeds = prompt_embeds.to(device=device, dtype=target_dtype)
                if hasattr(p_embeds, "ndim") and p_embeds.ndim == 2:
                    p_embeds = p_embeds.unsqueeze(0)
                    
                pp_embeds = pooled_prompt_embeds.to(device=device, dtype=target_dtype) if pooled_prompt_embeds is not None else None
                if pp_embeds is not None and hasattr(pp_embeds, "ndim") and pp_embeds.ndim == 1:
                    pp_embeds = pp_embeds.unsqueeze(0)

            # Renderizado a resolución nativa completa desde el primer paso.
            init_lat_h = (height // 16) * 2
            init_lat_w = (width // 16) * 2

            latents_shape = (1, 16, init_lat_h, init_lat_w)
            latents_init = torch.randn(latents_shape, generator=generator, device="cpu", dtype=pipeline.transformer.dtype).to(device)

            latent = engine.generate(
                latents=latents_init,
                prompt_embeds=p_embeds,
                pooled_prompt_embeds=pp_embeds,
                num_inference_steps=steps,
                # show_telemetry fuerza 3 syncs CPU-GPU por paso (.item() sobre E_L_in/
                # v_RMS/E_L_out) para armar el postfix del progress bar -- con solo 8
                # pasos por imagen ese overhead fijo es significativo. Se paga solo en
                # el paso de warmup (donde ya se mide/imprime aparte) y se apaga en
                # velocidad real (mode="speed").
                show_telemetry=(mode == "warmup"),
                guidance_scale=guidance,
                generator=generator,
                prompt_embeds_mask=prompt_embeds_mask,
                step_callback=step_callback,
            )
        else:
            if prompt_embeds is not None:
                target_dtype = getattr(pipeline, "dtype", torch.bfloat16)
                if hasattr(pipeline, "transformer") and pipeline.transformer is not None:
                    target_dtype = getattr(pipeline.transformer, "dtype", target_dtype)
                if target_dtype not in (torch.bfloat16, torch.float16, torch.float32):
                    target_dtype = torch.bfloat16

                p_embeds = prompt_embeds.to(device=device, dtype=target_dtype)
                if hasattr(p_embeds, "ndim") and p_embeds.ndim == 2:
                    p_embeds = p_embeds.unsqueeze(0)
                    
                kwargs = {
                    "prompt_embeds": p_embeds,
                    "width": width,
                    "height": height,
                    "generator": generator,
                    "output_type": "latent",
                    "callback_on_step_end": step_callback
                }
                kwargs.update(dit_specific_kwargs)

                import inspect
                if pooled_prompt_embeds is not None and "pooled_prompt_embeds" in inspect.signature(pipeline.__call__).parameters:
                    pp_embeds = pooled_prompt_embeds.to(device=device, dtype=target_dtype)
                    if hasattr(pp_embeds, "ndim") and pp_embeds.ndim == 1:
                        pp_embeds = pp_embeds.unsqueeze(0)
                    kwargs["pooled_prompt_embeds"] = pp_embeds
                if prompt_embeds_mask is not None and "prompt_embeds_mask" in inspect.signature(pipeline.__call__).parameters:
                    pe_mask = prompt_embeds_mask.to(device=device)
                    if hasattr(pe_mask, "ndim") and pe_mask.ndim == 1:
                        pe_mask = pe_mask.unsqueeze(0)
                    kwargs["prompt_embeds_mask"] = pe_mask
                if guidance > 1.0 and "negative_prompt_embeds" in inspect.signature(pipeline.__call__).parameters:
                    # CFG con embeddings precomputados: hace falta el negativo. Los .pt antiguos de Z-Image lo guardaban (mal nombrado)
                    # en `prompt_embeds_mask` ([N, dim] con la misma dim que el positivo).
                    neg = negative_prompt_embeds
                    if (neg is None and torch.is_tensor(prompt_embeds_mask) and prompt_embeds_mask.ndim == 2
                            and prompt_embeds_mask.shape[-1] == p_embeds.shape[-1]):
                        neg = prompt_embeds_mask
                    if neg is None:
                        raise RuntimeError("guidance > 1 con embeddings precomputados pero sin negative_prompt_embeds: "
                                           "regenerar los embeddings con precompute_embeddings.py")
                    neg = neg.to(device=device, dtype=target_dtype)
                    if "negative_prompt_embeds_mask" in inspect.signature(pipeline.__call__).parameters:
                        # Krea2 (Raw con CFG): el pipeline hace dos pasadas separadas (cond y uncond) y quiere TENSORES con la misma forma
                        # que el positivo, mas la mascara del negativo (sin ella encode_prompt falla con prompt_embeds dado).
                        if negative_prompt_embeds_mask is None:
                            raise RuntimeError("Krea2 con CFG: falta negative_prompt_embeds_mask en los embeddings (regenerar con "
                                               "precompute_embeddings.py --negative-prompt \"\")")
                        if neg.ndim == p_embeds.ndim - 1:
                            neg = neg.unsqueeze(0)
                        nm = negative_prompt_embeds_mask.to(device=device)
                        kwargs["negative_prompt_embeds"] = neg
                        kwargs["negative_prompt_embeds_mask"] = nm.unsqueeze(0) if nm.ndim == 1 else nm
                    else:
                        if neg.ndim == 2:
                            neg = neg.unsqueeze(0)
                        # diffusers concatena `prompt_embeds + negative_prompt_embeds` para el batch del CFG: han de ser LISTAS (un tensor [seq, dim]
                        # por imagen); con tensores 3D esa suma seria aritmetica de tensores y falla (o peor, mezcla).
                        kwargs["prompt_embeds"] = list(kwargs["prompt_embeds"].unbind(0))
                        kwargs["negative_prompt_embeds"] = list(neg.unbind(0))
                    
                with atencion_preferida():   # SDPA con cuDNN (ver nucleo/transformer/atencion_sdpa.py)
                    output = pipeline(**kwargs)
            else:
                kwargs = {
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "generator": generator,
                    "output_type": "latent",
                    "callback_on_step_end": step_callback
                }
                kwargs["negative_prompt"] = negative_prompt
                kwargs.update(dit_specific_kwargs)
                with atencion_preferida():   # SDPA con cuDNN (ver nucleo/transformer/atencion_sdpa.py)
                    output = pipeline(**kwargs)
            latent = output.images
    finally:
        if prof is not None and profiler_active:
            prof.stop()
            profiler_active = False
            
        if mode in ("profile", "silicon") and prof is not None:
            timestamp_trace = datetime.now().strftime("%d%m%y_%H%M")
            trace_prefix = f"trace_{mode}_{run_name}"
            if out_dir is not None:
                trace_path = Path(out_dir) / "reports" / f"{trace_prefix}_{timestamp_trace}.json.gz"
            else:
                trace_path = Path(ROOT_DIR) / "logs" / "tribunal" / f"{trace_prefix}_{timestamp_trace}.json.gz"
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(str(trace_path))
            print(f"  [+] Trace [{mode.upper()}] exportado en: {trace_path}")

        if mode == "warmup" and prof is not None:
            # Diagnostico temporal de los 21 min de warmup: desglose por operador,
            # tanto en tiempo CUDA (kernels reales en GPU) como CPU (compilacion JIT,
            # lanzamiento de kernels, overhead de Python) -- para localizar si el
            # cuello de botella es un kernel concreto o trabajo en el host.
            try:
                print("\n" + "=" * 100)
                print("  [DIAGNOSTICO WARMUP] Desglose de tiempo del primer paso (self CUDA time):")
                print("=" * 100)
                print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
                print("\n" + "=" * 100)
                print("  [DIAGNOSTICO WARMUP] Desglose de tiempo del primer paso (self CPU time):")
                print("=" * 100)
                print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20))
                print("=" * 100 + "\n")
            except Exception as e:
                print(f"  [WARN] Error generando diagnostico de warmup: {e}")

    # latent is already set from try block (either engine.generate or output.images)
    
    # Decodificar
    image = None
    if not skip_vae:
        # Descargar temporalmente el transformer a CPU para liberar VRAM antes de decodificar con VAE (evita picos)
        transformer_device = next(pipeline.transformer.parameters()).device
        was_on_cuda = "cuda" in str(transformer_device)
        if was_on_cuda:
            pipeline.transformer.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

        # Activar VAE Tiling si la resolución es alta (previene OOM en 2K/4K/8K)
        use_vae_tiling = (height >= 1024 or width >= 1024)
        if use_vae_tiling:
            if hasattr(pipeline, "enable_vae_tiling"):
                try:
                    pipeline.enable_vae_tiling()
                    print("  [VAE] VAE Tiling activado a nivel de pipeline.")
                except Exception:
                    pass
            if hasattr(pipeline, "vae") and pipeline.vae is not None:
                if hasattr(pipeline.vae, "enable_tiling"):
                    try:
                        pipeline.vae.enable_tiling()
                        print("  [VAE] VAE Tiling activado en pipeline.vae.")
                    except Exception:
                        pass
                if hasattr(pipeline.vae, "enable_slicing"):
                    try:
                        pipeline.vae.enable_slicing()
                    except Exception:
                        pass

        with torch.no_grad():
            if torch.cuda.is_available() and not latent.is_cuda:
                latent_gpu = latent.to("cuda")
            else:
                latent_gpu = latent
            latent_gpu = latent_gpu.to(pipeline.vae.dtype)
            # OJO: Z-Image-Turbo tambien usa un VAE tipo flux2 (AutoencoderKLFlux2, con
            # atributo .bn), asi que "hasattr(vae, 'bn')" NO identifica exclusivamente a
            # SeFi -- hay que discriminar por la clase del transformer, igual que hace
            # FluxZImagePipeline.__call__ con su variable is_sefi.
            is_sefi_transformer = pipeline.transformer.__class__.__name__ == "Flux2SEFITransformer2DModel"
            is_krea_vae = pipeline.vae.__class__.__name__ == "AutoencoderKLQwenImage"
            if is_sefi_transformer and hasattr(pipeline.vae, "bn"):
                # VAE tipo flux2 con normalizacion BatchNorm (SeFi): el pipeline ya
                # devuelve el latente desnormalizado (latents * bn_std + bn_mean) dentro
                # de FluxZImagePipeline.__call__ (rama is_sefi). No usa scaling_factor/
                # shift_factor en absoluto (ver sefi.modeling.texture_latent_codec:
                # _use_flux2_bn=True implica scaling_factor=None). Dividir aqui de nuevo
                # corrompe la escala del latente antes de decodificar.
                decoded = pipeline.vae.decode(latent_gpu, return_dict=False)[0]
            elif is_krea_vae:
                # AutoencoderKLQwenImage (Krea) NO tiene scaling_factor/shift_factor -- usa
                # latents_mean/latents_std POR CANAL (16 valores) y un VAE 5D con eje temporal
                # (video-VAE reutilizado para imagen, t=1). Replica exactamente lo que hace
                # Krea2Pipeline.__call__ internamente (diffusers/pipelines/krea2/pipeline_krea2.py):
                # sin esto, el decode usaba scaling_factor=1.0 por defecto (sin normalizar en
                # absoluto), produciendo una imagen con colores/rango completamente incorrectos.
                latents_unpacked = pipeline._unpack_latents(latent_gpu, height, width)
                latents_unpacked = latents_unpacked.to(pipeline.vae.dtype)
                z_dim = pipeline.vae.config.z_dim
                latents_mean = torch.tensor(pipeline.vae.config.latents_mean).view(1, z_dim, 1, 1, 1).to(latents_unpacked.device, latents_unpacked.dtype)
                latents_std_inv = 1.0 / torch.tensor(pipeline.vae.config.latents_std).view(1, z_dim, 1, 1, 1).to(latents_unpacked.device, latents_unpacked.dtype)
                latents_unpacked = latents_unpacked / latents_std_inv + latents_mean
                decoded = pipeline.vae.decode(latents_unpacked, return_dict=False)[0][:, :, 0]
            else:
                scaling_factor = getattr(pipeline.vae.config, "scaling_factor", 1.0)
                if scaling_factor is None:
                    scaling_factor = 1.0
                # decode() enruta automáticamente a tiled_decode() si enable_tiling() fue llamado
                decoded = pipeline.vae.decode(latent_gpu / scaling_factor, return_dict=False)[0]
            image = pipeline.image_processor.postprocess(decoded, output_type="pil")[0]
            del decoded
            
        # Restaurar transformer a la GPU
        if was_on_cuda:
            pipeline.transformer.to(transformer_device)
            gc.collect()
            torch.cuda.empty_cache()
    
    elapsed_time = time.time() - start_time
    monitor.capture_sample()
    monitor.stop()
    s = monitor.get_summary()
    
    # Procesar métricas del profiler
    tflops = 0.0
    top_kernels = []
    if mode in ("profile", "silicon") and prof is not None:
        if mode == "profile":
            try:
                total_flops_profiled = sum(event.flops for event in prof.key_averages() if event.flops > 0)
                estimated_total_flops = total_flops_profiled * (steps / profiled_steps)
                tflops = estimated_total_flops / 1e12
            except Exception:
                pass
        
        try:
            events = prof.key_averages()
            cuda_events = [e for e in events if e.device_time_total > 0]
            cuda_events.sort(key=lambda x: x.device_time_total, reverse=True)
            for e in cuda_events[:3]:
                top_kernels.append({
                    "name": e.key,
                    "cuda_time_ms": round(e.device_time_total / 1000.0, 2),
                    "cpu_time_ms": round(e.cpu_time_total / 1000.0, 2),
                    "calls": e.count
                })
        except Exception as e:
            print(f"  [WARN] Error procesando kernels en el profiler: {e}")

    # Procesar métricas de NVML (sólo modo speed)
    avg_power_w = 0.0
    avg_gpu_util = 0.0
    avg_mem_util = 0.0
    if mode == "speed" and power_samples:
        avg_power_w = round(sum(power_samples) / len(power_samples), 2)
        avg_gpu_util = round(sum(gpu_util_samples) / len(gpu_util_samples), 1)
        avg_mem_util = round(sum(mem_util_samples) / len(mem_util_samples), 1)
    
    # vram_process_gb_max: VRAM aislada a ESTE proceso (nvidia-smi por PID, con
    # fallback a torch.cuda.max_memory_reserved) -- NO vram_dedicated_gb_max, que es
    # el uso de TODA la GPU (contaminado por navegador, escritorio, etc. -- ver
    # resource_monitor.py._get_gpu_vram).
    peak_vram = s.get('vram_process_gb_max', 0.0)
    if peak_vram == 0.0 or mode in ("profile", "silicon"):
        peak_vram = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
        
    peak_ram = s.get('sys_ram_used_gb_max', 0.0)
    if peak_ram == 0.0 or mode in ("profile", "silicon"):
        peak_ram = psutil.Process().memory_info().rss / 1e9
        
    mem_details = capture_memory_metrics()
    mem_details.update(s)
    
    return {
        "image": image,
        "latent": latent.detach().clone().cpu(),
        "time_s": elapsed_time if mode == "speed" else 0.0,
        "vram_suelo_gb": vram_suelo_gb,
        "vram_peak_gb": peak_vram,
        "ram_peak_gb": peak_ram,
        "tflops": tflops,
        "top_kernels": top_kernels,
        "avg_power_w": avg_power_w,
        "avg_gpu_util": avg_gpu_util,
        "avg_mem_util": avg_mem_util,
        "mem_details": mem_details,
        "is_offloaded": is_offloaded
    }
