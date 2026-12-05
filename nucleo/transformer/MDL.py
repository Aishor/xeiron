# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
MDL.py — Motor de Difusión Líquida (Liquid Diffusion Engine)
=================================================================
Interfaz de inferencia nativa y depurada para Z-Image-Turbo / Flux-SeFi / Krea-2
(Rectified Flow). Elimina el overhead del pipeline genérico de Diffusers, normaliza
el timestep al formato esperado por el modelo y ejecuta el paso de Euler directamente
en la GPU, in-place. Soporta CFG (Classifier-Free Guidance) para modelos no destilados.

Renderizado a resolución nativa completa desde el primer paso, sin cascada ni
mecanismos de super-resolución en cadena.

Autor: Axel L. Rocholl Gullón
Proyecto: XEIRON
"""

import torch
import triton
import triton.language as tl
import torch.nn.functional as F
from typing import Optional, Any, Callable
import math
import sys
from tqdm.auto import tqdm

# =============================================================================
# KERNEL TRITON: EULER STEP IN-PLACE
# =============================================================================

@triton.jit
def _euler_step_inplace_kernel(
    x_ptr, v_ptr,
    dt,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Kernel Triton que actualiza el latente x_t in-place.
    Ecuación: x_{t+dt} = x_t + dt * v_pred
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Cargar latente actual y predicción en BF16 nativo
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)

    # Matemática del scheduler
    out = x + dt * v

    # Escribir DIRECTAMENTE sobre el latente original (ahorra VRAM)
    tl.store(x_ptr + offs, out, mask=mask)


def mdl_fused_scheduler_step(x_t: torch.Tensor, v_pred: torch.Tensor, dt: float):
    """
    Lanzador del kernel in-place.
    Modifica x_t directamente en VRAM. No retorna nada.
    """
    N = x_t.numel()
    BLOCK_SIZE = 1024
    grid = (math.ceil(N / BLOCK_SIZE),)

    _euler_step_inplace_kernel[grid](
        x_t, v_pred,
        dt,
        N,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4
    )


# =============================================================================
# HELPERS: DETECCIÓN DE ARQUITECTURA Y CONSTRUCCIÓN DE KWARGS
# =============================================================================

def _detect_arch(transformer: torch.nn.Module) -> str:
    """Detecta la arquitectura del transformer por nombre de clase.

    Returns:
        "z_image"  — ZImageTransformer2DModel  (cap_feats, patch_size)
        "sefi"     — Flux2SEFITransformer2DModel (hidden_states, img_ids, txt_ids)
        "krea"     — KreaTurbo / Krea2 (hidden_states, img_ids, txt_ids variante)
        "generic"  — fallback
    """
    cls_name = transformer.__class__.__name__
    if "ZImage" in cls_name:
        return "z_image"
    elif "SEFI" in cls_name or "Flux2" in cls_name:
        return "sefi"
    elif "Krea" in cls_name:
        return "krea"
    return "generic"


def _build_latent_ids(lat_h: int, lat_w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Genera el tensor de coordenadas latentes img_ids [1, lat_h * lat_w, 3] para Flux/SeFi/Krea."""
    latent_image_ids = torch.zeros(lat_h, lat_w, 3, device=device, dtype=dtype)
    latent_image_ids[:, :, 1] = torch.arange(lat_h, device=device, dtype=dtype).unsqueeze(1)
    latent_image_ids[:, :, 2] = torch.arange(lat_w, device=device, dtype=dtype).unsqueeze(0)
    return latent_image_ids.reshape(1, lat_h * lat_w, 3)


def _pack_latents_flux(latents: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    """Empaqueta latentes al formato secuencial de Flux: [B, C, H, W] -> [B, H*W//4, C*4]."""
    B, C, H, W = latents.shape
    latents = latents.view(B, C, H // patch_size, patch_size, W // patch_size, patch_size)
    latents = latents.permute(0, 2, 4, 3, 5, 1).contiguous()
    return latents.view(B, (H // patch_size) * (W // patch_size), patch_size * patch_size * C)


def _unpack_latents_flux(packed: torch.Tensor, lat_h: int, lat_w: int, patch_size: int = 2) -> torch.Tensor:
    """Desempaqueta de [B, seq, C*4] a [B, C, H, W]."""
    B, seq, D = packed.shape
    C = D // (patch_size * patch_size)
    latents = packed.view(B, lat_h // patch_size, lat_w // patch_size, patch_size, patch_size, C)
    return latents.permute(0, 5, 1, 3, 2, 4).contiguous().view(B, C, lat_h, lat_w)


def _pack_latents_krea(latents: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    """Empaqueta latentes al formato secuencial de Krea: [B, C, H, W] -> [B, (H//p)*(W//p), C*p*p]."""
    B, C, H, W = latents.shape
    latents = latents.view(B, C, H // patch_size, patch_size, W // patch_size, patch_size)
    latents = latents.permute(0, 2, 4, 1, 3, 5).contiguous()
    return latents.reshape(B, (H // patch_size) * (W // patch_size), C * patch_size * patch_size)


def _unpack_latents_krea(packed: torch.Tensor, lat_h: int, lat_w: int, patch_size: int = 2) -> torch.Tensor:
    """Desempaqueta de [B, seq, C*p*p] a [B, C, lat_h, lat_w]."""
    B, seq, D = packed.shape
    C = D // (patch_size * patch_size)
    latents = packed.view(B, lat_h // patch_size, lat_w // patch_size, C, patch_size, patch_size)
    latents = latents.permute(0, 3, 1, 4, 2, 5).contiguous()
    return latents.reshape(B, C, lat_h, lat_w)


# =============================================================================
# MOTOR DE DIFUSIÓN LÍQUIDA
# =============================================================================

class LiquidDiffusionEngine:
    """
    Bucle de difusión líquida: renderizado a resolución nativa completa desde
    el primer paso, sin cascada ni etapas intermedias.

    Arquitecturas soportadas:
      - "z_image"  (ZImageTransformer2DModel)
      - "sefi"     (Flux2SEFITransformer2DModel)
      - "krea"     (Krea2Transformer2DModel / KreaTurboTransformer)
    """
    def __init__(
        self,
        transformer: torch.nn.Module,
        scheduler: Any,
    ):
        self.transformer = transformer
        self.scheduler = scheduler
        device = getattr(transformer, "device", None)
        if device is None or (isinstance(device, torch.device) and device.type in ("cpu", "meta")) or (isinstance(device, str) and device in ("cpu", "meta")):
            device = None
            for p in transformer.parameters():
                if p.device.type == "cuda":
                    device = p.device
                    break
            if device is None:
                for b in transformer.buffers():
                    if b.device.type == "cuda":
                        device = b.device
                        break
        if device is None or (isinstance(device, torch.device) and device.type in ("cpu", "meta")) or (isinstance(device, str) and device in ("cpu", "meta")):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.arch = _detect_arch(transformer)

    def _forward_z_image(
        self,
        latents: torch.Tensor,
        prompt_embeds: Any,
        t_val: torch.Tensor,
        grid_h: int,
        grid_w: int,
        do_cfg: bool,
        guidance_scale: float,
    ) -> torch.Tensor:
        """Forward pass para ZImageTransformer2DModel (interfaz cap_feats)."""
        latent_model_input = latents.to(device=self.device, dtype=self.transformer.dtype)
        if do_cfg:
            latent_model_input = torch.cat([latent_model_input] * 2)

        latent_model_input = latent_model_input.unsqueeze(2)  # (B, C, 1, H, W)
        latent_model_input_list = list(latent_model_input.unbind(dim=0))

        n_batch = latent_model_input.shape[0]
        if not isinstance(t_val, torch.Tensor):
            t_val = torch.tensor(t_val, device=self.device)
        timestep_input = t_val.expand(n_batch).to(device=self.device, dtype=self.transformer.dtype)

        self.transformer._grid_h = grid_h
        self.transformer._grid_w = grid_w

        if isinstance(prompt_embeds, torch.Tensor):
            if prompt_embeds.ndim == 3:
                cap_feats_list = []
                for b_idx in range(prompt_embeds.shape[0]):
                    pe = prompt_embeds[b_idx]
                    mask = pe.abs().sum(dim=-1) > 1e-5
                    if mask.any():
                        last_valid = mask.nonzero()[-1].item() + 1
                        pe_clean = pe[:last_valid]
                    else:
                        pe_clean = pe
                    cap_feats_list.append(pe_clean)
            else:
                cap_feats_list = [prompt_embeds]
        elif isinstance(prompt_embeds, list):
            cap_feats_list = prompt_embeds
        else:
            cap_feats_list = [prompt_embeds]

        if len(cap_feats_list) < n_batch:
            cap_feats_list = cap_feats_list * (n_batch // len(cap_feats_list))

        cap_feats_list = [
            c.to(device=self.device, dtype=self.transformer.dtype) if isinstance(c, torch.Tensor) else c
            for c in cap_feats_list
        ]

        kwargs = {
            "x": latent_model_input_list,
            "t": timestep_input,
            "cap_feats": cap_feats_list,
            "return_dict": False,
        }
        model_out_list = self.transformer(**kwargs)[0]
        v_pred_batch = torch.stack([ti.to(latents.dtype) for ti in model_out_list], dim=0).squeeze(2)
        del model_out_list, kwargs

        if do_cfg:
            v_uncond, v_cond = v_pred_batch.chunk(2)
            return v_uncond + guidance_scale * (v_cond - v_uncond)
        return v_pred_batch

    def _forward_krea(
        self,
        latents: torch.Tensor,
        prompt_embeds: Any,
        t_val: torch.Tensor,
        lat_h: int,
        lat_w: int,
        do_cfg: bool,
        guidance_scale: float,
        prompt_embeds_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass específico para Krea2 (Krea2Transformer2DModel)."""
        patch_size = getattr(self.transformer.config, "patch_size", 2)
        grid_h = lat_h // patch_size
        grid_w = lat_w // patch_size

        packed = _pack_latents_krea(latents.to(self.transformer.dtype), patch_size)

        if not isinstance(t_val, torch.Tensor):
            t_val = torch.tensor(t_val, device=latents.device)

        is_scaled = (t_val.item() > 1.0) if t_val.numel() == 1 else bool((t_val > 1.0).all())
        t_input = (t_val / getattr(self.scheduler.config, "num_train_timesteps", 1000)).expand(packed.shape[0]).to(packed.dtype) if is_scaled else t_val.expand(packed.shape[0]).to(packed.dtype)

        text_seq_len = prompt_embeds.shape[1]
        img_seq_len = packed.shape[1]
        total_seq_len = text_seq_len + img_seq_len

        # Construir position_ids para Krea: (text_seq_len + grid_h * grid_w, 3)
        pos_ids = torch.zeros((total_seq_len, 3), device=latents.device, dtype=torch.long)
        image_ids = torch.zeros(grid_h, grid_w, 3, device=latents.device, dtype=torch.long)
        image_ids[..., 1] = torch.arange(grid_h, device=latents.device)[:, None]
        image_ids[..., 2] = torch.arange(grid_w, device=latents.device)[None, :]
        image_ids = image_ids.reshape(grid_h * grid_w, 3)
        pos_ids[text_seq_len:, :] = image_ids

        kwargs = {
            "hidden_states": packed,
            "encoder_hidden_states": prompt_embeds,
            "timestep": t_input,
            "position_ids": pos_ids,
            "return_dict": False,
        }
        if prompt_embeds_mask is not None:
            kwargs["encoder_attention_mask"] = prompt_embeds_mask.to(latents.device)

        model_out = self.transformer(**kwargs)[0]
        v_pred_packed = model_out.to(latents.dtype)
        v_pred_batch = _unpack_latents_krea(v_pred_packed, lat_h, lat_w, patch_size)

        if do_cfg:
            v_uncond, v_cond = v_pred_batch.chunk(2)
            return v_uncond + guidance_scale * (v_cond - v_uncond)
        return v_pred_batch

    def _forward_flux_sefi(
        self,
        latents: torch.Tensor,
        prompt_embeds: Any,
        pooled_prompt_embeds: Optional[torch.Tensor],
        t_val: torch.Tensor,
        lat_h: int,
        lat_w: int,
        do_cfg: bool,
        guidance_scale: float,
        txt_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass para Flux/SeFi (interfaz hidden_states + img_ids)."""
        patch_size = getattr(self.transformer.config, "patch_size", 2)

        img_ids = _build_latent_ids(lat_h // patch_size, lat_w // patch_size, latents.device, latents.dtype)

        packed = _pack_latents_flux(latents.to(self.transformer.dtype), patch_size)
        B = packed.shape[0]

        if do_cfg:
            packed = packed.repeat(2, 1, 1)
            img_ids_input = img_ids.repeat(2, 1, 1)
            if isinstance(prompt_embeds, torch.Tensor):
                encoder_hs = prompt_embeds  # ya incluye cond/uncond en dim 0
            else:
                encoder_hs = prompt_embeds
        else:
            img_ids_input = img_ids

        if not isinstance(t_val, torch.Tensor):
            t_val = torch.tensor(t_val, device=latents.device)

        t_input = t_val.expand(packed.shape[0]).to(packed.dtype) / 1000.0

        import inspect
        forward_sig = inspect.signature(self.transformer.forward)

        kwargs = {
            "hidden_states": packed,
            "timestep": t_input,
            "encoder_hidden_states": prompt_embeds,
            "return_dict": False,
        }
        if "img_ids" in forward_sig.parameters:
            kwargs["img_ids"] = img_ids_input.to(self.transformer.dtype)
        if txt_ids is not None and "txt_ids" in forward_sig.parameters:
            kwargs["txt_ids"] = txt_ids.to(self.transformer.dtype)
        if pooled_prompt_embeds is not None and "pooled_projections" in forward_sig.parameters:
            kwargs["pooled_projections"] = pooled_prompt_embeds

        if "position_ids" in forward_sig.parameters:
            # position_ids tiene forma (text_seq_len + image_seq_len, 3)
            text_seq_len = prompt_embeds.shape[1]
            img_seq_len = packed.shape[1]
            total_seq_len = text_seq_len + img_seq_len

            pos_ids = torch.zeros((total_seq_len, 3), device=latents.device, dtype=torch.long)
            pos_ids[text_seq_len:, :] = img_ids_input[0].to(torch.long)
            kwargs["position_ids"] = pos_ids.to(device=latents.device)

        model_out = self.transformer(**kwargs)[0]

        # Desempaquetar de formato secuencial a [B, C, H, W]
        v_pred_packed = model_out.to(latents.dtype)
        v_pred_batch = _unpack_latents_flux(v_pred_packed, lat_h, lat_w, patch_size)
        del model_out, kwargs

        if do_cfg:
            v_uncond, v_cond = v_pred_batch.chunk(2)
            return v_uncond + guidance_scale * (v_cond - v_uncond)
        return v_pred_batch

    def _forward_step(
        self,
        latents: torch.Tensor,
        prompt_embeds: Any,
        pooled_prompt_embeds: Optional[torch.Tensor],
        t_val: torch.Tensor,
        lat_h: int,
        lat_w: int,
        do_cfg: bool,
        guidance_scale: float,
        txt_ids: Optional[torch.Tensor] = None,
        prompt_embeds_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Despacha el forward al método correcto según la arquitectura detectada (atención SDPA con cuDNN, ver atencion_sdpa.py)."""
        from nucleo.transformer.atencion_sdpa import atencion_preferida
        with atencion_preferida():
            return self._forward_step_arq(latents, prompt_embeds, pooled_prompt_embeds, t_val, lat_h, lat_w, do_cfg, guidance_scale,
                                          txt_ids, prompt_embeds_mask)

    def _forward_step_arq(self, latents, prompt_embeds, pooled_prompt_embeds, t_val, lat_h, lat_w, do_cfg, guidance_scale,
                          txt_ids=None, prompt_embeds_mask=None) -> torch.Tensor:
        if not isinstance(t_val, torch.Tensor):
            t_val = torch.tensor(t_val, device=latents.device)

        if self.arch == "z_image":
            grid_h = lat_h // 2
            grid_w = lat_w // 2
            return self._forward_z_image(
                latents, prompt_embeds, t_val, grid_h, grid_w, do_cfg, guidance_scale
            )
        elif self.arch == "krea":
            return self._forward_krea(
                latents, prompt_embeds, t_val, lat_h, lat_w, do_cfg, guidance_scale,
                prompt_embeds_mask=prompt_embeds_mask
            )
        elif self.arch == "sefi":
            return self._forward_flux_sefi(
                latents, prompt_embeds, pooled_prompt_embeds,
                t_val, lat_h, lat_w, do_cfg, guidance_scale, txt_ids
            )
        else:
            # Fallback genérico: intentar interfaz Z-Image
            grid_h = lat_h // 2
            grid_w = lat_w // 2
            return self._forward_z_image(
                latents, prompt_embeds, t_val, grid_h, grid_w, do_cfg, guidance_scale
            )

    @torch.no_grad()
    def generate(
        self,
        latents: torch.Tensor,
        prompt_embeds: Any,
        pooled_prompt_embeds: Optional[torch.Tensor] = None,
        num_inference_steps: int = 8,
        guidance_scale: float = 0.0,
        show_telemetry: bool = True,
        generator: Optional[torch.Generator] = None,
        txt_ids: Optional[torch.Tensor] = None,
        prompt_embeds_mask: Optional[torch.Tensor] = None,
        step_callback: Optional[Callable] = None,
    ) -> torch.Tensor:
        """
        Ejecuta el bucle de difusión líquida a resolución nativa completa desde
        el primer paso.

        Args:
            latents:               Tensor latente inicial [B, C, H, W].
            prompt_embeds:         Embeddings del prompt (formato según arquitectura).
            pooled_prompt_embeds:  Embeddings pooled (Flux/SeFi/Krea).
            num_inference_steps:   Número total de pasos de difusión.
            guidance_scale:        Escala CFG (>1.0 activa CFG).
            show_telemetry:        Mostrar métricas E_L y v_RMS por paso.
            generator:             Generador torch para reproducibilidad.
            txt_ids:               IDs de texto para Flux/SeFi (opcional).
            step_callback:         Opcional, llamado como step_callback(self, step_idx, t,
                                    {}) al final de cada paso -- mismo rol que
                                    callback_on_step_end de diffusers (p.ej. cortar el
                                    profiler tras N pasos). Sin esto la traza de
                                    torch.profiler capturaba el bucle MDL completo en vez
                                    de detenerse en profiled_steps, igual que en el
                                    pipeline estandar, inflando gpu_kernel_time_ms.
        """
        # 0. Asegurar latentes en el dispositivo y tipo del motor
        latents = latents.to(device=self.device, dtype=self.transformer.dtype)

        # 1. Configurar scheduler
        import inspect
        sched_dev = "cpu" if (isinstance(self.device, torch.device) and self.device.type == "meta") or getattr(self.device, "type", str(self.device)) == "meta" else self.device
        set_timesteps_sig = inspect.signature(self.scheduler.set_timesteps)
        if self.arch == "z_image":
            patch_size = 2
            seq_len = (latents.shape[2] // patch_size) * (latents.shape[3] // patch_size)

            # calculate_shift nativo -- SOLO si el propio scheduler declara
            # use_dynamic_shifting=True. El scheduler_config.json real de
            # Z-Image-Turbo trae use_dynamic_shifting=false y un shift ESTATICO
            # calibrado (shift=3.0), y NO define base_image_seq_len/
            # max_image_seq_len/base_shift/max_shift en absoluto -- antes este
            # bloque calculaba `mu` incondicionalmente, cayendo en los defaults
            # hardcodeados de abajo (256/4096/0.5/1.15, genericos estilo Flux,
            # no calibrados para este modelo) e ignorando tanto el shift=3.0
            # real como cualquier scheduler_shift que el nodo XeironSampler
            # intentara fijar en scheduler.config.shift -- el programa de
            # ruido resultante no era el que el modelo espera, dejando ruido
            # residual (grano) tras los 8 pasos. Con use_dynamic_shifting=False
            # no se calcula mu en absoluto: dejar que set_timesteps() use el
            # shift estatico del propio config (comportamiento nativo de
            # FlowMatchEulerDiscreteScheduler cuando use_dynamic_shifting=False).
            use_dynamic = bool(self.scheduler.config.get("use_dynamic_shifting", False))
            mu = None
            if use_dynamic:
                base_seq = self.scheduler.config.get("base_image_seq_len", 256)
                max_seq = self.scheduler.config.get("max_image_seq_len", 4096)
                b_shift = self.scheduler.config.get("base_shift", 0.5)
                m_shift = self.scheduler.config.get("max_shift", 1.15)
                m_val = (m_shift - b_shift) / (max_seq - base_seq)
                b_val = b_shift - m_val * base_seq
                mu = seq_len * m_val + b_val

            # Tabla lineal de sigmas nativa para Z-Image Turbo
            sigmas = torch.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps).tolist()
            if "sigmas" in set_timesteps_sig.parameters:
                if mu is not None and "mu" in set_timesteps_sig.parameters:
                    self.scheduler.set_timesteps(sigmas=sigmas, device=sched_dev, mu=mu)
                else:
                    self.scheduler.set_timesteps(sigmas=sigmas, device=sched_dev)
            elif mu is not None and "mu" in set_timesteps_sig.parameters:
                self.scheduler.set_timesteps(num_inference_steps, device=sched_dev, mu=mu)
            else:
                self.scheduler.set_timesteps(num_inference_steps, device=sched_dev)

            print(f"[MDL] z_image shift: use_dynamic_shifting={use_dynamic} | "
                  f"{'mu='+str(round(mu,4)) if mu is not None else 'shift_estatico='+str(self.scheduler.config.get('shift'))}")
        elif self.arch == "krea":
            mu = 1.15
            set_timesteps_sig = inspect.signature(self.scheduler.set_timesteps)
            if "mu" in set_timesteps_sig.parameters:
                self.scheduler.set_timesteps(num_inference_steps, device=sched_dev, mu=mu)
            else:
                self.scheduler.set_timesteps(num_inference_steps, device=sched_dev)
        else:
            set_timesteps_sig = inspect.signature(self.scheduler.set_timesteps)
            if "mu" in set_timesteps_sig.parameters:
                self.scheduler.set_timesteps(num_inference_steps, device=sched_dev, mu=1.0)
            else:
                self.scheduler.set_timesteps(num_inference_steps, device=sched_dev)

        timesteps = self.scheduler.timesteps.to(self.device)
        sigmas_cpu = self.scheduler.sigmas.detach().cpu()
        dts = (sigmas_cpu[1:] - sigmas_cpu[:-1]).tolist()  # dt es negativo (sigmas decrecen)

        do_cfg = guidance_scale > 1.0 and (
            (isinstance(prompt_embeds, torch.Tensor) and prompt_embeds.shape[0] == 2 * latents.shape[0])
        )

        B, C, lat_H, lat_W = latents.shape

        print(f"\n--- INICIANDO MOTOR DE DIFUSIÓN LÍQUIDA (MDL | Renderizado Puro) ---")
        if show_telemetry:
            print(f"Arquitectura: {self.arch.upper()} | Resolución Latente: {lat_H}x{lat_W}")
            print(f"Pasos: {len(timesteps)} | CFG: {do_cfg} (scale={guidance_scale})\n")
        else:
            print(f"Modo Rápido | Pasos: {len(timesteps)} | CFG: {do_cfg} | Arq: {self.arch}")

        # 2. Bucle de Difusión
        total_steps = len(timesteps)
        progress_bar = tqdm(total=total_steps, desc="MDL Generando", file=sys.stdout)

        for i, t in enumerate(timesteps):
            dt = dts[i]

            if show_telemetry:
                e_l_in = latents.float().pow(2).mean().sqrt().item()

            # ---- FORWARD PASS ----
            t_num = float(t.item()) if isinstance(t, torch.Tensor) else float(t)
            if self.arch == "z_image":
                t_val = (1000 - t_num) / 1000 if t_num > 1.0 else (1.0 - t_num)
            else:
                t_val = t_num / 1000 if t_num > 1.0 else t_num
            dt_corrected = -dt if self.arch == "z_image" else dt

            v_pred = self._forward_step(
                latents, prompt_embeds, pooled_prompt_embeds,
                t_val=t_val,
                lat_h=lat_H, lat_w=lat_W,
                do_cfg=do_cfg, guidance_scale=guidance_scale,
                txt_ids=txt_ids,
                prompt_embeds_mask=prompt_embeds_mask,
            )

            # ---- EULER STEP IN-PLACE ----
            mdl_fused_scheduler_step(latents, v_pred, dt_corrected)

            # Liberar memoria en alta resolución
            if torch.cuda.is_available() and (lat_H // 2) * (lat_W // 2) >= 16384:
                torch.cuda.empty_cache()

            if show_telemetry:
                v_rms = v_pred.float().pow(2).mean().sqrt().item()
                e_l_out = latents.float().pow(2).mean().sqrt().item()
                t_val_disp = float(t_val)
                stats = (
                    f"t={t_val_disp:.3f} | dt={dt_corrected:.4f} | "
                    f"E_L_in={e_l_in:.4f} | v_RMS={v_rms:.4f} | E_L_out={e_l_out:.4f}"
                )
                progress_bar.set_postfix_str(stats)

            del v_pred
            progress_bar.update(1)

            if step_callback is not None:
                step_callback(self, i, t, {})

        progress_bar.close()
        if show_telemetry:
            print("--- DIFUSIÓN COMPLETADA ---\n")
        return latents
