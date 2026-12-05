# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Plugin_ComfyUI / forward_directo.py
===============================================================================
Forward del transformer: llama a ZImageTransformer2DModel / Krea2Transformer2DModel
de diffusers directamente.

CFG: se aplica la fórmula del pipeline oficial de diffusers (ZImagePipeline):
    pred = cond + g * (cond - uncond),   con g = cfg_plugin - 1
que es exactamente la convención estándar de ComfyUI/KSampler
(uncond + cfg*(cond - uncond)). Por eso cfg 5 en el plugin = guidance 4 oficial.
El batch de embeddings llega como [uncond, cond] (XeironSampler lo construye).

La atención usa cuDNN con prioridad si nucleo.transformer.atencion_sdpa está
disponible (opcional: sin él, SDPA por defecto de PyTorch).
"""
import contextlib

import torch


def _atencion():
    try:
        from nucleo.transformer.atencion_sdpa import atencion_preferida
        return atencion_preferida()
    except Exception:
        return contextlib.nullcontext()


def detectar_arch(transformer) -> str:
    nombre = transformer.__class__.__name__
    if "ZImage" in nombre:
        return "z_image"
    if "Krea" in nombre:
        return "krea"
    return "z_image"  # por defecto


def _pack_krea(latents: torch.Tensor, p: int = 2) -> torch.Tensor:
    B, C, H, W = latents.shape
    x = latents.view(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5).contiguous()
    return x.reshape(B, (H // p) * (W // p), C * p * p)


def _unpack_krea(packed: torch.Tensor, lat_h: int, lat_w: int, p: int = 2) -> torch.Tensor:
    B, _, D = packed.shape
    C = D // (p * p)
    x = packed.view(B, lat_h // p, lat_w // p, C, p, p).permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.reshape(B, C, lat_h, lat_w)


def _cfg(pred: torch.Tensor, cfg: float, do_cfg: bool) -> torch.Tensor:
    if not do_cfg:
        return pred
    uncond, cond = pred.chunk(2)
    return cond + (cfg - 1.0) * (cond - uncond)   # fórmula diffusers con g = cfg - 1


def _forward_z_image(transformer, latents, prompt_embeds, t_val, do_cfg):
    dtype, device = transformer.dtype, latents.device
    x = latents.to(dtype)
    if do_cfg:
        x = torch.cat([x, x])
    x_list = list(x.unsqueeze(2).unbind(dim=0))               # (C, 1, H, W) por muestra
    t = torch.tensor(float(t_val), device=device, dtype=dtype).expand(x.shape[0])

    # Longitud real de cada prompt: el relleno son ceros exactos (XeironCLIPTextEncode / ceros del sampler).
    caps = []
    for pe in prompt_embeds:
        mask = pe.abs().sum(dim=-1) > 1e-5
        caps.append(pe[: mask.nonzero()[-1].item() + 1] if mask.any() else pe)
    caps = [c.to(device=device, dtype=dtype) for c in caps]
    if len(caps) < x.shape[0]:
        caps = caps * (x.shape[0] // len(caps))

    out = transformer(x=x_list, t=t, cap_feats=caps, return_dict=False)[0]
    return torch.stack([o.to(latents.dtype) for o in out], dim=0).squeeze(2)


def _forward_krea(transformer, latents, prompt_embeds, t_val, lat_h, lat_w, do_cfg):
    dtype, device = transformer.dtype, latents.device
    p = getattr(transformer.config, "patch_size", 2)
    x = latents.to(dtype)
    if do_cfg:
        x = torch.cat([x, x])
    packed = _pack_krea(x, p)
    t = torch.tensor(float(t_val), device=device, dtype=dtype).expand(packed.shape[0])

    gh, gw = lat_h // p, lat_w // p
    n_txt = prompt_embeds.shape[1]
    pos = torch.zeros((n_txt + gh * gw, 3), device=device, dtype=torch.long)
    ids = torch.zeros(gh, gw, 3, device=device, dtype=torch.long)
    ids[..., 1] = torch.arange(gh, device=device)[:, None]
    ids[..., 2] = torch.arange(gw, device=device)[None, :]
    pos[n_txt:] = ids.reshape(gh * gw, 3)

    out = transformer(hidden_states=packed, encoder_hidden_states=prompt_embeds.to(dtype), timestep=t,
                      position_ids=pos, return_dict=False)[0]
    return _unpack_krea(out.to(latents.dtype), lat_h, lat_w, p)


def forward_directo(transformer, arch, latents, prompt_embeds, t_val, lat_h, lat_w, cfg, do_cfg):
    """Predicción de velocidad v ya con CFG aplicada. `latents` [B,C,H,W]; `prompt_embeds` [B(o 2B),seq,dim(,capas)]."""
    with _atencion():
        if arch == "krea":
            pred = _forward_krea(transformer, latents, prompt_embeds, t_val, lat_h, lat_w, do_cfg)
        else:
            pred = _forward_z_image(transformer, latents, prompt_embeds, t_val, do_cfg)
    return _cfg(pred, cfg, do_cfg)
