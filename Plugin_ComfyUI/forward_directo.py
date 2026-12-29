# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Plugin_ComfyUI / forward_directo.py
===============================================================================
Forward de los transformers de diffusers (ZImageTransformer2DModel / Krea2Transformer2DModel) con latentes de ComfyUI.

`sigma` va siempre en float32: en bf16 (8 bits de mantisa) el tiempo que ve el modelo, sigma*1000, puede desviarse hasta 2 unidades
frente a la pipeline oficial.

La atención usa cuDNN con prioridad si nucleo.transformer.atencion_sdpa está disponible (opcional: sin él, SDPA por defecto).
"""
import contextlib

import torch


def _atencion():
    try:
        from nucleo.transformer.atencion_sdpa import atencion_preferida
        return atencion_preferida()
    except Exception:
        return contextlib.nullcontext()


def _pack_krea(latents: torch.Tensor, p: int = 2) -> torch.Tensor:
    B, C, H, W = latents.shape
    x = latents.view(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5).contiguous()
    return x.reshape(B, (H // p) * (W // p), C * p * p)


def _unpack_krea(packed: torch.Tensor, lat_h: int, lat_w: int, p: int = 2) -> torch.Tensor:
    B, _, D = packed.shape
    C = D // (p * p)
    x = packed.view(B, lat_h // p, lat_w // p, C, p, p).permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.reshape(B, C, lat_h, lat_w)


def _a_lote(t: torch.Tensor, n: int) -> torch.Tensor:
    """Repite el conditioning hasta n muestras (una imagen por prompt, o el mismo prompt para todo el lote)."""
    if t.shape[0] == n:
        return t
    return t.repeat((-(-n // t.shape[0]),) + (1,) * (t.ndim - 1))[:n]


def forward_z_image(transformer, latents, prompt_embeds, sigma, mask=None):
    """latents [B,C,H,W], prompt_embeds [b,seq,dim], sigma [B] -> salida cruda del transformer (= -velocidad)."""
    dtype, n = transformer.dtype, latents.shape[0]
    pe = _a_lote(prompt_embeds, n).to(device=latents.device, dtype=dtype)
    # Longitud real de cada prompt: la máscara si la hay; si no, el relleno son ceros exactos (XeironCLIPTextEncode).
    validos = _a_lote(mask, n).to(latents.device) > 0 if mask is not None else pe.abs().sum(dim=-1) > 1e-5
    caps = [c[: int(v.nonzero()[-1]) + 1] if v.any() else c for c, v in zip(pe, validos)]
    t = 1.0 - sigma.to(device=latents.device, dtype=torch.float32)
    with _atencion():
        out = transformer(x=list(latents.to(dtype).unsqueeze(2).unbind(0)), t=t, cap_feats=caps, return_dict=False)[0]
    return torch.stack([o.to(latents.dtype) for o in out], dim=0).squeeze(2)


def forward_krea(transformer, latents, prompt_embeds, sigma):
    """latents [B,C,H,W], prompt_embeds [b,seq,capas*dim] o [b,seq,capas,dim], sigma [B] -> velocidad."""
    dtype, device, (n, _, h, w) = transformer.dtype, latents.device, latents.shape
    pe = _a_lote(prompt_embeds, n).to(device=device, dtype=dtype)
    capas = transformer.config.num_text_layers
    if pe.ndim == 3:
        if pe.shape[-1] % capas or pe.shape[-1] // capas != transformer.config.text_hidden_dim:
            raise ValueError(f"Krea2 espera un conditioning de {capas}x{transformer.config.text_hidden_dim} valores por token y ha "
                             f"recibido {pe.shape[-1]}: carga el text encoder con el tipo 'krea2'.")
        pe = pe.unflatten(-1, (capas, -1))
    gh, gw, n_txt = h // 2, w // 2, pe.shape[1]
    pos = torch.zeros((n_txt + gh * gw, 3), device=device, dtype=torch.long)
    ids = torch.zeros(gh, gw, 3, device=device, dtype=torch.long)
    ids[..., 1] = torch.arange(gh, device=device)[:, None]
    ids[..., 2] = torch.arange(gw, device=device)[None, :]
    pos[n_txt:] = ids.reshape(gh * gw, 3)
    with _atencion():
        out = transformer(hidden_states=_pack_krea(latents.to(dtype)), encoder_hidden_states=pe,
                          timestep=sigma.to(device=device, dtype=torch.float32), position_ids=pos, return_dict=False)[0]
    return _unpack_krea(out.to(latents.dtype), h, w)


def velocidad(modelo, latents, positivo, negativo, sigma: float, cfg: float, opciones=None):
    """dx/dsigma con CFG: uncond + cfg*(cond - uncond). `negativo` None = sin CFG. `modelo`: TransformerXeiron (diffusion_model)."""
    n = latents.shape[0]

    def pasada(x, emb):
        s = torch.full((x.shape[0],), sigma, device=x.device, dtype=torch.float32)
        return modelo(x, s, context=emb, transformer_options={**(opciones or {}), "sigmas": s[:1]})

    if negativo is None:
        return pasada(latents, positivo)
    pos, neg = _a_lote(positivo, n), _a_lote(negativo, n)
    if pos.shape[1:] == neg.shape[1:]:
        uncond, cond = pasada(torch.cat([latents, latents]), torch.cat([neg, pos])).chunk(2)
    else:                                    # longitudes distintas: por separado (rellenar con ceros metería tokens falsos en Krea2)
        uncond, cond = pasada(latents, neg), pasada(latents, pos)
    return uncond + cfg * (cond - uncond)
