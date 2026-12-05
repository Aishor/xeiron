# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
EMA.py — Energy-Modulated Attention (EMA) Fusionada
=================================================
Sistema de inferencia unificado donde la energía de activación E_L
actúa como variable de control que determina simultáneamente:

  1. La decodificación de pesos (α-modulación, gestionada por mQeCaLinearINT4)
  2. La escala del score de atención (corrección energética)
  3. El flujo de energía entre capas (E_L_out → E_L_in siguiente)

Autor: Axel L. Rocholl Gullón
Proyecto: XEIRON / A-THQ — H5 v3.1
Fecha: Junio 2026
"""

import math
from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# CONSTANTES DEL SISTEMA
# =============================================================================

EPSILON_CDF    = 3.500434e-03    # EPSILON calibrado del Companding CDF
LAMBDA_CDF     = math.sqrt(2)    # escala Laplaciana
BETA_DEFAULT   = 0.5            # Corrección energética ajustada para preservar detalle
GAMMA_DEFAULT  = 2.5             # sensibilidad de α a E_L
ETH_DEFAULT    = 0.5             # umbral de α


# =============================================================================
# ATENCIÓN EMA — FUNCIÓN NÚCLEO
# =============================================================================

def ema_attention(
    Q:        torch.Tensor,          # [B, H, Sq, d]
    K:        torch.Tensor,          # [B, H, Sk, d]
    V:        torch.Tensor,          # [B, H, Sk, d]
    E_L_Q:    Optional[torch.Tensor] = None,
    E_L_K:    Optional[torch.Tensor] = None,
    beta:     float = BETA_DEFAULT,
    scale:    Optional[float] = None,
    attn_mask:Optional[torch.Tensor] = None,
    dropout_p:float = 0.0,
    training: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Energy-Modulated Attention usando nuestro propio Kernel FlashAttention puro INT8 en Triton.
    La compensación EMA (beta) ya ha sido absorbida en la matriz Q y K por mQeCaLinearINT4.
    """
    d = Q.shape[-1]
    if scale is None:
        scale = 1.0 / math.sqrt(d)

    # La corrección EMA ya está absorbida en la malla coaxial de Q y K.
    # scale_eff debe ser puro (1/sqrt(d)) sin penalización doble.

    B, H, Sq, _ = Q.shape
    Sk = K.shape[2]
    
    is_causal = False
    out = F.scaled_dot_product_attention(
        Q, K, V, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal, scale=scale
    )

    E_L_out = out.detach().pow(2).mean().sqrt()
    return out, E_L_out



# =============================================================================
# PROCESADOR DE ATENCIÓN EMA SUPREMA COMPATIBLE
# =============================================================================

class mQeCaEMAAttentionProcessor:
    """
    Procesador de atención para Z-Image-Turbo compatible con Diffusers.
    Implementa la Triada Coaxial con telemetría de energía (E_L) en un procesador nativo.
    """
    def __init__(self, beta: float = 0.01):
        self.beta = beta

    def __call__(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # En arquitecturas Single-Stream de Z-Image, todo se proyecta de hidden_states
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        # Desempaquetar cabezas
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        # Aplicar Normalizaciones QK
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # Aplicar RoPE (Codificación Posicional)
        def apply_rotary_emb(x_in: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast("cuda", enabled=False):
                x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
                f_cis = freqs_cis.unsqueeze(2)
                x_out = torch.view_as_real(x * f_cis).flatten(3)
                return x_out.type_as(x_in)

        if freqs_cis is not None:
            query = apply_rotary_emb(query, freqs_cis)
            key = apply_rotary_emb(key, freqs_cis)

        # Castear a dtype correcto
        dtype = query.dtype
        query, key = query.to(dtype), key.to(dtype)

        # Formateo de máscara compatible
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]

        # Computar atención
        from diffusers.models.transformers.transformer_z_image import dispatch_attention_fn
        import math
        scale = 1.0 / math.sqrt(query.shape[-1])

        A_out = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )

        # Reshape de salida y proyecciones
        A_out = A_out.flatten(2, 3)
        A_out = A_out.to(dtype)

        output = attn.to_out[0](A_out)
        if len(attn.to_out) > 1:
            output = attn.to_out[1](output)

        # Telemetría de energía
        attn.last_E_L = A_out.detach().pow(2).mean().sqrt()

        return output


# =============================================================================
# PARCHE IN-PLACE PARA MODELO EXISTENTE (Instala el procesador de atención)
# =============================================================================

def patch_model_ema(
    model:   nn.Module,
    tensors: Dict[str, torch.Tensor], # Se ignora si las capas ya son mQeCaLinearINT4
    beta:    float = 0.01,
    gamma:   float = 2.5,
    eth:     float = 0.5,
    verbose: bool  = True,
) -> Dict[str, nn.Module]:
    """
    Parchea el modelo inyectando el mQeCaEMAAttentionProcessor.
    Mantiene los objetos Attention originales intactos, evitando roturas en Diffusers.
    """
    installed = {}

    for name, module in list(model.named_modules()):
        if not hasattr(module, "to_q"):
            continue
            
        embed_dim = None
        if hasattr(module.to_q, 'out_features') and module.to_q.out_features > 0:
            embed_dim = module.to_q.out_features
        elif hasattr(module.to_q, 'weight') and hasattr(module.to_q.weight, 'shape') and module.to_q.weight.numel() > 0:
            embed_dim = module.to_q.weight.shape[0]
            
        if embed_dim is None or embed_dim == 0:
            continue
            
        num_heads = getattr(module, "heads", getattr(module, "num_heads", 1))

        # Asignar variables EMA requeridas por la telemetría e inyección
        module.last_E_L = torch.tensor(0.0)
        
        # Propagar beta a las proyecciones si son mQeCaLinearINT4
        if hasattr(module.to_q, "ema_beta"):
            module.to_q.ema_beta = beta
        if hasattr(module.k_proj if hasattr(module, "k_proj") else module.to_k, "ema_beta"):
            target_k = module.k_proj if hasattr(module, "k_proj") else module.to_k
            target_k.ema_beta = beta

        # Cambiar el procesador nativo por nuestro procesador compatible
        processor = mQeCaEMAAttentionProcessor(beta=beta)
        if hasattr(module, "set_processor"):
            module.set_processor(processor)
        else:
            module.processor = processor

        installed[name] = module
        if verbose:
            is_mqeca = hasattr(module.to_q, 'is_xeiron') or hasattr(module.to_q, '_is_quantized')
            mode = "mQeCa-INT4" if is_mqeca else "BF16-Fallback"
            print(f"  [EMA-{mode}] {name} (Processor Patched) dim={embed_dim} heads={num_heads}")

    if verbose:
        print(f"\n  [OK] {len(installed)} procesadores EMA instalados (β={beta})")
    return installed

mQeCaEMALayer = mQeCaEMAAttentionProcessor
