# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

import os
import re
import numpy as np
import torch
import gguf
from gguf.quants import dequantize

def extract_gguf_tensor_to_torch(tensor, device=None, target_dtype=torch.bfloat16):
    """
    Convierte cualquier tensor GGUF (tipos float, integer o cuantizados) a un tensor PyTorch
    en el dispositivo y tipo de dato especificados.
    """
    raw_bytes = np.frombuffer(tensor.data, dtype=np.uint8).copy()
    type_name = tensor.tensor_type.name
    shape = tuple(reversed(tensor.shape))
    
    if type_name == 'F32':
        np_arr = np.frombuffer(raw_bytes, dtype=np.float32).copy()
        t = torch.from_numpy(np_arr).to(device=device, dtype=target_dtype).reshape(shape)
    elif type_name == 'F16':
        np_arr = np.frombuffer(raw_bytes, dtype=np.float16).copy()
        t = torch.from_numpy(np_arr).to(device=device, dtype=target_dtype).reshape(shape)
    elif type_name == 'BF16':
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint16).copy()
        t = torch.from_numpy(np_arr).view(torch.bfloat16).to(device=device).reshape(shape)
        if target_dtype != torch.bfloat16:
            t = t.to(target_dtype)
    elif type_name == 'I8':
        np_arr = np.frombuffer(raw_bytes, dtype=np.int8).copy()
        t = torch.from_numpy(np_arr).to(device=device, dtype=target_dtype).reshape(shape)
    elif type_name == 'I16':
        np_arr = np.frombuffer(raw_bytes, dtype=np.int16).copy()
        t = torch.from_numpy(np_arr).to(device=device, dtype=target_dtype).reshape(shape)
    elif type_name == 'I32':
        np_arr = np.frombuffer(raw_bytes, dtype=np.int32).copy()
        t = torch.from_numpy(np_arr).to(device=device, dtype=target_dtype).reshape(shape)
    elif type_name == 'I64':
        np_arr = np.frombuffer(raw_bytes, dtype=np.int64).copy()
        t = torch.from_numpy(np_arr).to(device=device, dtype=target_dtype).reshape(shape)
    elif type_name == 'U8':
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
        t = torch.from_numpy(np_arr).to(device=device, dtype=target_dtype).reshape(shape)
    elif type_name == 'U16':
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint16).copy()
        t = torch.from_numpy(np_arr).to(device=device, dtype=target_dtype).reshape(shape)
    elif type_name == 'U32':
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint32).copy()
        t = torch.from_numpy(np_arr).to(device=device, dtype=target_dtype).reshape(shape)
    elif type_name == 'U64':
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint64).copy()
        t = torch.from_numpy(np_arr).to(device=device, dtype=target_dtype).reshape(shape)
    else:
        from gguf.quants import dequantize
        np_arr = dequantize(raw_bytes, tensor.tensor_type)
        t = torch.from_numpy(np_arr).to(device=device, dtype=target_dtype).reshape(shape)
        
    del raw_bytes, np_arr
    return t


def load_gguf_model(path, prefix_mapping=None):
    """
    Carga y decuantiza un archivo GGUF.
    `prefix_mapping` es opcional, por ejemplo, para añadir "transformer." al inicio de las claves si es necesario para el pipeline.
    """
    print(f"[*] Cargando GGUF: {os.path.basename(path)}")
    reader = gguf.GGUFReader(path)
    tensors = {}
    for tensor in reader.tensors:
        name = tensor.name
        try:
            w = extract_gguf_tensor_to_torch(tensor, device=None, target_dtype=torch.bfloat16)
        except Exception as e:
            print(f"    ⚠️ Error decuantizando {name} ({tensor.tensor_type.name}): {e}")
            continue
            
        if prefix_mapping:
            name = prefix_mapping(name)

        tensors[name] = w
    return tensors


# =============================================================================
# MAPEO DE CLAVES: GGUF (convención llama.cpp) -> transformers Qwen3
# =============================================================================
# Verificado 1:1 contra models/text_encoders/qwen3_4b-z-image-turbo.safetensors
# (398 claves en ambos lados, mismo orden y forma tras el mapeo).
#
# IMPORTANTE: el .safetensors en disco tiene sus claves con prefijo "model."
# (formato Qwen3ForCausalLM), pero Z-Image-Turbo carga el Text Encoder como
# un Qwen3Model "pelado" (pipe.text_encoder) — su state_dict() real NO lleva
# ese prefijo (embed_tokens.weight, layers.N...., norm.weight). El mapeo de
# abajo genera claves SIN "model." para que encajen con el objeto en memoria,
# no con el fichero en disco.
_QWEN3_GGUF_SUFFIX_MAP = {
    "attn_norm.weight":   "input_layernorm.weight",
    "attn_q.weight":      "self_attn.q_proj.weight",
    "attn_k.weight":      "self_attn.k_proj.weight",
    "attn_v.weight":      "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "ffn_norm.weight":    "post_attention_layernorm.weight",
    "ffn_gate.weight":    "mlp.gate_proj.weight",
    "ffn_up.weight":      "mlp.up_proj.weight",
    "ffn_down.weight":    "mlp.down_proj.weight",
}

_QWEN3_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def qwen3_gguf_key_map(name: str) -> str:
    """
    Traduce una clave GGUF de Qwen3 (llama.cpp) a su equivalente en el
    state_dict de transformers.Qwen3Model (mismo usado por Z-Image-Turbo
    como Text Encoder). Claves sin mapeo conocido se devuelven sin cambios.
    """
    if name == "token_embd.weight":
        return "embed_tokens.weight"
    if name == "output_norm.weight":
        return "norm.weight"
    m = _QWEN3_BLK_RE.match(name)
    if not m:
        return name
    idx, suffix = m.group(1), m.group(2)
    mapped = _QWEN3_GGUF_SUFFIX_MAP.get(suffix)
    if mapped is None:
        return name
    return f"layers.{idx}.{mapped}"


# =============================================================================
# MAPEO DE CLAVES: GGUF (convención llama.cpp / Gemma) -> LTX-2.5 Gemma4
# =============================================================================
# =============================================================================
# MAPEO DE CLAVES: GGUF (llama.cpp) -> transformers Qwen3_5 HIBRIDO
# (Qwen3.8-27B: 48 capas de atencion lineal tipo GDN + 16 de atencion completa)
# =============================================================================
# Verificado 1:1 contra models/Qwen3.8-27B-text/model.safetensors.index.json
# (tensores de capa 0 = lineal, capa 3 = completa; ambos leidos con gguf.GGUFReader
# sobre Qwen3.8-27B-UD-IQ2_S.gguf, no adivinado). Diferencias reales frente al
# mapeo denso de arriba: "post_attention_norm.weight" (no "ffn_norm.weight"), y
# el bloque ssm_* completo no tiene equivalente en absoluto en el mapa denso.
_QWEN3_5_HYBRID_GGUF_SUFFIX_MAP = {
    "attn_norm.weight":            "input_layernorm.weight",
    "post_attention_norm.weight":  "post_attention_layernorm.weight",
    "ffn_gate.weight":             "mlp.gate_proj.weight",
    "ffn_up.weight":               "mlp.up_proj.weight",
    "ffn_down.weight":             "mlp.down_proj.weight",
    # Capas de atencion completa (16 de 64, full_attention_interval=4)
    "attn_q.weight":       "self_attn.q_proj.weight",
    "attn_k.weight":       "self_attn.k_proj.weight",
    "attn_v.weight":       "self_attn.v_proj.weight",
    "attn_output.weight":  "self_attn.o_proj.weight",
    "attn_q_norm.weight":  "self_attn.q_norm.weight",
    "attn_k_norm.weight":  "self_attn.k_norm.weight",
    # Capas de atencion lineal (48 de 64, Gated DeltaNet)
    "attn_qkv.weight":     "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight":    "linear_attn.in_proj_z.weight",
    "ssm_alpha.weight":    "linear_attn.in_proj_a.weight",
    "ssm_beta.weight":     "linear_attn.in_proj_b.weight",
    "ssm_conv1d.weight":   "linear_attn.conv1d.weight",
    "ssm_dt.bias":         "linear_attn.dt_bias",
    "ssm_a":               "linear_attn.A_log",
    "ssm_norm.weight":     "linear_attn.norm.weight",
    "ssm_out.weight":      "linear_attn.out_proj.weight",
}

_QWEN3_5_HYBRID_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def qwen3_5_hybrid_gguf_key_map(name: str) -> str:
    """Traduce una clave GGUF de Qwen3.5/Qwen3.8 (hibrido lineal+completa) a su
    equivalente en el state_dict de Qwen3_5TextModel (prefijo 'model.' incluido,
    a diferencia de qwen3_gguf_key_map que devuelve sin prefijo)."""
    if name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if name == "output_norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    m = _QWEN3_5_HYBRID_BLK_RE.match(name)
    if not m:
        return name
    idx, suffix = m.group(1), m.group(2)
    mapped = _QWEN3_5_HYBRID_GGUF_SUFFIX_MAP.get(suffix)
    if mapped is None:
        return name
    return f"model.layers.{idx}.{mapped}"


_GEMMA_GGUF_SUFFIX_MAP = {
    "attn_norm.weight":   "input_layernorm.weight",
    "attn_q.weight":      "self_attn.q_proj.weight",
    "attn_k.weight":      "self_attn.k_proj.weight",
    "attn_v.weight":      "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "post_attn_norm.weight": "post_attention_layernorm.weight",
    "ffn_norm.weight":    "post_attention_layernorm.weight",
    "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
    "ffn_gate.weight":    "mlp.gate_proj.weight",
    "ffn_up.weight":      "mlp.up_proj.weight",
    "ffn_down.weight":    "mlp.down_proj.weight",
}

_GEMMA_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def gemma_gguf_key_map(name: str) -> str:
    """
    Traduce una clave GGUF de Gemma4 (llama.cpp) a la convención Comfy/LTX-2.5
    esperada por el pipeline nativo de LTX-2 (model.layers.N... / model.embed_tokens...).
    """
    if name in ("token_embd.weight", "model.embed_tokens.weight"):
        return "model.embed_tokens.weight"
    if name in ("output_norm.weight", "model.norm.weight"):
        return "model.norm.weight"
    if name.startswith("model.layers.") or name.startswith("model.language_model."):
        return name
    m = _GEMMA_BLK_RE.match(name)
    if m:
        idx, suffix = m.group(1), m.group(2)
        mapped = _GEMMA_GGUF_SUFFIX_MAP.get(suffix, suffix)
        return f"model.layers.{idx}.{mapped}"
    return name


# =============================================================================
# MAPEO DE CLAVES: GGUF (convencion llama.cpp propia de Z-Image-Turbo) ->
# diffusers.ZImageTransformer2DModel
# =============================================================================
# Verificado tensor a tensor contra models/Z-Image-Turbo/transformer/*.safetensors
# (nombres exactos leidos con gguf.GGUFReader, NO adivinados). A diferencia de
# Krea2/Flux2, Z-Image-Turbo NUNCA tuvo un key_mapper propio -- patch_model_with_gguf
# se llamaba con el mapeo por defecto (_default_gguf_key_map, escrito para la
# convencion "blocks.N.attn.wq" de Krea2), que no reconoce NINGUNO de los prefijos
# reales de Z-Image ("layers.", "noise_refiner.", "context_refiner.", "x_embedder.",
# "final_layer.", "t_embedder.", "cap_embedder."). Resultado: 210 parametros del
# modelo (noise_refiner, context_refiner, all_x_embedder, all_final_layer enteros)
# nunca recibian ningun tensor del .gguf. No crasheaba ni se notaba visualmente
# porque para esta arquitectura el transformer se construye con
# DiffusionPipeline.from_pretrained() ANTES del parcheo (pesos reales bf16, no un
# esqueleto meta vacio) -- los parametros sin mapear simplemente CONSERVABAN su
# peso bf16 original sin comprimir, produciendo silenciosamente un modelo hibrido
# (mayoria de capas cuantizadas + varios submodulos enteros en precision completa)
# en vez de un GGUF realmente equivalente al anunciado. Esto infla tanto el VRAM
# como la fidelidad medida de esa fila "GGUF" en cualquier tribunal previo a este
# fix (ver memoria z_image_gguf_key_mapper.md).
_ZIMAGE_GGUF_FUSED_QKV_SUFFIX = ".attention.qkv.weight"


def z_image_gguf_key_map(name: str) -> str:
    clean_name = name
    for prefix in ("model.transformer.", "transformer.", "model.diffusion_model.", "diffusion_model.", "model."):
        if clean_name.startswith(prefix):
            clean_name = clean_name[len(prefix):]
            break

    # attention.qkv.weight (fusionado Q+K+V en una sola matriz, orden Q,K,V
    # verificado empiricamente por similitud coseno contra los pesos bf16 reales
    # -- ver z_image_gguf_key_map.__doc__ mas abajo y memoria asociada) se deja
    # SIN renombrar a proposito: no existe ningun atributo "qkv" en el modelo
    # (diffusers.Attention usa to_q/to_k/to_v separados), asi que lo gestiona
    # aparte `_inject_fused_qkv()` ANTES del recorrido generico de Linear, que
    # localiza estas claves por el sufijo literal `_ZIMAGE_GGUF_FUSED_QKV_SUFFIX`.
    if clean_name.endswith(_ZIMAGE_GGUF_FUSED_QKV_SUFFIX):
        return clean_name

    clean_name = clean_name.replace(".attention.out.", ".attention.to_out.0.")
    clean_name = clean_name.replace(".attention.q_norm.", ".attention.norm_q.")
    clean_name = clean_name.replace(".attention.k_norm.", ".attention.norm_k.")

    # x_embedder/final_layer son ModuleDict en el modelo (self.all_x_embedder,
    # self.all_final_layer), con una entrada por variante de (patch_size,
    # f_patch_size) soportada -- pero el .gguf solo exporta UNA variante (la
    # usada al forjar) con el nombre "pelado" sin el prefijo "all_" ni la clave
    # del dict. Los defaults del modelo son patch_size=2, f_patch_size=1 (ver
    # transformer_z_image.py), que es lo unico que este .gguf trae -- hardcodeado
    # aqui porque no hay forma de leerlo del propio .gguf.
    if clean_name.startswith("x_embedder."):
        clean_name = "all_x_embedder.2-1." + clean_name[len("x_embedder."):]
    elif clean_name.startswith("final_layer."):
        clean_name = "all_final_layer.2-1." + clean_name[len("final_layer."):]

    # layers.N.*, noise_refiner.N.*, context_refiner.N.* (normas, feed_forward,
    # adaLN_modulation), t_embedder.mlp.*, cap_embedder.*, x_pad_token,
    # cap_pad_token: coinciden 1:1 con los nombres reales del modelo, sin
    # necesidad de traduccion (verificado contra el safetensors denso).
    return clean_name


def _resolve_submodule(model: "nn.Module", dotted_path: str):
    """Camina el arbol de modulos por una ruta con puntos (soporta ModuleList/
    ModuleDict, cuyos hijos tambien viven en `_modules` bajo claves de texto,
    p.ej. 'layers.0' o 'all_x_embedder.2-1'). Devuelve None si algun tramo no existe."""
    if not dotted_path:
        return model
    obj = model
    for tok in dotted_path.split("."):
        if not hasattr(obj, tok):
            return None
        obj = getattr(obj, tok)
    return obj


import torch.nn as nn
import torch.nn.functional as F


def _DEQUANT_DTYPE(dtype_entrada):
    """Precision de la ARITMETICA de decuantizacion. gguf-py y llama.cpp decuantizan en fp32; ComfyUI-GGUF (dequant_gguf_gpu.py) lo hace en
    el dtype que se le pida, y con bf16 cada paso intermedio (d*scale, d*q, - dmin*m) se redondea: medido (2026-11-23, Qwen3-4B) 41,4 dB frente a
    la referencia en Q4_K, 50,6 en Q6_K y 53,4 en Q8_0, contra el suelo inevitable del bf16 de 55,6 / 55,6 / 56,2 dB. En fp32 coincide con
    gguf-py exactamente (diferencia maxima 0). Se decuantiza en fp32 y se redondea UNA vez a bf16. GGUF_DEQUANT_FP32=0 vuelve al
    comportamiento anterior (para reproducir mediciones antiguas)."""
    return torch.float32 if os.environ.get("GGUF_DEQUANT_FP32", "1") != "0" else dtype_entrada


class GGUFFusedQKVSlice(nn.Module):
    """Como GGUFLinear, pero para un peso QKV FUSIONADO en el .gguf (una sola
    matriz con Q+K+V concatenados a lo largo de out_features -- convencion del
    export de Z-Image-Turbo) que en `diffusers.models.attention_processor.Attention`
    son 3 nn.Linear independientes (to_q/to_k/to_v). Dequantiza el tensor fusionado
    COMPLETO en cada forward y descarta 2/3 del resultado -- 3x trabajo redundante
    por atencion, pero simple y correcto; optimizarlo (cachear el dequant una vez
    por los 3 forwards de una misma atencion) queda pendiente si el rendimiento del
    tribunal GGUF de Z-Image llega a importar. El orden Q,K,V fue verificado
    empiricamente (similitud coseno ~1.0 contra los pesos bf16 reales del
    checkpoint denso para cada tercio), no asumido."""

    def __init__(self, original_linear, gguf_tensor, slice_start: int, slice_len: int, device, shared_weight=None):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = slice_len
        self.tensor_type = gguf_tensor.tensor_type
        self.original_shape = tuple(reversed(gguf_tensor.shape))
        self.slice_start = slice_start
        self.slice_len = slice_len

        # shared_weight: el MISMO nn.Parameter para to_q/to_k/to_v de una atencion. Antes cada slice copiaba el
        # tensor fusionado entero a VRAM (3 copias, 2 redundantes: +1,8 GB en Q4_K_M y +2,6 GB en Q8_0 en Z-Image-Turbo).
        if shared_weight is not None:
            self.quantized_weight = shared_weight
        else:
            raw_bytes = np.frombuffer(gguf_tensor.data, dtype=np.uint8).copy()
            self.quantized_weight = nn.Parameter(
                torch.from_numpy(raw_bytes).to(device),
                requires_grad=False
            )
        self.bias = None  # diffusers.Attention se instancia con bias=False para Z-Image

        self.register_buffer("_dummy_weight", torch.empty((0,), dtype=torch.bfloat16, device=device), persistent=False)

    @property
    def weight(self) -> torch.Tensor:
        return self._dummy_weight

    def forward(self, x):
        from .dequant_gguf_gpu import dequantize as dequantize_gpu

        with torch.no_grad():
            weight_full = dequantize_gpu(
                self.quantized_weight,
                self.tensor_type,
                self.original_shape,
                dtype=_DEQUANT_DTYPE(x.dtype)
            ).to(device=x.device, dtype=x.dtype)
            weight_slice = weight_full[self.slice_start:self.slice_start + self.slice_len, :].contiguous()
            out = F.linear(x, weight_slice, None)
            del weight_full, weight_slice
            return out


def _find_fused_qkv_entries(model: "nn.Module", quantized_tensors: dict):
    """Localiza las entradas `*.attention.qkv.weight` en `quantized_tensors`
    (ya mapeadas por `z_image_gguf_key_map`, que las deja sin renombrar a
    proposito) y las EXTRAE del dict (pop) para que ni el recorrido de Linear
    ni el de passthrough intenten tratarlas como un tensor normal. Devuelve una
    lista de (prefijo_modulo, gguf_tensor, attn_submodule) para las que
    localizan un `<prefijo>.attention` real en `model` con to_q/to_k/to_v."""
    entries = []
    for key in [k for k in quantized_tensors if k.endswith(_ZIMAGE_GGUF_FUSED_QKV_SUFFIX)]:
        tensor = quantized_tensors.pop(key)
        prefix = key[: -len(_ZIMAGE_GGUF_FUSED_QKV_SUFFIX)]
        attn = _resolve_submodule(model, prefix + ".attention")
        if attn is None or not all(hasattr(attn, a) for a in ("to_q", "to_k", "to_v")):
            continue
        entries.append((prefix, tensor, attn))
    return entries


class GGUFLinear(nn.Module):
    def __init__(self, original_linear, gguf_tensor, device):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.tensor_type = gguf_tensor.tensor_type
        self.original_shape = tuple(reversed(gguf_tensor.shape))
        
        # Obtener los bytes crudos y almacenarlos como tensor uint8 en la GPU (VRAM)
        raw_bytes = np.frombuffer(gguf_tensor.data, dtype=np.uint8).copy()
        self.quantized_weight = nn.Parameter(
            torch.from_numpy(raw_bytes).to(device),
            requires_grad=False
        )
        
        if original_linear.bias is not None:
            self.bias = nn.Parameter(original_linear.bias.data.clone().to(device), requires_grad=False)
        else:
            self.bias = None
            
        # Parche de compatibilidad: previene crasheos si el pipeline interno busca el dtype o device de .weight
        self.register_buffer("_dummy_weight", torch.empty((0,), dtype=torch.bfloat16, device=device), persistent=False)

    @property
    def weight(self) -> torch.Tensor:
        return self._dummy_weight
            
    def forward(self, x):
        from .dequant_gguf_gpu import dequantize as dequantize_gpu
        
        # Decuantización nativa 100% GPU con liberación inmediata de tensores
        with torch.no_grad():
            weight_bf16 = dequantize_gpu(
                self.quantized_weight,
                self.tensor_type,
                self.original_shape,
                dtype=_DEQUANT_DTYPE(x.dtype)
            ).to(device=x.device, dtype=x.dtype)
            bias = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
            out = F.linear(x, weight_bf16, bias)
            del weight_bf16
            return out

def _default_gguf_key_map(name: str) -> str:
    """
    Traduce una clave GGUF (convencion llama.cpp para Krea2/Flux2) a su
    equivalente en el arbol de modulos de la clase diffusers correspondiente
    (Krea2Transformer2DModel, etc). UNICA fuente de verdad para este mapeo --
    tanto `patch_model_with_gguf` (carga real) como `audit_gguf_coverage`
    (verificacion sin GPU, ver mas abajo) llaman a esta misma funcion, para
    que una correccion aqui no pueda quedar desincronizada entre ambas rutas
    como paso con el bug historico de 'last.down'/'last.up'/'txtin.' (ver
    memoria load_gguf_key_mapping_bugs.md): dos tensores GGUF sin relacion
    con Krea2FinalLayer colisionaban sobre 'final_layer.linear' (crash por
    forma incorrecta) y 'txt_in' (la proyeccion de texto) se quedaba entero
    sin cargar porque el mapeo buscaba el prefijo equivocado ('txtin.' en vez
    de 'txtmlp.', que es el real) -- sin ningun error visible, solo una
    imagen sin condicionamiento de texto (ruido tipo caleidoscopio bajo
    cfg=0.0). `audit_gguf_coverage` existe precisamente para detectar este
    tipo de fallo silencioso automaticamente en cualquier modelo nuevo, antes
    de gastar tiempo de render en descubrirlo a mano.
    """
    clean_name = name
    for prefix in ("model.transformer.", "transformer.", "model.diffusion_model.", "diffusion_model.", "model."):
        if clean_name.startswith(prefix):
            clean_name = clean_name[len(prefix):]
            break

    # Mapeo de nombres GGUF para Krea2 / Flux2
    clean_name = clean_name.replace('.attn.wq.', '.attn.to_q.')
    clean_name = clean_name.replace('.attn.wk.', '.attn.to_k.')
    clean_name = clean_name.replace('.attn.wv.', '.attn.to_v.')
    clean_name = clean_name.replace('.attn.wo.', '.attn.to_out.0.')
    clean_name = clean_name.replace('.attn.gate.', '.attn.to_gate.')
    clean_name = clean_name.replace('.mlp.down.', '.ff.down.')
    clean_name = clean_name.replace('.mlp.gate.', '.ff.gate.')
    clean_name = clean_name.replace('.mlp.up.', '.ff.up.')
    clean_name = clean_name.replace('.prenorm.scale', '.norm1.weight')
    clean_name = clean_name.replace('.postnorm.scale', '.norm2.weight')
    clean_name = clean_name.replace('.attn.qknorm.qnorm.scale', '.attn.norm_q.weight')
    clean_name = clean_name.replace('.attn.qknorm.knorm.scale', '.attn.norm_k.weight')
    clean_name = clean_name.replace('.mod.lin', '.scale_shift_table')

    if clean_name.startswith('blocks.'):
        clean_name = 'transformer_' + clean_name
    elif clean_name.startswith('first.'):
        clean_name = 'img_in.' + clean_name[6:]
    elif clean_name.startswith('tproj.1.'):
        clean_name = 'time_mod_proj.' + clean_name[8:]
    elif clean_name.startswith('tmlp.0.'):
        clean_name = 'time_embed.linear_1.' + clean_name[7:]
    elif clean_name.startswith('tmlp.2.'):
        clean_name = 'time_embed.linear_2.' + clean_name[7:]
    elif clean_name.startswith('txtmlp.0.'):
        # Krea2TextProjection (txt_in): norm, linear_1, gelu (sin peso, por
        # eso el salto de indice 0->1->3), linear_2. Unico tensor bajo el
        # indice 0 es '.scale' (RMSNorm no tiene bias) -- el parametro real
        # en Krea2RMSNorm se llama .weight, no .scale, asi que se traduce
        # explicitamente en vez de concatenar el sufijo tal cual (como si
        # procede para 1./3., que son Linear con .weight/.bias reales).
        clean_name = 'txt_in.norm.weight'
    elif clean_name.startswith('txtmlp.1.'):
        clean_name = 'txt_in.linear_1.' + clean_name[len('txtmlp.1.'):]
    elif clean_name.startswith('txtmlp.3.'):
        clean_name = 'txt_in.linear_2.' + clean_name[len('txtmlp.3.'):]
    elif clean_name.startswith('txtfusion.'):
        clean_name = 'text_fusion.' + clean_name[10:]
    elif clean_name.startswith('last.linear.'):
        # OJO: el .gguf de Krea2 tambien trae 'last.down.weight' y
        # 'last.up.weight' (ambos 6144x6144, Q8_0) que NO corresponden a
        # ningun modulo de Krea2FinalLayer (que solo tiene un unico
        # nn.Linear(hidden_size, out_channels=64) -- 'last.linear.weight' es
        # el unico tensor con la forma correcta [64, 6144]). Se dejan
        # 'last.down.'/'last.up.' sin mapear a proposito: no encajan con
        # ningun submodulo real y se descartan sin error mas abajo (y
        # `audit_gguf_coverage` los reporta como "GGUF sin destino", que es
        # la clasificacion correcta -- no son un bug, son tensores muertos
        # del checkpoint original).
        clean_name = 'final_layer.linear.' + clean_name[len('last.linear.'):]
    elif clean_name.startswith('last.norm.scale'):
        clean_name = 'final_layer.norm.weight'
    elif clean_name.startswith('last.modulation.lin'):
        clean_name = 'final_layer.scale_shift_table'

    return clean_name


def _strip_model_prefixes(k: str) -> str:
    for p in ("model.language_model.model.", "language_model.model.", "model.model.", "model.language_model.", "model.", "language_model."):
        if k.startswith(p):
            return k[len(p):]
    return k


def _build_quantized_tensor_map(gguf_path: str, key_mapper=None) -> dict:
    """Lee un .gguf y devuelve {clave_mapeada: gguf_tensor} usando
    `key_mapper` si se da, o `_default_gguf_key_map` (la logica real de
    produccion, no una copia) en caso contrario. Compartido entre la carga
    real (`patch_model_with_gguf`) y la auditoria sin GPU
    (`audit_gguf_coverage`)."""
    reader = gguf.GGUFReader(gguf_path)
    mapper = key_mapper if key_mapper is not None else _default_gguf_key_map
    quantized_tensors = {}
    for tensor in reader.tensors:
        quantized_tensors[mapper(tensor.name)] = tensor
    return quantized_tensors


def audit_gguf_coverage(model: nn.Module, gguf_path: str, key_mapper=None) -> dict:
    """
    Verifica SIN cargar nada en GPU (ni siquiera materializar tensores; el
    `model` puede estar entero en device='meta') que el mapeo de claves entre
    un .gguf y la arquitectura de `model` es completo y consistente, usando
    EXACTAMENTE la misma logica de mapeo/clasificacion que `patch_model_with_gguf`
    (via `_default_gguf_key_map` / `_build_quantized_tensor_map`) para que el
    reporte no pueda divergir silenciosamente del comportamiento real de carga.

    Pensado como chequeo previo (segundos, sin GPU) antes de quemar minutos de
    render: los dos bugs reales encontrados en Krea2 (colision sobre
    'final_layer.linear', y 'txt_in' completo sin mapear) habrian aparecido
    aqui como 'model_unmatched' (parametros que se quedan sin ningun tensor
    fuente, memoria sin inicializar) sin necesidad de generar ni una imagen.

    Devuelve un dict:
      - "gguf_unmatched": [(nombre_gguf, shape, tensor_type), ...] -- tensores
        del .gguf que no encontraron ningun destino en el modelo. Puede
        incluir tensores legitimamente muertos del checkpoint original (no
        es automaticamente un bug; revisar caso a caso).
      - "model_unmatched": [(nombre_param, shape), ...] -- parametros/buffers
        del modelo que NO recibieron ningun tensor fuente. Estos SI son
        siempre sospechosos: significan pesos sin inicializar (basura de
        `to_empty()`) en produccion.
      - "shape_mismatch": [(nombre, shape_modelo, shape_gguf), ...] -- pares
        emparejados por nombre cuyo numel no coincide (ni con un reshape).
      - "matched_linear": int, "matched_passthrough": int -- conteos de
        coincidencias correctas, para contexto.
    """
    quantized_tensors = _build_quantized_tensor_map(gguf_path, key_mapper=key_mapper)
    total_gguf_tensors = len(quantized_tensors)

    consumed_gguf_keys = set()
    shape_mismatch = []
    matched_linear = 0
    fused_qkv_model_keys = set()

    def _shape_from_gguf(tensor) -> tuple:
        return tuple(reversed(tensor.shape))

    # QKV fusionado (convencion Z-Image-Turbo): se extrae ANTES de construir
    # `normalized_quantized` (pop en _find_fused_qkv_entries) para que ni el
    # recorrido de Linear ni el de passthrough los traten como tensores sueltos.
    for prefix, tensor, attn in _find_fused_qkv_entries(model, quantized_tensors):
        dim = attn.to_q.out_features
        got = _shape_from_gguf(tensor)
        expected_total = (3 * dim, attn.to_q.in_features)
        if got != expected_total:
            shape_mismatch.append((prefix + ".attention.qkv.weight", expected_total, got))
        matched_linear += 3
        for sub in ("to_q", "to_k", "to_v"):
            fused_qkv_model_keys.add(_strip_model_prefixes(f"{prefix}.attention.{sub}.weight"))

    normalized_quantized = {_strip_model_prefixes(k): (k, v) for k, v in quantized_tensors.items()}

    def _patch_recursive(module, prefix=""):
        nonlocal matched_linear
        for name, child in list(module.named_children()):
            full_name = f"{prefix}{name}"
            weight_name = f"{full_name}.weight"
            stripped = _strip_model_prefixes(weight_name)

            orig_k, tensor = normalized_quantized.get(stripped, (None, None))
            if tensor is None and weight_name in quantized_tensors:
                orig_k = weight_name
                tensor = quantized_tensors[weight_name]

            is_quantized_type = tensor is not None and tensor.tensor_type.name not in ("F32", "F16", "BF16")
            if isinstance(child, nn.Linear) and is_quantized_type:
                consumed_gguf_keys.add(orig_k)
                expected = (child.out_features, child.in_features)
                got = _shape_from_gguf(tensor)
                if expected != got and (child.out_features * child.in_features) != (got[0] * got[1] if len(got) == 2 else -1):
                    shape_mismatch.append((full_name + ".weight", expected, got))
                matched_linear += 1
            else:
                _patch_recursive(child, prefix=f"{full_name}.")

    _patch_recursive(model)

    named_params = dict(model.named_parameters())
    named_buffers = dict(model.named_buffers())
    norm_params = {_strip_model_prefixes(k): (k, v) for k, v in named_params.items()}
    norm_buffers = {_strip_model_prefixes(k): (k, v) for k, v in named_buffers.items()}

    matched_passthrough = 0
    matched_model_keys = set()
    gguf_unmatched = []
    for clean_name, tensor in quantized_tensors.items():
        if clean_name in consumed_gguf_keys:
            continue
        stripped = _strip_model_prefixes(clean_name)
        target_obj = None
        if stripped in norm_params:
            target_obj = norm_params[stripped][1]
        elif clean_name in named_params:
            target_obj = named_params[clean_name]
        elif stripped in norm_buffers:
            target_obj = norm_buffers[stripped][1]
        elif clean_name in named_buffers:
            target_obj = named_buffers[clean_name]

        if target_obj is None:
            gguf_unmatched.append((clean_name, _shape_from_gguf(tensor), tensor.tensor_type.name))
            continue

        matched_model_keys.add(stripped)
        matched_passthrough += 1
        got = _shape_from_gguf(tensor)
        if target_obj.shape != got and target_obj.numel() != (int(np.prod(got)) if got else 0):
            shape_mismatch.append((clean_name, tuple(target_obj.shape), got))

    # Parametros/buffers del modelo que ni el bucle de Linear ni el de
    # passthrough lograron emparejar con ningun tensor del .gguf -- estos son
    # los que se quedarian con memoria sin inicializar en una carga real.
    model_unmatched = []
    for pname, p in named_params.items():
        stripped = _strip_model_prefixes(pname)
        if (pname in consumed_gguf_keys or stripped in matched_model_keys or pname in matched_model_keys
                or stripped in fused_qkv_model_keys or pname in fused_qkv_model_keys):
            continue
        # Los pesos/bias ya inyectados como GGUFLinear (quantized_weight,
        # _dummy_weight) no vienen del passthrough -- se excluyen buscando si
        # el nombre corresponde a una capa ya contabilizada en matched_linear
        # (heuristica: termina en .weight y su padre quedo parcheado). Para
        # simplicidad y seguridad (falsos positivos > falsos negativos en un
        # chequeo de auditoria), solo se excluyen aqui los que YA aparecen en
        # consumed_gguf_keys por nombre exacto de arriba.
        model_unmatched.append((pname, tuple(p.shape)))
    for bname, b in named_buffers.items():
        stripped = _strip_model_prefixes(bname)
        if bname in consumed_gguf_keys or stripped in matched_model_keys or bname in matched_model_keys:
            continue
        model_unmatched.append((bname, tuple(b.shape)))

    return {
        "gguf_unmatched": gguf_unmatched,
        "model_unmatched": model_unmatched,
        "shape_mismatch": shape_mismatch,
        "matched_linear": matched_linear,
        "matched_passthrough": matched_passthrough,
        "total_gguf_tensors": total_gguf_tensors,
    }


def patch_model_with_gguf(model, gguf_path, device, key_mapper=None):
    """
    Lee el archivo GGUF, reemplaza las capas nn.Linear del modelo por GGUFLinear (que mantienen
    los pesos cuantizados en VRAM y decuantizan al vuelo), y carga el resto de tensores normales
    (embeddings, normas, etc.) directamente en BF16.
    """
    print(f"[*] Parcheando modelo con GGUF en VRAM: {os.path.basename(gguf_path)}")
    if hasattr(model, "to_empty"):
        es_meta = any(p.device.type == "meta" for p in model.parameters())
        if es_meta:
            # CRITICO: to_empty() reemplaza PARAMETROS *Y BUFFERS* por memoria sin
            # inicializar -- incluidos los buffers persistent=False (p.ej.
            # rotary_emb.inv_freq) que accelerate.init_empty_weights() ya habia
            # calculado correctamente en CPU real (solo los parametros quedan en
            # 'meta', los buffers se computan de verdad). Sin restaurarlos, RoPE
            # queda con basura de memoria y el modelo genera texto degenerado
            # (SQNR de peso perfecto, salida ininteligible) -- mismo bug que
            # destruyo la cache AdaLN de MiniMax-H3, ver memoria
            # to_empty_destruye_buffers_no_persistentes. Aqui recurrio en un
            # cargador distinto (Qwen3-4B via este mismo patch_model_with_gguf,
            # 2026-09-25): se guardan los buffers reales antes de to_empty() y se
            # restauran justo despues.
            buffers_reales = {name: buf.detach().clone() for name, buf in model.named_buffers() if buf.device.type != "meta"}
            model.to_empty(device="cpu")
            for name, buf_guardado in buffers_reales.items():
                partes = name.split(".")
                submod = model
                for p in partes[:-1]:
                    submod = getattr(submod, p)
                setattr(submod, partes[-1], buf_guardado.clone())

    quantized_tensors = _build_quantized_tensor_map(gguf_path, key_mapper=key_mapper)

    patched_keys = set()
    patched_count = 0

    # QKV fusionado (convencion Z-Image-Turbo, ver z_image_gguf_key_map): un
    # peso Q+K+V concatenado que no tiene un unico nn.Linear destino real en el
    # modelo (son 3 -- to_q/to_k/to_v). Se resuelve ANTES del recorrido generico:
    # si el tensor viene cuantizado, se reemplazan to_q/to_k/to_v por
    # GGUFFusedQKVSlice (dequant-y-corta en cada forward); si viene sin
    # cuantizar (F32/F16/BF16 -- algunos bloques de este .gguf se dejaron asi),
    # se decuantiza una vez y se copia cada tercio directamente en los Linear
    # reales ya existentes (mas simple y sin coste extra en cada forward).
    for prefix, tensor, attn in _find_fused_qkv_entries(model, quantized_tensors):
        dim = attn.to_q.out_features
        if tensor.tensor_type.name in ("F32", "F16", "BF16"):
            w_full = extract_gguf_tensor_to_torch(tensor, device=device, target_dtype=attn.to_q.weight.dtype)
            attn.to_q.weight.data.copy_(w_full[0:dim])
            attn.to_k.weight.data.copy_(w_full[dim:2 * dim])
            attn.to_v.weight.data.copy_(w_full[2 * dim:3 * dim])
            del w_full
        else:
            attn.to_q = GGUFFusedQKVSlice(attn.to_q, tensor, 0, dim, device)
            _compartido = attn.to_q.quantized_weight          # una sola copia en VRAM para las tres rebanadas
            attn.to_k = GGUFFusedQKVSlice(attn.to_k, tensor, dim, dim, device, shared_weight=_compartido)
            attn.to_v = GGUFFusedQKVSlice(attn.to_v, tensor, 2 * dim, dim, device, shared_weight=_compartido)
        patched_count += 3

    normalized_quantized = {_strip_model_prefixes(k): (k, v) for k, v in quantized_tensors.items()}

    def _patch_recursive(module, prefix=""):
        nonlocal patched_count
        for name, child in list(module.named_children()):
            full_name = f"{prefix}{name}"
            weight_name = f"{full_name}.weight"
            stripped = _strip_model_prefixes(weight_name)

            orig_k, tensor = normalized_quantized.get(stripped, (None, None))
            if tensor is None and weight_name in quantized_tensors:
                orig_k = weight_name
                tensor = quantized_tensors[weight_name]

            is_quantized_type = tensor is not None and tensor.tensor_type.name not in ("F32", "F16", "BF16")
            if isinstance(child, nn.Linear) and is_quantized_type:
                gguf_linear = GGUFLinear(child, tensor, device)
                setattr(module, name, gguf_linear)
                patched_keys.add(orig_k)
                patched_count += 1
            else:
                _patch_recursive(child, prefix=f"{full_name}.")

    _patch_recursive(model)
    print(f"  [OK] Parcheadas {patched_count} capas nn.Linear con GGUFLinear en VRAM.")

    # Cargar el resto de parámetros no parcheados directamente en VRAM
    named_params = dict(model.named_parameters())
    named_buffers = dict(model.named_buffers())

    norm_params = {_strip_model_prefixes(k): (k, v) for k, v in named_params.items()}
    norm_buffers = {_strip_model_prefixes(k): (k, v) for k, v in named_buffers.items()}

    loaded_rest = 0
    for clean_name, tensor in quantized_tensors.items():
        if clean_name in patched_keys:
            continue

        stripped = _strip_model_prefixes(clean_name)
        target_obj = None
        if stripped in norm_params:
            target_obj = norm_params[stripped][1]
        elif clean_name in named_params:
            target_obj = named_params[clean_name]
        elif stripped in norm_buffers:
            target_obj = norm_buffers[stripped][1]
        elif clean_name in named_buffers:
            target_obj = named_buffers[clean_name]

        try:
            target_dtype = target_obj.dtype if target_obj is not None else torch.bfloat16
            w = extract_gguf_tensor_to_torch(tensor, device=device, target_dtype=target_dtype)
        except Exception as e:
            print(f"    ⚠️ Error decuantizando {clean_name} ({tensor.tensor_type.name}): {e}")
            continue

        if target_obj is not None:
            if target_obj.shape != w.shape and target_obj.numel() == w.numel():
                w = w.view(target_obj.shape)
            target_obj.data.copy_(w)
            loaded_rest += 1

        del w

    print(f"  [OK] Cargados {loaded_rest} tensores no lineales adicionales directamente en VRAM.")

    # Asegurar que todos los módulos no meta se ubiquen en el device correcto
    for p in model.parameters():
        if p.device.type != device.type if isinstance(device, torch.device) else str(p.device) != str(device):
            p.data = p.data.to(device)
    for b in model.buffers():
        if b.device.type != device.type if isinstance(device, torch.device) else str(b.device) != str(device):
            b.data = b.data.to(device)

    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    print("  [OK] Parche GGUF en VRAM completado exitosamente.")

