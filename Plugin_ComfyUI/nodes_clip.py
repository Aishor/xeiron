# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Plugin_ComfyUI / nodes_clip.py
===============================================================================
Nodos de ComfyUI para los text-encoders XEIRON (Qwen3-family cuantizados en
.xeiron, CEQ v11) -- alternativa en VRAM baja a CLIPLoaderGGUF+CLIPTextEncode
para el prompt positivo/negativo de Z-Image-Turbo.

La carga (esqueleto sobre 'meta', inyección CEQ v11, tie_weights()) es la misma
mecánica que nodes_llm.py y que nucleo/transformer/tools/validar_krea2_te_xeiron.py
-- ya validada. `XeironCLIPLoader` es genérico: carga cualquiera de los 3
text-encoders .xeiron forjados en el proyecto (mismo `model_type: "qwen3"` en
los tres, ver models-export/{qwen3_4b,krea2_qwen_te,minimax_h3_te}).

`XeironCLIPTextEncode` SOLO implementa la receta de Z-Image-Turbo, verificada
línea a línea contra el código real de diffusers
(.venv/Lib/site-packages/diffusers/pipelines/z_image/pipeline_z_image.py
::ZImagePipeline._encode_prompt): plantilla de chat
"<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n"
(apply_chat_template con enable_thinking=True), tokenizado a longitud fija con
padding, capa hidden_states[-2] (NO last_hidden_state), y las posiciones de
padding puestas a cero (igual que hace Qwen3_4BModel de ComfyUI con
enable_attention_masks/return_attention_masks=True en comfy/text_encoders/
z_image.py) -- el sampler (forward_directo.py) detecta el padding por magnitud, así que necesita que
esas posiciones sean CERO de verdad, no la embedding de un token de relleno.

Krea2-TextEncoder y MiniMax-H3-TextEncoder NO están implementados aquí a
propósito. Su receta real (pipeline_krea2.py::get_text_hidden_states) es mucho
más compleja: prefijo/sufijo de plantilla fijos con padding EN MEDIO de la
secuencia, varias capas del encoder apiladas (text_encoder_select_layers), y
posiciones RoPE personalizadas que saltan el padding -- reimplementarla mal
degradaría la imagen en silencio, sin ningún error visible. El propio script de
validación del proyecto (validar_krea2_te_xeiron.py) usa una receta MÁS SIMPLE
que la de producción real (tokenizado plano, last_hidden_state, sin plantilla)
y mide un SQNR de salida real bajo (11.26 dB, ver memoria
krea2_qwen_te_forge_estado) -- ese hueco entre receta simplificada y receta
real de producción sigue sin cerrarse, así que no se expone aquí como si
fuera equivalente a CLIPLoaderGGUF.
"""

import importlib
import os
import re
import sys
from pathlib import Path

import torch

from .nodes import setup_paths, node_status, listar_xeiron_checkpoints, resolver_xeiron
from . import gestor_vram

_FORGE_ROOT = setup_paths()
_TOOLS_DIR = os.path.join(_FORGE_ROOT, "nucleo", "transformer", "tools") if _FORGE_ROOT else None
if _TOOLS_DIR and os.path.isdir(_TOOLS_DIR) and _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

DEFAULT_BASE_MODEL_DIR = Path(_FORGE_ROOT or ".") / "models" / "Qwen3-4B"

# Los tres text-encoders Qwen3-family forjados en el proyecto -- todos
# `model_type: "qwen3"` en su config.json (misma mecánica de carga exacta,
# ver nucleo/transformer/tools/validar_krea2_te_xeiron.py).
_TE_DIRS = [
    Path(_FORGE_ROOT or ".") / "models-export" / "qwen3-4b-z-image-turbo-textencoder-xeiron",
    Path(_FORGE_ROOT or ".") / "models-export" / "qwen3-4b-xeiron",
    Path(_FORGE_ROOT or ".") / "models-export" / "qwen3_4b",
    Path(_FORGE_ROOT or ".") / "models-export" / "krea2_qwen_te",
    Path(_FORGE_ROOT or ".") / "models-export" / "minimax_h3_te",
]

# La arquitectura (receta de tokenizado/capa) se elige AQUÍ, en el loader, junto
# con el .xeiron -- no en XeironCLIPTextEncode. Si viviera en el nodo de encode,
# dos instancias (positive/negative) compartiendo el mismo XeironCLIPLoader
# podrían quedar con arch distinta entre sí (una desincronización silenciosa:
# nada avisa si se cambia una y se olvida la otra) y cualquier grafo de un
# tercero que las use como nodos intermedios se rompería igual al cambiar de
# modelo. Solo "z_image" está implementada -- ver docstring del módulo.
ENCODER_ARCHS = ["z_image", "krea2", "minimax_h3"]

_ARCH_DEFAULT_BASE_DIR = {
    "z_image": DEFAULT_BASE_MODEL_DIR,
    "krea2": Path(_FORGE_ROOT or ".") / "models" / "Krea2-TextEncoder-text",
    "minimax_h3": Path(_FORGE_ROOT or ".") / "models" / "MiniMax-H3-TextEncoder-text",
}

DEFAULT_PT_DIR = Path(_FORGE_ROOT or ".") / "models-work" / "embeddings-comfyui"

_KREA2_PREFIX = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
)
_KREA2_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
_KREA2_START_IDX = 34
_KREA2_NUM_SUFFIX = 5
_KREA2_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)


def _get_xeiron_files():
    files = []
    for d in _TE_DIRS:
        if d.exists():
            files.extend(str(p) for p in sorted(d.glob("*.xeiron")))
    files.extend(listar_xeiron_checkpoints())
    return files or [str(_TE_DIRS[0] / "qwen3_4b.xeiron")]


def _generate_slug(text, max_len=15):
    """Mismo slugificador que nucleo/transformer/tools/precompute_embeddings.py
    -- para que los .pt guardados aquí sigan la misma convención de nombre."""
    slug = text.lower()
    slug = re.sub(r"[^a-z0-9\s_]", "", slug)
    slug = re.sub(r"[\s_]+", "_", slug).strip("_")
    words = [w for w in slug.split("_") if w not in ["a", "an", "the", "style", "cinematic"]]
    clean_slug = "_".join(words)
    return clean_slug[:max_len].strip("_")


class XeironCLIPLoader:
    """Carga un text-encoder XEIRON (.xeiron, CEQ v11) -- misma mecánica que
    XeironLLMLoader, pero devuelve el Qwen3Model interno (sin lm_head) listo
    para encode, no un modelo de chat."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "xeiron_model": (_get_xeiron_files(), {}),
                "arch": (ENCODER_ARCHS, {
                    "default": "z_image",
                    "tooltip": "Receta de codificación para este text-encoder (tokenizado, plantilla, capa). "
                               "Solo 'z_image' está implementada -- 'krea2'/'minimax_h3' existen en el selector "
                               "para dejar el sitio correcto ya preparado, pero XeironCLIPTextEncode lanza "
                               "NotImplementedError con ellas (ver README, sección CLIP XEIRON)."
                }),
            },
            "optional": {
                "base_model_path": ("STRING", {"default": "", "multiline": False,
                                                "tooltip": "Directorio del modelo base (tokenizer + config.json). Vacío = "
                                                           "el por defecto de `arch` (models/Qwen3-4B, "
                                                           "models/Krea2-TextEncoder-text o models/MiniMax-H3-TextEncoder-text)."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **kw):
        return gestor_vram.token_de("XeironCLIPLoader", kw)

    RETURN_TYPES = ("XEIRON_CLIP",)
    RETURN_NAMES = ("clip",)
    FUNCTION = "load_clip"
    CATEGORY = "Xeiron/CLIP"

    def load_clip(self, xeiron_model, arch="z_image", base_model_path="", unique_id=None):
        import time
        t0 = time.perf_counter()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        xeiron_model = resolver_xeiron(xeiron_model)
        base_model_path = base_model_path or str(_ARCH_DEFAULT_BASE_DIR[arch])

        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from accelerate import init_empty_weights
        try:
            from nucleo.transformer.Code_Triton.dequantizer import cargar_modelo as _cargar_modelo_ceq11
        except ImportError:
            from nucleo.transformer.Code_Triton.dequantizer import cargar_modelo as _cargar_modelo_ceq11

        print(f"\n{'=' * 80}\n[*] [XEIRON CLIP LOADER] {Path(xeiron_model).name} | arch={arch} | base={base_model_path}\n{'=' * 80}")

        try:
            tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=False, use_fast=True)
        except AttributeError:
            # tokenizer_config guardado con transformers 5.x (extra_special_tokens como lista) y
            # leído con 4.x (espera dict): esos tokens siguen en tokenizer.json, ids idénticos.
            tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=False, use_fast=True,
                                                      extra_special_tokens={})
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        config = AutoConfig.from_pretrained(base_model_path, trust_remote_code=False)
        with init_empty_weights():
            # AutoModelForCausalLM (no AutoModel): el .xeiron guarda las claves con
            # prefijo "model." -- ver bug documentado en validar_krea2_te_xeiron.py
            # y memoria xeiron_meta_skeleton_generic_bugs (AutoModel da el arbol sin
            # prefijo, cargar_modelo() no encuentra ninguna clave y el modelo queda
            # en cero SIN avisar).
            modelo_causal = AutoModelForCausalLM.from_config(config, trust_remote_code=False, torch_dtype=torch.bfloat16)

        _clave = gestor_vram.clave_de("XeironCLIPLoader", dict(xeiron_model=xeiron_model))
        try:
            _est = int(os.path.getsize(xeiron_model) * 1.2)
        except OSError:
            _est = 5 * 1024 ** 3
        gestor_vram.hacer_sitio(_clave, _est)
        _alloc0 = torch.cuda.memory_allocated() if device == "cuda" else 0
        _cargar_modelo_ceq11(modelo_causal, xeiron_model, device=device, verify_sha=True)
        # Con el contenedor nuevo la lm_head puede venir cuantizada (sin .weight); solo se ata si es densa y quedó en meta.
        _w_head = getattr(modelo_causal.lm_head, "weight", None)
        if getattr(modelo_causal.config, "tie_word_embeddings", False) and _w_head is not None and _w_head.is_meta:
            modelo_causal.tie_weights()
        modelo_causal.eval()
        modelo = modelo_causal.model  # Qwen3Model interno -- da output_hidden_states, sin lm_head
        sin_cargar = [n for n, p in modelo.named_parameters() if p.is_meta]
        if sin_cargar:
            raise RuntimeError(f"El .xeiron no cubre {len(sin_cargar)} pesos del text-encoder: {sin_cargar[:5]}")

        elapsed = time.perf_counter() - t0
        vram_txt = f" | VRAM: {torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB" if device == "cuda" else ""
        node_status(unique_id, f"[OK] [XEIRON CLIP LOADER] Montado en {device.upper()} en {elapsed:.1f}s{vram_txt}")

        bundle = {"tokenizer": tokenizer, "model": modelo, "device": device, "arch": arch,
                  "xeiron_name": Path(xeiron_model).name}
        modelo = modelo_causal = None
        def _soltar(b=bundle):
            b["model"] = None
        gestor_vram.registrar(_clave, gestor_vram.medir_bytes(_alloc0), _soltar)
        return (bundle,)


class XeironCLIPTextEncode:
    """Codifica un prompt con un text-encoder XEIRON (.xeiron). Devuelve
    CONDITIONING en el formato estándar de ComfyUI -- conecta directamente a
    `positive`/`negative` de `XeironSampler` (una instancia por prompt, igual
    que CLIPTextEncode nativo)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("XEIRON_CLIP",),
                "text": ("STRING", {"default": "", "multiline": True}),
                "max_sequence_length": ("INT", {"default": 512, "min": 8, "max": 2048}),
            },
            "optional": {
                "save_pt": ("BOOLEAN", {"default": False,
                                         "tooltip": "Guarda el embedding en disco con el mismo formato que "
                                                    "precompute_embeddings.py ({'prompt_embeds': tensor [seq,dim] "
                                                    "sin padding, 'prompt': texto}) -- reutilizable por "
                                                    "batch_tribunal.py y demás herramientas de producción."}),
                "pt_path": ("STRING", {"default": "", "multiline": False,
                                        "tooltip": "Ruta del .pt a guardar. Vacío = auto: "
                                                   "models-work/embeddings-comfyui/prompt_<slug>_embeds.pt "
                                                   "(mismo slugificador que precompute_embeddings.py)."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode"
    CATEGORY = "Xeiron/CLIP"

    def _encode_krea2(self, clip, text, max_sequence_length, unique_id):
        """Receta de Krea2Pipeline.get_text_hidden_states (diffusers 0.39): plantilla
        Qwen-Image, 12 capas apiladas, se descartan los 34 tokens del prefijo de sistema.
        Solo tokens reales (sin padding): equivale a la receta con padding en medio +
        posiciones que lo saltan, porque el padding queda enmascarado y las posiciones
        de los tokens reales son contiguas. Salida (1, seq, 12*dim), como el
        CLIPTextEncode nativo de Krea2; XeironSampler la desempaqueta."""
        import time
        t0 = time.perf_counter()
        tokenizer = clip["tokenizer"]
        modelo = clip["model"]
        if modelo is None:
            raise RuntimeError("El text-encoder se liberó de la GPU para dejar sitio a otro modelo. Vuelve a ejecutar: el cargador se reejecutará solo.")

        prompt_ids = tokenizer(
            _KREA2_PREFIX + text, truncation=True,
            max_length=max_sequence_length + _KREA2_START_IDX - _KREA2_NUM_SUFFIX, return_tensors="pt",
        ).input_ids
        suffix_ids = tokenizer(_KREA2_SUFFIX, return_tensors="pt").input_ids
        input_ids = torch.cat([prompt_ids, suffix_ids], dim=1).to(modelo.device)
        n = input_ids.shape[1]
        position_ids = torch.arange(n, device=modelo.device).unsqueeze(0)

        with torch.no_grad():
            out = modelo(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                position_ids=position_ids,
                output_hidden_states=True,
            )
        hidden = torch.stack([out.hidden_states[i] for i in _KREA2_LAYERS], dim=2)[:, _KREA2_START_IDX:]
        hidden = hidden.reshape(hidden.shape[0], hidden.shape[1], -1).float().cpu()

        node_status(unique_id, f"[OK] [XEIRON CLIP ENCODE krea2] {hidden.shape[1]} tokens en {time.perf_counter() - t0:.2f}s")
        return ([[hidden, {"pooled_output": None}]],)

    def encode(self, clip, text, max_sequence_length=512, save_pt=False, pt_path="", unique_id=None):
        arch = clip.get("arch", "z_image")
        if arch == "krea2":
            return self._encode_krea2(clip, text, max_sequence_length, unique_id)
        if arch != "z_image":
            raise NotImplementedError(
                f"XeironCLIPTextEncode: arch={arch!r} (fijada en XeironCLIPLoader) no está implementada. "
                "La receta real de Krea2/MiniMax-H3 (pipeline_krea2.py::get_text_hidden_states) usa "
                "plantilla con padding en medio de la secuencia, varias capas del encoder apiladas y "
                "posiciones RoPE que saltan el padding -- no portada aquí para no arriesgar una "
                "degradación silenciosa de la imagen. Usa CLIPLoaderGGUF+CLIPTextEncode nativos para esos modelos."
            )

        import time
        t0 = time.perf_counter()
        tokenizer = clip["tokenizer"]
        modelo = clip["model"]
        if modelo is None:
            raise RuntimeError("El text-encoder se liberó de la GPU para dejar sitio a otro modelo. Vuelve a ejecutar: el cargador se reejecutará solo.")
        device = clip["device"]

        # Receta exacta de ZImagePipeline._encode_prompt (diffusers): plantilla de
        # chat de un solo turno, tokenizado a longitud fija, capa hidden_states[-2]
        # (equivalente a layer_idx=-2 de comfy.text_encoders.z_image.Qwen3_4BModel).
        messages = [{"role": "user", "content": text}]
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        inputs = tokenizer(
            input_text, padding="max_length", max_length=max_sequence_length,
            truncation=True, return_tensors="pt",
        ).to(modelo.device)

        with torch.no_grad():
            out = modelo(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                output_hidden_states=True,
            )
        hidden = out.hidden_states[-2].float()
        # Poner a cero las posiciones de padding: el sampler (forward_directo.py) detecta el padding por
        # magnitud (pe.abs().sum(-1) > 1e-5), igual que hace ComfyUI internamente
        # con enable_attention_masks=True -- si se dejara la embedding real del
        # token de relleno, el sampler creería que todo el prompt es "válido" hasta el
        # final de max_sequence_length.
        mask = inputs.attention_mask.unsqueeze(-1).to(hidden.dtype)
        hidden = (hidden * mask).cpu()

        pt_saved = ""
        if save_pt:
            # Mismo formato que precompute_embeddings.py (ver batch_tribunal.py:
            # p_data["prompt_embeds"]) -- sin padding, [seq_real, dim], sin dim de
            # batch, para que un .pt guardado aquí sea intercambiable con los que
            # ya genera esa herramienta.
            real_len = int(inputs.attention_mask[0].sum().item())
            unpadded = hidden[0, :real_len].clone()
            out_path = Path(pt_path) if pt_path else DEFAULT_PT_DIR / f"prompt_{_generate_slug(text)}_embeds.pt"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"prompt_embeds": unpadded, "prompt": text}, out_path)
            pt_saved = f" | .pt: {out_path}"

        elapsed = time.perf_counter() - t0
        n_real = int(inputs.attention_mask[0].sum().item())
        node_status(unique_id, f"[OK] [XEIRON CLIP ENCODE] {n_real}/{max_sequence_length} tokens reales en {elapsed:.2f}s{pt_saved}")

        return ([[hidden, {"pooled_output": None}]],)


NODE_CLASS_MAPPINGS = {
    "XeironCLIPLoader": XeironCLIPLoader,
    "XeironCLIPTextEncode": XeironCLIPTextEncode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "XeironCLIPLoader": "XEIRON CLIP Loader (XEIRON text-encoder)",
    "XeironCLIPTextEncode": "XEIRON CLIP Text Encode",
}
