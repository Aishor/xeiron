# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
generate_qwen_xeiron.py
===============================================================================
XEIRON: Motor de Inferencia Nativo XEIRON (.xeiron) para modelos Qwen3.5-family
===============================================================================
Carga un modelo forjado en formato binario .xeiron (CEQ v11, Sintesis Bajo
Demanda) y ejecuta inferencia interactiva o benchmarks.

Nota de compatibilidad: este script cargaba antes tensores con quant_fmt
"xeiron_ceq_v9"/"xeiron_field" (formato CEQ v9.5), que el XeironReader actual
ya no soporta -- solo entiende {"ceq_v11", "passthrough"} (ver nucleo/common/
reader.py). Se reescribio para inyectar via dequantizer.cargar_modelo(), el
mismo mecanismo generico (arquitectura-agnostico) que usan los pipelines de
Z-Image-Turbo y Krea-2-Turbo: sustituye cada nn.Linear cuantizado por un
LinearCEQ11 que sintetiza el peso bajo demanda, sin materializar nunca el
tensor denso completo salvo en el camino general torch (multi-etapa).
"""
from __future__ import annotations

import json
import os
import sys
import time
import argparse
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    import transformers
    from transformers import (
        AutoConfig,
        AutoTokenizer,
        AutoModelForCausalLM,
        TextStreamer,
    )
except ImportError:
    raise ImportError(
        "Se requiere la librería 'transformers'. Instala las dependencias con: pip install transformers accelerate"
    )

try:
    from nucleo.common.reader import XeironReader
except ImportError:
    from nucleo.transformer.reader import XeironReader

try:
    from nucleo.transformer.Code_Triton.dequantizer import cargar_modelo as _cargar_modelo_ceq11
except ImportError:
    from nucleo.transformer.Code_Triton.dequantizer import cargar_modelo as _cargar_modelo_ceq11


BENCHMARK_PROMPTS = [
    "Explica brevemente qué es la entropía en termodinámica e información.",
    "¿Cuáles son los tres principios fundamentales de la robótica según Isaac Asimov?",
    "Escribe una función en Python para calcular el n-ésimo número de Fibonacci de forma eficiente.",
    "Si tengo 3 manzanas y compro 4 más, pero me como 2 y le regalo 1 a un amigo, ¿cuántas manzanas me quedan?",
    "Resume la teoría de la relatividad general de Einstein en 3 frases concisas.",
    "Traduce al inglés: 'La forja alquímica transmuta el conocimiento en campos armónicos de alta fidelidad.'",
    "¿Cuál es la diferencia principal entre un microprocesador y un microcontrolador?",
    "Resuelve paso a paso: Si 2x + 5 = 17, ¿cuánto vale x?",
    "Explica el concepto de ortogonalidad en álgebra lineal y da un ejemplo geométrico en 2D.",
    "Escribe un breve poema de 4 versos sobre una supernova en el cosmos."
]


class OutputLogger:
    """Duplica la salida estándar a consola y archivo de log si está configurado."""
    def __init__(self, log_path: str | None = None):
        self.terminal = sys.stdout
        self.log_file = None
        if log_path:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            self.log_file = open(log_path, "a", encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        if self.log_file:
            self.log_file.write(message)
        self.flush()

    def flush(self):
        self.terminal.flush()
        if self.log_file:
            self.log_file.flush()

    def close(self):
        if self.log_file:
            self.log_file.close()


def _ids_fin(tokenizer):
    """Tokens de fin de generacion: el eos del tokenizer, los fines de turno conocidos (`<|im_end|>` de Qwen, `<turn|>` de Gemma 4) y los `eos_token_id`
    del generation_config.json del modelo (en Gemma 4: 1, 106 y 50). Sin esto un checkpoint sin generation_config.json (p. ej. Qwen3.5-4B) o un modelo cuyo
    turno no cierra con su eos (Gemma) no se detiene al terminar de responder."""
    ids = {tokenizer.eos_token_id}
    for nombre in ("<|im_end|>", "<turn|>"):
        i = tokenizer.convert_tokens_to_ids(nombre)
        if isinstance(i, int) and i >= 0 and i != tokenizer.unk_token_id:
            ids.add(i)
    ruta = getattr(tokenizer, "name_or_path", "") or ""
    try:
        gc = json.loads((Path(ruta) / "generation_config.json").read_text(encoding="utf-8"))
        e = gc.get("eos_token_id", [])
        ids.update([e] if isinstance(e, int) else e)
    except (OSError, ValueError):
        pass
    return sorted(i for i in ids if i is not None)


def cargar_modelo_xeiron(xeiron_path: str, base_model_path: str, device: str = "auto", stream_layers: bool = False):
    """
    Carga el esqueleto de Qwen3.5 e inyecta los tensores reconstruidos desde .xeiron.

    stream_layers: si True, las capas CEQ v11 no quedan residentes en VRAM de
    forma permanente -- cada una se copia a VRAM justo antes de su propio
    forward y se libera despues (ver dequantizer._instalar_streaming_vram).
    Necesario cuando el .xeiron completo (todas las capas residentes a la vez,
    el modo por defecto) no cabe en la VRAM disponible; a cambio, cada paso
    de inferencia es mas lento (trafico PCIe extra por capa).
    """
    path_obj = Path(xeiron_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Archivo XEIRON no encontrado: {xeiron_path}")

    print(f"[*] Abriendo contenedor binario XEIRON: {xeiron_path}")
    reader = XeironReader(xeiron_path, verify_sha256=True)
    total_tensores = len(reader._entries)
    print(f"    - Tensores indexados : {total_tensores}")
    print(f"    - Sello SHA-256      : {reader.fingerprint()[:16]}... (VÁLIDO)")

    # Comprobar si el archivo .xeiron tiene los archivos de configuración integrados en el TOC
    config_dict = reader._toc.get("arch", {}).get("custom", {}).get("config_files")
    if config_dict:
        print("[*] Detectados archivos de configuración integrados dentro del contenedor .xeiron.")
        nombre_modelo = path_obj.stem
        temp_dir = _ROOT / "models-work" / f"xeiron_runtime_{nombre_modelo}"
        temp_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in config_dict.items():
            fpath = temp_dir / fname
            if isinstance(content, str):
                with open(fpath, "w", encoding="utf-8") as out_f:
                    out_f.write(content)
            else:
                with open(fpath, "wb") as out_f:
                    out_f.write(content)
        base_model_path = str(temp_dir)
        print(f"    - Entorno de ejecución temporal inicializado en: {base_model_path}")

    print(f"[*] Cargando tokenizer desde: {base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        trust_remote_code=True,
        use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[*] Instanciando esqueleto arquitectural del modelo...")
    config = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)

    loaders = [AutoModelForCausalLM]
    for loader_name in ["AutoModelForImageTextToText", "AutoModelForMultimodalLM", "AutoModelForVision2Seq", "AutoModel"]:
        if hasattr(transformers, loader_name):
            loaders.append(getattr(transformers, loader_name))

    modelo = None
    errores = []
    for loader in loaders:
        try:
            # Esqueleto sobre 'meta': sin memoria real. Imprescindible para
            # modelos grandes (decenas de GB en denso) que no caben materializados
            # de una vez en RAM/VRAM -- cargar_modelo() (dequantizer.py) sustituye
            # las capas grandes por LinearCEQ11 directamente sobre este esqueleto
            # meta (no necesita datos reales) y solo materializa, al final y uno a
            # uno, los tensores passthrough que sobreviven (normas, embeddings).
            #
            # IMPORTANTE: se usa accelerate.init_empty_weights() (include_buffers=
            # False por defecto) y NO un `with torch.device("meta"):` crudo. Este
            # ultimo pone en meta TAMBIEN los buffers no persistentes calculados en
            # __init__ (ej. Qwen3_5TextRotaryEmbedding.inv_freq, que nunca se guarda
            # en el checkpoint/.xeiron por diseño de HF) -- esos buffers no aparecen
            # en el .xeiron (no son "passthrough", son puramente derivados de la
            # config) asi que cargar_modelo() jamas los materializa, y la primera
            # llamada a generate() revienta con "Cannot copy out of meta tensor; no
            # data!" en rotary_emb. init_empty_weights(include_buffers=False) deja
            # los parametros (pesos) en meta pero calcula los buffers de verdad
            # sobre CPU en el momento de construir el esqueleto, igual que hace HF
            # internamente en from_pretrained.
            from accelerate import init_empty_weights
            with init_empty_weights():
                modelo = loader.from_config(
                    config,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True
                )
            print(f"[OK] Esqueleto arquitectural instanciado sobre 'meta' (sin memoria real) desde config ({loader.__name__}).")
            break
        except Exception as e_cfg:
            # Probar ANTES from_config con las demas clases: con Muse-Glimmer AutoModelForCausalLM falla y el
            # from_pretrained de esa clase leia el denso de 55 GB (varios minutos) para nada (2026-12-20).
            errores.append(f"{loader.__name__} (from_config: {e_cfg})")
    if modelo is None:
        for loader in loaders:
            try:
                # Ultimo recurso si from_config falla bajo 'meta' con TODAS las clases: esto SI materializa el
                # modelo denso completo desde disco. Para modelos grandes puede agotar la RAM antes de inyectar CEQ v11.
                print("[!] from_config bajo 'meta' fallo; probando from_pretrained "
                      "(esto materializa el modelo denso completo -- puede agotar RAM en modelos grandes).")
                modelo = loader.from_pretrained(
                    base_model_path,
                    torch_dtype=torch.bfloat16,
                    device_map="cpu",
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )
                print(f"[OK] Esqueleto cargado vía from_pretrained ({loader.__name__}).")
                break
            except Exception as e_pre:
                errores.append(f"{loader.__name__} (from_pretrained: {e_pre})")

    if modelo is None:
        raise RuntimeError(f"No se pudo instanciar el modelo Qwen3.5. Detalles:\n" + "\n".join(errores))

    tiene_vision_xeiron = any(k.startswith("model.vision_tower.") for k in reader.keys())
    reader.close()  # cargar_modelo() vuelve a abrir el reader internamente

    # Muse-Glimmer solo texto: evita que _materializar_solo_meta() reserve ~3,85 GB vacios para la torre de vision excluida.
    if str(getattr(config, "model_type", "")) == "muse_glimmer" and not tiene_vision_xeiron and hasattr(modelo, "model"):
        modelo.model.vision_tower = None
        modelo.model.vision_adapter = None
        modelo.model.vision_projection = None
        print("[OK] Muse-Glimmer solo texto: modulos de vision vacios liberados antes de cargar.")

    target_device = "cuda" if (device == "auto" and torch.cuda.is_available()) or device == "cuda" else "cpu"
    if stream_layers:
        print(f"[*] Inyectando tensores XEIRON CEQ v11 (streaming por capa) en {target_device.upper()}...")
    else:
        print(f"[*] Inyectando tensores XEIRON CEQ v11 (Sintesis Bajo Demanda) en {target_device.upper()}...")
    t0_inj = time.perf_counter()
    # embed_en_cpu: la tabla de embeddings (2,5 GB en el 27B) se carga directa en CPU en vez de subir a la GPU y bajar
    # despues (pico de carga -2,5 GB). Opt-out XEIRON_EMBED_GPU=1.
    _cargar_modelo_ceq11(modelo, xeiron_path, device=target_device, verify_sha=True, stream_layers=stream_layers,
                         embed_en_cpu=os.environ.get("XEIRON_EMBED_GPU", "0") != "1")
    elapsed_inj = time.perf_counter() - t0_inj
    print(f"[OK] Inyeccion completada en {elapsed_inj:.2f}s.")

    # tie_weights() para modelos con tie_word_embeddings=true (p.ej. Qwen3-4B:
    # lm_head es una vista de embed_tokens, el .xeiron no lo guarda) ya lo aplica
    # _cargar_modelo_ceq11 (dequantizer.py::cargar_modelo) de forma generica --
    # ver memoria xeiron_meta_skeleton_generic_bugs. Verificado aqui igualmente
    # por si acaso, ya que esa memoria ya estuvo equivocada una vez sobre esto.
    if getattr(modelo.config, "tie_word_embeddings", False) and not getattr(modelo, "_lm_head_xeiron", False) and modelo.lm_head.weight.is_meta:
        raise RuntimeError("lm_head sigue en 'meta' tras cargar_modelo() -- tie_weights() generico no se aplico.")

    # Buffers derivados de la config (rotary_emb.inv_freq) nacen en CPU con init_empty_weights y nadie
    # los mueve: costaban una copia CPU->GPU sincrona por token e impedian capturar CUDA Graphs.
    if target_device != "cpu":
        for mod in modelo.modules():
            for nombre, buf in list(mod._buffers.items()):
                if buf is not None and buf.device.type == "cpu":
                    mod._buffers[nombre] = buf.to(target_device)

    modelo.eval()
    modelo.requires_grad_(False)
    if str(getattr(modelo.config, "model_type", "")).startswith("gemma4") and target_device != "cpu":
        from nucleo.transformer.Code_Triton.gemma_fusion import instalar     # kernels elementwise fusionados (opt-out XEIRON_SIN_FUSION=1)
        if instalar():
            print("[OK] Fusion de kernels de Gemma 4 instalada.")
    if (str(getattr(modelo.config, "model_type", "")).startswith("qwen3_5") and target_device != "cpu"
            and os.environ.get("XEIRON_FUSION_Q35", "1") == "1"):
        # Qwen3.5/3.8 (27B): normas, MLP, paso GDN y atencion de decode fusionados (nucleo/transformer/fusion_qwen3_5.py).
        # Por defecto desde 2026-11-27 (tribunal vigilado: +40..85 % en decode, PPL +0.0003 nats). Opt-out XEIRON_FUSION_Q35=0.
        from nucleo.transformer import fusion_qwen3_5
        if fusion_qwen3_5.activar(modelo):
            print("[OK] Fusion de kernels de Qwen3.5 instalada.")
    if (str(getattr(modelo.config, "model_type", "")).startswith("qwen3_5") and target_device != "cpu"
            and "XEIRON_GEMM_INT8" not in os.environ):
        # Prefill (pasadas de >16 tokens) con el GEMM int8 de tensor cores (Code_Triton/gemm_xeiron.py) en vez de reconstruir W en bf16
        # (80 % del prefill: dequant + GEMM bf16). Validado en el 27B: PPL +0,13 % (2026-10-21), servidor por defecto desde 2026-10-25.
        # El decode (1 token) y la verificacion MTP (3-4 tokens) siguen en el GEMV. Opt-out XEIRON_GEMM_INT8=0.
        from nucleo.transformer.Code_Triton import dequantizer as _dq
        _dq._GEMM_INT8 = True
        print("[OK] GEMM int8 en el prefill activado.")
    if str(getattr(modelo.config, "model_type", "")) == "qwen3" and target_device != "cpu" and not os.environ.get("XEIRON_SIN_FUSION"):
        # Qwen3 denso (4B...): norma/RoPE/SwiGLU fusionados + atencion de decodificacion split-KV (nucleo/transformer/fusion_qwen3_te.py).
        # Medido con Qwen3-4B-A4-L (5070 Ti, CUDA Graph): decodificacion 43 -> 161 tok/s. Opt-out: XEIRON_SIN_FUSION=1 (o XEIRON_FUSION_LLM=0).
        from nucleo.transformer import fusion_qwen3_te
        if fusion_qwen3_te.activar():
            print("[OK] Fusion de kernels de Qwen3 instalada.")
        if "XEIRON_GEMM_INT8" not in os.environ:
            # GEMM int8 en el prefill SOLO con >= 1024 tokens (medido, Qwen3-4B-A4-L: prefill de 8192 -32 %, PPL +0,009; con 512 en eager sale mas lento).
            from nucleo.transformer.Code_Triton import dequantizer as _DQ
            _DQ._GEMM_INT8 = True
            _DQ._GEMM_INT8_MIN_T = int(os.environ.get("XEIRON_GEMM_INT8_MIN_T", "1024"))
            print(f"[OK] GEMM int8 automatico (>= {_DQ._GEMM_INT8_MIN_T} tokens).")
    if str(getattr(modelo.config, "model_type", "")) == "muse_glimmer" and target_device != "cpu":
        from nucleo.transformer import fusion_muse_glimmer
        if fusion_muse_glimmer.instalar():
            print("[OK] Fusion de kernels de Muse-Glimmer instalada.")
        if os.environ.get("XEIRON_UNIFICAR_ESCALAS", "1") == "1":
            # Escalas de q/k/v/gate y gate/up en un solo tensor por grupo: gemm_xeiron_cat ya no las copia (~250 MiB menos en el 30B).
            from nucleo.transformer.Code_Triton import gemm_xeiron as _GK
            n_u = 0
            for _m in modelo.modules():
                _cls = type(_m).__name__
                if _cls == "MuseGlimmerTextMLP":
                    n_u += _GK.unificar_escalas((_m.gate_proj, _m.up_proj))
                elif _cls == "MuseGlimmerTextAttention":
                    n_u += _GK.unificar_escalas((_m.q_proj, _m.k_proj, _m.v_proj, _m.gate_proj))
            print(f"[OK] Escalas unificadas en {n_u} grupos de proyecciones.")
        if os.environ.get("XEIRON_UNIR_FILAS", "1") == "1":
            # ANTES de activar los segmentos ampliables: con los pesos en ellos y la VRAM casi llena (borrador + 32K), Windows pasaba parte de la
            # cache KV a la RAM y el prefill bajaba de 1130 a 660 tok/s (medido 2026-12-26).
            # Pesos de q/k/v y de gate/up seguidos en memoria: en el decode cada grupo es UN lanzamiento (156 menos por token en el 30B).
            from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import unir_filas
            n_f = 0
            for _m in modelo.modules():
                _cls = type(_m).__name__
                if _cls == "MuseGlimmerTextMLP":
                    n_f += unir_filas((_m.gate_proj, _m.up_proj))
                elif _cls == "MuseGlimmerTextAttention":
                    n_f += unir_filas((_m.q_proj, _m.k_proj, _m.v_proj))
                else:
                    continue
                torch.cuda.empty_cache()                # devuelve los tensores sueltos: sin esto el hueco de cada grupo se acumularia
            print(f"[OK] Filas unidas en {n_f} grupos de proyecciones.")
        if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ and os.environ.get("XEIRON_EXPANDABLE", "1") == "1":
            # Segmentos ampliables para lo que se asigne a partir de aqui (cache KV, prefill): sin ellos el A4-S con trozo 2048
            # se quedaba sin VRAM por ~300 MiB reservados e inservibles (fragmentacion; medido 2026-12-20). XEIRON_EXPANDABLE=0 lo apaga.
            try:
                torch.cuda.memory._set_allocator_settings("expandable_segments:True")
                print("[OK] Asignador CUDA con segmentos ampliables.")
            except Exception as _e:
                print(f"[!] No se pudo activar expandable_segments: {_e}")
        if "XEIRON_GEMM_INT8" not in os.environ:
            from nucleo.transformer.Code_Triton import dequantizer as _DQ
            _DQ._GEMM_INT8 = True
            _DQ._GEMM_INT8_MIN_T = int(os.environ.get("XEIRON_GEMM_INT8_MIN_T", "128"))
            print(f"[OK] GEMM int8 automatico para Muse-Glimmer (>= {_DQ._GEMM_INT8_MIN_T} tokens).")
    if target_device != "cpu":
        from nucleo.transformer.Code_Cpp.gemv_int8_dispatch import registrar_capas
        registrar_capas(modelo.modules())       # con ellas se mide, la primera vez en cada tarjeta, el reparto del GEMV
    return tokenizer, modelo


# Variantes de decodificacion elegibles: normal (--graph), --mtp, --kv4 (cache KV de atencion completa a 4 bits) y
# sus combinaciones. --ctx = tamano total del contexto (prompt + generacion) para el que se reserva la cache.
CONFIG_DEC = {"kv4": False, "ctx": None, "mtp_k": "2", "mtp_ks": None, "mtp_bits": None}


# Nombres segun NOMENCLATURA_XEIRON.md (bpw real: 4,25 / 6,25 / 8,25 -> A4-S / A6-S / A8-S); bf16 no es una variante XEIRON
NOMBRES_MTP = {"bf16": "Qwen3.8-27B-MTP-bf16.xeiron"}


def tiene_mtp_integrada(xeiron_path: str) -> bool:
    from nucleo.common.reader import XeironReader
    if not xeiron_path or not Path(xeiron_path).is_file():
        return False
    r = XeironReader(str(xeiron_path))
    try:
        return any(k.startswith("mtp.") for k in r.keys())
    finally:
        r.close()


def resolver_ruta_mtp(base_model_path: str, formato: str = None, xeiron_modelo: str = None) -> str:
    """Ruta de la MTP. Sin formato explicito y con un .xeiron de modelo que la lleva integrada (integrar_mtp_xeiron.py),
    es ese mismo fichero. Con formato (bf16 | 8 | 6 | 4) o sin MTP integrada, usa los .xeiron sueltos de
    forjar_mtp_xeiron.py (models-export/<modelo>/mtp/); bf16 (por defecto) cae al safetensors si aun no se forjo."""
    if not formato and tiene_mtp_integrada(xeiron_modelo):
        print("[OK] MTP integrada en el .xeiron del modelo.")
        return str(xeiron_modelo)
    asistente = Path(str(base_model_path).rstrip("/\\") + "-assistant")
    if asistente.is_dir() and (asistente / "config.json").exists():      # Gemma 4: el borrador MTP es un modelo -assistant aparte (directorio)
        return str(asistente)
    f = str(formato or "bf16").lower()
    f = "bf16" if f in ("", "bf16", "16") else f.removesuffix("b")
    xeiron = _ROOT / "models-export" / "qwen3.8_27b" / "mtp" / NOMBRES_MTP.get(f, f"Qwen3.8-27B-MTP-A{f}-S.xeiron")
    if xeiron.exists():
        return str(xeiron)
    if f == "bf16":
        return str(Path(base_model_path) / "mtp" / "mtp_head.safetensors")
    raise FileNotFoundError(f"Falta {xeiron}. Forjala con scripts-transformer\\Qwen3.8-27B\\convert\\forge_mtp.bat")


def _k_y_ks():
    """K por defecto (0..3 o 'auto') y K capturados. 'auto' (EXPERIMENTAL) captura 2 y 3 salvo que --mtp-ks diga otra cosa:
    con 1,2,3 los estados intermedios de GDN por K agotan la VRAM a ~100K."""
    k = str(CONFIG_DEC["mtp_k"])
    k_def = "auto" if k == "auto" else int(k)
    if CONFIG_DEC["mtp_ks"]:
        ks = tuple(int(x) for x in str(CONFIG_DEC["mtp_ks"]).split(","))
    else:
        ks = (2, 3) if k_def == "auto" else (k_def,)
    if k_def != "auto":
        ks = tuple(sorted(set(ks) | {k_def}))
    return k_def, ks


def crear_decodificador(modelo, max_len: int, ruta_mtp: str = None):
    """DecodificadorGrafo (1 token por paso) o, si ruta_mtp, DecodificadorMTP (especulativo con la capa MTP
    del propio modelo, 2 borradores por ciclo; solo greedy)."""
    kv4 = CONFIG_DEC["kv4"]
    if CONFIG_DEC["ctx"]:
        max_len = CONFIG_DEC["ctx"]
    if kv4 and max_len > 100_000:
        print(f"[AVISO] --ctx {max_len} > 100000: en una GPU de 16 GB el prefill agota la VRAM y se vuelve inutilizable "
              f"(medido: 128K tokens = 77 min de prefill). Techo practico ~100K.")
    if ruta_mtp and Path(ruta_mtp).is_dir():
        # Gemma 4 (borrador -assistant): atencion cruzada a la KV del modelo grande; K fijo (por defecto 3; el kernel GEMV rapido llega a T=4)
        from nucleo.transformer.tools.decode_espec_gemma import DecodificadorEspecGemma
        k_def, _ = _k_y_ks()
        bits = {None: 4, "4": 4, "5": 5, "6": 6, "8": 6, "bf16": 0}[CONFIG_DEC["mtp_bits"]]
        return DecodificadorEspecGemma(modelo, ruta_mtp, max_len=max_len, n_borradores=(3 if k_def in ("auto", 2) else k_def), bits_borrador=bits)
    if ruta_mtp:
        try:
            from nucleo.transformer.tools.decode_mtp import DecodificadorMTP
        except ImportError:
            from decode_mtp import DecodificadorMTP
        k_def, ks = _k_y_ks()
        if k_def == "auto":
            print("[AVISO] --mtp-k auto es EXPERIMENTAL: sus cifras no estan validadas con medicion limpia. "
                  "Por defecto usa K=2 fijo.")
            if max_len > 64_000 or len(ks) > 2:
                print(f"[AVISO] auto con --ctx {max_len} y K capturados {ks}: cada K guarda estados GDN propios; a ~100K "
                      f"con (1,2,3) el prefill pasa de 2.5 min a 34-56 min por desborde de VRAM. Usa K fijo o ctx <= 64K.")
        dec =DecodificadorMTP(modelo, ruta_mtp, max_len=max_len, kv4=kv4, n_borradores=(2 if k_def == 'auto' else k_def), ks=ks)
        if k_def == 'auto':
            dec.set_borradores('auto')
        return dec
    try:
        from nucleo.transformer.tools.decode_grafo_cuda import DecodificadorGrafo
    except ImportError:
        from decode_grafo_cuda import DecodificadorGrafo
    return DecodificadorGrafo(modelo, max_len=max_len, kv4=kv4)


def ejecutar_benchmark(tokenizer, modelo, xeiron_name: str, max_tokens: int, temperature: float, top_p: float, top_k: int, prompts: list = None, resultados_json: str = None, enable_thinking: bool = True, usar_grafo: bool = False, ruta_mtp: str = None):
    """Ejecuta una batería de 10 preguntas de prueba sobre el modelo XEIRON.

    usar_grafo: decodifica con DecodificadorGrafo (CUDA Graph) en vez de generate() de HF --
    mismo texto (greedy/muestreo idénticos, ver validacion en llm_decode_velocidad_diagnostico.md),
    mucho más rápido en CPUs lentas. El PRIMER prompt paga el coste de captura del grafo (~1-2s
    extra, se reporta en su tiempo); los siguientes no.
    """
    prompts_to_use = prompts if prompts else BENCHMARK_PROMPTS
    print("\n" + "=" * 80)
    print(f"     BENCHMARK FORENSE DE COHERENCIA XEIRON (.XEIRON) - [{xeiron_name}]")
    print(f"     max_tokens={max_tokens}  temperature={temperature}  top_p={top_p}  top_k={top_k}  grafo={usar_grafo}")
    print("=" * 80)

    dec = None
    if usar_grafo or ruta_mtp:
        dec = crear_decodificador(modelo, max(4096, max_tokens + 512), ruta_mtp)

    stats = []
    t_inicio_total = time.perf_counter()

    for idx, prompt in enumerate(prompts_to_use, 1):
        print(f"\n[Pregunta {idx:02d}/10]: {prompt}")
        print("-" * 80)

        messages = [
            {"role": "system", "content": "Eres un asistente de inteligencia artificial útil, preciso y conciso."},
            {"role": "user", "content": prompt}
        ]

        if hasattr(tokenizer, "apply_chat_template"):
            if str(getattr(modelo.config, "model_type", "")) == "muse_glimmer":
                kw_tpl = {"reasoning_effort": "low"} if not enable_thinking else {}
                input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw_tpl)
            else:
                input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                              enable_thinking=enable_thinking)
        else:
            input_text = f"<|im_start|>system\nEres un asistente útil.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

        inputs = tokenizer(input_text, return_tensors="pt").to(modelo.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            if dec is not None:
                new_tokens = dec.generar(inputs.input_ids, max_tokens, eos_token_id=_ids_fin(tokenizer),
                                         temperature=temperature, top_p=top_p, top_k=top_k)
            else:
                outputs = modelo.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature if temperature > 0 else None,
                    top_p=top_p if temperature > 0 else None,
                    top_k=top_k if temperature > 0 else None,
                    do_sample=(temperature > 0),
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=_ids_fin(tokenizer),
                )
                new_tokens = outputs[0][inputs.input_ids.shape[1]:]
        elapsed = time.perf_counter() - t0

        num_generated = len(new_tokens)
        tps = num_generated / max(elapsed, 0.001)

        respuesta = tokenizer.decode(new_tokens.tolist() if dec is not None else new_tokens, skip_special_tokens=True).strip()
        print(respuesta)
        print(f"\n[{num_generated} tokens generados en {elapsed:.2f}s | {tps:.1f} tokens/segundo | prompt={inputs.input_ids.shape[1]} tokens]")
        print("=" * 80)

        stats.append({
            "idx": idx, "prompt": prompt, "prompt_tokens": int(inputs.input_ids.shape[1]),
            "tokens_generados": num_generated, "tiempo_s": elapsed, "tokens_por_seg": tps,
            "respuesta": respuesta,
        })

    elapsed_total = time.perf_counter() - t_inicio_total
    total_tokens = sum(s["tokens_generados"] for s in stats)
    tiempos = [s["tiempo_s"] for s in stats]
    tps_lista = [s["tokens_por_seg"] for s in stats]
    tps_medio = sum(tps_lista) / len(tps_lista) if tps_lista else 0.0
    tps_agregado = total_tokens / max(elapsed_total, 0.001)
    vram_pico_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else None

    print("\n" + "=" * 80)
    print(f"     RESUMEN DEL BENCHMARK - [{xeiron_name}]")
    print("=" * 80)
    print(f"  {'#':>3} | {'tokens_prompt':>13} | {'tokens_gen':>10} | {'tiempo(s)':>9} | {'tok/s':>7}")
    print("  " + "-" * 56)
    for s in stats:
        print(f"  {s['idx']:>3} | {s['prompt_tokens']:>13} | {s['tokens_generados']:>10} | {s['tiempo_s']:>9.2f} | {s['tokens_por_seg']:>7.1f}")
    print("  " + "-" * 56)
    print(f"  Preguntas          : {len(stats)}")
    print(f"  Tiempo total       : {elapsed_total:.2f} s")
    print(f"  Tokens generados   : {total_tokens}")
    print(f"  Tok/s medio (por pregunta, promedio simple) : {tps_medio:.2f}")
    print(f"  Tok/s agregado (tokens totales / tiempo total) : {tps_agregado:.2f}")
    print(f"  Tiempo min/max por pregunta : {min(tiempos):.2f}s / {max(tiempos):.2f}s")
    if vram_pico_gb is not None:
        print(f"  VRAM pico (desde antes de cargar el modelo) : {vram_pico_gb:.3f} GB")
    print("=" * 80)

    if resultados_json:
        import json as _json
        out_path = Path(resultados_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            _json.dump({
                "xeiron": xeiron_name, "max_tokens": max_tokens, "temperature": temperature,
                "top_p": top_p, "top_k": top_k,
                "resumen": {
                    "preguntas": len(stats), "tiempo_total_s": elapsed_total,
                    "tokens_generados_total": total_tokens, "tok_s_medio": tps_medio,
                    "tok_s_agregado": tps_agregado, "vram_pico_gb": vram_pico_gb,
                },
                "preguntas": stats,
            }, f, indent=2, ensure_ascii=False)
        print(f"  [OK] Resultados guardados en: {out_path}")


def modo_interactivo(tokenizer, modelo, xeiron_name: str, max_tokens: int, temperature: float, top_p: float, top_k: int):
    """Inicia una sesión de chat interactiva token a token en streaming sobre el modelo XEIRON."""
    print("\n" + "=" * 80)
    print(f"   XEIRON: CHAT INTERACTIVO XEIRON (.XEIRON) - [{xeiron_name}]")
    print("   Comandos: 'salir', 'exit', 'limpiar' (para nuevo contexto)")
    print("=" * 80 + "\n")

    history = [
        {"role": "system", "content": "Eres un asistente de inteligencia artificial inteligente, amable y conciso."}
    ]

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    while True:
        try:
            user_input = input("\n[Usuario] > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n[*] Saliendo de la sesión de chat...")
            break

        if not user_input:
            continue

        if user_input.lower() in ["salir", "exit", "quit", "q"]:
            print("[*] Sesión de chat finalizada.")
            break

        if user_input.lower() in ["limpiar", "clear", "cls"]:
            history = [history[0]]
            print("[*] Contexto de conversación reiniciado.")
            continue

        history.append({"role": "user", "content": user_input})

        if hasattr(tokenizer, "apply_chat_template"):
            input_text = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        else:
            input_text = ""
            for msg in history:
                input_text += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
            input_text += "<|im_start|>assistant\n"

        inputs = tokenizer(input_text, return_tensors="pt").to(modelo.device)

        print(f"\n[Qwen3.5 XEIRON {xeiron_name}] > ", end="", flush=True)

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = modelo.generate(
                **inputs,
                streamer=streamer,
                max_new_tokens=max_tokens,
                temperature=temperature if temperature > 0 else None,
                top_p=top_p if temperature > 0 else None,
                top_k=top_k if temperature > 0 else None,
                do_sample=(temperature > 0),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=_ids_fin(tokenizer),
            )
        elapsed = time.perf_counter() - t0

        new_tokens = outputs[0][inputs.input_ids.shape[1]:]
        assistant_resp = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        history.append({"role": "assistant", "content": assistant_resp})

        tps = len(new_tokens) / max(elapsed, 0.001)
        print(f"\n\n({len(new_tokens)} tokens | {elapsed:.2f}s | {tps:.1f} tok/s)")


def modo_interactivo_grafo(tokenizer, modelo, xeiron_name: str, max_tokens: int, temperature: float, top_p: float,
                            top_k: int, enable_thinking: bool = True, ruta_mtp: str = None):
    """Igual que modo_interactivo pero decodificando con DecodificadorGrafo (CUDA Graph): en Qwen3-4B
    esto paso de 4 a 50 tok/s (ver memoria llm_decode_velocidad_diagnostico.md) al eliminar el overhead
    de lanzar miles de kernels pequenos por token via generate() de HF."""
    try:
        from nucleo.transformer.tools.decode_grafo_cuda import DecodificadorGrafo
    except ImportError:
        from decode_grafo_cuda import DecodificadorGrafo

    print("\n" + "=" * 80)
    print(f"   XEIRON: CHAT INTERACTIVO XEIRON [GRAFO CUDA] - [{xeiron_name}]")
    print("   Comandos: 'salir', 'exit', 'limpiar' (para nuevo contexto)")
    if ruta_mtp:
        print("             '/mtp' (ver borradores MTP), '/mtp N' o '/mtp auto' (cambiar en vivo, N = K capturados)")
    print("=" * 80 + "\n")

    dec = crear_decodificador(modelo, max(4096, max_tokens + 512), ruta_mtp)
    history = [
        {"role": "system", "content": "Eres un asistente de inteligencia artificial inteligente, amable y conciso."}
    ]

    while True:
        try:
            user_input = input("\n[Usuario] > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n[*] Saliendo de la sesión de chat...")
            break
        if not user_input:
            continue
        if user_input.lower() in ["salir", "exit", "quit", "q"]:
            print("[*] Sesión de chat finalizada.")
            break
        if user_input.lower() in ["limpiar", "clear", "cls"]:
            history = [history[0]]
            print("[*] Contexto de conversación reiniciado.")
            continue

        if user_input.lower().startswith("/mtp"):
            if not hasattr(dec, "set_borradores"):
                print("[*] Este decodificador no usa MTP (arranca con --mtp).")
                continue
            arg = user_input[4:].strip().lower()
            if arg:
                try:
                    dec.set_borradores("auto" if arg == "auto" else int(arg))
                except (ValueError, TypeError) as e:
                    print(f"[!] {e}")
                    continue
            print(f"[*] MTP: borradores por defecto = {dec.K} | disponibles = {dec.ks}" + (" + 'auto'" if len([k for k in dec.ks if k > 0]) > 1 else ""))
            continue

        history.append({"role": "user", "content": user_input})
        if str(getattr(modelo.config, "model_type", "")) == "muse_glimmer":
            kw_tpl = {"reasoning_effort": "low"} if not enable_thinking else {}
            input_text = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True, **kw_tpl)
        else:
            input_text = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=enable_thinking)
        ids = tokenizer(input_text, return_tensors="pt").input_ids.to(dec.dev)

        print(f"\n[XEIRON {xeiron_name}] > ", end="", flush=True)
        buffer = []

        def _mostrar(tok_id: int):
            buffer.append(tok_id)
            # Decodificar el buffer completo (no solo el token nuevo) evita mostrar bytes UTF-8 partidos.
            print(tokenizer.decode(buffer, skip_special_tokens=True)[len(tokenizer.decode(buffer[:-1], skip_special_tokens=True)):], end="", flush=True)

        e0, c0 = (dec.stats["emitidos"], dec.stats["ciclos"]) if hasattr(dec, "stats") else (0, 0)
        t0 = time.perf_counter()
        salida = dec.generar(ids, max_tokens, eos_token_id=_ids_fin(tokenizer),
                             temperature=temperature, top_p=top_p, top_k=top_k, on_token=_mostrar)
        elapsed = time.perf_counter() - t0

        assistant_resp = tokenizer.decode(salida.tolist(), skip_special_tokens=True).strip()
        history.append({"role": "assistant", "content": assistant_resp})
        tps = len(salida) / max(elapsed, 0.001)
        extra = ""
        if hasattr(dec, "stats") and dec.stats["ciclos"] > c0:
            extra = f" | MTP K={dec.K} {(dec.stats['emitidos'] - e0) / (dec.stats['ciclos'] - c0):.2f} tok/ciclo"
        print(f"\n\n({len(salida)} tokens | {elapsed:.2f}s | {tps:.1f} tok/s{extra})")


def main():
    parser = argparse.ArgumentParser(description="Inferencia XEIRON para Qwen3.5-0.8B")
    parser.add_argument("--xeiron-path", type=str, required=True, help="Ruta al archivo binario .xeiron")
    parser.add_argument("--base-model-path", type=str, default=str(_ROOT / "models" / "Qwen3.5-0.8B"), help="Ruta al modelo base para arquitectura y tokenizer")
    parser.add_argument("--interactive", action="store_true", help="Modo chat interactivo en consola")
    parser.add_argument("--benchmark", action="store_true", help="Ejecutar benchmark de 10 preguntas de prueba")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt único para generación directa")
    parser.add_argument("--max-tokens", type=int, default=256, help="Máximo de nuevos tokens generados")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperatura de muestreo (0 = determinista)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-P nucleus sampling")
    parser.add_argument("--top-k", type=int, default=40, help="Top-K sampling")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Dispositivo de cómputo")
    parser.add_argument("--vram-stream", action="store_true",
                        help="Streaming de VRAM por capa CEQ v11 (cada capa se copia a VRAM solo durante su "
                             "propio forward y se libera despues, en vez de quedar residente todo el modelo "
                             "a la vez). Necesario si el .xeiron completo no cabe en la VRAM disponible; "
                             "a cambio, la inferencia es mas lenta (trafico PCIe extra por capa).")
    parser.add_argument("--log-file", type=str, default=None, help="Archivo para duplicar logs")
    parser.add_argument("--prompts-file", type=str, default=None, help="Archivo TXT con los prompts a usar en el benchmark")
    parser.add_argument("--json-out", type=str, default=None, help="Ruta para guardar el resumen del benchmark (tiempo, tokens, tok/s por pregunta) en JSON")
    parser.add_argument("--no-thinking", action="store_true", help="Desactiva el modo razonamiento de Qwen3 (enable_thinking=False): responde directo, sin gastar --max-tokens en <think>")
    parser.add_argument("--graph", action="store_true", help="Decodifica con CUDA Graph (DecodificadorGrafo) en vez de generate() de HF -- mucho mas rapido en CPUs lentas (ver llm_decode_velocidad_diagnostico.md); soportado en --interactive y --benchmark")
    parser.add_argument("--mtp", action="store_true", help="Decodificacion especulativa con la capa MTP del propio modelo (<base>/mtp/mtp_head.safetensors), 2 borradores por ciclo; implica --graph y greedy (Qwen3.8-27B: ~44 -> ~74 tok/s de decode)")
    parser.add_argument("--mtp-k", default="2", help="Borradores MTP por ciclo: 0 (sin MTP), 1, 2, 3 o auto (una politica elige K en cada ciclo segun la aceptacion medida y el contexto). Con auto se capturan los grafos de K=1,2,3 (~0.3-0.5 GB cada uno). En el chat se cambia en vivo con /mtp")
    parser.add_argument("--mtp-ks", default=None, help="K para los que se capturan grafos, separados por comas (p. ej. 0,1,2,3); cada peticion puede elegir entre ellos")
    parser.add_argument("--mtp-bits", default=None, choices=["bf16", "8", "6", "5", "4"], help="Formato de la capa MTP (.xeiron separado, ver convert\\forge_mtp.bat): bf16 (defecto en Qwen), 8, 6 o 4 bits; menos bits = menos VRAM (bf16 0.85 GB, 4b 0.23 GB) y posible bajada de aceptacion. En Gemma (borrador -assistant, se cuantiza al cargar con la forja XEIRON): 4 por defecto (misma aceptacion que bf16 y ~+10%% de velocidad), 5, 6 o bf16")
    parser.add_argument("--kv4", action="store_true", help="Cache KV de atencion completa a 4 bits (Hadamard + Lloyd-Max, ~4.06 bits/valor: ~4x mas contexto en la misma VRAM); implica --graph; combinable con --mtp. Solo Qwen3.8-27B (head_dim 256, 6 cabezas Q por KV)")
    parser.add_argument("--ctx", type=int, default=None, help="Tamano total del contexto (prompt + generacion) para el que se reserva la cache; por defecto max(4096, max_tokens+512), y 65536 con --kv4")
    args = parser.parse_args()
    ruta_mtp = None
    if args.kv4:
        args.graph = True
        CONFIG_DEC["kv4"] = True
    CONFIG_DEC["ctx"] = args.ctx if args.ctx else (65536 if args.kv4 else None)
    CONFIG_DEC["mtp_k"] = args.mtp_k
    CONFIG_DEC["mtp_ks"] = args.mtp_ks
    CONFIG_DEC["mtp_bits"] = args.mtp_bits
    if args.mtp:
        try:
            ruta_mtp = resolver_ruta_mtp(args.base_model_path, args.mtp_bits, args.xeiron_path)
        except FileNotFoundError as e:
            parser.error(f"--mtp: {e}")
        if not Path(ruta_mtp).exists():
            parser.error(f"--mtp: no existe {ruta_mtp}")
        args.graph = True

    logger = OutputLogger(args.log_file)
    if args.log_file:
        sys.stdout = logger

    xeiron_name = Path(args.xeiron_path).name

    try:
        print("=" * 80)
        print("         XEIRON: GENERADOR DE TEXTO XEIRON (familia Qwen3 / Qwen3.5)")
        print("=" * 80)
        print(f" [*] Archivo XEIRON    : {args.xeiron_path}")
        print(f" [*] Modelo Base      : {args.base_model_path}")
        print(f" [*] Dispositivo      : {args.device.upper()}")
        print(f" [*] Streaming VRAM   : {'SI (capa a capa, mas lento)' if args.vram_stream else 'NO (todo residente)'}")
        print(f" [*] Temperatura      : {args.temperature}")
        print(f" [*] Max New Tokens   : {args.max_tokens}")
        print("-" * 80)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        tokenizer, modelo = cargar_modelo_xeiron(args.xeiron_path, args.base_model_path, device=args.device,
                                                stream_layers=args.vram_stream)

        prompts_list = None
        if args.prompts_file and Path(args.prompts_file).exists():
            with open(args.prompts_file, "r", encoding="utf-8") as pf:
                prompts_list = []
                for line in pf:
                    line = line.strip()
                    if line and not line.startswith("#") and not line.startswith("//"):
                        prompts_list.append(line)

        if args.benchmark:
            ejecutar_benchmark(tokenizer, modelo, xeiron_name, args.max_tokens, args.temperature, args.top_p, args.top_k, prompts=prompts_list, resultados_json=args.json_out, enable_thinking=not args.no_thinking, usar_grafo=args.graph, ruta_mtp=ruta_mtp)
        elif args.interactive or (not args.prompt and not args.benchmark):
            if args.graph:
                modo_interactivo_grafo(tokenizer, modelo, xeiron_name, args.max_tokens, args.temperature, args.top_p,
                                       args.top_k, enable_thinking=not args.no_thinking, ruta_mtp=ruta_mtp)
            else:
                modo_interactivo(tokenizer, modelo, xeiron_name, args.max_tokens, args.temperature, args.top_p, args.top_k)
        elif args.prompt and args.graph:
            # --graph / --mtp tambien con prompt unico (antes se ignoraban y se usaba generate() de HF)
            dec = crear_decodificador(modelo, max(4096, args.max_tokens + 512), ruta_mtp)
            if str(getattr(modelo.config, "model_type", "")).startswith("gemma"):
                # Gemma sin plantilla ni BOS degenera ("....111"): el texto crudo no es un uso valido; se envuelve como turno de usuario
                r = tokenizer.apply_chat_template([{"role": "user", "content": args.prompt}], add_generation_prompt=True, tokenize=True)
                ids = torch.tensor([list(r["input_ids"] if hasattr(r, "keys") else r)], device="cuda")
            else:
                ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to("cuda")
            print(f"\n[Prompt]: {args.prompt}\n[Respuesta XEIRON]:")
            buf = []

            def _mostrar(t: int):
                buf.append(t)
                print(tokenizer.decode(buf, skip_special_tokens=True)[len(tokenizer.decode(buf[:-1], skip_special_tokens=True)):],
                      end="", flush=True)

            t0 = time.perf_counter()
            salida = dec.generar(ids, args.max_tokens, eos_token_id=_ids_fin(tokenizer), temperature=args.temperature,
                                 top_p=args.top_p, top_k=args.top_k, on_token=_mostrar)
            print(f"\n\n({len(salida)} tokens | {time.perf_counter() - t0:.2f}s)")
        elif args.prompt:
            inputs = tokenizer(args.prompt, return_tensors="pt").to(modelo.device)
            streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            print(f"\n[Prompt]: {args.prompt}\n[Respuesta XEIRON]:")
            with torch.no_grad():
                modelo.generate(
                    **inputs,
                    streamer=streamer,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temperature if args.temperature > 0 else None,
                    top_p=args.top_p if args.temperature > 0 else None,
                    top_k=args.top_k if args.temperature > 0 else None,
                    do_sample=(args.temperature > 0),
                    pad_token_id=tokenizer.pad_token_id,
                )
    finally:
        if args.log_file:
            sys.stdout = logger.terminal
            logger.close()


if __name__ == "__main__":
    main()
