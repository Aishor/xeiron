# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
muse_glimmer_capas.py
===============================================================================
Herramienta de streaming capa a capa para Muse-Glimmer-1.5-30B (solo texto).
Necesita una version de transformers que incluya `muse_glimmer` (la fijada en requirements.txt sirve).

Por que streaming:
  El modelo denso BF16 ocupa ~59,55 GB (~55,7 GB solo texto), que no cabe ni en
  16 GB de VRAM ni en 32 GB de RAM. Esta
  herramienta mantiene las ventanas de estados ocultos en CPU (100x1024x6656 bf16
  ~= 1,36 GB) y carga una unica `MuseGlimmerTextDecoderLayer` cada vez en GPU.

Subcomandos:
  capturar-h : captura la matriz H = E[x^T x] (fp32) por grupo de entrada para
               la compensacion GPTQ por planos. Guarda un fichero por capa:
               `<out>/model.language_model.layers.{i}.pt` con el formato exacto
               de `capturar_h_llm_completa.py` (`grupos`: attn_in, attn_out_in,
               ffn_in, ffn_hid_in; `meta`). Reanudable via `<out>/_estado.pt`.
               Ocupa ~2 GB por capa (~105 GB las 52 capas).

  ppl        : calcula la perplejidad estilo `llama-perplexity` (ventanas
               contiguas de `--ctx` tokens, puntuando solo la segunda mitad)
               tanto sobre el modelo denso BF16 como sobre un `.xeiron`
               (descuantizando cada tensor al vuelo con `XeironReader` +
               `LinearCliffordPolar.reconstruir_peso()`).

Uso:
  .venv\\Scripts\\python -m nucleo.transformer.tools.muse_glimmer_capas capturar-h ^
      --base models/Muse-Glimmer-1.5-30B ^
      --tokens-bin models-work/calibracion_textos/calib_muse_A.bin ^
      --ventanas 1024 --out models-work/calibracion/H_muse_glimmer_30b_A

  .venv\\Scripts\\python -m nucleo.transformer.tools.muse_glimmer_capas ppl ^
      --base models/Muse-Glimmer-1.5-30B ^
      [--xeiron models-export/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-A4-S.xeiron] ^
      --texto models-work/ppl/corpus_ppl.txt ^
      --ctx 1024 --chunks 40 ^
      --json-out models-work/ppl/muse_glimmer_bf16.json

Advertencias:
  - Exige `ventana <= sliding_window` (2048) para evitar mascara de ventana
    especial; todas las capas usan la mascara causal estandar.
  - Usa la GPU que indique CUDA_VISIBLE_DEVICES. Probada en una RTX 5070 Ti de 16 GB.
  - Un solo proceso de GPU a la vez.
  - Nunca sobrescribe ficheros de capa `.pt` ya existentes en `capturar-h`.
===============================================================================
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_ROOT), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BOS_TOKEN_ID = 200000

GRUPOS_HOOK: Dict[str, str] = {
    "attn_in": "self_attn.q_proj",
    "attn_out_in": "self_attn.o_proj",
    "ffn_in": "mlp.gate_proj",
    "ffn_hid_in": "mlp.down_proj",
}

_FORMATOS_CUANT = (
    "clifford_polar",
    "clifford_hopf",
    "hexagonal_a2",
    "clifford_torus_r4",
    "xeiron_field",
    "ceq_v11",
)


def _verificar_gpu(device: str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Se solicito CUDA pero no hay GPU disponible.")
        nombre = torch.cuda.get_device_name(dev.index or 0)
        print(f"[*] GPU activa: {nombre}", flush=True)
    return dev


def _liberar_cuda(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _vram_pico_gb(dev: torch.device) -> float:
    if dev.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)


def _leer_config_texto(base_dir: Path, attn_impl: Optional[str] = None):
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig

    cfg = MuseGlimmerConfig.from_pretrained(str(base_dir))
    text_cfg = cfg.text_config
    if attn_impl is not None:
        text_cfg._attn_implementation = attn_impl
    elif not getattr(text_cfg, "_attn_implementation", None):
        text_cfg._attn_implementation = "sdpa"
    return cfg, text_cfg


def _es_cuantizado(quant_fmt: str) -> bool:
    return any(quant_fmt.startswith(p) for p in _FORMATOS_CUANT)


class _LectorPesosBase:
    """Acceso uniforme por prefijo a los safetensors de un directorio HF."""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        idx_path = self.base_dir / "model.safetensors.index.json"
        if idx_path.exists():
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: Dict[str, str] = data["weight_map"]
            self._single_file: Optional[Path] = None
        else:
            st = self.base_dir / "model.safetensors"
            if not st.exists():
                raise FileNotFoundError(
                    f"No se encontro ni model.safetensors.index.json ni model.safetensors en {self.base_dir}"
                )
            with safe_open(str(st), framework="pt", device="cpu") as f:
                self.weight_map = {k: st.name for k in f.keys()}
            self._single_file = st
        self._handles: Dict[str, object] = {}

    def _abrir(self, shard_name: str):
        if shard_name not in self._handles:
            ruta = self.base_dir / shard_name
            self._handles[shard_name] = safe_open(str(ruta), framework="pt", device="cpu")
        return self._handles[shard_name]

    def has_tensor(self, key: str) -> bool:
        return key in self.weight_map

    def get_tensor(self, key: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if key not in self.weight_map:
            raise KeyError(f"Tensor no encontrado en safetensors: {key}")
        f = self._abrir(self.weight_map[key])
        t = f.get_tensor(key)
        return t.to(device=device, dtype=dtype)

    def get_by_prefix(self, prefix: str, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k in self.weight_map:
            if k.startswith(prefix):
                out[k[len(prefix):]] = self.get_tensor(k, device=device, dtype=dtype)
        return out

    def close(self) -> None:
        self._handles.clear()


class _LectorPesosXeiron:
    """Descuantiza tensores al vuelo desde un `.xeiron` usando `LinearCliffordPolar`."""

    def __init__(self, xeiron_path: Path, verify_sha: bool = False):
        from nucleo.common.reader import XeironReader

        self.reader = XeironReader(str(xeiron_path), verify_sha256=verify_sha)
        print(self.reader.aviso_autenticidad(), flush=True)
        self._keys = set(self.reader.keys())

    def has_tensor(self, key: str) -> bool:
        return self.reader.has_tensor(key)

    def get_tensor(self, key: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        from nucleo.transformer.Code_Triton.dequantizer import (
            LinearCliffordPolar,
            LinearHexagonalA2,
            _rotar_hadamard,
        )

        entry = self.reader.get_entry(key)
        qfmt = str(entry.quant_fmt)
        if not _es_cuantizado(qfmt):
            t = self.reader.load_tensor_raw(key, device=str(device))
            return t.to(device=device, dtype=dtype)

        if device.type != "cuda":
            raise RuntimeError(
                f"La descuantizacion Triton de {key} ({qfmt}) requiere CUDA."
            )

        tensors = self.reader.load_clifford_tensors(key, device=str(device))
        if qfmt.startswith("hexagonal_a2"):
            capa_tmp = LinearHexagonalA2(
                in_features=entry.shape[1],
                out_features=entry.shape[0],
                packed_bytes=tensors["packed_bytes"],
                centers=tensors["centers"],
                gravity=tensors["gravity"],
                block_size=entry.block_size,
                pad_len=entry.pad_len,
                bits=getattr(entry, "bits", 4),
                act_scale=tensors.get("act_scale"),
                quant_fmt=qfmt,
                hadamard_group=getattr(entry, "hadamard_group", 0),
            ).to(device)
        else:
            capa_tmp = LinearCliffordPolar(
                in_features=entry.shape[1],
                out_features=entry.shape[0],
                packed_bytes=tensors["packed_bytes"],
                centers=tensors["centers"],
                gravity=tensors["gravity"],
                r_packed=tensors.get("r_packed"),
                sub_scales=tensors.get("sub_scales"), tabla_enr=tensors.get("tabla_enr"),
                block_size=entry.block_size,
                pad_len=entry.pad_len,
                bits=getattr(entry, "bits", 4),
                act_scale=tensors.get("act_scale"),
                quant_fmt=qfmt,
                hadamard_group=getattr(entry, "hadamard_group", 0),
            ).to(device)

        with torch.no_grad():
            w = capa_tmp.reconstruir_peso(device=device)
            hg = getattr(entry, "hadamard_group", 0) or 0
            if hg > 0:
                for i0 in range(0, w.shape[0], 16384):
                    w[i0:i0 + 16384] = _rotar_hadamard(w[i0:i0 + 16384].float(), hg).to(w.dtype)
            act_scale = tensors.get("act_scale")
            if act_scale is not None:
                # Si la forja uso --calib (AWQ), W almacenada esta escalada por act_scale.
                w = w / act_scale.to(device=device, dtype=torch.float32).view(1, -1).to(w.dtype)
        w = w.to(device=device, dtype=dtype).contiguous()
        del capa_tmp, tensors
        return w

    def get_by_prefix(self, prefix: str, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k in sorted(self._keys):
            if k.startswith(prefix):
                out[k[len(prefix):]] = self.get_tensor(k, device=device, dtype=dtype)
        return out

    def close(self) -> None:
        self.reader.close()


def _construir_mascaras(text_cfg, inputs_embeds: torch.Tensor, position_ids: torch.Tensor):
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    mask_kwargs = {
        "config": text_cfg,
        "inputs_embeds": inputs_embeds,
        "attention_mask": None,
        "cache": None,
        "position_ids": position_ids,
    }
    return {
        "full_attention": create_causal_mask(**mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
    }


def _cargar_capa_en_dispositivo(text_cfg, layer_idx: int, lector, device: torch.device, dtype: torch.dtype):
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

    prefijo = f"model.language_model.layers.{layer_idx}."
    sd = lector.get_by_prefix(prefijo, device=device, dtype=dtype)
    layer = MuseGlimmerTextDecoderLayer(text_cfg, layer_idx).to(device=device, dtype=dtype)
    # Respeta posibles buffers/normas en fp32 si la clase los declarase
    keep_fp32 = getattr(layer, "_keep_in_fp32_modules", None) or []
    for mod_name, mod in layer.named_modules():
        if any(mod_name.endswith(k) for k in keep_fp32):
            mod.to(dtype=torch.float32)
            for k in list(sd.keys()):
                if k.startswith(mod_name + "."):
                    sd[k] = sd[k].to(dtype=torch.float32)
    missing, unexpected = layer.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f"Capa {layer_idx}: faltan claves al cargar: {missing}")
    if unexpected:
        print(f"  [!] Capa {layer_idx}: claves inesperadas ignoradas: {unexpected}", flush=True)
    del sd
    layer.eval()
    return layer


def _embed_ventanas(
    text_cfg,
    lector,
    ventanas: Sequence[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> List[torch.Tensor]:
    """Convierte cada ventana [1, T] de token ids a su embedding normalizado en CPU."""
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextNormedEmbedding

    t0 = time.perf_counter()
    emb_w = lector.get_tensor("model.language_model.embed_tokens.weight", device=device, dtype=dtype)
    emb = MuseGlimmerTextNormedEmbedding(
        text_cfg.vocab_size, text_cfg.hidden_size, text_cfg.pad_token_id, text_cfg.rms_norm_eps
    ).to(device=device, dtype=dtype)
    emb.weight = nn.Parameter(emb_w, requires_grad=False)
    emb.eval()
    estados: List[torch.Tensor] = []
    with torch.no_grad():
        for w in ventanas:
            h = emb(w.to(device=device))
            estados.append(h.cpu())
    del emb, emb_w
    _liberar_cuda(device)
    print(f"[*] Embedding de {len(estados)} ventanas listo ({time.perf_counter() - t0:.1f} s, VRAM pico {_vram_pico_gb(device):.2f} GB)", flush=True)
    return estados


def _kld_nv(n_vocab: int) -> int:
    return 2 * ((n_vocab + 1) // 2) + 4


def _escribir_cabecera_kld(f, n_ctx: int, n_vocab: int, ventanas_ids: Sequence[torch.Tensor]) -> None:
    n_chunk = len(ventanas_ids)
    f.write(b"_logits_")
    f.write(struct.pack("<iii", int(n_ctx), int(n_vocab), int(n_chunk)))
    for w in ventanas_ids:
        arr = w[0].detach().cpu().to(torch.int32).numpy()
        f.write(arr.tobytes())


def _codificar_fila_kld(lg_f: torch.Tensor, nv: int) -> np.ndarray:
    """Codifica [n_pos, n_vocab] float32 al formato uint16 de llama-perplexity --kl-divergence-base."""
    n_pos, n_vocab = lg_f.shape
    max_logit = lg_f.amax(dim=-1, keepdim=True)
    min_logit = torch.maximum(lg_f.amin(dim=-1, keepdim=True), max_logit - 16.0)
    lse = torch.logsumexp(lg_f.to(torch.float64), dim=-1, keepdim=True).to(torch.float32)
    min_log_prob = (min_logit - lse).squeeze(-1)
    scale = ((max_logit - min_logit) / 65535.0).squeeze(-1)

    q = torch.zeros((n_pos, n_vocab), dtype=torch.int32, device=lg_f.device)
    nonzero = scale > 0
    if nonzero.any():
        inv_s = torch.zeros_like(scale)
        inv_s[nonzero] = 1.0 / scale[nonzero]
        vals = torch.round((lg_f - min_logit) * inv_s.unsqueeze(-1))
        vals = vals.clamp(0.0, 65535.0).to(torch.int32)
        mask = (lg_f > min_logit) & nonzero.unsqueeze(-1)
        q = torch.where(mask, vals, q)

    out = np.zeros((n_pos, nv), dtype=np.uint16)
    out[:, :2] = scale.detach().cpu().numpy().astype(np.float32).view(np.uint16).reshape(n_pos, 2)
    out[:, 2:4] = min_log_prob.detach().cpu().numpy().astype(np.float32).view(np.uint16).reshape(n_pos, 2)
    out[:, 4:4 + n_vocab] = q.detach().cpu().numpy().astype(np.uint16)
    return out


def _aplicar_norma_y_cabeza(
    text_cfg,
    lector,
    estados: Sequence[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
    devolver_logits: bool = False,
    ventanas_ids: Optional[Sequence[torch.Tensor]] = None,
    puntuar_segunda_mitad: bool = True,
    export_kld_base: Optional[Path] = None,
    kld_base: Optional[Path] = None,
) -> Tuple[Optional[List[torch.Tensor]], float, int, List[float], Optional[dict]]:
    """Aplica `norm` final + `lm_head` + `output_multiplier` + softcap tanh."""
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerRMSNorm

    t0 = time.perf_counter()
    norm_w = lector.get_tensor("model.language_model.norm.weight", device=device, dtype=dtype)
    norm = MuseGlimmerRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps).to(device=device, dtype=dtype)
    norm.weight = nn.Parameter(norm_w, requires_grad=False)
    norm.eval()
    lm_w = lector.get_tensor("lm_head.weight", device=device, dtype=dtype)

    out_mult = float(text_cfg.output_multiplier)
    softcap = float(text_cfg.final_logit_softcapping)

    logits_out: Optional[List[torch.Tensor]] = [] if devolver_logits else None
    nll_total = 0.0
    n_tok = 0
    nll_por_ventana: List[float] = []

    f_exp = None
    f_kld = None
    kld_nv = 0
    kld_n_vocab = 0
    kld_n_pos_esperado = 0
    kld_stats: Optional[dict] = None

    # Acumuladores float64 identicos a kl_divergence_result en perplexity.cpp
    sum_nll = sum_nll2 = 0.0
    sum_nll_b = sum_nll_b2 = sum_nll_nb = 0.0
    sum_kld = sum_kld2 = 0.0
    sum_pd = sum_pd2 = sum_pd4 = 0.0
    n_same_top = 0
    kld_count = 0
    kld_por_ventana: List[float] = []
    nll_base_por_ventana: List[float] = []

    try:
        if export_kld_base is not None:
            if ventanas_ids is None:
                raise ValueError("export_kld_base requiere ventanas_ids")
            export_kld_base = Path(export_kld_base)
            export_kld_base.parent.mkdir(parents=True, exist_ok=True)
            n_ctx = int(ventanas_ids[0].shape[1])
            n_vocab = int(lm_w.shape[0])
            kld_nv = _kld_nv(n_vocab)
            f_exp = open(export_kld_base, "wb")
            _escribir_cabecera_kld(f_exp, n_ctx, n_vocab, ventanas_ids)

        if kld_base is not None:
            if ventanas_ids is None:
                raise ValueError("kld_base requiere ventanas_ids")
            f_kld = open(kld_base, "rb")
            magic = f_kld.read(8)
            if magic != b"_logits_":
                raise ValueError(f"{kld_base} no es un fichero _logits_ valido: magic={magic!r}")
            kld_n_ctx, kld_n_vocab, kld_n_chunk = struct.unpack("<iii", f_kld.read(12))
            seq_len0 = int(ventanas_ids[0].shape[1])
            if kld_n_ctx != seq_len0 or kld_n_chunk < len(ventanas_ids):
                raise ValueError(
                    f"Cabecera .kld incompatible: ctx={kld_n_ctx} (esperado {seq_len0}), "
                    f"chunks={kld_n_chunk} (necesarios {len(ventanas_ids)})"
                )
            base_tokens = np.frombuffer(f_kld.read(kld_n_chunk * kld_n_ctx * 4), dtype=np.int32)
            # Validar que los tokens coinciden en las ventanas evaluadas
            eval_tokens = np.concatenate([w[0].detach().cpu().numpy().astype(np.int32) for w in ventanas_ids])
            if not np.array_equal(base_tokens[:len(eval_tokens)], eval_tokens):
                raise ValueError("Los tokens del fichero --kld-base no coinciden con las ventanas evaluadas")
            kld_nv = _kld_nv(kld_n_vocab)
            kld_n_pos_esperado = kld_n_ctx - 1 - (kld_n_ctx // 2)

        with torch.no_grad():
            for idx, h_cpu in enumerate(estados):
                h = norm(h_cpu.to(device=device, dtype=dtype))
                lg = F.linear(h, lm_w)
                lg = lg * out_mult
                lg = lg / softcap
                lg = torch.tanh(lg)
                lg = lg * softcap

                if devolver_logits and logits_out is not None:
                    logits_out.append(lg.cpu())

                if ventanas_ids is not None:
                    x = ventanas_ids[idx].to(device=device)
                    lg_f = lg[0].float()
                    seq_len = x.shape[1]
                    inicio = (seq_len // 2) if puntuar_segunda_mitad else 0
                    lg_eval = lg_f[inicio:-1]
                    n_v = int(lg_eval.shape[0])

                    if f_exp is not None:
                        block = _codificar_fila_kld(lg_eval, kld_nv)
                        f_exp.write(block.tobytes())

                    lp = F.log_softmax(lg_eval, dim=-1)
                    target = x[0, inicio + 1:].unsqueeze(1)
                    v_nll_vec = -lp.gather(1, target).squeeze(1)
                    v_nll = float(v_nll_vec.to(torch.float64).sum().item())
                    nll_total += v_nll
                    n_tok += n_v
                    nll_por_ventana.append(v_nll / n_v)

                    if f_kld is not None:
                        if n_v != kld_n_pos_esperado:
                            raise ValueError(f"n_pos={n_v} != kld_n_pos={kld_n_pos_esperado}")
                        raw = f_kld.read(n_v * kld_nv * 2)
                        if len(raw) != n_v * kld_nv * 2:
                            raise EOFError(f"Fin inesperado leyendo {kld_base} en ventana {idx}")
                        block = np.frombuffer(raw, dtype=np.uint16).reshape(n_v, kld_nv)
                        sc = torch.from_numpy(block[:, :2].view(np.float32).reshape(n_v).copy()).to(device)
                        mn = torch.from_numpy(block[:, 2:4].view(np.float32).reshape(n_v).copy()).to(device)
                        q_np = block[:, 4:4 + kld_n_vocab]

                        kld_v_sum = 0.0
                        nll_b_v_sum = 0.0
                        # Procesar en micro-lotes de 128 posiciones para no disparar VRAM
                        for r0 in range(0, n_v, 128):
                            r1 = min(r0 + 128, n_v)
                            q_t = torch.from_numpy(q_np[r0:r1].astype(np.float32)).to(device)
                            p_log_b = sc[r0:r1, None] * q_t + mn[r0:r1, None]
                            lp_s = lp[r0:r1]
                            lg_s = lg_eval[r0:r1]
                            tg_s = target[r0:r1, 0]
                            ar = torch.arange(r1 - r0, device=device)

                            nll_q = (-lp_s[ar, tg_s]).to(torch.float64)
                            nll_b = (-p_log_b[ar, tg_s]).to(torch.float64)

                            mask_b = p_log_b > -16.0
                            p_b = torch.where(mask_b, torch.exp(p_log_b), torch.zeros_like(p_log_b))
                            kld_vec = (p_b.to(torch.float64) * (p_log_b - lp_s).to(torch.float64)).sum(dim=-1)

                            p_diff = (torch.exp(-nll_q) - torch.exp(-nll_b)).to(torch.float64)
                            same = (lg_s.argmax(dim=-1) == p_log_b.argmax(dim=-1))

                            sum_nll += float(nll_q.sum().item())
                            sum_nll2 += float((nll_q * nll_q).sum().item())
                            sum_nll_b += float(nll_b.sum().item())
                            sum_nll_b2 += float((nll_b * nll_b).sum().item())
                            sum_nll_nb += float((nll_q * nll_b).sum().item())
                            sum_kld += float(kld_vec.sum().item())
                            sum_kld2 += float((kld_vec * kld_vec).sum().item())
                            sum_pd += float(p_diff.sum().item())
                            pd2 = p_diff * p_diff
                            sum_pd2 += float(pd2.sum().item())
                            sum_pd4 += float((pd2 * pd2).sum().item())
                            n_same_top += int(same.sum().item())
                            kld_count += int(r1 - r0)
                            kld_v_sum += float(kld_vec.sum().item())
                            nll_b_v_sum += float(nll_b.sum().item())
                            del q_t, p_log_b, mask_b, p_b, kld_vec

                        kld_por_ventana.append(kld_v_sum / n_v)
                        nll_base_por_ventana.append(nll_b_v_sum / n_v)

                    del lg_f, lg_eval, lp, target, v_nll_vec
                del h, lg

        if f_kld is not None and kld_count > 0:
            def _mu_se(s, s2, cnt):
                mu = s / cnt
                var = s2 / cnt - mu * mu
                se = math.sqrt(var / (cnt - 1)) if (var > 0.0 and cnt > 10) else 0.0
                return mu, se

            mu_nll, se_nll = _mu_se(sum_nll, sum_nll2, kld_count)
            mu_b, se_b = _mu_se(sum_nll_b, sum_nll_b2, kld_count)
            cov = (sum_nll_nb / kld_count - mu_nll * mu_b) / (kld_count - 1) if kld_count > 10 else 0.0
            ln_ratio = mu_nll - mu_b
            ln_ratio_var = max(0.0, se_nll * se_nll + se_b * se_b - 2.0 * cov)
            ln_ratio_se = math.sqrt(ln_ratio_var)
            mu_kld, se_kld = _mu_se(sum_kld, sum_kld2, kld_count)
            mu_pd2, se_pd2 = _mu_se(sum_pd2, sum_pd4, kld_count)
            p_diff_rms = math.sqrt(max(0.0, mu_pd2))
            p_diff_rms_se = (0.5 / p_diff_rms * se_pd2) if p_diff_rms > 0 else 0.0
            same_top = n_same_top / kld_count
            same_top_se = math.sqrt(same_top * (1.0 - same_top) / max(1, kld_count - 1))

            # IC 95% pareado por ventana (n = len(ventanas_ids))
            nv_w = len(nll_por_ventana)
            if nv_w > 1:
                diffs_w = [a - b for a, b in zip(nll_por_ventana, nll_base_por_ventana)]
                d_mu = sum(diffs_w) / nv_w
                d_sd = math.sqrt(sum((x - d_mu) ** 2 for x in diffs_w) / (nv_w - 1))
                d_ic95 = 1.96 * d_sd / math.sqrt(nv_w)
                k_mu_w = sum(kld_por_ventana) / nv_w
                k_sd_w = math.sqrt(sum((x - k_mu_w) ** 2 for x in kld_por_ventana) / (nv_w - 1))
                k_ic95 = 1.96 * k_sd_w / math.sqrt(nv_w)
            else:
                d_ic95 = 0.0
                k_ic95 = 0.0

            kld_stats = {
                "kld_base": str(kld_base),
                "ppl_base_reconstruida": math.exp(mu_b),
                "ln_ppl_ratio": ln_ratio,
                "ln_ppl_ratio_se_token": ln_ratio_se,
                "ln_ppl_ratio_ic95_ventana": d_ic95,
                "kld_media": mu_kld,
                "kld_se_token": se_kld,
                "kld_ic95_ventana": k_ic95,
                "kld_por_ventana": kld_por_ventana,
                "nll_base_por_ventana": nll_base_por_ventana,
                "p_diff_rms_pct": 100.0 * p_diff_rms,
                "p_diff_rms_se_pct": 100.0 * p_diff_rms_se,
                "same_top_pct": 100.0 * same_top,
                "same_top_se_pct": 100.0 * same_top_se,
                "count": kld_count,
            }
    finally:
        if f_exp is not None:
            f_exp.close()
        if f_kld is not None:
            f_kld.close()

    del norm, norm_w, lm_w
    _liberar_cuda(device)
    print(f"[*] Norma final + lm_head listos ({time.perf_counter() - t0:.1f} s, VRAM pico {_vram_pico_gb(device):.2f} GB)", flush=True)
    return logits_out, nll_total, n_tok, nll_por_ventana, kld_stats


def ejecutar_streaming_ids(
    base_dir: Path,
    ventanas_ids: Sequence[torch.Tensor],
    xeiron_path: Optional[Path] = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    attn_impl: Optional[str] = None,
    devolver_logits: bool = False,
    calcular_ppl: bool = True,
    puntuar_segunda_mitad: bool = True,
    bos_por_ventana: bool = False,
    export_kld_base: Optional[Path] = None,
    kld_base: Optional[Path] = None,
    capturar_h_dir: Optional[Path] = None,
    reanudar: bool = True,
    meta_extra: Optional[dict] = None,
    guardar_estado_cada: int = 1,
    max_capas: Optional[int] = None,
) -> dict:
    """
    Funcion importable (usada por el CLI y por el test sintetico en CPU).
    Ejecuta `MuseGlimmerTextModel` + cabeza en streaming capa a capa.
    """
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextRotaryEmbedding

    dev = _verificar_gpu(device)
    base_dir = Path(base_dir)
    _, text_cfg = _leer_config_texto(base_dir, attn_impl=attn_impl)

    if not ventanas_ids:
        raise ValueError("ventanas_ids esta vacio")
    seq_len = int(ventanas_ids[0].shape[1])
    for w in ventanas_ids:
        if w.shape[1] != seq_len:
            raise ValueError("Todas las ventanas deben tener la misma longitud")
    sliding_window = int(getattr(text_cfg, "sliding_window", seq_len))
    assert seq_len <= sliding_window, (
        f"ventana ({seq_len}) > sliding_window ({sliding_window}); "
        f"esta herramienta exige ventana <= sliding_window."
    )

    lector = _LectorPesosXeiron(xeiron_path) if xeiron_path is not None else _LectorPesosBase(base_dir)
    try:
        num_layers = int(text_cfg.num_hidden_layers)
        rotary_emb = MuseGlimmerTextRotaryEmbedding(text_cfg)
        position_ids = torch.arange(seq_len, device=dev).unsqueeze(0)

        start_layer = 0
        estados: Optional[List[torch.Tensor]] = None
        estado_path = (capturar_h_dir / "_estado.pt") if capturar_h_dir is not None else None

        if capturar_h_dir is not None:
            capturar_h_dir.mkdir(parents=True, exist_ok=True)
            if reanudar and estado_path is not None and estado_path.exists():
                est = torch.load(estado_path, map_location="cpu", weights_only=False)
                if (
                    est.get("ventanas") == len(ventanas_ids)
                    and est.get("ventana") == seq_len
                    and est.get("siguiente_capa", 0) <= num_layers
                ):
                    start_layer = int(est["siguiente_capa"])
                    estados = est["estados"]
                    print(f"[*] Reanudando desde capa {start_layer}/{num_layers} ({estado_path})", flush=True)
                else:
                    print("[!] _estado.pt no coincide con los parametros actuales; empezando desde capa 0", flush=True)

        if estados is None:
            if bos_por_ventana:
                ventanas_in = []
                for w in ventanas_ids:
                    wc = w.clone()
                    wc[0, 0] = int(getattr(text_cfg, "bos_token_id", BOS_TOKEN_ID))
                    ventanas_in.append(wc)
            else:
                ventanas_in = list(ventanas_ids)
            estados = _embed_ventanas(text_cfg, lector, ventanas_in, device=dev, dtype=dtype)

        # Mascara y RoPE comunes (todas las ventanas tienen igual seq_len y sin padding)
        with torch.no_grad():
            dummy_emb = estados[0].to(device=dev, dtype=dtype)
            causal_mask_mapping = _construir_mascaras(text_cfg, dummy_emb, position_ids)
            position_embeddings = rotary_emb(dummy_emb, position_ids)
            del dummy_emb

        t_global = time.perf_counter()
        for i in range(start_layer, min(num_layers, max_capas or num_layers)):
            t_capa = time.perf_counter()
            capa_file = (capturar_h_dir / f"model.language_model.layers.{i}.pt") if capturar_h_dir is not None else None
            guardar_h = capturar_h_dir is not None and capa_file is not None and not capa_file.exists()

            layer = _cargar_capa_en_dispositivo(text_cfg, i, lector, device=dev, dtype=dtype)
            attn_mask = causal_mask_mapping[text_cfg.layer_types[i]]
            pos_emb = position_embeddings if text_cfg.layer_rope_theta[i] else None

            acum: Dict[str, torch.Tensor] = {}
            cuenta: Dict[str, int] = {}
            hooks = []

            if guardar_h:
                def _make_hook(grupo: str):
                    def _fn(mod, inputs):
                        x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                        if grupo not in acum:
                            acum[grupo] = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float32, device=x.device)
                            cuenta[grupo] = 0
                        for r0 in range(0, x.shape[0], 1024):
                            xg = x[r0:r0 + 1024].float()
                            acum[grupo].addmm_(xg.T, xg)
                        cuenta[grupo] += int(x.shape[0])
                    return _fn

                for g_name, sub_name in GRUPOS_HOOK.items():
                    mod = layer.get_submodule(sub_name)
                    hooks.append(mod.register_forward_pre_hook(_make_hook(g_name)))

            with torch.no_grad():
                for k_v, h_cpu in enumerate(estados):       # en el sitio: con 1000 ventanas dos copias (27 GB) no caben en RAM
                    h_in = h_cpu.to(device=dev, dtype=dtype)
                    h_out = layer(
                        h_in,
                        attention_mask=attn_mask,
                        position_embeddings=pos_emb,
                        position_ids=position_ids,
                        cache=None,
                    )
                    if isinstance(h_out, tuple):
                        h_out = h_out[0]
                    estados[k_v] = h_out.cpu()
                    del h_in, h_out

            for hk in hooks:
                hk.remove()

            if guardar_h and capa_file is not None:
                datos = {
                    g: {"H": (acum[g] / cuenta[g]).cpu(), "n": cuenta[g]}
                    for g in GRUPOS_HOOK
                }
                meta = {
                    "capa": i,
                    "ventanas": len(ventanas_ids),
                    "ventana": seq_len,
                    "tokens": cuenta["attn_in"],
                    "base": str(base_dir),
                }
                if meta_extra:
                    meta.update(meta_extra)
                torch.save({"grupos": datos, "meta": meta}, capa_file)
                del datos

            del layer, acum, cuenta, hooks
            _liberar_cuda(dev)

            if capturar_h_dir is not None and estado_path is not None and ((i + 1) % guardar_estado_cada == 0 or i + 1 == num_layers):
                tmp_path = estado_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "siguiente_capa": i + 1,
                        "estados": estados,
                        "ventanas": len(ventanas_ids),
                        "ventana": seq_len,
                        "base": str(base_dir),
                    },
                    tmp_path,
                )
                tmp_path.replace(estado_path)

            dt = time.perf_counter() - t_capa
            estado_h = "H guardada" if guardar_h else ("H ya existia" if capturar_h_dir is not None else "ok")
            print(
                f"  capa {i:02d}/{num_layers - 1:02d} ({text_cfg.layer_types[i]:17s}) | "
                f"{dt:6.2f} s | total {time.perf_counter() - t_global:7.1f} s | "
                f"VRAM pico {_vram_pico_gb(dev):.2f} GB | {estado_h}",
                flush=True,
            )

        resultado: dict = {"num_layers": num_layers, "ventanas": len(ventanas_ids), "ventana": seq_len}
        if devolver_logits or calcular_ppl or export_kld_base is not None or kld_base is not None:
            logits_out, nll_total, n_tok, nll_por_ventana, kld_stats = _aplicar_norma_y_cabeza(
                text_cfg,
                lector,
                estados,
                device=dev,
                dtype=dtype,
                devolver_logits=devolver_logits,
                ventanas_ids=ventanas_ids if (calcular_ppl or export_kld_base is not None or kld_base is not None) else None,
                puntuar_segunda_mitad=puntuar_segunda_mitad,
                export_kld_base=export_kld_base,
                kld_base=kld_base,
            )
            if devolver_logits:
                resultado["logits"] = logits_out
            if calcular_ppl:
                ppl = math.exp(nll_total / n_tok) if n_tok > 0 else float("nan")
                resultado.update(
                    {
                        "ppl": ppl,
                        "tokens_puntuados": n_tok,
                        "nll_por_ventana": nll_por_ventana,
                    }
                )
            if kld_stats is not None:
                resultado["kld"] = kld_stats
        return resultado
    finally:
        lector.close()


def _tokenizar_textos(
    base_dir: Path,
    ficheros: Sequence[Path],
    excluir: Sequence[Path] = (),
) -> List[int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(base_dir))
    lineas_excl = set()
    for p in excluir:
        if p.exists():
            for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = ln.strip()
                if len(s) >= 20:
                    lineas_excl.add(s)

    ids: List[int] = []
    saltadas = 0
    for f in ficheros:
        raw = f.read_text(encoding="utf-8", errors="ignore")
        if lineas_excl:
            filtradas = []
            for ln in raw.splitlines():
                if ln.strip() in lineas_excl:
                    saltadas += 1
                    continue
                filtradas.append(ln)
            raw = "\n".join(filtradas)
        ids.extend(tok(raw, add_special_tokens=False).input_ids)
    if saltadas:
        print(f"[*] Lineas excluidas por coincidencia exacta: {saltadas}", flush=True)
    return ids


def _hacer_ventanas(ids: Sequence[int], ventana: int, max_ventanas: int, offset_ventanas: int = 0) -> List[torch.Tensor]:
    n_disp = len(ids) // ventana - offset_ventanas
    n_v = min(max_ventanas, n_disp) if max_ventanas > 0 else n_disp
    if n_v <= 0:
        raise ValueError(f"No hay suficientes tokens ({len(ids)}) para ventanas de {ventana} (offset {offset_ventanas}).")
    out = []
    for i in range(n_v):
        ini = (offset_ventanas + i) * ventana
        out.append(torch.tensor([ids[ini:ini + ventana]], dtype=torch.long))
    return out


def _cmd_capturar_h(args: argparse.Namespace) -> None:
    base_dir = Path(args.base)
    textos = [Path(t) for t in (args.texto or [])]
    excluir = [Path(e) for e in (args.excluir or [])]
    out_dir = Path(args.out)

    if args.tokens_bin:
        textos = [Path(args.tokens_bin)]
        ids = np.fromfile(args.tokens_bin, dtype=np.int32).tolist()
    elif textos:
        ids = _tokenizar_textos(base_dir, textos, excluir=excluir)
    else:
        raise ValueError("Debes indicar --texto o --tokens-bin")
    ventanas = _hacer_ventanas(ids, args.ventana, args.ventanas, args.offset_ventanas)
    print(f"[*] {len(ids)} tokens -> {len(ventanas)} ventanas de {args.ventana} (BOS ref={BOS_TOKEN_ID})", flush=True)

    t0 = time.perf_counter()
    ejecutar_streaming_ids(
        base_dir=base_dir,
        ventanas_ids=ventanas,
        xeiron_path=None,
        device=args.device,
        dtype=torch.bfloat16,
        devolver_logits=False,
        calcular_ppl=False,
        capturar_h_dir=out_dir,
        reanudar=not args.no_reanudar,
        meta_extra={"textos": [str(t) for t in textos], "excluir": [str(e) for e in excluir]},
        guardar_estado_cada=max(1, args.guardar_estado_cada),
        max_capas=args.max_capas,
    )
    print(f"[OK] Captura de H completada en {out_dir} ({time.perf_counter() - t0:.0f} s)", flush=True)


def _cmd_ppl(args: argparse.Namespace) -> None:
    base_dir = Path(args.base)
    xeiron_path = Path(args.xeiron) if args.xeiron else None
    export_kld = Path(args.export_kld_base) if args.export_kld_base else None
    kld_base = Path(args.kld_base) if args.kld_base else None

    if args.tokens_bin:
        raw_tok = np.fromfile(args.tokens_bin, dtype=np.int32)
        necesarios = args.ctx * args.chunks
        if raw_tok.size < necesarios:
            raise ValueError(f"{args.tokens_bin} tiene {raw_tok.size} tokens; se necesitan {necesarios}")
        ventanas = [
            torch.from_numpy(raw_tok[i * args.ctx:(i + 1) * args.ctx].astype(np.int64)).unsqueeze(0)
            for i in range(args.chunks)
        ]
        fuente_texto = args.tokens_bin
        print(
            f"[*] {raw_tok.size} tokens en {args.tokens_bin}; {len(ventanas)} ventanas de {args.ctx} "
            f"(bos_por_ventana={args.bos_por_ventana})",
            flush=True,
        )
    else:
        if not args.texto:
            raise ValueError("Debes indicar --texto o --tokens-bin")
        texto_path = Path(args.texto)
        ids = _tokenizar_textos(base_dir, [texto_path])
        ventanas = _hacer_ventanas(ids, args.ctx, args.chunks)
        fuente_texto = str(texto_path)
        print(
            f"[*] {len(ids)} tokens en {texto_path}; {len(ventanas)} ventanas de {args.ctx} "
            f"(segunda mitad puntuada, bos_por_ventana={args.bos_por_ventana})",
            flush=True,
        )

    t0 = time.perf_counter()
    res = ejecutar_streaming_ids(
        base_dir=base_dir,
        ventanas_ids=ventanas,
        xeiron_path=xeiron_path,
        device=args.device,
        dtype=torch.bfloat16,
        devolver_logits=False,
        calcular_ppl=True,
        puntuar_segunda_mitad=True,
        bos_por_ventana=args.bos_por_ventana,
        export_kld_base=export_kld,
        kld_base=kld_base,
    )
    dt = time.perf_counter() - t0
    print(f"\nPPL = {res['ppl']:.4f} sobre {res['tokens_puntuados']} tokens puntuados ({dt:.1f} s)", flush=True)
    if "kld" in res:
        k = res["kld"]
        print(f"PPL base (.kld)    = {k['ppl_base_reconstruida']:.4f}", flush=True)
        print(f"ln(PPL/PPL_base)   = {k['ln_ppl_ratio']:+.5f} +/- {k['ln_ppl_ratio_se_token']:.5f} (IC95 ventana +/- {k['ln_ppl_ratio_ic95_ventana']:.5f})", flush=True)
        print(f"Mean KLD           = {k['kld_media']:.5f} +/- {k['kld_se_token']:.5f} (IC95 ventana +/- {k['kld_ic95_ventana']:.5f})", flush=True)
        print(f"RMS Δp             = {k['p_diff_rms_pct']:.3f} +/- {k['p_diff_rms_se_pct']:.3f} %", flush=True)
        print(f"Same top token     = {k['same_top_pct']:.3f} +/- {k['same_top_se_pct']:.3f} %", flush=True)
    if export_kld is not None:
        print(f"[OK] Base KLD exportada en {export_kld} ({export_kld.stat().st_size / 1e9:.3f} GB)", flush=True)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "xeiron": str(xeiron_path) if xeiron_path else str(base_dir),
            "texto": fuente_texto,
            "bos_por_ventana": bool(args.bos_por_ventana),
            "ctx": args.ctx,
            "ventanas": res["ventanas"],
            "tokens_puntuados": res["tokens_puntuados"],
            "ppl": res["ppl"],
            "nll_por_ventana": res["nll_por_ventana"],
            "tamano_gb": (xeiron_path.stat().st_size / 1e9) if xeiron_path else None,
            "segundos": dt,
        }
        if "kld" in res:
            payload["kld"] = res["kld"]
        out_p.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"[OK] JSON escrito en {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Streaming capa a capa para Muse-Glimmer-1.5-30B (solo texto)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_h = sub.add_parser("capturar-h", help="Captura H = E[x^T x] por capa y grupo de entrada")
    p_h.add_argument("--base", required=True)
    p_h.add_argument("--texto", action="append")
    p_h.add_argument("--tokens-bin", default=None, help="Fichero int32 con los tokens ya preparados, en lugar de --texto")
    p_h.add_argument("--guardar-estado-cada", type=int, default=1, help="Capas entre puntos de reanudacion (el estado ocupa 13,6 MB por ventana)")
    p_h.add_argument("--max-capas", type=int, default=None, help="Solo las primeras N capas (pruebas)")
    p_h.add_argument("--excluir", action="append", default=[])
    p_h.add_argument("--ventana", type=int, default=1024)
    p_h.add_argument("--ventanas", type=int, default=100)
    p_h.add_argument("--offset-ventanas", type=int, default=0)
    p_h.add_argument("--out", required=True)
    p_h.add_argument("--device", default="cuda")
    p_h.add_argument("--no-reanudar", action="store_true")
    p_h.set_defaults(func=_cmd_capturar_h)

    p_ppl = sub.add_parser("ppl", help="Evalua perplejidad estilo llama-perplexity en streaming")
    p_ppl.add_argument("--base", required=True)
    p_ppl.add_argument("--xeiron", default=None)
    p_ppl.add_argument("--texto", default=None)
    p_ppl.add_argument("--tokens-bin", default=None, help="Fichero int32 little-endian con los tokens exactos")
    p_ppl.add_argument("--bos-por-ventana", action="store_true", help="Fuerza BOS en pos=0 de cada ventana (como llama-perplexity)")
    p_ppl.add_argument("--export-kld-base", default=None, help="Exporta log-probs _logits_ compatible con llama-perplexity")
    p_ppl.add_argument("--kld-base", default=None, help="Evalua KLD/top-1 contra un fichero _logits_")
    p_ppl.add_argument("--ctx", type=int, default=1024)
    p_ppl.add_argument("--chunks", type=int, default=40)
    p_ppl.add_argument("--json-out", default=None)
    p_ppl.add_argument("--device", default="cuda")
    p_ppl.set_defaults(func=_cmd_ppl)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
