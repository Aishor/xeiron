# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
sc_measure_qwen_llm.py
===============================================================================
XEIRON: Medicion de sensibilidad por tensor (estilo EXL3 sc_measure.py),
adaptada a un LLM/text-encoder denso (Qwen3-4B y familia). A diferencia de
sc_measure_z_image.py (que necesita interceptar un paso de un bucle de
difusion), un LLM se mide con UN solo forward pass real: se inyecta ruido
gaussiano isotropo de norma de Frobenius relativa (rfn) conocida en cada
tensor candidato, se corre el modelo, y se mide cuanto se degrada el
last_hidden_state (la salida que consume Z-Image-Turbo como condicionamiento
de texto) frente a la version limpia.

Uso:
    python -m nucleo.transformer.tools.sc_measure_qwen_llm \\
        --model-dir models/Qwen3-4B \\
        --calib-file models-work/Setup_files/calib_texto_qwen3_4b.txt \\
        --profile models-work/Setup_files/layer_profile_qwen3_4b.json \\
        --out models-work/sensibilidad/qwen3_4b_sensibilidad.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_CAPAS_PROHIBIDAS = [
    'embed_tokens', 'embedder', 'embedding', 'lm_head',
    'norm', 'layernorm', 'rotary_emb', 'bias',
]


def _cargar_reglas_bypass(profile_path: Optional[str]) -> Dict[str, Any]:
    if not profile_path or not Path(profile_path).exists():
        return {}
    with open(profile_path, "r", encoding="utf-8") as f:
        return json.load(f).get("layers", {})


def _es_candidato(nombre: str, tensor: torch.Tensor, profile_rules: Dict[str, Any]) -> bool:
    mejor_pat, mejor_pos, mejor_cfg = None, None, None
    for pat, cfg in profile_rules.items():
        pos = nombre.find(pat)
        if pos < 0:
            continue
        if mejor_pat is None or pos < mejor_pos or (pos == mejor_pos and len(pat) > len(mejor_pat)):
            mejor_pat, mejor_pos, mejor_cfg = pat, pos, cfg
    if mejor_pat is not None and mejor_cfg.get("mode") in ("bf16", "excluir", "bypass"):
        return False
    if any(p in nombre.lower() for p in _CAPAS_PROHIBIDAS):
        return False
    if tensor.dim() < 2 or tensor.numel() < 65536:
        return False
    return True


def _ruido_rfn(shape, norma_peso: float, rfn: float, generador: torch.Generator) -> torch.Tensor:
    ruido = torch.randn(shape, generator=generador, dtype=torch.float32, device="cpu")
    return ruido * (rfn * norma_peso / ruido.norm().clamp(min=1e-12))


class _LectorPesos:
    """Lee pesos del checkpoint en disco. Con --offload los parametros descargados son 'meta' en el
    modelo (accelerate los trae de su weights_map en cada forward), asi que ni su norma ni una
    escritura en param.data son fiables: la norma se lee del safetensors."""

    def __init__(self, model_dir: Path):
        from safetensors import safe_open
        self._safe_open = safe_open
        self.dir = model_dir
        idx = model_dir / "model.safetensors.index.json"
        if idx.exists():
            self.mapa = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        else:
            with safe_open(str(model_dir / "model.safetensors"), framework="pt") as f:
                self.mapa = {k: "model.safetensors" for k in f.keys()}

    def norma(self, nombre: str) -> float:
        # AutoModel (sin --offload) nombra 'layers.N...'; el checkpoint guarda 'model.layers.N...'
        if nombre not in self.mapa and f"model.{nombre}" in self.mapa:
            nombre = f"model.{nombre}"
        with self._safe_open(str(self.dir / self.mapa[nombre]), framework="pt") as f:
            return f.get_tensor(nombre).float().norm().item()


def _con_ruido_en_salida(modulo: torch.nn.Module, ruido: torch.Tensor):
    """(W+N)x = Wx + Nx: el ruido se suma en la salida del Linear con un forward hook, asi funciona
    igual si el peso vive en GPU, CPU o disco (offload), sin tocar param.data."""
    cache = {}

    def hook(mod, entradas, salida):
        x = entradas[0]
        if x.device not in cache:
            cache[x.device] = ruido.to(device=x.device, dtype=x.dtype)
        return salida + F.linear(x, cache[x.device])

    return modulo.register_forward_hook(hook)


@torch.no_grad()
def medir_sensibilidad(
    model_dir: Path,
    calib_file: Path,
    profile_path: Optional[str],
    rfn_levels: List[float],
    max_length: int,
    prompt_index: int,
    device: str,
    out_path: Path,
    limite_tensores: int = 0,
    draws: int = 1,
    offload: bool = False,
) -> None:
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, AutoConfig

    print(f"  [*] Cargando modelo denso ({model_dir.name}) en {device}...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    if offload:
        # Denso demasiado grande para GPU+RAM juntas (p.ej. MiniMax-H3-TextEncoder-text,
        # 50GB en bf16 sobre 16GB VRAM): mismo patron que
        # la calibracion de LLM (cargar_modelo_denso) -- device_map="auto" +
        # offload a disco, con margen de RAM reservado para overhead de Python/hooks.
        # Usa AutoModelForCausalLM (no AutoModel) porque device_map="auto" con
        # accelerate.dispatch_model necesita el punto de entrada completo del
        # checkpoint; se toma hidden_states[-1] via output_hidden_states=True en vez
        # de .last_hidden_state (que no existe en la salida de un *ForCausalLM).
        import psutil
        offload_dir = ROOT / "models-work" / "offload_sc_measure"
        offload_dir.mkdir(parents=True, exist_ok=True)
        config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
        ram_libre_gb = psutil.virtual_memory().available / (1024 ** 3)
        ram_utilizable_gb = max(ram_libre_gb - 6.0, 2.0)
        max_memory = None
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            max_memory = {0: f"{vram_gb - 1.0:.0f}GiB", "cpu": f"{ram_utilizable_gb:.0f}GiB"}
            print(f"  [*] Offload activado. max_memory: GPU0={max_memory[0]} cpu={max_memory['cpu']}  "
                  f"disco={offload_dir}")
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), config=config, torch_dtype=torch.bfloat16, device_map="auto",
            max_memory=max_memory, offload_folder=str(offload_dir), offload_state_dict=True,
            low_cpu_mem_usage=True, trust_remote_code=True,
        )
    else:
        model = AutoModel.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16).to(device)
    model.eval()
    print(f"  [OK] Modelo cargado en {time.time() - t0:.1f}s")

    profile_rules = _cargar_reglas_bypass(profile_path)
    candidatos = [
        (nombre, param) for nombre, param in model.named_parameters()
        if _es_candidato(nombre, param, profile_rules)
    ]
    if limite_tensores > 0:
        candidatos = candidatos[:limite_tensores]
    print(f"  [*] Tensores candidatos (mismo criterio que compiler.py): {len(candidatos)}")

    def _hidden(out):
        # AutoModel -> .last_hidden_state directo. AutoModelForCausalLM (modo
        # --offload) no tiene ese atributo -- se pide output_hidden_states=True
        # y se toma la ultima capa de la tupla (equivalente).
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            return out.last_hidden_state
        return out.hidden_states[-1]

    lineas = [l.strip() for l in open(calib_file, "r", encoding="utf-8") if l.strip()]
    prompt = lineas[prompt_index]
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
    print(f"  [*] Prompt de sonda ({len(inputs['input_ids'][0])} tokens): {prompt[:80]}...")

    salida_ref = _hidden(model(**inputs, output_hidden_states=offload)).detach().float()
    print(f"  [OK] Referencia limpia capturada. Shape={tuple(salida_ref.shape)}")
    # Suelo numerico: dos forwards limpios identicos deberian dar mse ~0. Si no, cualquier mse
    # medido por debajo de este suelo es ruido del propio forward, no sensibilidad.
    salida_ref2 = _hidden(model(**inputs, output_hidden_states=offload)).detach().float()
    mse_suelo = F.mse_loss(salida_ref2, salida_ref).item()
    print(f"  [*] Suelo numerico (2 forwards limpios): mse={mse_suelo:.3e}  (var salida={salida_ref.var().item():.3e})")
    lector = _LectorPesos(model_dir)

    resultados = []
    ya_medidos = set()
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            previo = json.load(f)
        resultados = previo.get("results", [])
        ya_medidos = {r["key"] for r in resultados}
        print(f"  [*] Reanudando: {len(ya_medidos)} tensores ya medidos en {out_path.name}")

    gen_ruido = torch.Generator("cpu")
    t_ini = time.time()
    n_total = len(candidatos)
    n_hecho = 0

    for nombre, param in candidatos:
        n_hecho += 1
        if nombre in ya_medidos:
            continue

        modulo = model.get_submodule(nombre.rsplit(".", 1)[0])
        original_norm = max(lector.norma(nombre), 1e-12)
        niveles = []
        for rfn_objetivo in rfn_levels:
            mses, coss, rfns_reales = [], [], []
            for draw in range(draws):
                gen_ruido.manual_seed(zlib.crc32(f"{nombre}|{rfn_objetivo}|{draw}".encode()))
                ruido = _ruido_rfn(tuple(param.shape), original_norm, rfn_objetivo, gen_ruido)
                rfns_reales.append(ruido.norm().item() / original_norm)

                h = _con_ruido_en_salida(modulo, ruido)
                try:
                    salida_ruidosa = _hidden(model(**inputs, output_hidden_states=offload)).detach().float()
                finally:
                    h.remove()
                mses.append(F.mse_loss(salida_ruidosa, salida_ref).item())
                coss.append(F.cosine_similarity(
                    salida_ruidosa.flatten().unsqueeze(0), salida_ref.flatten().unsqueeze(0)
                ).item())

            mse_media = sum(mses) / len(mses)
            mse_std = (sum((m - mse_media) ** 2 for m in mses) / len(mses)) ** 0.5 if draws > 1 else 0.0
            niveles.append({
                "rfn_objetivo": rfn_objetivo,
                "rfn_real": sum(rfns_reales) / len(rfns_reales),
                "mse": mse_media,
                "mse_std": mse_std,
                "cos_sim": sum(coss) / len(coss),
                "draws": draws,
            })

        resultados.append({"key": nombre, "numel": param.numel(), "shape": list(param.shape), "levels": niveles})

        if n_hecho % 10 == 0 or n_hecho == n_total:
            transcurrido = time.time() - t_ini
            eta = transcurrido / max(n_hecho, 1) * (n_total - n_hecho)
            print(f"    [{n_hecho}/{n_total}] {nombre[:50]:<50} mse@rfn{rfn_levels[0]}={niveles[0]['mse']:.3e} "
                  f"({transcurrido:.0f}s transcurridos, ETA {eta:.0f}s)")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({
                    "modelo": str(model_dir), "calib_file": str(calib_file),
                    "prompt_index": prompt_index, "rfn_levels": rfn_levels, "mse_suelo": mse_suelo,
                    "results": resultados,
                }, f, indent=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "modelo": str(model_dir), "calib_file": str(calib_file),
            "prompt_index": prompt_index, "rfn_levels": rfn_levels, "mse_suelo": mse_suelo,
            "results": resultados,
        }, f, indent=2)
    print(f"  [OK] Sensibilidad medida para {len(resultados)} tensores -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--calib-file", required=True)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--rfn-levels", default="0.01,0.03,0.1")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--prompt-index", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--offload", action="store_true",
                     help="Denso demasiado grande para GPU+RAM juntas: device_map='auto' + offload a disco "
                          "(mismo patron de carga de la calibracion de LLM para Qwen3.8-27B). Mas lento.")
    args = ap.parse_args()

    rfn_levels = [float(x) for x in args.rfn_levels.split(",")]
    print("=" * 90)
    print("  MEDICION DE SENSIBILIDAD POR TENSOR (salida real, estilo EXL3) -- LLM/TEXT-ENCODER")
    print("=" * 90)
    print(f"  Niveles rfn sondeados: {rfn_levels}")

    medir_sensibilidad(
        model_dir=Path(args.model_dir),
        calib_file=Path(args.calib_file),
        profile_path=args.profile,
        rfn_levels=rfn_levels,
        max_length=args.max_length,
        prompt_index=args.prompt_index,
        device=args.device,
        out_path=Path(args.out),
        limite_tensores=args.limit,
        draws=args.draws,
        offload=args.offload,
    )


if __name__ == "__main__":
    main()
