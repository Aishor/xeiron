# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
embeds_krea2_vl.py
===============================================================================
Embeddings de Krea2 CON IMAGEN DE REFERENCIA pasada por la torre de vision del codificador (Qwen3VLModel completo), en el formato de
`precompute_embeddings.py` ((1,1024,12,2560) + mascara; prefijo de sistema fuera; sufijo del asistente en las 5 ultimas posiciones),
para batch_tribunal.py --embeds-dir. Cada prompt se empareja con su imagen de validacion: prompt_NNN_*.png -> linea NNN del fichero de prompts.
    --xeiron F       codificador cuantizado (sin el: bf16 de --base)
    --sin-imagen     mismo prompt sin imagen (control: demuestra que la imagen cambia el condicionamiento)
Escribe tambien <out>/prompts_vl.txt con los prompts elegidos en el orden de los ids de salida.
No es el pipeline de edicion de Ostris (parche de latentes de referencia + LoRA): es solo el condicionamiento a traves del codificador.
===============================================================================
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--xeiron", default=None)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--imagenes", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--lado-vlm", type=int, default=384, help="lado al que se reduce la imagen para el VLM (los nodos de la comunidad usan ~384x384)")
    ap.add_argument("--sin-imagen", action="store_true")
    a = ap.parse_args()

    from PIL import Image
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModel, AutoTokenizer, Qwen2VLImageProcessor
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from precompute_embeddings import generate_slug
    from nucleo.transformer.tools.evaluar_te_salida import _KREA_CAPAS, _KREA_PREFIJO_TOK, _KREA_PREFIX, _KREA_SUFFIX

    prompts = [l.strip() for l in Path(a.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    imgs = sorted(p for p in Path(a.imagenes).iterdir() if p.suffix.lower() in (".png", ".jpg"))[:a.limit]
    cfg = AutoConfig.from_pretrained(a.base)
    tok = AutoTokenizer.from_pretrained(a.base)
    vc = cfg.vision_config
    proc = Qwen2VLImageProcessor(patch_size=vc.patch_size, merge_size=vc.spatial_merge_size, temporal_patch_size=vc.temporal_patch_size,
                                 image_mean=[0.5] * 3, image_std=[0.5] * 3, do_resize=False)
    if a.xeiron:
        from nucleo.transformer.Code_Triton.dequantizer import cargar_modelo as _cargar
        with init_empty_weights():
            m = AutoModel.from_config(cfg, dtype=torch.bfloat16)
        _cargar(m, a.xeiron, device="cuda", verify_sha=True, stream_layers=False, embed_en_cpu=False)
        for mod in m.modules():
            for n, b in list(mod._buffers.items()):
                if b is not None and b.device.type == "cpu":
                    mod._buffers[n] = b.to("cuda")
    else:
        m = AutoModel.from_pretrained(a.base, dtype=torch.bfloat16).to("cuda")
    m.eval()
    if any(p.is_meta for p in m.parameters()):
        sys.exit("[ERROR] parametros en 'meta' tras cargar")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    elegidos = []
    for seq, f in enumerate(imgs, 1):
        idx = int(re.match(r"prompt_(\d+)_", f.name).group(1))
        p = prompts[idx - 1]
        elegidos.append(p)
        pref = _KREA_PREFIX
        if a.sin_imagen:
            ids = tok(pref + p, return_tensors="pt", add_special_tokens=False).input_ids
            extra = {}
        else:
            im = Image.open(f).convert("RGB").resize((a.lado_vlm, a.lado_vlm), Image.BICUBIC)
            r = proc(images=[im], return_tensors="pt")
            n_tok = int(r["image_grid_thw"].prod().item() // (vc.spatial_merge_size ** 2))
            ids = tok(pref + "<|vision_start|>" + "<|image_pad|>" * n_tok + "<|vision_end|>" + p, return_tensors="pt", add_special_tokens=False).input_ids
            extra = {"pixel_values": r["pixel_values"].to("cuda", torch.bfloat16), "image_grid_thw": r["image_grid_thw"].to("cuda")}
        suf = tok(_KREA_SUFFIX, return_tensors="pt", add_special_tokens=False).input_ids
        ids = torch.cat([ids, suf], dim=1).to("cuda")
        if extra:
            extra["mm_token_type_ids"] = (ids == cfg.image_token_id).long()
        with torch.no_grad():
            hs = m(input_ids=ids, output_hidden_states=True, **extra).hidden_states
        q = torch.stack([hs[j][0] for j in _KREA_CAPAS], dim=1)[_KREA_PREFIJO_TOK:]      # (T, 12, D)
        nsuf = suf.shape[1]
        emb = torch.zeros(1, 1024, q.shape[1], q.shape[2], dtype=torch.bfloat16)
        mask = torch.zeros(1, 1024, dtype=torch.bool)
        cuerpo = q[:-nsuf].cpu()
        if cuerpo.shape[0] + nsuf > 1024:
            sys.exit(f"[ERROR] {f.name}: {cuerpo.shape[0] + nsuf} tokens > 1024")
        emb[0, :cuerpo.shape[0]] = cuerpo.to(torch.bfloat16)
        emb[0, 1024 - nsuf:] = q[-nsuf:].cpu().to(torch.bfloat16)
        mask[0, :cuerpo.shape[0]] = True
        mask[0, 1024 - nsuf:] = True
        torch.save({"prompt_embeds": emb, "prompt_embeds_mask": mask}, out / f"prompt_{seq:03d}_{generate_slug(p)}_embeds.pt")
        print(f"[{seq:2d}/{len(imgs)}] {f.name[:44]:44s} tokens {ids.shape[1]} (cuerpo {cuerpo.shape[0]})", flush=True)
    (out / "prompts_vl.txt").write_text("\n".join(elegidos) + "\n", encoding="utf-8")
    print(f"[OK] {len(imgs)} embeddings en {out}")


if __name__ == "__main__":
    main()
