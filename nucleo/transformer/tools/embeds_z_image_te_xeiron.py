# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
embeds_z_image_te_xeiron.py
===============================================================================
Paso 1 del tribunal del codificador de texto de Z-Image-Turbo (Qwen3-4B).

Con un codificador `.xeiron` (o el bf16 denso con --bf16) calcula los embeddings de los prompts como lo hace ZImagePipeline
(plantilla de chat con enable_thinking=True, hidden_states[-2], solo tokens reales) y los guarda con el MISMO formato que
`precompute_embeddings.py`: se copia cada fichero bf16 de --src-embeds y se sustituye `prompt_embeds`. Asi `batch_tribunal.py
--embeds-dir` puede renderizar con el mismo DiT y solo cambia el codificador.

Ademas mide, por variante: tiempo de carga, VRAM del modelo y pico durante la codificacion, tiempo por prompt (mediana, tras un
calentamiento) y fidelidad frente al bf16 guardado (error relativo por token despues de la RMSNorm del DiT, coseno). Escribe
`<out-dir>/medidas.json`. No sirve el SQNR global: 1-3 tokens con activaciones masivas dominan el error.
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

MIB = 1024 * 1024


def _sync():
    torch.cuda.synchronize()


class _GrafoPrefill:
    """Forward del codificador capturado en un CUDA Graph por tramo de longitud. Con atencion causal, rellenar a la DERECHA no cambia
    las salidas de los tokens reales; cada tramo se verifica contra el forward eager antes de usarse."""

    def __init__(self, base, dev, pad_id, tramo, selector=None):
        import torch
        self.torch, self.base, self.dev, self.pad, self.tramo = torch, base, dev, pad_id, tramo
        self.selector = selector or (lambda hs: hs[-2])     # de los hidden_states a la salida que se consume (con eje de batch delante)
        self.g = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.ok = True
        try:    # los buffers de x del GEMM int8 los capturan los grafos: no vaciarlos al cambiar de forma (illegal memory access en el replay)
            from nucleo.transformer.Code_Triton import gemm_xeiron as _gx
            _gx._XBUF_MAX = 1 << 30
        except Exception:
            pass

    def _fwd(self, ids):
        return self.selector(self.base(input_ids=ids, output_hidden_states=True).hidden_states)

    def _rellenar(self, ids, L):
        sid = self.torch.full((1, L), self.pad, dtype=ids.dtype, device=self.dev)
        sid[:, : ids.shape[1]] = ids
        return sid

    def preparar(self, ids):
        """Captura (si falta) el grafo del tramo de ids y lo verifica. Devuelve False si hay que usar eager."""
        torch = self.torch
        T = ids.shape[1]
        L = -(-T // self.tramo) * self.tramo
        if L in self.g:
            return self.ok
        if not self.ok:
            return False
        try:
            sid = self._rellenar(ids, L)
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st), torch.no_grad():
                for _ in range(2):
                    self._fwd(sid)
            torch.cuda.current_stream().wait_stream(st)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(g, pool=self.pool):
                out = self._fwd(sid)
            torch.cuda.synchronize()
            g.replay()
            torch.cuda.synchronize()
            with torch.no_grad():
                ref = self._fwd(ids)[0].float()
            got = out[0, :T].float()
            rel = ((ref - got).norm() / ref.norm().clamp(min=1e-30)).item()
            print(f"[grafo] tramo {L} tokens: error relativo del grafo vs eager {rel:.2e}", flush=True)
            if rel > 2e-2:   # bf16 y A8-S dan 6e-3 a 1e-2 por el orden de las sumas; A3/A4-S pasaban de 1e-2 en el tramo de 640 y caian a eager
                print("[grafo] AVISO: el grafo no coincide con el forward eager; se usa eager", flush=True)
                self.ok = False
                return False
            self.g[L] = (g, sid, out)
            return True
        except Exception as e:                                 # noqa: BLE001 - cualquier fallo de captura: volver a eager
            print(f"[grafo] AVISO: captura fallida ({type(e).__name__}: {e}); se usa eager", flush=True)
            self.ok = False
            return False

    def correr(self, ids):
        T = ids.shape[1]
        L = -(-T // self.tramo) * self.tramo
        g, sid, out = self.g[L]
        sid.fill_(self.pad)
        sid[:, :T] = ids
        g.replay()
        return out[0, :T]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xeiron", default=None, help="codificador .xeiron")
    ap.add_argument("--gguf", default=None, help="codificador GGUF (se carga con transformers, que lo descuantiza a bf16: sirve para FIDELIDAD, no para velocidad)")
    ap.add_argument("--sin-grafo", action="store_true", help="forward eager (sin CUDA Graph); por defecto se captura un grafo por tramo de longitud")
    ap.add_argument("--tramo", type=int, default=64, help="los prompts se rellenan a la derecha hasta un multiplo de este numero de tokens")
    ap.add_argument("--reps", type=int, default=5, help="repeticiones del forward por prompt para el tiempo (mediana)")
    ap.add_argument("--bf16", action="store_true", help="en vez de un .xeiron, mide el Qwen3-4B denso bf16 (--base)")
    ap.add_argument("--base", required=True, help="directorio del Qwen3-4B denso (tokenizer/config; con --bf16 tambien los pesos)")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--ref-embeds", default=None, help="embeddings de la variante de REFERENCIA (p. ej. emb_A8-S); si se da, la fidelidad se mide contra ellos y no contra --src-embeds")
    ap.add_argument("--src-embeds", required=True, help="embeddings bf16 de partida (precompute_embeddings.py)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--etiqueta", default=None)
    ap.add_argument("--tok-err-max", type=float, default=0.5,
                    help="solo comprueba ALINEACION (un embedding desalineado da ~1,0); no es un umbral de calidad")
    a = ap.parse_args()
    if sum(map(bool, (a.xeiron, a.bf16, a.gguf))) != 1:
        sys.exit("[ERROR] indica exactamente uno de --xeiron, --gguf o --bf16")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from nucleo.transformer.tools.evaluar_te_salida import _entradas, _salida, _rms_peso_z_image, _rmsnorm

    prompts = [l.strip() for l in Path(a.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        prompts = prompts[:a.limit]
    src, out = Path(a.src_embeds), Path(a.out_dir)
    refd = Path(a.ref_embeds) if a.ref_embeds else None
    out.mkdir(parents=True, exist_ok=True)

    torch.cuda.empty_cache()
    base_vram = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    if a.bf16:
        tok = AutoTokenizer.from_pretrained(a.base)
        m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).cuda().eval()
        etiqueta = a.etiqueta or "bf16"
    elif a.gguf:
        gp = Path(a.gguf)
        tok = AutoTokenizer.from_pretrained(a.base)
        m = AutoModelForCausalLM.from_pretrained(str(gp.parent), gguf_file=gp.name, dtype=torch.bfloat16).cuda().eval()
        etiqueta = a.etiqueta or gp.stem
    else:
        from nucleo.transformer.tools.generate_qwen_xeiron import cargar_modelo_xeiron
        tok, m = cargar_modelo_xeiron(a.xeiron, a.base, device="cuda")
        etiqueta = a.etiqueta or Path(a.xeiron).stem
    _sync()
    carga_s = time.perf_counter() - t0
    dev = next(p for p in m.parameters() if p.device.type == "cuda").device
    vram_modelo = (torch.cuda.memory_allocated() - base_vram) / MIB
    pico_carga = (torch.cuda.max_memory_allocated() - base_vram) / MIB

    # calentamiento: compila kernels y llena cachés; no cuenta en los tiempos
    _salida(m, _entradas(tok, prompts[0], "z_image", dev), "z_image")
    _sync()
    torch.cuda.reset_peak_memory_stats()

    w_rms = _rms_peso_z_image()
    filas, ms, ms_cpu, ntok, ms_eager = [], [], [], [], []
    grafo = None
    for i, p in enumerate(prompts, start=1):
        cand = sorted(src.glob(f"prompt_{i:03d}_*_embeds.pt"))
        if not cand:
            sys.exit(f"[ERROR] falta el embedding bf16 del prompt {i} en {src}")
        d = torch.load(cand[0], map_location="cpu", weights_only=False)
        if refd is not None:
            cr = sorted(refd.glob(cand[0].name))
            if not cr:
                sys.exit(f"[ERROR] falta el embedding de referencia del prompt {i} en {refd}")
            ref = torch.load(cr[0], map_location="cpu", weights_only=False)["prompt_embeds"].float()
        else:
            ref = d["prompt_embeds"].float()
        ids = _entradas(tok, p, "z_image", dev)
        # Tiempo separado: forward en GPU (sin copia a CPU) y copia a CPU aparte.
        base = m.model if hasattr(m, "model") and hasattr(m.model, "layers") else m
        if grafo is None and not a.sin_grafo:
            grafo = _GrafoPrefill(base, dev, tok.pad_token_id if tok.pad_token_id is not None else 0, a.tramo)
        usa_grafo = grafo is not None and grafo.preparar(ids)
        if i == 1:                                     # forward eager de referencia para el informe (una vez)
            er = []
            for _r in range(max(1, a.reps)):
                _sync()
                t = time.perf_counter()
                with torch.no_grad():
                    base(input_ids=ids, output_hidden_states=True)
                _sync()
                er.append((time.perf_counter() - t) * 1000)
            ms_eager.append(sorted(er)[len(er) // 2])
        reps = []
        for _r in range(max(1, a.reps)):
            _sync()
            t = time.perf_counter()
            with torch.no_grad():
                hs_gpu = grafo.correr(ids) if usa_grafo else base(input_ids=ids, output_hidden_states=True).hidden_states[-2][0]
            _sync()
            reps.append((time.perf_counter() - t) * 1000)
        ms.append(sorted(reps)[len(reps) // 2])
        t = time.perf_counter()
        q = hs_gpu.float().cpu()                 # (T, D) float, en CPU
        _sync()
        ms_cpu.append((time.perf_counter() - t) * 1000)
        del hs_gpu
        ntok.append(int(q.shape[0]))
        if q.shape != ref.shape:
            sys.exit(f"[ERROR] prompt {i}: forma {tuple(q.shape)} frente a {tuple(ref.shape)} del bf16 guardado")
        rr, qq = (_rmsnorm(ref, w_rms), _rmsnorm(q, w_rms)) if w_rms is not None else (ref, q)
        et = (rr - qq).pow(2).sum(-1) / rr.pow(2).sum(-1).clamp(min=1e-30)
        med = et.median().item()
        if med > a.tok_err_max:
            sys.exit(f"[ERROR] prompt {i}: mediana de error relativo por token {med:.3f}: embeddings desalineados, no se escribe")
        cos = torch.nn.functional.cosine_similarity(ref, q, dim=-1)
        filas.append({"prompt": i, "tokens": ntok[-1], "err_tok_mediana": med, "err_tok_p95": et.quantile(0.95).item(),
                      "sqnr_tok_db": -10 * math.log10(max(et.mean().item(), 1e-30)),
                      "cos_medio": cos.mean().item(), "cos_min": cos.min().item(), "ms": ms[-1]})
        rb = d["prompt_embeds"].float()                    # embedding bf16 (--src-embeds): base del analisis del codificador
        if refd is not None:
            rbn = _rmsnorm(rb, w_rms) if w_rms is not None else rb
            eb = (rbn - qq).pow(2).sum(-1) / rbn.pow(2).sum(-1).clamp(min=1e-30)
            filas[-1]["sqnr_bf16_db"] = -10 * math.log10(max(eb.mean().item(), 1e-30))
            filas[-1]["cos_bf16"] = torch.nn.functional.cosine_similarity(rb, q, dim=-1).mean().item()
        else:
            filas[-1]["sqnr_bf16_db"], filas[-1]["cos_bf16"] = filas[-1]["sqnr_tok_db"], filas[-1]["cos_medio"]
        d["prompt_embeds"] = q.to(d["prompt_embeds"].dtype)
        torch.save(d, out / cand[0].name)
        print(f"[{i:3d}/{len(prompts)}] {ntok[-1]:4d} tok | {ms[-1]:6.1f} ms | err/token mediana {med:.4f} p95 {filas[-1]['err_tok_p95']:.4f} "
              f"| cos medio {filas[-1]['cos_medio']:.4f}", flush=True)

    pico = (torch.cuda.max_memory_allocated() - base_vram) / MIB
    ms_s = sorted(ms)
    res = {
        "etiqueta": etiqueta, "xeiron": a.xeiron, "fidelidad_contra": (str(refd) if refd else "bf16 (--src-embeds)"), "n_prompts": len(prompts),
        "carga_s": carga_s, "vram_modelo_mib": vram_modelo, "vram_pico_codificar_mib": pico, "vram_pico_carga_mib": pico_carga,
        "ms_mediana": ms_s[len(ms_s) // 2], "ms_copia_cpu_mediana": sorted(ms_cpu)[len(ms_cpu) // 2],
        "ms_nota": "ms_* = forward en GPU sin copia a CPU; la copia va aparte en ms_copia_cpu_mediana", "ms_media": sum(ms) / len(ms), "ms_max": ms_s[-1],
        "ms_por_token_mediana": sorted(x / n for x, n in zip(ms, ntok))[len(ms) // 2],
        "err_tok_mediana_media": sum(f["err_tok_mediana"] for f in filas) / len(filas),
        "sqnr_tok_db_medio": sum(f["sqnr_tok_db"] for f in filas) / len(filas),
        "cos_medio": sum(f["cos_medio"] for f in filas) / len(filas),
        "sqnr_bf16_db_medio": sum(f["sqnr_bf16_db"] for f in filas) / len(filas),
        "cos_bf16_medio": sum(f["cos_bf16"] for f in filas) / len(filas),
        "tamano_fichero_gib": (Path(a.xeiron or a.gguf).stat().st_size / 2**30) if (a.xeiron or a.gguf) else None,
        "es_gguf_descuantizado": bool(a.gguf), "reps": a.reps,
        "cuda_graph": bool(grafo is not None and grafo.ok and grafo.g), "ms_eager_primer_prompt": (ms_eager[0] if ms_eager else None),
        "prompts": filas,
    }
    (out / "medidas.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[OK] {etiqueta}: carga {carga_s:.1f} s | VRAM modelo {vram_modelo:.0f} MiB, pico {pico:.0f} MiB | mediana {res['ms_mediana']:.1f} ms/prompt "
          f"| SQNR por token {res['sqnr_tok_db_medio']:.2f} dB | coseno {res['cos_medio']:.4f}")


if __name__ == "__main__":
    main()
