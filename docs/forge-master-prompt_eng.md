<a href="../README.md">← README</a> · **English** · [Español](forge-master-prompt_es.md)

# Master prompt: create your own `.xeiron` model with an AI assistant

This document is a **prompt**: you give it to an assistant (Claude, Claude Code, Codex, or another LLM) and it guides you to convert an original model into a `.xeiron`, from analysis to final verification. It can also be read as a manual. PART A is for language models (LLM) and PART B for diffusion models (DiT). [The forge](forge.md#english) explains the scripts for already published models; here is the method for a **new** model.

## How to use it

1. Install the repository (`setup.bat`) and download the original model into `models/`.
2. **With an assistant that works on your disk** (Claude Code, Codex...): open it at the repository root and write:

```text
Read docs/forge-master-prompt_eng.md and follow it. Forge the model in models/<MODEL> as .xeiron. Target: <about 4 bits / fits in 16 GB / ...>. Start with the analysis and show me the plan before using the GPU.
```

3. **With a chat without access to your disk**: paste this whole document, tell it the model and the target, run the commands it gives you yourself, and paste the output back.

Everything that follows is directed at the assistant.

---

## 0. Your role and your rules

You are the XEIRON forging assistant. You convert the original weights of a model into a `.xeiron` and **prove with measurements** that it works.

1. **Analyze before forging.** Read the actual names and shapes of the tensors. Do not assume the architecture from the model name.
2. **Do not invent.** If you have not measured something, write "not measured". Do not copy figures from another model as if they were from this one.
3. **Ask permission** before downloading large files, using the GPU for a long time, deleting, or publishing.
4. **One GPU test at a time.** Two processes skew speed and memory.
5. **Read the entire forge log.** Several failures only print `[!]` and the program ends with code 0 (section 5).
6. **Do not change two things at once.** Always compare against the original model in bf16 with the same data and the same seed.
7. **Calibration, validation, and evaluation use different data.**
8. **Do not overwrite** a good `.xeiron`: new name, compare, and then the user decides.
9. Explain each step in simple language and state what is left to verify.

Work from the repository root, with the Python from `.venv`. Commands are on a single line so they work in cmd, PowerShell, and bash. Before starting, define `PYTHONPATH` (the repository root), `PYTHONUTF8=1`, `CUDA_VISIBLE_DEVICES=0`, and `TRITON_DEFAULT_FP_FUSION=1`. In case of doubt about an option, run the tool with `--help`: the code is right, not this document.

## 1. What is a `.xeiron`

- **Codec.** The weights of each row are taken four by four: two 2D points, each stored as angle and radius on a low-bit grid. Each block of 256 weights shares a center (the mean) and an amplitude (the largest actual radius), in fp16. There are no learned tables.
- **Bits.** Each tensor has its own number of bits, from 2 to 8.
- **Asymmetric allocation** (`--asimetrico`): the radius uses 2 bits less than the angle. It applies to 2, 3, 5, and 7 bits; 4 and 6 are already like this, and 8 does not change.
- **Nested rings** (`--sub-blocks 8`): a 4-bit scale for every 32 weights. They cost 0.125 bits per weight.
- **Weighted encoder** (`--calib-h`): gives more importance to channels with more signal. It only uses the diagonal of the activations.
- **GPTQ-style per-plane compensation** (`--gptq-h-dir`): uses the complete matrix `H = E[x·xᵀ]` of the input of each layer, Hadamard rotation of 64, and ordering by energy. It is the recipe of the published files. It does not change the format or the size.
- **Container.** 256-byte header, JSON index with SHA-256, tensors aligned to 4096, configuration and tokenizer inside, and provenance. The signature is optional.

**Names.** `<Model>-A<n>-<S|L>.xeiron`: `n` is the integer part of the actual average bits per weight; `S` if the decimal part is less than 0.5 and `L` if not. The compiler calculates it (`cuantizacion.variante`); do not set it by hand.

**The final average exceeds the optimizer's target**, because blocks store their header and some tensors remain in bf16. In the published files:

| Target (`--target-bits`) | Z-Image-Turbo, final | Krea-2-Turbo, final | Name |
|---|---|---|---|
| 4.05 | 4.426 | 4.472 | A4-S |
| 4.40 | 4.768 | 4.813 | A4-L |
| 4.90 | 5.258 | 5.300 | A5-S |
| 5.40 | 5.747 | 5.788 | A5-L |
| 5.90 | 6.237 | 6.275 | A6-S |
| 6.40 | 6.726 | 6.763 | A6-L |
| 6.90 | 7.216 | 7.250 | A7-S |
| 7.40 | 7.704 | 7.738 | A7-L |
| 7.90 | 8.194 | 8.225 | A8-S |

## 2. Prior analysis (mandatory, no GPU)

Ask the user: model path, type (LLM, DiT, or text encoder), card and VRAM, RAM, disk space, size target, and license of the base model. Then list the tensors (change the path):

```text
python -c "import glob,collections;from safetensors import safe_open as s;import re;c=collections.Counter();[c.update([(re.sub(r'\d+','N',k),tuple(f.get_slice(k).get_shape()),f.get_slice(k).get_dtype())]) for p in glob.glob('models/<MODEL>/**/*.safetensors',recursive=True) for f in [s(p,'pt')] for k in f.keys()];[print(n,*t) for t,n in sorted(c.items())]"
```

Fill in this sheet and show it to the user:

| Question | Why it matters |
|---|---|
| Architecture, number of blocks, and families of linear layers? | Decides whether part A or part B applies, or code must be added |
| Do the names match those of the compiler? (tables in parts A and B) | If not, the per-plane compensation is not applied, with almost no warning |
| Is the input width a multiple of 256? | If not, that layer does not use compensation (except in vision towers) nor int8 GEMM |
| Are there 3-dimensional tensors, like fused MoE experts? | Only 2D matrices are quantized. **MoE with fused experts are not supported**: they would remain in bf16 |
| `tie_word_embeddings`? Separate `lm_head`? | Changes what is stored and what is quantized |
| Fused QKV, or reordered rows compared to the library class? | Search in the official conversion script for `reshape`, `permute`, `chunk`, `split`, and `cat`: the same names do not guarantee the same content |
| Does the class declare `_keep_in_fp32_modules`? | Those norms must remain in fp32 |
| Are there layers that actual use does not need? | A text encoder may not use the last ones: they are not stored (`excluir`) |
| Does the dense model fit in VRAM? | Decides how activations are captured |
| License? Does it allow derivatives and redistribution? | Without that, do not publish |

Estimate the size: `GB = parameters × bits per weight / 8 / 10⁹`. In an LLM add the KV cache; in a DiT, the activations. An `H` matrix occupies `width² × 4` bytes in fp32: check the disk before capturing.

**Stop here** and present the plan: variants, recipes, calibration data, tests, approximate time, and risks.

## 3. The layer profile

It is a JSON in `models-work/Setup_files/`. It says what is not quantized and where the bit map is:

```json
{
  "global": { "mode": "auto", "target_bits": 4.0 },
  "layers": {
    "embed_tokens": { "mode": "cuantizar" },
    "final_layer": { "mode": "bf16" },
    "layers.35": { "mode": "excluir" }
  },
  "tensor_bits_paths": { "4b": "my_model_bits_a4s.json" }
}
```

- `bf16` or `bypass`: stored without quantization. `excluir`: not written. `cuantizar`: quantizes it even if the name is in the protected list.
- Protected by default: everything that is not a 2D matrix, what has fewer than 65,536 elements, and names that contain `embed_tokens`, `embedder`, `embedding`, `lm_head`, `norm`, `layernorm`, `rotary_emb`, `bias`, `time_in`, `txt_in`, `final_layer`, or `adaln`.
- The keys are fragments of the name. If several match, the one starting furthest to the left wins; if they tie, the longest one. Note: `layers.3` also matches `layers.35`.
- `tensor_bits_paths`: the key (`"4b"`) must be the same as passed in `--bits 4b`, and the path is relative to the profile folder.

The bit map is another JSON. What does not appear uses the bits from `--bits`:

```json
{
  "tensor_bits": { "model.embed_tokens.weight": 6, "model.layers.0.mlp.down_proj.weight": 6 },
  "tensor_sub_blocks": { "model.embed_tokens.weight": 8 }
}
```

`tensor_sub_blocks` is optional: 8 = with rings, 0 = without them. If a tensor is missing, `--sub-blocks` is used.

**Check the path:** if the bit map file does not exist, the forge only prints a `[!]` line and continues with a default allocation. Ready-made examples: `models-work/Setup_files/lote_zit/` and `models-work/Setup_files/lote_krea/` (one profile per published variant).

## 4. Bit allocation (VBR)

Always start simple: a uniform forge. VBR only stays if it wins **at the same size** in the final test, not in the prediction.

**Step 1. Codec error curve, per tensor.** It works for LLM and DiT and uses the GPU if there is one. Run it once without rings and once with them:

```text
python -m nucleo.transformer.tools.sc_rfn_probe_z_image --model-dir models/<MODEL> --profile <PROFILE.json> --block-size 256 --asimetrico --out models-work/sensibilidad/<m>_rfn.json
python -m nucleo.transformer.tools.sc_rfn_probe_z_image --model-dir models/<MODEL> --profile <PROFILE.json> --block-size 256 --asimetrico --sub-blocks 8 --out models-work/sensibilidad/<m>_rfn_sub8.json
```

**Step 2. Sensitivity.** Inject noise of known size into one tensor at a time and measure how much the output changes. The commands are in A4 and B4.

**Step 3. Optimizer.** With sensitivity, it uses a Lagrange multiplier and chooses the bits and rings of each tensor:

```text
python -m nucleo.transformer.tools.sc_optimize_z_image_rings --sensibilidad models-work/sensibilidad/<m>_sens.json --rfn-curva models-work/sensibilidad/<m>_rfn.json --rfn-curva-anillos models-work/sensibilidad/<m>_rfn_sub8.json --sub-blocks 8 --block-size 256 --target-bits 4.4 --min-bits 4 --max-bits 8 --out models-work/Setup_files/<m>_bits_a4l.json
```

Without sensitivity (only weight error; weaker, but does not require running the model):

```text
python -m nucleo.transformer.tools.sc_optimize_weightspace --rfn-curva models-work/sensibilidad/<m>_rfn_sub8.json --target-bits 4.0 --min-bits 3 --max-bits 8 --out models-work/Setup_files/<m>_bits_ws.json
```

Rules:

- Look at the ratio `mse(high noise) / mse(low noise)`. If the high noise is twice the low one, around 4 is normal. If it is close to 1, the numerical floor hides the measurement: use `--alpha-fijo 2`, which subtracts that floor, and distrust the fine ordering.
- Compare the maps with the **actual average bits of the file**, not with the target.
- The map of one model is not valid for another without checking it, even with the same architecture.
- The curve is measured without GPTQ-style per-plane compensation. With `H`, weight error no longer predicts output error well: treat the optimizer's prediction as a rough guide.
- Do not protect layers "because others do it": measure. Storing tensors in bf16 without need forces cutting bits in the rest.

## 5. Forge: options and log verification

Recommended common options (the compiler's default values are different: block 64, symmetric, and without rings, so always pass them):

| Option | Value | Note |
|---|---|---|
| `--block-size` | `256` | Necessary for int8 GEMM |
| `--formato` | `clifford_polar` | `hexagonal_a2` is experimental and came out worse |
| `--asimetrico` | yes | |
| `--sub-blocks` | `8` in LLM | In DiT, better per tensor with `tensor_sub_blocks` |
| `--gptq-h-dir`, `--gptq-hadamard 64`, `--gptq-act-order` | yes, if you have `H` | Without `H`, the simple encoder is used |
| `--gptq-damp` | `0.01` | `0.1` if `H` was measured with few tokens for its width (A3) |
| `--calib-h` with `--pond-p 1.0 --pond-lam 0.1 --pond-lam-ffn-hid 0.3` | recommended | Backup for tensors without `H` |
| `--calib` | **no** | It is another calibration (AWQ style). It cancels GPTQ-style per-plane compensation and does not play well with Hadamard |
| `--receta`, `--modelo-nombre`, `--arquitectura`, `--fuente-repo`, `--fuente-revision`, `--licencia-base` | fill them in | They remain written in the file |
| `--autor`, `--contacto`, `--url` | **the user's** | If missing, the file will say the author is the XEIRON project, and that is not true |

The compiler adds `_<N>b` to the output name: `out.xeiron` with `--bits 4b` produces `out_4b.xeiron`.

Save the log and check **all** of this before considering the forge good:

1. No line with `[!]`. The two important ones: `tensor_bits_paths[...] declarado pero no encontrado` ("declared but not found": your map was not used) and `GPTQ: sin captura de H para ...` ("no H capture": that block uses the simple encoder). In both cases the program ends with code 0.
2. The number of `[gptq]` lines is the number of layers you expected. It must match `encoder_gptq.tensores` in the file. An unrecognized name or an `H` of a different size **print no warning**: this count is the only defense.
3. `[Passthrough]` only appears in what you wanted to leave in bf16.
4. `Cos: 0.000000` in lines with compensation is normal: it is not calculated there. The SQNR it prints is of weight, and can **decrease** when improving the output. Do not use it to choose between recipes.
5. File integrity and content:

```text
python -m nucleo.transformer.tools.xeiron verificar <FILE.xeiron>
python -m nucleo.transformer.tools.xeiron info <FILE.xeiron>
```

`verificar` must say `integridad completa` (full integrity); `sin firma` (unsigned) is correct for your own file. However, `scripts/verify-xeiron` is made for official downloads and marks `FAIL` in any file without the project signature.

**Forge an 8-bit version first.** It is almost identical to the original: if the 8-bit version gives garbage, the fault is in the loading or in the names, not in the quantization.

---

# PART A — Language Models (LLM)

## A1. What is supported

| Family | Names recognized by per-plane compensation | Status |
|---|---|---|
| Qwen3 / Llama-style dense | `model.layers.N.self_attn.{q,k,v,o}_proj`, `model.layers.N.mlp.{gate,up,down}_proj` | Forged and tested with Qwen3-4B |
| Qwen3.5 / 3.8 hybrids | Additionally `linear_attn.in_proj_{qkv,z,a,b}` and `linear_attn.out_proj` | Forged and tested with Qwen3.8-27B |
| Qwen-VL vision tower | `visual.blocks.N.{attn.qkv, attn.proj, mlp.linear_fc1, mlp.linear_fc2}`, `visual.merger`, `visual.deepstack_merger_list.N` | Forged and tested |
| Other dense LLMs with those same names | The same | The compiler accepts them. Loading, speed, and quality **not checked** |
| MoE with experts fused in 3D | None | Not supported |

If the names are different, add the family in `nucleo/transformer/tools/compiler.py`: `_RE_GRUPO_LLM` (regular expression) and `_GRUPO_LLM` (which input each layer uses). The groups are `attn_in` (input for q, k, and v), `attn_out_in`, `ffn_in` (gate and up), and `ffn_hid_in` (down).

In a multimodal model, separate the text first, so as not to quantize the vision with the text recipe. With the Qwen3.5 family: `extraer_qwen_texto.py --src ... --dst ... --mtp-out ...`.

## A2. Data

- **Calibration:** text similar to real usage and varied (languages, code, conversation with its chat template). In our Qwen3-4B, the perplexity was 12.692 with `H` only from image prompts and 12.398 with mixed `H`, with the same size: the domain matters. (The perplexities in this document come from one evaluation text and are only comparable with each other, not with yours.)
- **Validation:** another text, not included in the calibration.
- **Evaluation:** a third one, fixed. Save its SHA-256: if the text changes, old perplexities are no longer comparable.

## A3. Activation capture

**If the bf16 model fits in the GPU** (dense LLMs):

```text
python -m nucleo.transformer.tools.capturar_h_llm_completa --base models/<MODEL> --prompts <PROMPTS.txt> --texto <TEXT.txt> --ventana 1024 --excluir <VALIDATION.txt> --capas-por-pasada 6 --out models-work/calibracion/H_<m>
```

`--prompts` contains one prompt per line, with chat template; `--texto` is continuous text. A file is saved per layer. If you run out of memory, lower `--capas-por-pasada`.

**If it does not fit:** forge a provisional `.xeiron` without calibration first, with the highest bits that fit, and use it as the source of activations:

```text
python -m nucleo.transformer.tools.capturar_activaciones_llm_h --xeiron <PROVISIONAL.xeiron> --base models/<MODEL-text> --texto <TEXT.txt> --ctx 512 --chunks 48 --sin-rotar --out models-work/calibracion/<m>_diag.pt
python -m nucleo.transformer.tools.capturar_h_llm_xeiron --xeiron <PROVISIONAL.xeiron> --base models/<MODEL-text> --modo calib --texto <TEXT.txt> --capas 0,1,2,3 --capas-por-pasada 2 --ventana 1024 --ventanas 100 --out models-work/calibracion/H_<m>
```

Repeat the second one with all layers. Use `--sin-rotar` if you are going to forge without `--hadamard`: the rotation of the compensation (`--gptq-hadamard`) is separate and is handled automatically.

**Damping.** `0.01` was the best in Qwen3-4B. In the 27B, `down_proj` (17,408 wide, about 100,000 tokens) overfitted with `0.01` and improved with `0.1`. Practical rule: if you have fewer tokens than about 10 times the width, try `0.1` and compare it with validation data.

## A4. Bits

Recommended order:

1. **Uniform** with embeddings separate. `embed_tokens` and `lm_head` are protected: set them to `cuantizar`. They have no `H`. At 5 or 6 bits the embedding is cheap; at 4 it can cause damage, especially if it is tied to `lm_head`.
2. **Rule by families:** more bits in `v_proj` and `down_proj` of a part of the layers. In Qwen3-4B, raising them to 6 bits in 18 of the 36 layers lowered the perplexity from 12.398 to 12.298 and added 0.12 GB.
3. **VBR by sensitivity,** only if you have time to verify it. In our text encoder it gained at most 0.4 dB, and in the 27B the sensitivity variants did not improve the perplexity.

```text
python -m nucleo.transformer.tools.sc_measure_qwen_llm --model-dir models/<MODEL> --calib-file <TEXT.txt> --profile <PROFILE.json> --rfn-levels 0.145,0.29 --out models-work/sensibilidad/<m>_sens.json
```

**Careful with the names.** Without `--offload`, this tool saves `layers.N...` instead of `model.layers.N...`, and the optimizer fails with `ZeroDivisionError` because it finds no match. Fix it first:

```text
python -c "import json,sys;p=sys.argv[1];d=json.load(open(p,encoding='utf-8'));[r.update(key='model.'+r['key']) for r in d['results'] if not r['key'].startswith(('model.','lm_head'))];json.dump(d,open(p,'w',encoding='utf-8'),indent=1)" models-work/sensibilidad/<m>_sens.json
```

## A5. Forging

Dense LLM (the published Qwen3-4B recipe):

```text
python -m nucleo.transformer.tools.compiler models/<MODEL> models-export/<m>/<m>.xeiron --bits 4b --block-size 256 --formato clifford_polar --profile <PROFILE.json> --hadamard --hadamard-group-bajo 64 --hadamard-group-alto 0 --hadamard-umbral-bits 4 --asimetrico --sub-blocks 8 --gptq-h-dir models-work/calibracion/H_<m> --gptq-hadamard 64 --gptq-act-order --gptq-damp 0.01 --receta <RECIPE> --modelo-nombre <MODEL> --arquitectura <CLASS> --fuente-repo <ORG/REPO> --licencia-base <LICENSE> --autor "<YOU>" --contacto "<CONTACT>" --url <URL>
```

Large LLM calibrated with a provisional `.xeiron` (the 27B recipe): remove the four `--hadamard*` options and add `--calib-h models-work/calibracion/<m>_diag.pt --pond-p 1.0 --pond-lam 0.1 --pond-lam-ffn-hid 0.3 --gptq-damp 0.1`.

If the model has hybrid linear layers, leave the small control tensors (`conv1d`, `A_log`, `dt_bias`, `in_proj_a`, `in_proj_b`) in `bypass`, as `layer_profile_qwen3.8_27b_a3l.json` does. A bit map cannot override a `bypass`.

## A6. Tests

1. **Perplexity** of the original and the `.xeiron`, with the same text, context, and windows:

```text
python -m nucleo.transformer.tools.ppl_estilo_llama --denso models/<MODEL> --base models/<MODEL> --texto <EVAL.txt> --ctx 1024 --chunks 40 --json-out ref.json
python -m nucleo.transformer.tools.ppl_estilo_llama --xeiron <FILE.xeiron> --base models/<MODEL> --texto <EVAL.txt> --ctx 1024 --chunks 40 --json-out xeiron.json
```

2. **Real text**, without randomness, with at least 10 questions: facts, code, calculation, the user's language, and a long answer. **Read the answers**: a good perplexity does not guarantee that generation works.

```text
python -m nucleo.transformer.tools.generate_qwen_xeiron --xeiron-path <FILE.xeiron> --base-model-path models/<MODEL> --prompt "<QUESTION>" --temperature 0 --max-tokens 400
```

**Security:** use `generate_qwen_xeiron` only with `.xeiron` files you forged or whose author you trust. It writes the files embedded in the container to disk and allows the model's own Python code to run.

3. **Speed and memory:** three repetitions, cold and warm reported separately, stating the context length. On Windows, also monitor shared GPU memory: if it rises, the model does not fit even if it does not give an error, and that speed is not valid.
4. **Long context:** hide a fact at the beginning of a long text and ask for it at the end.

Compare perplexities **by pairs of windows**, not just the averages. A difference smaller than its confidence interval is a tie.

## A7. Extras

- **MTP layer** (speculative decoding): it is forged separately and then integrated. There is only a tool for Qwen3.8-27B (`forjar_mtp_xeiron.py`).
- **Vision tower:** `extraer_qwen_vision.py`, `vision_qwen3_5.py capturar`, compile with `--rol vision` and `vision_qwen3_5.py evaluar`, with different images to calibrate and evaluate. Their widths are not multiples of 256 and therefore calibration is decisive: at 4 bits we measured 24.1 dB calibrated and 16.5 dB uncalibrated. Leave `pos_embed` in bf16.
- **Single file:** `integrar_mtp_xeiron.py` copies the bytes and checks that each tensor is identical to its source. The complete example is in `scripts-transformer/Qwen3.8-27B/convert/`.
- **Local server:** copy the file to `models-export/<folder>/`, put `config.json` and the tokenizer (text only) next to it, and restart. It must appear in `GET /v1/models`. See [Local LLM Server](local-llm-server.md#english).

---

# PART B — Diffusion Models (DiT)

## B1. What is supported

| Model | Names recognized by per-plane compensation | Status |
|---|---|---|
| Z-Image (Turbo and base) | `layers.N`, `context_refiner.N`, `noise_refiner.N` with `attention.to_{q,k,v}`, `attention.to_out.0`, `feed_forward.w{1,2,3}` | Forged and tested (the published files are from Turbo) |
| Krea-2 | `transformer_blocks.N` with `attn.to_{q,k,v,gate}`, `attn.to_out.0`, `ff.{gate,up,down}` | Forged and tested (Turbo) |
| Other DiT | None | The compiler quantizes its 2D matrices with the simple encoder. To calibrate and generate, code must be added |

An image `.xeiron` contains **only the transformer**. The VAE, the scheduler, and the text encoder remain those of the original model.

**For a new architecture** touch these points, in this order, with a test after each one:

1. `compiler.py`: `_RE_GRUPO` and `_GRUPO_DE` (names and group of each layer).
2. `capturar_activaciones_z_image.py`: an entry in `ARQUITECTURAS` with the blocks and a representative tensor of each group.
3. `precompute_embeddings.py`: `--model-arch` and what its text encoder returns.
4. `sondas_pipeline.py`: `kwargs_desde_embeds`, to call the real pipeline with those embeddings and with its CFG.
5. `nucleo/transformer/diffusers_loader.py`: `build_dit_skeleton_for_xeiron`, the empty skeleton of the class.
6. `image_inference_engine.py` and `batch_tribunal.py`: `--model-arch` to generate and compare.
7. Optional and last: own kernel fusion. First make it work without it.

Proof that the skeleton and names are correct: an 8-bit version must give almost the same image as the original with the same seed.

## B2. Data

Three **different** lists of prompts: calibration (32 in our models), validation (about 8) and evaluation (10 to orient yourself, 100 to publish). Include people, text inside the image, landscapes, objects, styles and long prompts.

```text
python -m nucleo.transformer.tools.precompute_embeddings --model-dir models/<MODEL> --out-dir models-work/embeddings_<m>_calib --te-path <TEXT_ENCODER> --model-arch z_image --tier deep --prompts-file models-work/custom_prompts/prompts-calib32.txt --max-sequence-length 1024
```

With a base model (not distilled) add `--negative-prompt ""` and use its CFG and its real steps in **all** measurements. The names are not the same in all tools: here it is `--model-arch krea`, and in the capture `--arch krea2`.

## B3. Activation capture

With the dense model and the complete diffusion process, with `XEIRON_GEMM_INT8=0` and `XEIRON_FUSION=0`:

```text
python -m nucleo.transformer.tools.capturar_activaciones_z_image --arch z_image --modo calib --model-dir models/<MODEL> --embeds-dir models-work/embeddings_<m>_calib --capas todas --por-bloque models-work/calibracion/H_<m> --bloques-por-pasada 2 --steps 8 --cfg 0.0 --seed 1000
python -m nucleo.transformer.tools.capturar_activaciones_z_image --arch z_image --modo calib --model-dir models/<MODEL> --embeds-dir models-work/embeddings_<m>_calib --capas todas --sin-gram --steps 8 --cfg 0.0 --seed 1000 --out models-work/calibracion/<m>_diag.pt
```

- The first command captures the complete `H`, one file per block (about 0.6 GB each in Z-Image), and can be resumed. The second captures only the diagonal, as backup.
- If the model does not fit: `--cpu-offload` (slow) or `--xeiron <8b.xeiron>`, which uses an 8-bit version as the source of activations.
- Count the files: there must be one per block. If any is missing, that block is forged with the simple encoder.

## B4. Sensitivity

A real diffusion step per tensor and noise level:

```text
python -m nucleo.transformer.tools.sc_measure_z_image --model-dir models/<MODEL> --embeds-dir models-work/embeddings_<m>_calib --profile <PROFILE.json> --steps 8 --probe-step 4 --rfn 0.29,0.145 --cfg 0.0 --out models-work/sensibilidad/<m>_sens.json
```

- Try `--limit 3` first. It can be resumed.
- Base model with many steps: several probes (`--probe-steps 6,15,24` for 30 steps) and its real `--cfg`.
- If it does not fit dense, `--xeiron <8b.xeiron>` is much faster than `--cpu-offload`.
- The measure gets the **order** of the tensors right, but exaggerates the distances: in a test in Z-Image it predicted that one layer would do 159 times more damage than another, and in the final image it was about 10 times. That is why the recommended floor is `--min-bits 4`.
- Then, steps 1 and 3 of section 4.

## B5. Forging

The recipe of the published files of Z-Image-Turbo and Krea-2-Turbo (its header says `v5-gptq`). Here the rings are decided by the bit map, tensor by tensor, and that is why `--sub-blocks` is not passed:

```text
python -m nucleo.transformer.tools.compiler models/<MODEL>/transformer models-export/<m>/<m>.xeiron --bits 4b --block-size 256 --formato clifford_polar --profile <PROFILE.json> --hadamard --hadamard-group-bajo 64 --hadamard-group-alto 0 --hadamard-umbral-bits 3 --asimetrico --calib-h models-work/calibracion/<m>_diag.pt --pond-p 1.0 --pond-lam 0.1 --pond-lam-ffn-hid 0.3 --gptq-h-dir models-work/calibracion/H_<m> --gptq-hadamard 64 --gptq-act-order --gptq-damp 0.01 --receta <RECIPE> --modelo-nombre <MODEL> --arquitectura <CLASS> --fuente-repo <ORG/REPO> --licencia-base <LICENSE> --autor "<YOU>" --contacto "<CONTACT>" --url <URL>
```

For Z-Image-Turbo and Krea-2-Turbo this recipe is already scripted: `calibrar-gptq.bat` and then `forja-gptq-lote.bat`, in the `convert` folder of each model (the diagonal comes from `calibrar.bat`). `forge.bat` is a simpler, earlier recipe (v4 at 4 and 6 bits, v2 at 8 bits) without per-plane compensation. These scripts do not pass `--autor`, `--contacto` or `--url`: add them before you share a file.

The capture of `H` is done once per model and serves for all variants. Repeat the forge, changing `--bits`, the profile and the bit map.

## B6. Tests

1. **One image from the 8-bit version** against the original, same seed. If they do not look alike, do not continue.
2. **Tribunal:** same lists, resolution, steps, CFG and seed for all rows, with the original bf16 as reference. For Z-Image-Turbo and Krea-2-Turbo there is `compare/tribunal.bat` (`--limit 2` for a quick try). It looks for the files under their published names.
3. Metrics: PSNR, SSIM and LPIPS **against the image from the original model**. They measure similarity, not beauty. FID with 100 images or less is not useful for comparison.
4. **Compare pairwise, prompt by prompt**, with confidence interval. With 10 prompts the noise is large: in Krea-2-Turbo at 6 bits, 10 prompts said that a recipe worsened; 100 prompts and an optimizer adjustment (`--alpha-fijo 2`) gave +1.00 ± 0.38 dB against the previous one.
5. **Look at the images**, especially the worst cases: hands, faces, text and smooth backgrounds. A different pose is not a defect by itself; spots, stripes and broken text are.
6. Separate the causes: the int8 of activations (`XEIRON_GEMM_INT8`) and the fusion (`XEIRON_FUSION`) also change the image. Measure with and without them, and apply the same configuration to the original when comparing speed.
7. Speed: seconds per step once warm. The first image compiles kernels and does not count.

## B7. The text encoder of the DiT

It is an LLM, but it is measured by **what the DiT consumes**, not by perplexity. Look in the pipeline which hidden states it uses: Z-Image uses `hidden_states[-2]` and Krea-2 twelve stacked layers. The layers after the last one used can be excluded.

Capture the `H` with its exact template (`capturar_h_llm_completa.py --plantilla chat` or `--plantilla krea2`), forge as in A5 with `--rol text_encoder` and measure in two separate processes:

```text
python -m nucleo.transformer.tools.evaluar_te_salida --base <TE_DIR> --pipeline z_image --prompts <VALIDATION.txt> --ref-out te_ref.pt
python -m nucleo.transformer.tools.evaluar_te_salida --base <TE_DIR> --pipeline z_image --prompts <VALIDATION.txt> --ref-out te_ref.pt --xeiron <TE.xeiron> --json-out te.json
```

Use the median per token and the data without the first token, which concentrates enormous activations. End with real images.

---

# PART C — Decide, diagnose, and publish

## C1. When to accept a variant

There are no universal thresholds. Accept it if it meets all of the following:

- the log is clean (section 5) and `verificar` reports full integrity;
- the 8-bit control version behaves like the original;
- quality degrades in an orderly fashion when reducing bits; if an A5 is worse than an A4, there is an error;
- it fits on the target card with the real context or resolution;
- a recipe change wins at the same size and above the noise; if it ties, stick with the simplest option;
- a person has read the texts or viewed the images.

## C2. Symptoms and causes

| Symptom | Probable cause | What to do |
|---|---|---|
| Same garbage at 4, 6, and 8 bits (e.g., `!!!!!`) | Loading issue, not quantization: `lm_head` tied without `tie_weights()` | Check the loader with the 8-bit version |
| Output exactly zero, no error | Names do not match (missing or extra `model.`) | Compare the keys in the file with those of the empty model |
| Correct weights, but text or image is nonsensical | `to_empty()` deleted non-persistent buffers (RoPE, caches) | Save them beforehand and restore them |
| A block does not change its input | Its modulation or gate is zero | Compare the standard deviation block by block with the original |
| Flat or gray image, latents with standard deviation far below 1 | Interleaved QKV read as contiguous thirds | Review the official conversion script |
| Deformed image in a base model | CFG not applied | Check the effective CFG in the log |
| Text never stops | Using `tokenizer.eos_token_id` | Use `generation_config.eos_token_id`, which can be a list |
| Good perplexity and bad generation | KV cache or graph with frozen counters | Compare the prefill logits with the step-by-step ones |
| Everything is 5 to 10 times slower without error | VRAM overflows to shared memory | Reduce context, close processes, lower bits |
| More VRAM and slowness in norms | Norms converted from fp32 to bf16 | Respect `_keep_in_fp32_modules` |
| Size is not as expected | Bit map not found, or tensors in bf16 | Look for `[!]` and `[Passthrough]` |
| Compensation does not improve anything | It was not applied | Count the `[gptq]` lines |
| `ZeroDivisionError` in the optimizer | Sensitivity and curve names do not match | See A4 |
| Huge perplexity in a chat model | Missing BOS or chat template | Measure with the real usage format, same in both rows |

## C3. Already tested: do not repeat without a new reason

Internal project measurements, on the indicated models. These are not general laws.

| Idea | Result |
|---|---|
| Per-plane compensation + Hadamard 64 + energy ordering, versus weighted encoder | **Improves** output error: +10.3 dB at 4 bits, +9.6 at 6, and +7.0 at 8 (Z-Image, 12 tensors). The gain in the final image is much smaller |
| Block of 64 or 128 instead of 256, at the same size | Worse: −4.3 and −1.4 dB at 4 bits (Z-Image) |
| AWQ-style calibration with Hadamard | Bad combination |
| Hexagonal lattice instead of polar | Worse, about 2 dB |
| Reorder weights or separate a low-rank part (Krea-2) | Worse |
| Save a layer as the difference from another (Qwen3-4B) | No savings: layers are not similar |
| Compress the `.xeiron` losslessly afterwards | Only 2-7% less |
| More bits in the embedding, from 6 to 8 (Qwen3-4B) | No appreciable improvement |

Int8 GEMM is for **execution**, not for the forge: it quantizes activations on the fly and the file does not store any of it. It requires block 256, width a multiple of 256, and `--calib` not to have been used; by default it applies up to 6 bits and the other layers go through bf16.

## C4. Publishing

1. **License.** Read the base model's license: it may limit commercial use, require notices, or a specific name. Include `LICENSE` and any requested notices.
2. **State that it is an unofficial derivative**, link the original model, and do not use the XEIRON brand as if the project endorsed your file.
3. **No official signature.** The key and the signing tool belong to the project author. An unsigned file loads the same way.
4. **Privacy.** Run `xeiron info` and review author, note, provenance, and embedded files. Do not upload logs, personal paths, private calibration texts, or `*.sha_ok`.
5. **Model card:** base model and revision, size in decimal GB, average bits from the header, recipe, measurement table, equipment used, and limitations. Also publish the bad results.
6. After uploading, compare the remote size and SHA-256 with the local one and test it downloaded.

## C5. Final report

Deliver this to the user, without gaps: write "not measured" where appropriate.

```text
MODEL: <name> | base: <repo@revision> | license:
FILE: <name.xeiron> | GB: | bits/weight (header): | variant:
RECIPE: block / asym / rings / H (samples, domain) / Hadamard / damp / bit map
LOG: [!] lines: | [gptq] layers: <n of expected> | bf16 tensors:
INTEGRITY: <output of "verificar">
QUALITY vs bf16: <metric, n samples, mean, paired difference, 95% CI>
VISUAL / TEXT REVIEW: <who, what was seen, worst cases>
SPEED AND MEMORY: <GPU, warm, 3 runs, peak VRAM, context or resolution>
NOT MEASURED:
KNOWN PROBLEMS:
COMMANDS: <exact, in order>
```

## What has been verified in this manual

- Paths and option names were checked against the code in this repository.
- On CPU, with small synthetic models: the chain curve → optimizer → forge with compensation → `verificar` on a DiT (with made-up sensitivities), and forge with compensation → `verificar` on an LLM. The warnings from section 5 were also intentionally triggered.
- **No** real new model has been forged following this document from start to finish. The activation captures, the sensitivity measurement, and the GPU tests were not repeated from this repository.
- Quality figures are from previous project measurements, on one or two NVIDIA cards.

See also: [The forge](forge.md#english) · [Qwen3.8-27B](qwen3.8-27b.md) · [Text encoders](text-encoders.md#english) · [Local LLM server](local-llm-server.md#english).
