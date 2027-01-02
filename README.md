<p align="center">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="assets/xeiron_transparente_tinta_clara.svg">
<img src="assets/xeiron_transparente_tinta_oscura.svg" alt="XEIRON" width="420">
</picture>
</p>

**Run large AI models, language and image, on your own graphics card, with much smaller weights.**

XEIRON is a quantization format (`.xeiron`), a GPU engine that rebuilds the weights while it computes, and an application to use the models: chat with them, give a coding agent a job, serve them to your editor through an OpenAI-compatible API, or generate images in ComfyUI.

**Web: [xeiron.dev](https://xeiron.dev)** · Paper: [PDF](paper/xeiron-paper-v2-en.pdf) · [Zenodo](https://doi.org/10.5281/zenodo.24864289) · Weights: [Z-Image-Turbo](https://huggingface.co/Xeiron/z-image-turbo-xeiron) · [Krea-2-Turbo](https://huggingface.co/Xeiron/krea2-turbo-xeiron) · [Quick start](#quick-start-windows) · [See the evaluation](docs/evaluation.md) · [Check it yourself](#check-it-yourself) · [Ko-fi](https://ko-fi.com/xeiron)

> **Help wanted: run the benchmark and send us your result.** The panel now measures a language model under the same conditions on every machine, with the context full. We have only tried XEIRON on a few cards, so every report counts, slow results and failures to fit included. [How to do it](#send-us-your-benchmark) (a few clicks).

### The application

![XEIRON panel, home: chat, agent, files, images, models and benchmark](assets/panel_home_en.png)

<details>
<summary><kbd>&nbsp;🔍 <b>Click to see how it tells you which models fit your card</b>&nbsp;</kbd></summary>

![XEIRON panel, model downloads with what fits on a 16 GB card](assets/panel_models_en.png)

</details>

### What you can do with it

**All the documentation, in one index: [`docs/`](docs/README.md)** (features, models, MCP tools).

Tools to **use** models on your own machine, and to build them. Each one has its own page:

| What | What it is for | Start here |
|---|---|---|
| **ComfyUI plugin** | run the `.xeiron` image models inside ComfyUI | [ComfyUI](#comfyui) |
| **Forge** | build your own `.xeiron` from the original model: calibration, polar quantization, bit allocation and writing, with the recipes used for the published files (unsigned output) | [The forge](docs/forge.md) |
| **Local LLM server** | serve `.xeiron` language models through an OpenAI-compatible API (also Ollama-style and WebSocket), so your editor or chat client can use a model running on your GPU | [Local LLM server](docs/local-llm-server.md) |
| **Qwen3.8-27B with MTP and vision** | the 27B model in four `.xeiron` files, each with text, an MTP layer for faster generation and a vision tower to read images; you pick MTP and vision when you load the model | [Qwen3.8-27B](docs/qwen3.8-27b.md) |
| **MCP server** | let an AI agent such as Claude Code call your local models as tools (14 tools: chat, delegate a task on files, load models, telemetry, agents...) | [MCP, agent and panel](docs/mcp-agent-panel.md) |
| **Local coding agent** | a small agent on your local model that reads, edits and tests code in one folder, with persistent memory | [MCP, agent and panel](docs/mcp-agent-panel.md#the-local-agent) |
| **Monitoring panel** | web page with GPU, VRAM, tokens per second, loaded models and what each one has switched on | [MCP, agent and panel](docs/mcp-agent-panel.md#the-monitoring-panel) |
| **Text encoders** | Qwen3-4B and Qwen3-VL-4B in `.xeiron`, the language models that feed Z-Image-Turbo and Krea-2-Turbo; they can also be run on their own | [Text encoders](docs/text-encoders.md) |

All of this was tried on one RTX 5070 Ti (16 GB) under Windows; the pages say exactly what was measured and what was not.

### Model catalog

| Model | Use | Files | Size (GB) |
|---|---|---|---|
| [Muse-Glimmer-1.5-30B](https://huggingface.co/Xeiron/muse-glimmer-1.5-30b-xeiron) | chat, code, images | `A2-L` to `A4-L` | 11.6 to 18.9 |
| [Qwen3.8-27B](https://huggingface.co/Xeiron/qwen3.8-27b-xeiron) | chat, code, images | `A3-S` to `A4-S` | 11.8 to 14.8 |
| [Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/Xeiron/nemotron-labs-cascade-3-30b-a3b-xeiron) | chat, code, tools | `A2-S` to `A4-S` | 9.8 to 17.2 |
| [Z-Image-Turbo](https://huggingface.co/Xeiron/z-image-turbo-xeiron) | image generation | `A4-S` to `A8-S` | 3.4 to 6.3 |
| [Krea-2-Turbo](https://huggingface.co/Xeiron/krea2-turbo-xeiron) | image generation | `A4-S` to `A8-S` | 7.2 to 13.2 |
| [Qwen3-4B](https://huggingface.co/Xeiron/qwen3-4b-z-image-turbo-textencoder-xeiron) | text encoder for Z-Image-Turbo | `A3-S` to `A8-S` | see repository |
| [Qwen3-VL-4B](https://huggingface.co/Xeiron/qwen3-4b-vl-krea-2-turbo-textencoder-xeiron) | text encoder for Krea-2-Turbo | see repository | see repository |

The size of a file is not all the VRAM it needs. Which ones fit a 16 GB card, and with how much context: [model list](docs/models.md).

> **Version 1.1.0.** XEIRON is built by **a single developer**: there is no company, team or lab behind it. It is still an early version: expect bugs, it has been tried on few machines, and formats and instructions may change.

- **XEIRON** is the architecture: the quantization scheme, the bit allocation and the inference engine (Triton kernels and int8 GEMM on tensor cores).
- **`.xeiron`** is the file format that holds the quantized weights.

### New since 1.1.0

These are on the `main` branch: you get them with `git clone` or `git pull`.

- **Candidate tree in the Muse-Glimmer draft:** the model now checks several possible continuations at once instead of one. Muse A3-L wrote 9.6 % more tokens/s with 32K of context full (RTX 5070 Ti, greedy, copying on). It is on by default; `XEIRON_DFLASH_ARBOL=0` turns it off.
- **The Monitor shows what is in use** in the loaded model: K/V cache format, draft, candidate tree, text copying, vision, reasoning and more, as labels.
- **Hover explanations** on the panel's figures, buttons and options, in English and Spanish.
- **Speed at a glance:** the last request and the averages of the last 10 and 100.
- **Benchmark v2** with a live screen and an HTML report, and the signature status of every `.xeiron` file in the panel.
- **Muse-Glimmer fidelity to the original,** measured against other quantizations: [table](docs/evaluation.md#muse-glimmer-15-30b-fidelity-to-the-original).

### New in 1.1.0

- **Nemotron-Labs Cascade-3 30B-A3B**, with its own engine: text and tools, no vision or draft.
- **Faster Muse-Glimmer:** with the 1.1.0 files and the draft at 32K, A2-L writes 140 tokens/s, A3-S 110 and A3-L 106 (RTX 5070 Ti).
- **Copying already-seen text** (Muse, Qwen3.8-27B): in our test, renaming a file seen long before went from 150 to 446 tokens/s (Muse).
- **Conversations in RAM** and a compressed K/V cache in Muse.
- **3- and 4-bit trellis** files (they do not open with 1.0).
- **Panel as an application**, and a native `MODEL` in ComfyUI.

Figures from one machine (16 GB RTX 5070 Ti, Windows).

### Image models: quality and speed

XEIRON stores the transformer weights of large image models in far fewer bits and decodes them on the GPU during the matrix product, so a dense copy of the whole transformer is never kept in memory. In the paper's evaluation:

- the weights are about **70 % smaller** at the 4-bit level;
- a **12.8-billion-parameter** model runs on a **16 GB** card;
- at 4 and 6 bits it is **1.5–2× faster than GGUF** at similar bits, and also faster than the unquantized model run the same way;
- in quality against GGUF at similar bits it is ahead in 2 of 8 comparisons, behind in 1 and tied in the rest.

#### About 4 bits

![Krea-2-Turbo at about 4 bits: original, XEIRON and GGUF](assets/comparison_krea2_4bit.jpg)

<details>
<summary><kbd>&nbsp;🔍 <b>Click to see the comparison at about 6 bits</b>&nbsp;</kbd></summary>

![Krea-2-Turbo at about 6 bits: original, XEIRON and GGUF](assets/comparison_krea2_6bit.jpg)

</details>

<details>
<summary><kbd>&nbsp;🔍 <b>Click to see the comparison at about 8 bits</b>&nbsp;</kbd></summary>

![Krea-2-Turbo at about 8 bits: original, XEIRON and GGUF](assets/comparison_krea2_8bit.jpg)

</details>

<sub>

Krea-2-Turbo, 1024×1024, 8 steps, CFG 0, seed 4386, RTX 5090, without kernel fusion. Prompts 8, 17, 52 and 87 of the 100-prompt evaluation list, chosen by hand as examples; the averages over all 100 are in [Results](#results). Click an image to see it larger. The fewer the bits, the more both XEIRON and GGUF drift from the original in pose and detail.

</sub>

### How it works

- **Polar quantization on the flat Clifford torus.** Every four neighbouring weights are treated as two 2D points. Each point is stored as an angle and a radius on a low-resolution grid, with a base value and an amplitude shared by a block of weights.
- **No learned codebook in the base format.** The weights are computed from the stored angles and radii. Since 1.1.0, files with trellis points at 3 and 4 bits add a small table of 4096 points per bit level (8 KB), fitted when the file is forged: each point is chosen with its own bits and those of the previous points, so the same bits reach more values.
- **Adaptive bit allocation.** Bits are not spread evenly: tensors that affect the output more get more of them, based on measured sensitivity.
- **Decoding on the GPU.** Blocks are rebuilt when the computation needs them.

These are third-party models compressed after training, not models trained from scratch. This repository contains both sides: inference, and the [forge](docs/forge.md) that builds `.xeiron` files from the original models. The forge produces unsigned files; the signing key stays with the author.

### Results

100 prompts, 1024×1024, 8 steps, CFG 0, seed 4386, RTX 5090, without kernel fusion. **PSNR measures how close each image is to the one from the original model**, not how good it looks.

#### Z-Image-Turbo

| Variant | Bits/weight | Peak VRAM (GB) | Seconds/image | PSNR (dB) |
|---|---:|---:|---:|---:|
| Original (16 bits) | 16 | 13.51 | 2.84 | reference |
| **XEIRON A4-S** | 4.45 | 5.33 | 2.34 | 20.49 |
| **XEIRON A4-L** | 4.79 | 5.48 | 2.34 | 21.99 |
| GGUF Q4_K_M | 5.00 | 5.27 | 4.19 | 22.60 |
| **XEIRON A6-L** | 6.75 | 6.86 | 2.61 | 27.89 |
| GGUF Q6_K | 7.00 | 6.83 | 4.07 | 27.64 |
| **XEIRON A8-S** | 8.22 | 7.90 | 3.04 | 31.21 |
| GGUF Q8_0 | 9.39 | 8.54 | 3.10 | 31.07 |

Not everything favours XEIRON: here GGUF Q4_K_M scores higher PSNR than A4-S and A4-L (A4-S uses fewer bits). Kernel fusion also speeds up the original model (2.04 s), which then beats XEIRON without fusion, and XEIRON with fusion from A7 upwards.

![Quality against peak VRAM, Z-Image-Turbo](assets/z_image_quality_vram_en.png)

![Seconds per image, Z-Image-Turbo](assets/z_image_seconds_per_image_en.png)

#### Krea-2-Turbo

| Variant | Bits/weight | Peak VRAM (GB) | Seconds/image | PSNR (dB) |
|---|---:|---:|---:|---:|
| Original (16 bits) | 16 | 25.53 | 6.30 | reference |
| **XEIRON A4-S** | 4.48 | 8.91 | 5.21 | 19.86 |
| GGUF Q4_K_M | 4.67 | 9.01 | 8.44 | 19.80 |
| **XEIRON A6-L** | 6.77 | 12.16 | 5.84 | 25.65 |
| GGUF Q6_K | 6.61 | 11.88 | 8.90 | 24.16 |
| **XEIRON A8-S** | 8.23 | 14.39 | 6.68 | 27.06 |
| GGUF Q8_0 | 8.55 | 14.38 | 7.09 | 26.58 |

<details>
<summary><kbd>&nbsp;🔍 <b>Click to see the Krea-2-Turbo plots</b>&nbsp;</kbd></summary>

![Quality against peak VRAM, Krea-2-Turbo](assets/krea2_quality_vram_en.png)

![Seconds per image, Krea-2-Turbo](assets/krea2_seconds_per_image_en.png)

</details>

Full reports, images and per-prompt data are in the `evaluation-5090` folder of each Hugging Face repository. Method and limitations are in the [paper](paper/xeiron-paper-v2-en.pdf).

### Models and licenses

These are modified, unofficial versions, not affiliated with or endorsed by the original authors. Each one is governed by the license of its original model (Krea-2-Turbo: Krea 2 Community License): read it before using it. The image files contain the **transformer only**; the text encoder, VAE and scheduler come from the original model. `A<n>` is the integer part of the average bits per weight, `S` and `L` the lower and upper half of that step. Every file and its size: [model list](docs/models.md).

### Requirements

- NVIDIA GPU. Developed and tested on a 16 GB card.
- Windows is the main platform (tested with Python 3.14, PyTorch with CUDA 13.0 and Triton). Linux scripts are included but experimental.
- Disk space: about 33 GB (Z-Image-Turbo) or 62 GB (Krea-2-Turbo) for the full original repository, plus the `.xeiron` files you choose.

### Quick start (Windows)

**1. Install.** This creates `.venv` and installs the dependencies:

```bat
git clone https://github.com/Aishor/xeiron
cd xeiron
.\setup.bat
```

**2. Download the original model:**

```bat
scripts-transformer\z-image-turbo\download\DL-Z-Image-Turbo.bat
```

For Krea-2-Turbo use `scripts-transformer\krea-2-turbo\download\DL-Krea-2-Turbo.bat`. Its repository is gated: first accept the license on its Hugging Face page and run `.venv\Scripts\hf.exe auth login`.

**3. Download a `.xeiron`.** For example, one variant of Z-Image-Turbo:

```bat
.venv\Scripts\hf.exe download xeiron/z-image-turbo-xeiron Z-Image-Turbo-A4-S.xeiron --local-dir models-export\z-image-turbo-xeiron
```

For Krea-2-Turbo the folder is `models-export\krea-2-turbo-xeiron`.

**4. Generate images:**

```bat
scripts-transformer\z-image-turbo\inference\INF-Z-Image-Turbo.bat
```

A menu lists the `.xeiron` files you have. To skip it, pass the variant: `INF-Z-Image-Turbo.bat A5-L`. The prompts are read from `models-work/custom_prompts/`; add `--limit 1` to generate only the first one. Images are saved under `outputs/<Model>/INF_001/`.

Optionally, `utils\precompute-embedings.bat` computes the prompt embeddings once so they can be reused. It first deletes the previous `.pt` files in that model's embeddings folder.

#### With an AI assistant

Open the repository with Claude Code, Codex or another assistant that works on your computer and write:

```text
Read AGENTS.md and install XEIRON. Then run a model that fits my card and show me that it works.
```

At the end it may offer you a report of how it went. You read it and decide whether to publish it: [what it contains](docs/install-report.md).

#### Linux

Run `./instalar_venv_linux.sh` (creates `.venv-linux`), then use the `.sh` script that sits next to each `.bat`.

### Verify your downloads

Official files are signed. With Python 3.8+ and the `cryptography` package (no GPU or PyTorch needed):

```bat
python -I scripts\verify-xeiron\verify_xeiron.py models-export\z-image-turbo-xeiron
```

Official xeiron public key:

```
eea050f4701fc3b210aecaa292414d1ae1cb8208c4a21ac0086208cdc120b948
```

Get the verifier from this GitHub repository only. A valid signature proves origin and integrity, not image quality. Details: [`scripts/verify-xeiron/`](scripts/verify-xeiron/) (in Spanish).

### Check it yourself

You do not have to believe the tables. Compare the images at [xeiron.dev](https://xeiron.dev) (full reports: [Krea-2-Turbo](https://krea.xeiron.dev) · [Z-Image-Turbo](https://zimage.xeiron.dev)), or run the **tribunal**, the script that produced the figures, on your own card: [how to download or repeat the evaluation](docs/evaluation.md).

### Forge your own `.xeiron`

The forge is in this repository, so you can rebuild the published variants or try another bit level. Its output is **unsigned**, and the complete forges have not been re-run from this repository yet. For Muse-Glimmer it also includes the step that builds trellis files. Steps, recipes and limits: [The forge](docs/forge.md).

### ComfyUI

Clone this repository into `ComfyUI/custom_nodes/` and install the requirements with ComfyUI's Python. The loader outputs a regular ComfyUI `MODEL` (KSampler, img2img, inpainting, LoRA, Z-Image Fun ControlNet). Tested on an RTX 5070 Ti; LoRA only with a synthetic one, ControlNet only on tiny models on CPU. Steps and workflows: [`Plugin_ComfyUI/README.md`](Plugin_ComfyUI/README.md) (in Spanish).

### llama.cpp (experiment)

If you prefer llama.cpp, [xeiron-llama.cpp](https://github.com/Aishor/xeiron-llama.cpp) (branch `xeiron`) opens `.xeiron` files directly, without conversion: Muse-Glimmer 1.5 only, with GPU, draft model and vision. It is a frozen experiment, **not maintained**, tested on a single RTX 5070 Ti; you have to build it yourself. XEIRON changes there are GPL-3.0, like this repository. How to use it: [docs/xeiron.md](https://github.com/Aishor/xeiron-llama.cpp/blob/xeiron/docs/xeiron.md).

### Send us your benchmark

1. Install with `setup.bat` (see [Quick start](#quick-start-windows)).
2. Start the server with `scripts-transformer\server\launch_server.bat`. The panel opens by itself in your browser (`http://127.0.0.1:8765`). Without a model yet, the server starts empty.
3. In **Get models**, get a language model that fits your card (the panel tells you, and checks the SHA-256).
4. In **Benchmark**, run the **quick** test (32K context, without and with the draft) or the **full** one (adds 64K and vision).
5. Press **Send report**. The panel first shows you exactly what will be sent.

A report contains the model and its SHA-256, the speeds and VRAM used, and your hardware and software: GPU, VRAM, power limit, temperature, PCIe link, CPU, RAM, driver, operating system and XEIRON version. It holds no conversations, file paths or user names; a nickname is optional. **Nothing is sent unless you confirm it**: the report goes to a Google Sheet of the project, and a copy stays in `logs/benchmark/`. The panel is in Spanish with an English switch.

### Support the project

If XEIRON is useful to you, you can support its development on Ko-fi: [ko-fi.com/xeiron](https://ko-fi.com/xeiron). It helps pay for compute, testing and development.

### License

- **Code:** GNU GPL v3 (see [`LICENSE`](LICENSE)).
- **`.xeiron` weights:** derivative works, governed by the license of each original model. Read it before using them.

For a commercial license, use in closed software or consulting: xeiron.forge@gmail.com
