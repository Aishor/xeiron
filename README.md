<p align="center">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="assets/xeiron_transparente_tinta_clara.svg">
<img src="assets/xeiron_transparente_tinta_oscura.svg" alt="XEIRON" width="420">
</picture>
</p>

<p align="center"><a href="#english">English</a> · <a href="#espanol">Español</a></p>

<a id="english"></a>

## English

**Large image models, smaller weights, rebuilt on the GPU while they compute.**

It also includes a local LLM server (OpenAI-compatible), an MCP server for AI agents and a monitoring panel: see [what else is in this repository](#what-else-is-in-this-repository).

> **Help wanted: run the benchmark and send us your result.** The panel now measures a language model under the same conditions on every machine, with the context full. We have only tried XEIRON on a few cards, so every report counts, slow results and failures to fit included. [How to do it](#send-us-your-benchmark) (a few clicks).

**Web: [xeiron.dev](https://xeiron.dev)** · Paper: [PDF](paper/xeiron-paper-v2-en.pdf) · [Zenodo](https://doi.org/10.5281/zenodo.24864289) · Weights: [Z-Image-Turbo](https://huggingface.co/Xeiron/z-image-turbo-xeiron) · [Krea-2-Turbo](https://huggingface.co/Xeiron/krea2-turbo-xeiron) · [Quick start](#quick-start-windows) · [See the evaluation](#see-the-evaluation-without-a-gpu) · [Check it yourself](#check-it-yourself) · [Ko-fi](https://ko-fi.com/xeiron)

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

XEIRON stores the transformer weights of large image models in far fewer bits and decodes them on the GPU during the matrix product, so a dense copy of the whole transformer is never kept in memory. In the paper's evaluation:

- the weights are about **70 % smaller** at the 4-bit level;
- a **12.8-billion-parameter** model runs on a **16 GB** card;
- at 4 and 6 bits it is **1.5–2× faster than GGUF** at similar bits, and also faster than the unquantized model run the same way;
- in quality against GGUF at similar bits it is ahead in 2 of 8 comparisons, behind in 1 and tied in the rest.

> **Version 1.1.0.** XEIRON is built by **a single developer**: there is no company, team or lab behind it. It is still an early version: expect bugs, it has been tried on few machines, and formats and instructions may change.

- **XEIRON** is the architecture: the quantization scheme, the bit allocation and the inference engine (Triton kernels and int8 GEMM on tensor cores).
- **`.xeiron`** is the file format that holds the quantized weights.

### New in 1.1.0

- **Nemotron-Labs Cascade-3 30B-A3B.** The local server ships with its own engine for this model (Mamba2, mixture-of-experts and attention layers): text and tools, no vision or draft. A3-S on an RTX 5070 Ti with a full 32K-token context: reads at about 3,400 tokens/s and writes at about 180. Files: [Hugging Face](https://huggingface.co/Xeiron/nemotron-labs-cascade-3-30b-a3b-xeiron) · [Details](docs/local-llm-server.md#nemotron-labs-cascade-3-30b-a3b).
- **Faster Muse-Glimmer.** Draft-token verification uses tensor cores: the published A3-L goes from 87 to 101 tokens/s with the draft at 32K (average of 14 texts).
- **Copying already-seen text.** When Muse or Qwen3.8-27B repeat earlier text, as when rewriting a file, they advance several tokens at once: in our test renaming a file seen long before, from 150 to 446 tokens/s (Muse) and from 113 to 187 (Qwen).
- **Conversations in RAM.** Returning to a previous chat does not re-read it: in Muse, with 16K tokens, from 13 s to 0.5 s.
- **Compressed K/V cache in Muse.** By default with draft on RTX 30 or later: about 280 MiB less VRAM at 32K. Speed varies by text.
- **3- and 4-bit trellis** in the forge and reader (see [How it works](#how-it-works)). Trellis files do not open with 1.0.
- **Panel as an application**, with its own icon and window, new Settings, and a settings card for each model. `scripts-transformer\server\create_shortcut.bat` creates the shortcut.
- **ComfyUI:** the loader returns a native `MODEL` (see [ComfyUI](#comfyui)).

The figures in this section are from a single machine (16 GB RTX 5070 Ti, Windows).

### What else is in this repository

**All the documentation, in one index: [`docs/`](docs/README.md)** (features, models, MCP tools).

Quantizing image models is the core of the project. Around it, the repository contains tools to **use** models on your own machine. Each one has its own page:

| What | What it is for | Start here |
|---|---|---|
| **ComfyUI plugin** | run the `.xeiron` image models inside ComfyUI | [ComfyUI](#comfyui) |
| **Forge** | build your own `.xeiron` from the original model: calibration, polar quantization, bit allocation and writing, with the recipes used for the published files (unsigned output) | [The forge](docs/forge.md) |
| **Local LLM server** | serve `.xeiron` language models through an OpenAI-compatible API (also Ollama-style and WebSocket), so your editor or chat client can use a model running on your GPU | [Local LLM server](docs/local-llm-server.md) |
| **Qwen3.8-27B with MTP and vision** | the 27B model in four `.xeiron` files, each with text, an MTP layer for faster generation and a vision tower to read images; you pick MTP and vision when you load the model | [Qwen3.8-27B](docs/qwen3.8-27b.md) |
| **MCP server** | let an AI agent such as Claude Code call your local models as tools (14 tools: chat, delegate a task on files, load models, telemetry, agents...) | [MCP, agent and panel](docs/mcp-agent-panel.md) |
| **Local coding agent** | a small agent on your local model that reads, edits and tests code in one folder, with persistent memory | [MCP, agent and panel](docs/mcp-agent-panel.md#the-local-agent) |
| **Monitoring panel** | web page with GPU, VRAM, tokens per second and loaded models | [MCP, agent and panel](docs/mcp-agent-panel.md#the-monitoring-panel) |
| **Text encoders** | Qwen3-4B and Qwen3-VL-4B in `.xeiron`, the language models that feed Z-Image-Turbo and Krea-2-Turbo; they can also be run on their own | [Text encoders](docs/text-encoders.md) |

All of this was tried on one RTX 5070 Ti (16 GB) under Windows; the pages say exactly what was measured and what was not.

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

### Models

| Model | Original model | `.xeiron` files (Hugging Face) | Weight license |
|---|---|---|---|
| Z-Image-Turbo | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | [xeiron/z-image-turbo-xeiron](https://huggingface.co/Xeiron/z-image-turbo-xeiron) | Apache-2.0 |
| Krea-2-Turbo | [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) | [xeiron/krea2-turbo-xeiron](https://huggingface.co/Xeiron/krea2-turbo-xeiron) | Krea 2 Community License |

These are modified, unofficial versions, not affiliated with or endorsed by the original authors. Each `.xeiron` contains the **transformer only**: the text encoder, VAE and scheduler come from the original model.

#### Variants

`A<n>` is the integer part of the average bits per weight; `S` and `L` are the lower and upper half of that step. More bits mean a larger file. File sizes in GB:

| Variant | Z-Image-Turbo | Krea-2-Turbo |
|---|---|---|
| A4-S | 3.42 | 7.18 |
| A4-L | 3.69 | 7.73 |
| A5-S | 4.06 | 8.51 |
| A5-L | 4.44 | 9.29 |
| A6-S | 4.82 | 10.07 |
| A6-L | 5.19 | 10.85 |
| A7-S | 5.57 | 11.63 |
| A7-L | 5.95 | 12.41 |
| A8-S | 6.32 | 13.19 |

File size is not the total VRAM needed: the rest of the pipeline and the activations also use memory.

### Requirements

- NVIDIA GPU. Developed and tested on a 16 GB card.
- Windows is the main platform (tested with Python 3.14, PyTorch with CUDA 13.0 and Triton). Linux scripts are included but experimental.
- Disk space: about 33 GB (Z-Image-Turbo) or 62 GB (Krea-2-Turbo) for the full original repository, plus the `.xeiron` files you choose.

### Quick start (Windows)

**1. Install.** This creates `.venv` and installs the dependencies:

```bat
git clone https://github.com/Aishor/xeiron
cd xeiron
setup.bat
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

### See the evaluation without a GPU

**Online, nothing to install:**

- [xeiron.dev](https://xeiron.dev): image viewer comparing the original model, XEIRON and GGUF over the 100 prompts.
- Full RTX 5090 reports: [Krea-2-Turbo](https://krea.xeiron.dev) · [Z-Image-Turbo](https://zimage.xeiron.dev). Their images are WebP (quality 95); the original PNG files are on Hugging Face.

**Or download it** and read it offline, without a GPU and without downloading any model. You only need Python and the Hugging Face client:

```
pip install -U huggingface_hub
```

#### Z-Image-Turbo

**Quick look (about 12 MB):** the report with its tables, verdict and plots. The image galleries stay empty.

```
hf download xeiron/z-image-turbo-xeiron --include "evaluation-5090/index.html" --include "evaluation-5090/plots/*" --local-dir xeiron-eval-z-image
```

**Everything (about 12 GB, around 14,000 files):** all images of every configuration and the difference maps.

```
hf download xeiron/z-image-turbo-xeiron --include "evaluation-5090/*" --local-dir xeiron-eval-z-image
```

Then open `xeiron-eval-z-image\evaluation-5090\index.html` in your browser.

#### Krea-2-Turbo

**Quick look (about 12 MB):** the report with its tables, verdict and plots. The image galleries stay empty.

```
hf download xeiron/krea2-turbo-xeiron --include "evaluation-5090/index.html" --include "evaluation-5090/plots/*" --local-dir xeiron-eval-krea2
```

**Everything (about 12 GB, around 14,000 files):** all images of every configuration and the difference maps.

```
hf download xeiron/krea2-turbo-xeiron --include "evaluation-5090/*" --local-dir xeiron-eval-krea2
```

Then open `xeiron-eval-krea2\evaluation-5090\index.html` in your browser.

The full download has many files and Hugging Face may limit it (error 429). Log in with `hf auth login`, wait a few minutes and run the same command again: it continues where it stopped.

### Check it yourself

You do not have to believe the tables. The **tribunal** is the script that produced them: it generates the same prompts with the same seed using the original model, the GGUF quantizations and the nine XEIRON variants, and measures how close each one is to the original.

Do the install and the original model download from [Quick start](#quick-start-windows) first. Example for Z-Image-Turbo:

**1. All `.xeiron` variants (about 44 GB):**

```bat
.venv\Scripts\hf.exe download xeiron/z-image-turbo-xeiron --include "*.xeiron" --local-dir models-export\z-image-turbo-xeiron
```

**2. The GGUF rivals, from [unsloth](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) (about 17 GB):**

```bat
.venv\Scripts\hf.exe download unsloth/Z-Image-Turbo-GGUF z-image-turbo-Q4_K_M.gguf z-image-turbo-Q6_K.gguf z-image-turbo-Q8_0.gguf --local-dir models\gguf_z-image-turbo
```

**3. A short run first, with two prompts:**

```bat
scripts-transformer\z-image-turbo\compare\tribunal.bat --limit 2
```

**4. The full run (100 prompts, two passes: without and with kernel fusion; it takes hours):**

```bat
scripts-transformer\z-image-turbo\compare\tribunal.bat
```

**5. Build the HTML report:**

```bat
scripts-transformer\z-image-turbo\reports\tribunal_generate_html.bat
```

Images and `index.html` end up in `outputs\Z-Image-Turbo\Tribunal_Batch_NN\`.

**Krea-2-Turbo:** the same steps with the `krea-2-turbo` scripts, `xeiron/krea2-turbo-xeiron` into `models-export\krea-2-turbo-xeiron` (about 91 GB) and `krea2_turbo-Q4_K_M.gguf`, `-Q6_K.gguf`, `-Q8_0.gguf` from [vantagewithai](https://huggingface.co/vantagewithai/Krea-2-Turbo-GGUF) (about 32 GB) into `models\gguf-Krea-2-Turbo`. On a 16 GB card its unquantized baseline runs with CPU offload.

Times and VRAM depend on your card; the published tables come from an RTX 5090. Small PSNR differences between machines are expected.

### Forge your own `.xeiron`

The forge that builds `.xeiron` files from the original models is in this repository, so you can rebuild the published variants or try another bit level. For Z-Image-Turbo and Krea-2-Turbo:

```bat
scripts-transformer\z-image-turbo\download\DL-Z-Image-Turbo.bat
scripts-transformer\z-image-turbo\convert\calibrar.bat
scripts-transformer\z-image-turbo\convert\forge.bat
```

`calibrar.bat` measures the activations of the original model on 32 calibration prompts; `forge.bat` quantizes the transformer to 4, 6 and 8 bits and writes the files to `models-export/`, each with a per-layer quality certificate. The files come out **unsigned** (the signing key belongs only to the author and the signing tool is not included); they load and run the same, and `scripts/verify-xeiron` still checks their integrity. Calibration needs the dense model and the GPU, and the Krea-2-Turbo one runs with CPU offload, so it is slow. The compiler has been checked on a small synthetic model, but the complete forge of both models with these scripts has not been re-run from this repository yet. Details, recipes and file naming: [The forge](docs/forge.md). Forging the Qwen3.8-27B (text, MTP and vision tower) and the Qwen3-4B text encoder is covered in the same page, with the limits it lists; the Krea-2-Turbo text encoder is not included.

### ComfyUI

This repository also works as a ComfyUI custom node: clone it into `ComfyUI/custom_nodes/` and install the requirements with ComfyUI's Python. The Z-Image-Turbo workflow also needs its [text encoder](https://huggingface.co/Xeiron/qwen3-4b-z-image-turbo-textencoder-xeiron). The loader outputs a regular ComfyUI `MODEL`, so it works with `KSampler`, img2img, inpainting, the standard LoRA loaders and the Z-Image Fun ControlNet, and `low_vram` keeps the blocks in RAM. Steps and example workflows are in [`Plugin_ComfyUI/README.md`](Plugin_ComfyUI/README.md) (in Spanish). Tested on an RTX 5070 Ti: Z-Image-Turbo and Krea-2-Turbo images, their `.xeiron` text encoders and `low_vram`. LoRA was checked with a synthetic one and the ControlNet only on tiny models on CPU, not yet with downloaded files.

### Local LLM server, MCP and text encoders

Short version; the full pages explain every option.

- **Local LLM server.** `scripts-transformer\server\launch_server.bat` serves `.xeiron` language models (default `Qwen3.8-27B-A3-G16`, which must be in `models-export/`) through an OpenAI-compatible API (`/v1`), an Ollama-style one (`/api`), a native one (`/xeiron`) and a WebSocket (`/ws/chat`). It listens only on `127.0.0.1`; to open it to the network set `XEIRON_HOST=0.0.0.0` **and** `XEIRON_API_KEY`. Measured on one RTX 5070 Ti (16 GB), Windows: about 72 tokens/s streaming and 0.93 s to the first token with the 27B model. [Full page](docs/local-llm-server.md).
- **Qwen3.8-27B: text, MTP and vision in one file.** The four 27B files (`A3-S`, `A3-L`, `A3-G16`, `A4-S`, from 11.8 to 14.8 GB) carry the text model, an MTP layer (the model's own extra layer, used to generate several tokens per step) and a vision tower at 4 bits. MTP and vision are not separate files: you choose them when loading (`XEIRON_VARIANT`, `XEIRON_VISION=off|demanda|residente`, or `variant`/`vision`/`ctx` in `xeiron_load_model`), and what you leave off takes no VRAM. Images are sent in base64 through the OpenAI or Ollama API or the `imagenes` argument of `xeiron_chat`. The vision tower has only been tried on sample images, with no standard benchmark; video is not supported. [Full page](docs/qwen3.8-27b.md).
- **MCP server, local agent and panel.** `scripts-transformer\server\launch_mcp.bat` exposes 14 tools to agents such as Claude Code, including delegating a task on files to your local model and launching a local coding agent that keeps a persistent memory. `launch_panel.bat` opens a monitoring page at `http://127.0.0.1:8765`. [Full page](docs/mcp-agent-panel.md).
- **Text encoders.** [Qwen3-4B for Z-Image-Turbo](https://huggingface.co/Xeiron/qwen3-4b-z-image-turbo-textencoder-xeiron) and [Qwen3-VL-4B for Krea-2-Turbo](https://huggingface.co/Xeiron/qwen3-4b-vl-krea-2-turbo-textencoder-xeiron) are published as `.xeiron` and can be run as language models with `chat_qwen3_4b.bat` and `chat_qwen3_vl_4b.bat` (Qwen3-4B about 235 tokens/s; Qwen3-VL-4B only 1 to 4 tokens/s and not yet supported by the server; in ComfyUI it only encodes text prompts for Krea-2-Turbo). [Full page](docs/text-encoders.md).

Not tested yet: Cline against the 27B model and installing the `.mcpb` bundle in a desktop client.

### Repository layout

| Folder | Contents |
|---|---|
| `nucleo/` | `.xeiron` reader, GPU kernels and inference tools |
| `scripts-transformer/` | per model: download, forge (`convert/`), inference, comparison tribunal and reports |
| `scripts/` | `.xeiron` verifier |
| `mcp_server/` | MCP server, local agent and monitoring panel |
| `docs/` | pages for the forge, the LLM server, MCP/agent/panel and text encoders |
| `Plugin_ComfyUI/` | ComfyUI nodes and workflows |
| `models/`, `models-export/` | where original models and `.xeiron` files go (not versioned) |
| `models-work/` | prompts and embeddings |
| `paper/`, `assets/` | the paper (PDF) and the images of this page |

The comparison tribunal generates images with the original model, GGUF quantizations and the `.xeiron` variants using the same prompts and seed, and measures how close each one is to the original.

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

---

<a id="espanol"></a>

## Español

**Modelos de imagen grandes, con pesos más pequeños, reconstruidos en la GPU mientras calculan.**

Incluye además un servidor local de LLM (compatible con OpenAI), un servidor MCP para agentes de IA y un panel de monitorización: mira [qué más hay en este repositorio](#qué-más-hay-en-este-repositorio).

> **Se busca ayuda: pasa el benchmark y envíanos tu resultado.** El panel mide ahora un modelo de lenguaje en las mismas condiciones en todas las máquinas, con el contexto lleno. XEIRON solo se ha probado en unas pocas tarjetas, así que cada reporte cuenta, también los resultados lentos y lo que no cabe. [Cómo hacerlo](#envíanos-tu-benchmark) (unos pocos clics).

**Web: [xeiron.dev](https://xeiron.dev/?lang=es)** · Paper: [PDF](paper/xeiron-paper-v2-es.pdf) · [Zenodo](https://doi.org/10.5281/zenodo.24864289) · Pesos: [Z-Image-Turbo](https://huggingface.co/Xeiron/z-image-turbo-xeiron) · [Krea-2-Turbo](https://huggingface.co/Xeiron/krea2-turbo-xeiron) · [Inicio rápido](#inicio-rápido-windows) · [Ver la evaluación](#ver-la-evaluación-sin-gpu) · [Compruébalo tú mismo](#compruébalo-tú-mismo) · [Ko-fi](https://ko-fi.com/xeiron)

#### Unos 4 bits

![Krea-2-Turbo con unos 4 bits: original, XEIRON y GGUF](assets/comparison_krea2_4bit.jpg)

<details>
<summary><kbd>&nbsp;🔍 <b>Pulsa para ver la comparación con unos 6 bits</b>&nbsp;</kbd></summary>

![Krea-2-Turbo con unos 6 bits: original, XEIRON y GGUF](assets/comparison_krea2_6bit.jpg)

</details>

<details>
<summary><kbd>&nbsp;🔍 <b>Pulsa para ver la comparación con unos 8 bits</b>&nbsp;</kbd></summary>

![Krea-2-Turbo con unos 8 bits: original, XEIRON y GGUF](assets/comparison_krea2_8bit.jpg)

</details>

<sub>

Krea-2-Turbo, 1024×1024, 8 pasos, CFG 0, semilla 4386, RTX 5090, sin fusión de kernels. Prompts 8, 17, 52 y 87 de la lista de evaluación de 100, elegidos a mano como ejemplos; las medias de los 100 están en [Resultados](#resultados). Pulsa una imagen para verla más grande. Cuantos menos bits, más se apartan XEIRON y GGUF del original en pose y detalle.

</sub>

XEIRON guarda los pesos del transformer de modelos de imagen grandes en muchos menos bits y los descodifica en la GPU durante el producto de matrices, así que nunca mantiene en memoria una copia densa de todo el transformer. En la evaluación del paper:

- los pesos ocupan cerca de un **70 % menos** en el nivel de 4 bits;
- un modelo de **12 800 millones de parámetros** funciona en una tarjeta de **16 GB**;
- a 4 y 6 bits es **entre 1,5 y 2 veces más rápido que GGUF** con bits parecidos, y también más rápido que el modelo sin cuantizar ejecutado de la misma forma;
- en calidad frente a GGUF con bits parecidos gana en 2 de 8 comparaciones, pierde en 1 y empata en el resto.

> **Versión 1.1.0.** XEIRON lo desarrolla **una sola persona**: no hay empresa, equipo ni laboratorio detrás. Sigue siendo una versión temprana: puede haber errores, solo se ha probado en pocas máquinas y los formatos o instrucciones pueden cambiar.

- **XEIRON** es la arquitectura: el esquema de cuantización, el reparto de bits y el motor de inferencia (kernels Triton y GEMM int8 en tensor cores).
- **`.xeiron`** es el formato de fichero que contiene los pesos cuantizados.

### Novedades de la 1.1.0

- **Nemotron-Labs Cascade-3 30B-A3B.** El servidor local trae un motor propio para este modelo (capas Mamba2, de expertos y de atención): texto y herramientas, sin visión ni borrador. A3-S en una RTX 5070 Ti con 32K tokens de contexto llenos: lee a unos 3.400 tokens/s y escribe a unos 180. Ficheros: [Hugging Face](https://huggingface.co/Xeiron/nemotron-labs-cascade-3-30b-a3b-xeiron) · [Detalles](docs/local-llm-server.md#nemotron-labs-cascade-3-30b-a3b-1).
- **Muse-Glimmer más rápido.** La comprobación de los tokens del borrador usa tensor cores: el A3-L publicado pasa de 87 a 101 tokens/s con borrador a 32K (media de 14 textos).
- **Copiar texto ya visto.** Cuando Muse o el Qwen3.8-27B repiten texto anterior, como al reescribir un archivo, avanzan varios tokens de golpe: en nuestra prueba de renombrar en un archivo visto mucho antes, de 150 a 446 tokens/s (Muse) y de 113 a 187 (Qwen).
- **Conversaciones en RAM.** Al volver a un chat anterior no se relee: en Muse, con 16K tokens, de 13 s a 0,5 s.
- **Caché K/V comprimida en Muse.** Por defecto con borrador en RTX 30 o posterior: unos 280 MiB menos de VRAM a 32K. La velocidad cambia según el texto.
- **Enrejado a 3 y 4 bits** en la forja y el lector (ver [Cómo funciona](#cómo-funciona)). Los ficheros con enrejado no se abren con la 1.0.
- **Panel como aplicación**, con icono y ventana propia, Ajustes nuevos y fichas de cada modelo. `scripts-transformer\server\create_shortcut.bat` crea el acceso directo.
- **ComfyUI:** el cargador devuelve un `MODEL` nativo (ver [ComfyUI](#comfyui)).

Las cifras de estas novedades son de una sola máquina (RTX 5070 Ti de 16 GB, Windows).

### Qué más hay en este repositorio

**Toda la documentación, en un índice: [`docs/`](docs/README.md#espanol)** (funciones, modelos, herramientas MCP).

Cuantizar modelos de imagen es el núcleo del proyecto. A su alrededor, el repositorio trae herramientas para **usar** modelos en tu propia máquina. Cada una tiene su página:

| Qué | Para qué sirve | Por dónde empezar |
|---|---|---|
| **Plugin de ComfyUI** | ejecutar los modelos de imagen `.xeiron` dentro de ComfyUI | [ComfyUI](#comfyui) |
| **Forja** | crear tus propios `.xeiron` a partir del modelo original: calibración, cuantización polar, reparto de bits y escritura, con las recetas de los ficheros publicados (salida sin firmar) | [La forja](docs/forge.md#espanol) |
| **Servidor local de LLM** | servir modelos de lenguaje `.xeiron` con una API compatible con OpenAI (también estilo Ollama y WebSocket), para que tu editor o tu cliente de chat use un modelo que corre en tu GPU | [Servidor local de LLM](docs/local-llm-server.md#espanol) |
| **Qwen3.8-27B con MTP y visión** | el modelo de 27B en cuatro ficheros `.xeiron`, cada uno con texto, una capa MTP para generar más rápido y una torre de visión para leer imágenes; MTP y visión se eligen al cargar el modelo | [Qwen3.8-27B](docs/qwen3.8-27b.md#espanol) |
| **Servidor MCP** | dejar que un agente de IA como Claude Code llame a tus modelos locales como herramientas (14 herramientas: chat, delegar una tarea sobre archivos, cargar modelos, telemetría, agentes...) | [MCP, agente y panel](docs/mcp-agent-panel.md#espanol) |
| **Agente local de programación** | un agente pequeño sobre tu modelo local que lee, edita y prueba código en una carpeta, con memoria permanente | [MCP, agente y panel](docs/mcp-agent-panel.md#el-agente-local) |
| **Panel de monitorización** | página web con GPU, VRAM, tokens por segundo y modelos cargados | [MCP, agente y panel](docs/mcp-agent-panel.md#el-panel-de-monitorización) |
| **Codificadores de texto** | Qwen3-4B y Qwen3-VL-4B en `.xeiron`, los modelos de lenguaje que alimentan a Z-Image-Turbo y Krea-2-Turbo; también se pueden ejecutar por separado | [Codificadores de texto](docs/text-encoders.md#espanol) |

Todo esto se probó en una RTX 5070 Ti (16 GB) con Windows; las páginas dicen exactamente qué se midió y qué no.

### Cómo funciona

- **Cuantización polar sobre el toro plano de Clifford.** Cada cuatro pesos vecinos se tratan como dos puntos en 2D. De cada punto se guardan un ángulo y un radio en una rejilla de baja resolución, con un valor base y una amplitud compartidos por un bloque de pesos.
- **Sin codebook aprendido en el formato base.** Los pesos se calculan a partir de los ángulos y radios guardados. Desde la 1.1.0, los ficheros con puntos de enrejado a 3 y 4 bits añaden una tabla pequeña de 4096 puntos por nivel de bits (8 KB), ajustada al forjar: cada punto se elige con sus bits y los de los puntos anteriores, así que con los mismos bits hay más valores posibles.
- **Reparto de bits adaptativo.** Los bits no se reparten por igual: los tensores que más afectan a la salida reciben más, según su sensibilidad medida.
- **Descodificación en la GPU.** Los bloques se reconstruyen cuando el cálculo los necesita.

Son modelos de terceros comprimidos después de su entrenamiento, no modelos entrenados desde cero. Este repositorio contiene las dos partes: la inferencia y la [forja](docs/forge.md#espanol) que crea los `.xeiron` a partir de los modelos originales. La forja produce ficheros sin firmar; la clave de firma es solo del autor.

### Resultados

100 prompts, 1024×1024, 8 pasos, CFG 0, semilla 4386, RTX 5090, sin fusión de kernels. **El PSNR mide cuánto se parece cada imagen a la del modelo original**, no lo bonita que es.

#### Z-Image-Turbo

| Variante | Bits/peso | VRAM pico (GB) | Segundos/imagen | PSNR (dB) |
|---|---:|---:|---:|---:|
| Original (16 bits) | 16 | 13,51 | 2,84 | referencia |
| **XEIRON A4-S** | 4,45 | 5,33 | 2,34 | 20,49 |
| **XEIRON A4-L** | 4,79 | 5,48 | 2,34 | 21,99 |
| GGUF Q4_K_M | 5,00 | 5,27 | 4,19 | 22,60 |
| **XEIRON A6-L** | 6,75 | 6,86 | 2,61 | 27,89 |
| GGUF Q6_K | 7,00 | 6,83 | 4,07 | 27,64 |
| **XEIRON A8-S** | 8,22 | 7,90 | 3,04 | 31,21 |
| GGUF Q8_0 | 9,39 | 8,54 | 3,10 | 31,07 |

No todo favorece a XEIRON: aquí GGUF Q4_K_M logra más PSNR que A4-S y A4-L (A4-S usa menos bits). La fusión de kernels también acelera el modelo original (2,04 s), que así supera a XEIRON sin fusión, y a XEIRON con fusión a partir de A7.

![Calidad frente a VRAM pico, Z-Image-Turbo](assets/z_image_quality_vram_es.png)

![Segundos por imagen, Z-Image-Turbo](assets/z_image_seconds_per_image_es.png)

#### Krea-2-Turbo

| Variante | Bits/peso | VRAM pico (GB) | Segundos/imagen | PSNR (dB) |
|---|---:|---:|---:|---:|
| Original (16 bits) | 16 | 25,53 | 6,30 | referencia |
| **XEIRON A4-S** | 4,48 | 8,91 | 5,21 | 19,86 |
| GGUF Q4_K_M | 4,67 | 9,01 | 8,44 | 19,80 |
| **XEIRON A6-L** | 6,77 | 12,16 | 5,84 | 25,65 |
| GGUF Q6_K | 6,61 | 11,88 | 8,90 | 24,16 |
| **XEIRON A8-S** | 8,23 | 14,39 | 6,68 | 27,06 |
| GGUF Q8_0 | 8,55 | 14,38 | 7,09 | 26,58 |

<details>
<summary><kbd>&nbsp;🔍 <b>Pulsa para ver las gráficas de Krea-2-Turbo</b>&nbsp;</kbd></summary>

![Calidad frente a VRAM pico, Krea-2-Turbo](assets/krea2_quality_vram_es.png)

![Segundos por imagen, Krea-2-Turbo](assets/krea2_seconds_per_image_es.png)

</details>

Los informes completos, las imágenes y los datos por prompt están en la carpeta `evaluation-5090` de cada repositorio de Hugging Face. El método y sus límites están en el [paper](paper/xeiron-paper-v2-es.pdf).

### Modelos

| Modelo | Modelo original | Ficheros `.xeiron` (Hugging Face) | Licencia de los pesos |
|---|---|---|---|
| Z-Image-Turbo | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | [xeiron/z-image-turbo-xeiron](https://huggingface.co/Xeiron/z-image-turbo-xeiron) | Apache-2.0 |
| Krea-2-Turbo | [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) | [xeiron/krea2-turbo-xeiron](https://huggingface.co/Xeiron/krea2-turbo-xeiron) | Krea 2 Community License |

Son versiones modificadas y no oficiales, sin relación ni respaldo de los autores originales. Cada `.xeiron` contiene **solo el transformer**: el text encoder, el VAE y el scheduler salen del modelo original.

#### Variantes

`A<n>` es la parte entera de los bits medios por peso; `S` y `L`, la mitad baja o alta de ese escalón. Más bits significan un fichero mayor. Tamaño de los ficheros en GB:

| Variante | Z-Image-Turbo | Krea-2-Turbo |
|---|---|---|
| A4-S | 3.42 | 7.18 |
| A4-L | 3.69 | 7.73 |
| A5-S | 4.06 | 8.51 |
| A5-L | 4.44 | 9.29 |
| A6-S | 4.82 | 10.07 |
| A6-L | 5.19 | 10.85 |
| A7-S | 5.57 | 11.63 |
| A7-L | 5.95 | 12.41 |
| A8-S | 6.32 | 13.19 |

El tamaño del fichero no es toda la VRAM necesaria: el resto del pipeline y las activaciones también ocupan memoria.

### Requisitos

- GPU NVIDIA. Desarrollado y probado en una tarjeta de 16 GB.
- Windows es la plataforma principal (probado con Python 3.14, PyTorch con CUDA 13.0 y Triton). Los scripts de Linux están incluidos, pero son experimentales.
- Disco: unos 33 GB (Z-Image-Turbo) o 62 GB (Krea-2-Turbo) para el repositorio original completo, más los `.xeiron` que elijas.

### Inicio rápido (Windows)

**1. Instalar.** Crea `.venv` e instala las dependencias:

```bat
git clone https://github.com/Aishor/xeiron
cd xeiron
setup.bat
```

**2. Descargar el modelo original:**

```bat
scripts-transformer\z-image-turbo\download\DL-Z-Image-Turbo.bat
```

Para Krea-2-Turbo usa `scripts-transformer\krea-2-turbo\download\DL-Krea-2-Turbo.bat`. Su repositorio es de acceso restringido: antes acepta la licencia en su página de Hugging Face y ejecuta `.venv\Scripts\hf.exe auth login`.

**3. Descargar un `.xeiron`.** Por ejemplo, una variante de Z-Image-Turbo:

```bat
.venv\Scripts\hf.exe download xeiron/z-image-turbo-xeiron Z-Image-Turbo-A4-S.xeiron --local-dir models-export\z-image-turbo-xeiron
```

Para Krea-2-Turbo la carpeta es `models-export\krea-2-turbo-xeiron`.

**4. Generar imágenes:**

```bat
scripts-transformer\z-image-turbo\inference\INF-Z-Image-Turbo.bat
```

Un menú muestra los `.xeiron` que tienes. Para saltarlo, indica la variante: `INF-Z-Image-Turbo.bat A5-L`. Los prompts se leen de `models-work/custom_prompts/`; añade `--limit 1` para generar solo el primero. Las imágenes se guardan en `outputs/<Modelo>/INF_001/`.

De forma opcional, `utils\precompute-embedings.bat` calcula una vez los embeddings de los prompts para reutilizarlos. Antes borra los `.pt` anteriores de la carpeta de embeddings de ese modelo.

#### Linux

Ejecuta `./instalar_venv_linux.sh` (crea `.venv-linux`) y usa el `.sh` que está junto a cada `.bat`.

### Verifica tus descargas

Los ficheros oficiales están firmados. Con Python 3.8 o posterior y el paquete `cryptography` (sin GPU ni PyTorch):

```bat
python -I scripts\verify-xeiron\verify_xeiron.py models-export\z-image-turbo-xeiron
```

Clave pública oficial de xeiron:

```
eea050f4701fc3b210aecaa292414d1ae1cb8208c4a21ac0086208cdc120b948
```

Descarga el verificador solo desde este repositorio de GitHub. Una firma válida demuestra origen e integridad, no la calidad de imagen. Detalles en [`scripts/verify-xeiron/`](scripts/verify-xeiron/).

### Ver la evaluación sin GPU

**En línea, sin instalar nada:**

- [xeiron.dev](https://xeiron.dev/?lang=es): visor de imágenes que compara el modelo original, XEIRON y GGUF en los 100 prompts.
- Informes completos de la RTX 5090: [Krea-2-Turbo](https://krea.xeiron.dev) · [Z-Image-Turbo](https://zimage.xeiron.dev). Sus imágenes son WebP (calidad 95); los PNG originales están en Hugging Face.

**O descárgala** y revísala sin conexión, sin GPU y sin descargar ningún modelo. Solo necesitas Python y el cliente de Hugging Face:

```
pip install -U huggingface_hub
```

#### Z-Image-Turbo

**Vista rápida (unos 12 MB):** el informe con sus tablas, veredicto y gráficas. Las galerías de imágenes quedan vacías.

```
hf download xeiron/z-image-turbo-xeiron --include "evaluation-5090/index.html" --include "evaluation-5090/plots/*" --local-dir xeiron-eval-z-image
```

**Todo (unos 12 GB, cerca de 14 000 ficheros):** todas las imágenes de cada configuración y los mapas de diferencias.

```
hf download xeiron/z-image-turbo-xeiron --include "evaluation-5090/*" --local-dir xeiron-eval-z-image
```

Después abre `xeiron-eval-z-image\evaluation-5090\index.html` en el navegador.

#### Krea-2-Turbo

**Vista rápida (unos 12 MB):** el informe con sus tablas, veredicto y gráficas. Las galerías de imágenes quedan vacías.

```
hf download xeiron/krea2-turbo-xeiron --include "evaluation-5090/index.html" --include "evaluation-5090/plots/*" --local-dir xeiron-eval-krea2
```

**Todo (unos 12 GB, cerca de 14 000 ficheros):** todas las imágenes de cada configuración y los mapas de diferencias.

```
hf download xeiron/krea2-turbo-xeiron --include "evaluation-5090/*" --local-dir xeiron-eval-krea2
```

Después abre `xeiron-eval-krea2\evaluation-5090\index.html` en el navegador.

La descarga completa tiene muchos ficheros y Hugging Face puede limitarla (error 429). Inicia sesión con `hf auth login`, espera unos minutos y repite la misma orden: continúa donde se quedó.

### Compruébalo tú mismo

No tienes que creerte las tablas. El **tribunal** es el script que las produjo: genera los mismos prompts con la misma semilla con el modelo original, las cuantizaciones GGUF y las nueve variantes XEIRON, y mide cuánto se acerca cada una al original.

Antes haz la instalación y la descarga del modelo original del [Inicio rápido](#inicio-rápido-windows). Ejemplo para Z-Image-Turbo:

**1. Todas las variantes `.xeiron` (unos 44 GB):**

```bat
.venv\Scripts\hf.exe download xeiron/z-image-turbo-xeiron --include "*.xeiron" --local-dir models-export\z-image-turbo-xeiron
```

**2. Los rivales GGUF, de [unsloth](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) (unos 17 GB):**

```bat
.venv\Scripts\hf.exe download unsloth/Z-Image-Turbo-GGUF z-image-turbo-Q4_K_M.gguf z-image-turbo-Q6_K.gguf z-image-turbo-Q8_0.gguf --local-dir models\gguf_z-image-turbo
```

**3. Primero una pasada corta, con dos prompts:**

```bat
scripts-transformer\z-image-turbo\compare\tribunal.bat --limit 2
```

**4. La pasada completa (100 prompts, dos pasadas: sin y con fusión de kernels; tarda horas):**

```bat
scripts-transformer\z-image-turbo\compare\tribunal.bat
```

**5. Genera el informe HTML:**

```bat
scripts-transformer\z-image-turbo\reports\tribunal_generate_html.bat
```

Las imágenes y `index.html` quedan en `outputs\Z-Image-Turbo\Tribunal_Batch_NN\`.

**Krea-2-Turbo:** los mismos pasos con los scripts de `krea-2-turbo`, `xeiron/krea2-turbo-xeiron` en `models-export\krea-2-turbo-xeiron` (unos 91 GB) y `krea2_turbo-Q4_K_M.gguf`, `-Q6_K.gguf`, `-Q8_0.gguf` de [vantagewithai](https://huggingface.co/vantagewithai/Krea-2-Turbo-GGUF) (unos 32 GB) en `models\gguf-Krea-2-Turbo`. En una tarjeta de 16 GB su referencia sin cuantizar se ejecuta con descarga a CPU.

Los tiempos y la VRAM dependen de tu tarjeta; las tablas publicadas son de una RTX 5090. Es normal que el PSNR varíe un poco entre máquinas.

### Forja tus propios `.xeiron`

La forja que crea los `.xeiron` a partir de los modelos originales está en este repositorio, así que puedes reconstruir las variantes publicadas o probar otro nivel de bits. Para Z-Image-Turbo y Krea-2-Turbo:

```bat
scripts-transformer\z-image-turbo\download\DL-Z-Image-Turbo.bat
scripts-transformer\z-image-turbo\convert\calibrar.bat
scripts-transformer\z-image-turbo\convert\forge.bat
```

`calibrar.bat` mide las activaciones del modelo original con 32 prompts de calibración; `forge.bat` cuantiza el transformer a 4, 6 y 8 bits y escribe los ficheros en `models-export/`, cada uno con un certificado de calidad por capa. Los ficheros salen **sin firmar** (la clave de firma es solo del autor y la herramienta de firma no está incluida); se cargan y funcionan igual, y `scripts/verify-xeiron` sigue comprobando su integridad. La calibración necesita el modelo denso y la GPU, y la de Krea-2-Turbo va con descarga a CPU, así que es lenta. El compilador se ha comprobado con un modelo sintético pequeño, pero la forja completa de los dos modelos con estos scripts todavía no se ha repetido desde este repositorio. Detalles, recetas y nombres de fichero: [La forja](docs/forge.md#espanol). La forja del Qwen3.8-27B (texto, MTP y torre de visión) y del codificador de texto Qwen3-4B está en la misma página, con los límites que enumera; el codificador de texto de Krea-2-Turbo no está incluido.

### ComfyUI

Este repositorio funciona también como nodo personalizado de ComfyUI: clónalo en `ComfyUI/custom_nodes/` e instala las dependencias con el Python de ComfyUI. El workflow de Z-Image-Turbo necesita además su [codificador de texto](https://huggingface.co/Xeiron/qwen3-4b-z-image-turbo-textencoder-xeiron). El cargador devuelve un `MODEL` normal de ComfyUI: funciona con `KSampler`, img2img, inpaint, los cargadores de LoRA habituales y el Fun ControlNet de Z-Image, y `low_vram` deja los bloques en RAM. Los pasos y los workflows de ejemplo están en [`Plugin_ComfyUI/README.md`](Plugin_ComfyUI/README.md). Probado en una RTX 5070 Ti: imágenes de Z-Image-Turbo y Krea-2-Turbo, sus codificadores de texto `.xeiron` y `low_vram`. Las LoRA se han comprobado con una sintética y el ControlNet solo con modelos diminutos en CPU, todavía no con ficheros descargados.

### Servidor local de LLM, MCP y codificadores de texto

Versión corta; las páginas completas explican cada opción.

- **Servidor local de LLM.** `scripts-transformer\server\launch_server.bat` sirve modelos de lenguaje `.xeiron` (por defecto `Qwen3.8-27B-A3-G16`, que debe estar en `models-export/`) con una API compatible con OpenAI (`/v1`), otra estilo Ollama (`/api`), una nativa (`/xeiron`) y un WebSocket (`/ws/chat`). Solo escucha en `127.0.0.1`; para abrirlo a la red define `XEIRON_HOST=0.0.0.0` **y** `XEIRON_API_KEY`. Medido en una RTX 5070 Ti (16 GB), Windows: unos 72 tokens/s en streaming y 0,93 s hasta el primer token con el modelo de 27B. [Página completa](docs/local-llm-server.md#espanol).
- **Qwen3.8-27B: texto, MTP y visión en un fichero.** Los cuatro ficheros del 27B (`A3-S`, `A3-L`, `A3-G16`, `A4-S`, de 11,8 a 14,8 GB) llevan el modelo de texto, una capa MTP (la capa extra del propio modelo, para generar varios tokens por paso) y una torre de visión a 4 bits. MTP y visión no son ficheros aparte: se eligen al cargar (`XEIRON_VARIANT`, `XEIRON_VISION=off|demanda|residente`, o `variant`/`vision`/`ctx` en `xeiron_load_model`), y lo que se deja apagado no ocupa VRAM. Las imágenes se mandan en base64 por la API de OpenAI o de Ollama, o con el argumento `imagenes` de `xeiron_chat`. La torre de visión solo se ha probado con imágenes de muestra, sin prueba estándar; el vídeo no está soportado. [Página completa](docs/qwen3.8-27b.md#espanol).
- **Servidor MCP, agente local y panel.** `scripts-transformer\server\launch_mcp.bat` expone 14 herramientas a agentes como Claude Code, entre ellas delegar una tarea sobre archivos en tu modelo local y lanzar un agente local de programación con memoria permanente. `launch_panel.bat` abre una página de monitorización en `http://127.0.0.1:8765`. [Página completa](docs/mcp-agent-panel.md#espanol).
- **Codificadores de texto.** [Qwen3-4B para Z-Image-Turbo](https://huggingface.co/Xeiron/qwen3-4b-z-image-turbo-textencoder-xeiron) y [Qwen3-VL-4B para Krea-2-Turbo](https://huggingface.co/Xeiron/qwen3-4b-vl-krea-2-turbo-textencoder-xeiron) se publican como `.xeiron` y se pueden ejecutar como modelos de lenguaje con `chat_qwen3_4b.bat` y `chat_qwen3_vl_4b.bat` (Qwen3-4B unos 235 tokens/s; Qwen3-VL-4B solo de 1 a 4 tokens/s y todavía sin soporte en el servidor; en ComfyUI solo codifica prompts de texto para Krea-2-Turbo). [Página completa](docs/text-encoders.md#espanol).

Sin probar todavía: Cline contra el modelo de 27B e instalar el paquete `.mcpb` en un cliente de escritorio.

### Estructura del repositorio

| Carpeta | Contenido |
|---|---|
| `nucleo/` | lector `.xeiron`, kernels de GPU y herramientas de inferencia |
| `scripts-transformer/` | por modelo: descarga, forja (`convert/`), inferencia, tribunal de comparación e informes |
| `scripts/` | verificador de `.xeiron` |
| `mcp_server/` | servidor MCP, agente local y panel de monitorización |
| `docs/` | páginas de la forja, el servidor de LLM, MCP/agente/panel y codificadores de texto |
| `Plugin_ComfyUI/` | nodos y workflows de ComfyUI |
| `models/`, `models-export/` | donde van los modelos originales y los `.xeiron` (no se versionan) |
| `models-work/` | prompts y embeddings |
| `paper/`, `assets/` | el paper (PDF) y las imágenes de esta página |

El tribunal de comparación genera imágenes con el modelo original, cuantizaciones GGUF y las variantes `.xeiron`, con los mismos prompts y semilla, y mide cuánto se acerca cada una al original.

### Envíanos tu benchmark

1. Instala con `setup.bat` (mira [Inicio rápido](#inicio-rápido-windows)).
2. Arranca el servidor con `scripts-transformer\server\launch_server.bat`. El panel se abre solo en el navegador (`http://127.0.0.1:8765`). Si aún no tienes modelo, el servidor arranca vacío.
3. En **Bajar modelos**, descarga un modelo de lenguaje que quepa en tu tarjeta (el panel te lo dice y comprueba el SHA-256).
4. En **Benchmark**, lanza la prueba **rápida** (32K de contexto, sin borrador y con borrador) o la **completa** (añade 64K y visión).
5. Pulsa **Enviar reporte**. Antes, el panel te enseña exactamente lo que se va a enviar.

Un reporte lleva el modelo y su SHA-256, las velocidades y la VRAM usada, y tu equipo: GPU, VRAM, límite de potencia, temperatura, enlace PCIe, CPU, RAM, driver, sistema operativo y versión de XEIRON. No lleva conversaciones, rutas ni nombres de usuario; el apodo es opcional. **No se envía nada si no lo confirmas**: el reporte va a una hoja de Google del proyecto y queda una copia en `logs/benchmark/`.

### Apoya el proyecto

Si XEIRON te resulta útil, puedes apoyar su desarrollo en Ko-fi: [ko-fi.com/xeiron](https://ko-fi.com/xeiron). Ayuda a pagar cómputo, pruebas y desarrollo.

### Licencia

- **Código:** GNU GPL v3 (ver [`LICENSE`](LICENSE)).
- **Pesos `.xeiron`:** obras derivadas, regidas por la licencia de cada modelo original. Léela antes de usarlos.

Para licencia comercial, integración en software cerrado o consultoría: xeiron.forge@gmail.com

---

XEIRON
