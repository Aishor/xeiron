[← Back to the README](../README.md)

# The evaluation: see it or repeat it

## See the evaluation without a GPU

**Online, nothing to install:**

- [xeiron.dev](https://xeiron.dev): image viewer comparing the original model, XEIRON and GGUF over the 100 prompts.
- Full RTX 5090 reports: [Krea-2-Turbo](https://krea.xeiron.dev) · [Z-Image-Turbo](https://zimage.xeiron.dev). Their images are WebP (quality 95); the original PNG files are on Hugging Face.

**Or download it** and read it offline, without a GPU and without downloading any model. You only need Python and the Hugging Face client:

```
pip install -U huggingface_hub
```

### Z-Image-Turbo

**Quick look (about 12 MB):** the report with its tables, verdict and plots. The image galleries stay empty.

```
hf download xeiron/z-image-turbo-xeiron --include "evaluation-5090/index.html" --include "evaluation-5090/plots/*" --local-dir xeiron-eval-z-image
```

**Everything (about 12 GB, around 14,000 files):** all images of every configuration and the difference maps.

```
hf download xeiron/z-image-turbo-xeiron --include "evaluation-5090/*" --local-dir xeiron-eval-z-image
```

Then open `xeiron-eval-z-image\evaluation-5090\index.html` in your browser.

### Krea-2-Turbo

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

## Check it yourself

You do not have to believe the tables. The **tribunal** is the script that produced them: it generates the same prompts with the same seed using the original model, the GGUF quantizations and the nine XEIRON variants, and measures how close each one is to the original.

Do the install and the original model download from [Quick start](../README.md#quick-start-windows) first. Example for Z-Image-Turbo:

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
