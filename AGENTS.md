# XEIRON: guide for AI agents

You are helping someone install or use XEIRON on their computer, or changing its code. XEIRON runs image and language models compressed into `.xeiron` files on an NVIDIA GPU. What the user asks for always comes before this guide.

## Ask first

- **Large downloads.** Tell the user the size and the free disk space before downloading: a `.xeiron` takes 3 to 19 GB, and the original Z-Image-Turbo about 33 GB.
- **Long or heavy GPU jobs:** the forge, the tribunal and the full benchmark.
- **Accounts and licenses.** The user accepts model licenses and signs in to Hugging Face. Never ask for a token in the chat.
- **Deleting files, stopping programs you did not start, or opening the server to the network.**

Run one GPU job at a time. Two at once distort speed and memory.

## Install (Windows)

The commands in this guide are for **PowerShell**, from the repository root. Do not run the `cmd /c` ones in Git Bash: they hang there.

1. Check the requirements: `git --version`, `python --version` (3.10 or later) and `nvidia-smi`. An NVIDIA GPU is required. XEIRON is developed on 16 GB; [docs/models.md](docs/models.md) says what fits.
2. If you do not have the repository yet:

   ```
   git clone https://github.com/Aishor/xeiron
   cd xeiron
   ```

3. If `nvidia-smi` shows more than one card, choose one now (see the table).
4. Create `.venv` and install everything:

   ```
   cmd /c ".\setup.bat < NUL"
   ```

   The `.bat` files end in `pause`; `< NUL` stops them from waiting for a key. Keep the `.\`: some environments do not look for programs in the current folder. It downloads several GB. It took about 10 minutes in our test, so run it in the background.
5. It worked if the last lines show the versions, `CUDA disponible: True` and `[OK] Entorno listo`.

| Problem | What to do |
|---|---|
| No Python 3.14 | the script falls back to the system `python` (3.10 or later). To choose one: `$env:PY_VER="3.12"` before running it |
| `CUDA disponible: False` | update the NVIDIA driver. If that is not possible, run `.venv\Scripts\python -m pip uninstall -y torch torchvision`, set `$env:TORCH_INDEX="https://download.pytorch.org/whl/cu128"` and install again (without uninstalling, pip keeps the old one) |
| More than one NVIDIA card | before installing or running anything, set `$env:CUDA_DEVICE_ORDER="PCI_BUS_ID"` and `$env:CUDA_VISIBLE_DEVICES="0"`, with the index that `nvidia-smi` shows for the card you want. Repeat it in every new terminal |

Linux is experimental: `./instalar_venv_linux.sh` creates `.venv-linux`. There is a `.sh` next to many of the `.bat` files.

## Run a language model

1. Choose a file that fits in [docs/models.md](docs/models.md) and download it to a subfolder of `models-export/`. For example, for 16 GB:

   ```
   .venv\Scripts\hf.exe download Xeiron/muse-glimmer-1.5-30b-xeiron Muse-Glimmer-1.5-30B-A3-S.xeiron --local-dir models-export\muse-glimmer-1.5-30b
   ```

2. Start the server in the background, without `.xeiron` in the name. It keeps running until you stop it:

   ```
   scripts-transformer\server\launch_server_auto.bat Muse-Glimmer-1.5-30B-A3-S
   ```

3. Wait until `http://127.0.0.1:8080/health` lists the model in `models_loaded`. The API is OpenAI-compatible, at `http://127.0.0.1:8080/v1`.
4. The panel is at `http://127.0.0.1:8765`. It can also download models and check their SHA-256.

More: [local server](docs/local-llm-server.md) · [MCP and local agent](docs/mcp-agent-panel.md).

## Generate an image

For Z-Image-Turbo, download the original model (about 33 GB) and one `.xeiron` (3.4 GB), then generate one image:

```
cmd /c "scripts-transformer\z-image-turbo\download\DL-Z-Image-Turbo.bat < NUL"
.venv\Scripts\hf.exe download Xeiron/z-image-turbo-xeiron Z-Image-Turbo-A4-S.xeiron --local-dir models-export\z-image-turbo-xeiron
cmd /c "scripts-transformer\z-image-turbo\inference\INF-Z-Image-Turbo.bat A4-S --limit 1 < NUL"
```

The image is saved under `outputs/`. Look at it: a black or noisy image is a failure even if the program ends without errors. Krea-2-Turbo needs its license accepted first: see [Quick start](README.md#quick-start-windows). For ComfyUI, see [the plugin](Plugin_ComfyUI/README.md).

## Check that it works

Do not say it works because a command ended with code 0. Get a real answer or image, and read the log in `logs/`. Report only speeds you measured. If you did not test something, say so.

## Offer a report at the end

Reports from other computers help the project: XEIRON has been tested on very few cards. A failed installation is as useful as a good one.

While you work, note what failed, the error and what fixed it. When you finish, or if you cannot go on:

1. **Ask the user once** whether they want a report. If they say no, or have said they do not want one, or `XEIRON_AGENT_REPORT=0` is defined, do not mention it again.
2. If they agree, run the script with any Python. It writes a local file and sends nothing:

   ```
   python scripts/install-report/install_report.py --agent "<your name>" --task llm --result ok --model <file> --problem "<error>" --fix "<what solved it>" --measure http://127.0.0.1:8080
   ```

   `--task` is `install`, `llm`, `image`, `comfyui`, `mcp`, `forge` or `other`; `--result` is `ok`, `partial` or `failed`. Repeat `--problem` and `--fix` as needed. `--measure` is only for a running language model.
3. Show the user the whole report and the link. **The user decides, reads it and submits it.** Do not open the link, create the issue or send the report in any other way.

Write only technical facts: no conversations, prompts, file contents, names or paths. The script removes paths, names and keys, but check the text yourself. Details: [what a report contains](docs/install-report.md). For comparable speeds, the user can run the **Benchmark** in the panel, which has its own confirmation.

## Forge a model

For a new model, follow [docs/forge-master-prompt_eng.md](docs/forge-master-prompt_eng.md). For the published ones, [docs/forge.md](docs/forge.md).

## Change the code

- Code, comments and `.bat` messages are in Spanish; the documentation is in English and Spanish. Keep both languages in step.
- Every code file starts with the SPDX header that the others have. `.bat` files use CRLF.
- Tests: `setup.bat` does not install pytest. Run `.venv\Scripts\python -m pip install pytest` once, then `.venv\Scripts\python -m pytest -q tests`. The full run takes about 7 minutes, so run it in the background. Some need a GPU and are skipped without it.
- Do not add models, logs, local paths or personal data to git. Do not commit or push unless the user asks.
