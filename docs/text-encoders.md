<a href="../README.md">← README</a> · [English](#english) · [Español](#espanol)

<a id="english"></a>

# Qwen3-4B and Qwen3-VL-4B: text encoders

Z-Image-Turbo and Krea-2-Turbo read your prompt through a language model (the *text encoder*) before drawing. Those encoders are also published in `.xeiron` format, in several sizes:

| For | Model | Hugging Face repository | Files |
|---|---|---|---|
| Z-Image-Turbo | Qwen3-4B | [qwen3-4b-z-image-turbo-textencoder-xeiron](https://huggingface.co/Xeiron/qwen3-4b-z-image-turbo-textencoder-xeiron) | `Z-Image-Turbo-TextEncoder-A3-S` … `A8-S` |
| Krea-2-Turbo | Qwen3-VL-4B | [qwen3-4b-vl-krea-2-turbo-textencoder-xeiron](https://huggingface.co/Xeiron/qwen3-4b-vl-krea-2-turbo-textencoder-xeiron) | `Krea-2-Turbo-TextEncoder-A*` (text only) and `Krea-2-Turbo-TextEncoder-VL-A*` (complete, with the vision tower) |

Both are derived from Qwen models and keep their Apache 2.0 license. The `A<number>` in a name is the bit level (A4 is about 4 bits per weight); `S` and `L` are the lower and upper half of that level (`L` is larger).

In the image pipelines they are loaded for you (in ComfyUI, with the `XEIRON CLIP Loader` node; the tokenizer and configuration are read from the `.xeiron` file).

## Running them as language models

You can also chat with them directly, which is a quick way to check a download or to try a very small local model. Both scripts read the tokenizer and `config.json` from a base model folder.

| Variable | Meaning |
|---|---|
| `XEIRON_FILE` | the `.xeiron` file to run (a default under `models-export/` is set in each script) |
| `XEIRON_BASE` | folder with the original model's `config.json` and tokenizer (`models\Qwen3-4B` or `models\Qwen3-VL-4B`) |

**Qwen3-4B** (text only):

```bat
scripts-transformer\qwen3-4b\chat_qwen3_4b.bat
scripts-transformer\qwen3-4b\chat_qwen3_4b.bat --prompt "Hello"
```

Without arguments it opens an interactive chat. It decodes with CUDA Graph and an INT8 matrix-vector kernel.

**Qwen3-VL-4B** (text and images; use the complete `-VL-` file):

```bat
scripts-transformer\qwen3-vl-4b\chat_qwen3_vl_4b.bat "Explain what a text encoder is."
scripts-transformer\qwen3-vl-4b\chat_qwen3_vl_4b.bat "Describe the image in two sentences." photo.png
```

Close any XEIRON server that is using the GPU first. Use the pinned `transformers==5.25.0`: the Qwen3 fusion works with 5.14 and 5.25; with another version it switches itself off with a warning and decoding is slower.

## What was measured

On one RTX 5070 Ti (16 GB), Windows:

- **Qwen3-4B (A4-L):** 226 to 241 tokens/s once warmed up, with a peak of 3.1 GB of VRAM.
- **Qwen3-VL-4B:** it answers texts and describes images, but at about 1 to 4 tokens/s because it uses the plain transformers cache. It is a check, not a fast path. The local server does not support it yet. In ComfyUI it works as the text encoder of Krea-2-Turbo (`arch=krea2`), with text prompts only: image input is not supported.

The other tools in the repository that use these encoders (`embeds_*` and `evaluar_te_*` under `nucleo/transformer/tools/`) compute prompt embeddings and measure how close a compressed encoder is to the original.

See also: [Local LLM server](local-llm-server.md) · [MCP server, agent and panel](mcp-agent-panel.md).

---

<a id="espanol"></a>

# Qwen3-4B y Qwen3-VL-4B: codificadores de texto

Z-Image-Turbo y Krea-2-Turbo leen tu prompt con un modelo de lenguaje (el *codificador de texto*) antes de dibujar. Esos codificadores también se publican en formato `.xeiron`, en varios tamaños:

| Para | Modelo | Repositorio en Hugging Face | Ficheros |
|---|---|---|---|
| Z-Image-Turbo | Qwen3-4B | [qwen3-4b-z-image-turbo-textencoder-xeiron](https://huggingface.co/Xeiron/qwen3-4b-z-image-turbo-textencoder-xeiron) | `Z-Image-Turbo-TextEncoder-A3-S` … `A8-S` |
| Krea-2-Turbo | Qwen3-VL-4B | [qwen3-4b-vl-krea-2-turbo-textencoder-xeiron](https://huggingface.co/Xeiron/qwen3-4b-vl-krea-2-turbo-textencoder-xeiron) | `Krea-2-Turbo-TextEncoder-A*` (solo texto) y `Krea-2-Turbo-TextEncoder-VL-A*` (completos, con la torre de visión) |

Los dos derivan de modelos Qwen y mantienen su licencia Apache 2.0. El `A<número>` del nombre es el nivel de bits (A4 son unos 4 bits por peso); `S` y `L` son la mitad inferior y la superior de ese nivel (`L` es más grande).

En los flujos de imagen se cargan solos (en ComfyUI, con el nodo `XEIRON CLIP Loader`; el tokenizador y la configuración se leen del propio `.xeiron`).

## Ejecutarlos como modelos de lenguaje

También puedes chatear con ellos directamente, que es una forma rápida de comprobar una descarga o de probar un modelo local muy pequeño. Los dos scripts leen el tokenizador y el `config.json` de una carpeta con el modelo base.

| Variable | Qué es |
|---|---|
| `XEIRON_FILE` | el fichero `.xeiron` que se ejecuta (cada script trae uno por defecto en `models-export/`) |
| `XEIRON_BASE` | carpeta con el `config.json` y el tokenizador del modelo original (`models\Qwen3-4B` o `models\Qwen3-VL-4B`) |

**Qwen3-4B** (solo texto):

```bat
scripts-transformer\qwen3-4b\chat_qwen3_4b.bat
scripts-transformer\qwen3-4b\chat_qwen3_4b.bat --prompt "Hola"
```

Sin argumentos abre un chat interactivo. Decodifica con CUDA Graph y un kernel INT8 de matriz por vector.

**Qwen3-VL-4B** (texto e imágenes; usa el fichero completo `-VL-`):

```bat
scripts-transformer\qwen3-vl-4b\chat_qwen3_vl_4b.bat "Explica qué es un codificador de texto."
scripts-transformer\qwen3-vl-4b\chat_qwen3_vl_4b.bat "Describe la imagen en dos frases." foto.png
```

Cierra antes cualquier servidor XEIRON que tenga la GPU ocupada. Usa `transformers==5.25.0`, la versión fijada: la fusión de Qwen3 funciona con 5.14 y 5.25; con otra se apaga sola con un aviso y la decodificación va más lenta.

## Qué se ha medido

En una RTX 5070 Ti (16 GB), Windows:

- **Qwen3-4B (A4-L):** de 226 a 241 tokens/s una vez calentado, con un pico de 3,1 GB de VRAM.
- **Qwen3-VL-4B:** responde a textos y describe imágenes, pero a unos 1 a 4 tokens/s porque usa la caché normal de transformers. Es una comprobación, no un camino rápido. El servidor local todavía no lo soporta. En ComfyUI funciona como codificador de texto de Krea-2-Turbo (`arch=krea2`), solo con prompts de texto: no admite imágenes de entrada.

Las otras herramientas del repositorio que usan estos codificadores (`embeds_*` y `evaluar_te_*` en `nucleo/transformer/tools/`) calculan los embeddings de un prompt y miden cuánto se acerca un codificador comprimido al original.

Ver también: [Servidor local de LLM](local-llm-server.md) · [Servidor MCP, agente y panel](mcp-agent-panel.md).
