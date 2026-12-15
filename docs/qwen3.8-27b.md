# Qwen3.8-27B in `.xeiron`: text, MTP and vision tower in one file

**English** · [Español](#espanol)

The 27B language model comes as **four files**. Each one contains three things:

| Part | What it is | Bits |
|---|---|---|
| Text model | The Qwen3.8-27B weights, quantized with variable bits per tensor | 3 to 4 bits on average |
| MTP layer | The model's own extra prediction layer, used for speculative decoding (several tokens per step) | 4 bits |
| Vision tower | The image encoder, so the model can read pictures | 4 bits |

MTP and vision are **not separate files or variants**: they live inside the same file and you choose them **when the model is loaded**. What you do not turn on takes no VRAM.

Original model: `Qwen/Qwen3.8-27B` (Apache 2.0). Sizes are in decimal GB (1 GB = 10^9 bytes).

| File | Size | bits/weight | Perplexity (text) |
|---|---|---|---|
| Qwen3.8-27B-A3-S | 11.78 GB | 3.384 | 5.631 |
| Qwen3.8-27B-A3-L | 13.07 GB | 3.756 | 5.471 |
| Qwen3.8-27B-A3-G16 | 13.21 GB | 3.797 | 5.458 |
| Qwen3.8-27B-A4-S | 14.83 GB | 4.263 | 5.393 |

Name: `A<integer part of the bits per weight>-<S|L>` (S: fractional part 0 to 0.5; L: 0.5 to 1). `G16` is an `A3-L` with a different bit split, tuned for 16 GB cards; its header says `A3-L`. Perplexity: 40 windows of 1024 tokens, measured on the text-only variants, whose tensors are identical to those in these files.

## MTP: several tokens per step

MTP (multi-token prediction) is an extra layer that the model carries to guess the next tokens. The server uses it for **speculative decoding**: the layer proposes a few tokens (`XEIRON_MTP_K`, default 2, from 0 to 3), the full model checks them in one pass and keeps the ones that are right. When the guesses are right, you get more than one token per step.

You choose it with the decoding variant:

| Variant | MTP | 4-bit KV cache |
|---|---|---|
| `normal` | no | no |
| `kv4` | no | yes (about 4 times more context, and prefix reuse) |
| `mtp` | yes | no |
| `mtp-kv4` (default) | yes | yes |

MTP can change the exact words of an answer compared with `normal`, so a text that is not identical is not necessarily a worse text. The [tribunal report](qwen3.8-27b-tribunal.md) measures how often the text matches, for each file and mode.

## Vision tower: the model can read images

The vision tower is stored inside the file at 4 bits. Quality of the 4-bit tower against bf16: an average of 24.1 dB SQNR on its output, and 22.3 dB for the worst of 25 images that were not used to calibrate (cosine 0.9988). The test images are described correctly, but **no standard image-understanding benchmark has been run**. Video is not supported.

You choose it with `XEIRON_VISION` (or `--vision`, or `vision` when loading):

| Value | What happens |
|---|---|
| `off` (default) | The tower is not loaded. It takes no VRAM; an image in a request is replaced by a notice in the text |
| `demanda` | The weights stay in RAM and go up to the GPU only while an image is being encoded (recommended) |
| `residente` | The tower stays in the GPU: about 0.3 s less per new image, about 250 MiB more VRAM |

Each image is fitted to at most `XEIRON_VISION_MAX_PX` pixels (default 1048576, which is 1024 tokens; 1 token = 32 x 32 pixels). Remote URLs and file paths are rejected by the server: images go as base64 in the request. Details of the API are in the [server README](../scripts-transformer/server/README.md#mtp-y-visión-mismo-fichero-se-eligen-al-cargar); the code is `nucleo/transformer/vision_runtime.py`.

## Loading it with the options you want

Without restarting the server:

```powershell
curl.exe -X POST http://127.0.0.1:8080/xeiron/load -H "Content-Type: application/json" -d '{\"model_id\":\"Qwen3.8-27B-A3-G16\",\"variant\":\"mtp-kv4\",\"vision\":\"demanda\",\"ctx\":81920}'
```

Or from the MCP server: `xeiron_load_model` takes `variant`, `vision` and `ctx`, and `xeiron_chat` takes `imagenes=[paths]` (the local connector reads the file and sends it in base64). The panel on port 8765 has MTP/KV and vision selectors next to "Load". If the model is already loaded with other options, it reloads (about 25 to 45 s). See [MCP and agent panel](mcp-agent-panel.md) and [Local LLM server](local-llm-server.md).

## VRAM

RTX 5070 Ti with 16 GB (16 303 MiB), Windows 11, MTP and 4-bit KV cache. Peak of the whole GPU, in MiB.

| File | Context | No vision | Vision on demand | Vision resident |
|---|---|---|---|---|
| A3-S | 81920 | 13 936 | 14 012 | 14 260 |
| A3-L | 81920 | 15 130 | 15 248 | 15 462 |
| A3-G16 | 81920 | 15 318 | 15 340 | 15 608 |
| A4-S | 8192 | 15 442 | 15 612 | 15 760 |

`A4-S` only fits with a context of about 8192 on 16 GB. With resident vision, `A3-L` and `A3-G16` are very tight at 81920.

## What was measured, and what was not

- All figures are ours, on a single machine (RTX 5070 Ti 16 GB, Windows 11). Independent comparisons are welcome.
- Speed, text match against the normal mode and the bit map of every file: [tribunal report](qwen3.8-27b-tribunal.md) (in Spanish).
- It is not compared with other formats or programs for this model.
- **Not done yet:** Ed25519 signature of these files, a standard vision test and a text-in-image test, and a context above 8192 for `A4-S`.

<a id="espanol"></a>

# Qwen3.8-27B en `.xeiron`: texto, MTP y torre de visión en un fichero

[English](#qwen38-27b-in-xeiron-text-mtp-and-vision-tower-in-one-file) · **Español**

El modelo de lenguaje de 27B se distribuye en **cuatro ficheros**. Cada uno contiene tres cosas:

| Parte | Qué es | Bits |
|---|---|---|
| Modelo de texto | Los pesos del Qwen3.8-27B, cuantizados con bits variables por tensor | de 3 a 4 bits de media |
| Capa MTP | La capa extra de predicción del propio modelo, para decodificación especulativa (varios tokens por paso) | 4 bits |
| Torre de visión | El codificador de imágenes, para que el modelo pueda leer fotos | 4 bits |

El MTP y la visión **no son ficheros ni variantes aparte**: están dentro del mismo fichero y se eligen **al cargar el modelo**. Lo que no se activa no ocupa VRAM.

Modelo original: `Qwen/Qwen3.8-27B` (Apache 2.0). Tamaños en GB decimales (1 GB = 10^9 bytes).

| Fichero | Tamaño | bits/peso | Perplejidad (texto) |
|---|---|---|---|
| Qwen3.8-27B-A3-S | 11,78 GB | 3,384 | 5,631 |
| Qwen3.8-27B-A3-L | 13,07 GB | 3,756 | 5,471 |
| Qwen3.8-27B-A3-G16 | 13,21 GB | 3,797 | 5,458 |
| Qwen3.8-27B-A4-S | 14,83 GB | 4,263 | 5,393 |

Nombre: `A<parte entera de los bits/peso>-<S|L>` (S: decimal de 0 a 0,5; L: de 0,5 a 1). `G16` es una `A3-L` con otro reparto de bits, ajustada a tarjetas de 16 GB; su cabecera dice `A3-L`. Perplejidad: 40 ventanas de 1024 tokens, medida en las variantes de solo texto, cuyos tensores son idénticos a los de estos ficheros.

## MTP: varios tokens por paso

El MTP (predicción de varios tokens) es una capa extra que lleva el modelo para adivinar los tokens siguientes. El servidor la usa para **decodificación especulativa**: la capa propone unos pocos tokens (`XEIRON_MTP_K`, por defecto 2, de 0 a 3), el modelo completo los comprueba de una pasada y se queda con los que acierta. Cuando acierta, salen más de un token por paso.

Se elige con la variante de decodificación:

| Variante | MTP | Caché KV de 4 bits |
|---|---|---|
| `normal` | no | no |
| `kv4` | no | sí (unas 4 veces más contexto y reutilización de prefijo) |
| `mtp` | sí | no |
| `mtp-kv4` (por defecto) | sí | sí |

El MTP puede cambiar las palabras exactas de una respuesta respecto al modo `normal`, así que un texto que no sale idéntico no es por fuerza peor. El [informe del tribunal](qwen3.8-27b-tribunal.md) mide cuántas veces coincide el texto, por fichero y por modo.

## Torre de visión: el modelo puede leer imágenes

La torre de visión va dentro del fichero a 4 bits. Calidad de la torre a 4 bits frente a bf16: 24,1 dB de SQNR de media en su salida y 22,3 dB en la peor de 25 imágenes que no se usaron para calibrar (coseno 0,9988). Las imágenes de prueba se describen correctamente, pero **no se ha pasado ninguna prueba estándar de comprensión de imágenes**. Vídeo: no soportado.

Se elige con `XEIRON_VISION` (o `--vision`, o `vision` al cargar):

| Valor | Qué pasa |
|---|---|
| `off` (defecto) | La torre no se carga. No ocupa VRAM; una imagen en la petición se sustituye por un aviso en el texto |
| `demanda` | Los pesos se quedan en RAM y suben a la GPU solo mientras se codifica una imagen (recomendado) |
| `residente` | La torre se queda en la GPU: unos 0,3 s menos por imagen nueva y unos 250 MiB más de VRAM |

Cada imagen se ajusta a un máximo de `XEIRON_VISION_MAX_PX` píxeles (defecto 1048576, que son 1024 tokens; 1 token = 32 x 32 píxeles). El servidor rechaza las URL remotas y las rutas de fichero: las imágenes viajan en base64 dentro de la petición. Los detalles de la API están en el [README del servidor](../scripts-transformer/server/README.md#mtp-y-visión-mismo-fichero-se-eligen-al-cargar); el código es `nucleo/transformer/vision_runtime.py`.

## Cargarlo con las opciones que quieras

Sin reiniciar el servidor:

```powershell
curl.exe -X POST http://127.0.0.1:8080/xeiron/load -H "Content-Type: application/json" -d '{\"model_id\":\"Qwen3.8-27B-A3-G16\",\"variant\":\"mtp-kv4\",\"vision\":\"demanda\",\"ctx\":81920}'
```

O desde el servidor MCP: `xeiron_load_model` admite `variant`, `vision` y `ctx`, y `xeiron_chat` admite `imagenes=[rutas]` (el conector local lee el fichero y lo manda en base64). El panel del puerto 8765 tiene selectores de MTP/KV y visión junto a «Cargar». Si el modelo ya está cargado con otras opciones, se recarga (unos 25 a 45 s). Ver [MCP y panel del agente](mcp-agent-panel.md#espanol) y [Servidor local de LLM](local-llm-server.md#espanol).

## VRAM

RTX 5070 Ti de 16 GB (16 303 MiB), Windows 11, MTP y caché KV de 4 bits. Pico de toda la GPU, en MiB.

| Fichero | Contexto | Sin visión | Visión a demanda | Visión residente |
|---|---|---|---|---|
| A3-S | 81920 | 13 936 | 14 012 | 14 260 |
| A3-L | 81920 | 15 130 | 15 248 | 15 462 |
| A3-G16 | 81920 | 15 318 | 15 340 | 15 608 |
| A4-S | 8192 | 15 442 | 15 612 | 15 760 |

`A4-S` solo cabe con un contexto de unos 8192 en 16 GB. Con visión residente, `A3-L` y `A3-G16` van muy justas a 81920.

## Qué se ha medido y qué no

- Todas las cifras son propias, en una sola máquina (RTX 5070 Ti de 16 GB, Windows 11). Se agradecen las comparaciones independientes.
- Velocidad, coincidencia del texto con el modo normal y mapa de bits de cada fichero: [informe del tribunal](qwen3.8-27b-tribunal.md).
- No se compara con otros formatos ni programas para este modelo.
- **Todavía no hecho:** firma Ed25519 de estos ficheros, una prueba estándar de visión y de texto dentro de imágenes, y un contexto superior a 8192 para `A4-S`.
