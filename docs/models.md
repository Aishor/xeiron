<a href="../README.md">← README</a> · [English](#english) · [Español](#espanol)

<a id="english"></a>

# Models

Everything here was tried on one RTX 5070 Ti (16 GB) under Windows, except the image tables of the README (RTX 5090). The `.xeiron` weights keep the license of the original model.

## Image models (transformer only)

| Model | Variants | File size | Download | License |
|---|---|---|---|---|
| Z-Image-Turbo | `A4-S` to `A8-S` | 3.42 to 6.32 GB | [xeiron/z-image-turbo-xeiron](https://huggingface.co/Xeiron/z-image-turbo-xeiron) | Apache-2.0 |
| Krea-2-Turbo | `A4-S` to `A8-S` | 7.18 to 13.19 GB | [xeiron/krea2-turbo-xeiron](https://huggingface.co/Xeiron/krea2-turbo-xeiron) | Krea 2 Community License |

The text encoder, VAE and scheduler come from the original model. Quality, speed and VRAM per variant: [Results](../README.md#results). File size is not the total VRAM.

## Language models

| Model | Variants | File size | Served by the local server | Page |
|---|---|---|---|---|
| Qwen3.8-27B (text, MTP, vision) | `A3-S`, `A3-L`, `A3-G16`, `A4-S` | 11.78 to 14.83 GB | yes; MTP and KV4 only for this model | [Qwen3.8-27B](qwen3.8-27b.md) |
| Muse-Glimmer-1.5-30B (text, vision, draft) | `A2-L`, `A3-S`, `A3-L`, `A4-S`, `A4-L` | 11.8 to 19.0 GB | yes | [Local server](local-llm-server.md#muse-glimmer-15-30b) |
| Nemotron-Labs-Cascade-3-30B-A3B (text, tools) | `A2-S`, `A2-L`, `A3-S`, `A3-L`, `A4-S` | 9.8 to 17.2 GB | yes | [Local server](local-llm-server.md#nemotron-labs-cascade-3-30b-a3b), [Hugging Face](https://huggingface.co/Xeiron/nemotron-labs-cascade-3-30b-a3b-xeiron) |
| Qwen3-4B (Z-Image-Turbo text encoder) | `A3-S` to `A8-S` | see repository | run with `chat_qwen3_4b.bat` | [Text encoders](text-encoders.md) |
| Qwen3-VL-4B (Krea-2-Turbo text encoder) | text only and `-VL-` (with vision) | see repository | not supported yet | [Text encoders](text-encoders.md) |

Download links for the two text encoders are on their page. The Qwen3.8-27B page gives no download link; the files go in `models-export/`.

## VRAM of the Qwen3.8-27B on 16 GB

With the default context (81920) `A3-S`, `A3-L` and `A3-G16` fit; `A4-S` only with a context of about 8192. Full table: [VRAM](qwen3.8-27b.md#vram).

## Variant names

`A<n>` is the integer part of the average bits per weight; `S` and `L` are the lower and upper half of that step. `G16` is an `A3-L` with a bit split tuned for 16 GB cards.

## Forging them

| Model | Scripts | Notes |
|---|---|---|
| Z-Image-Turbo | `scripts-transformer/z-image-turbo/convert/` | [The forge](forge.md) |
| Krea-2-Turbo | `scripts-transformer/krea-2-turbo/convert/` | calibration runs with CPU offload on 16 GB |
| Qwen3.8-27B | `scripts-transformer/Qwen3.8-27B/convert/` | the recipes of the published `A3-S` and `A3-G16` are not included |
| Qwen3-4B | `scripts-transformer/qwen3-4b/convert/` | needs the dense BF16 captures |
| Muse-Glimmer-1.5-30B | `scripts-transformer/Muse-Glimmer-1.5-30B/convert/` | [six numbered steps](forge.md#forging-muse-glimmer-15-30b), the last one (trellis) optional |
| Qwen3-VL-4B | none | not forged by these scripts |

Forged files are unsigned; they load the same.

---

<a id="espanol"></a>

# Modelos

Todo lo que hay aquí se probó en una RTX 5070 Ti (16 GB) bajo Windows, excepto las tablas de imágenes del README (RTX 5090). Los pesos `.xeiron` conservan la licencia del modelo original.

## Modelos de imagen (solo transformer)

| Modelo | Variantes | Tamaño de archivo | Descarga | Licencia |
|---|---|---|---|---|
| Z-Image-Turbo | `A4-S` a `A8-S` | 3.42 a 6.32 GB | [xeiron/z-image-turbo-xeiron](https://huggingface.co/Xeiron/z-image-turbo-xeiron) | Apache-2.0 |
| Krea-2-Turbo | `A4-S` a `A8-S` | 7.18 a 13.19 GB | [xeiron/krea2-turbo-xeiron](https://huggingface.co/Xeiron/krea2-turbo-xeiron) | Krea 2 Community License |

El codificador de texto, el VAE y el planificador (scheduler) provienen del modelo original. Calidad, velocidad y VRAM por variante: [Resultados](../README.md#results). El tamaño del archivo no es la VRAM total.

## Modelos de lenguaje

| Modelo | Variantes | Tamaño de archivo | Servido por el servidor local | Página |
|---|---|---|---|---|
| Qwen3.8-27B (texto, MTP, visión) | `A3-S`, `A3-L`, `A3-G16`, `A4-S` | 11.78 a 14.83 GB | sí; MTP y KV4 solo para este modelo | [Qwen3.8-27B](qwen3.8-27b.md) |
| Muse-Glimmer-1.5-30B (texto, visión, borrador) | `A2-L`, `A3-S`, `A3-L`, `A4-S`, `A4-L` | 11,8 a 19,0 GB | sí | [Servidor local](local-llm-server.md#muse-glimmer-15-30b) |
| Nemotron-Labs-Cascade-3-30B-A3B (texto, herramientas) | `A2-S`, `A2-L`, `A3-S`, `A3-L`, `A4-S` | 9,8 a 17,2 GB | sí | [Servidor local](local-llm-server.md#nemotron-labs-cascade-3-30b-a3b-1), [Hugging Face](https://huggingface.co/Xeiron/nemotron-labs-cascade-3-30b-a3b-xeiron) |
| Qwen3-4B (codificador de texto de Z-Image-Turbo) | `A3-S` a `A8-S` | ver repositorio | se ejecuta con `chat_qwen3_4b.bat` | [Codificadores de texto](text-encoders.md) |
| Qwen3-VL-4B (codificador de texto de Krea-2-Turbo) | solo texto y `-VL-` (con visión) | ver repositorio | aún no compatible | [Codificadores de texto](text-encoders.md) |

Los enlaces de descarga para los dos codificadores de texto están en su página. La página de Qwen3.8-27B no proporciona enlace de descarga; los archivos van en `models-export/`.

## VRAM de Qwen3.8-27B en 16 GB

Con el contexto predeterminado (81920), `A3-S`, `A3-L` y `A3-G16` caben; `A4-S` solo con un contexto de aproximadamente 8192. Tabla completa: [VRAM](qwen3.8-27b.md#vram).

## Nombres de variantes

`A<n>` es la parte entera de los bits promedio por peso; `S` y `L` son la mitad inferior y superior de ese paso. `G16` es un `A3-L` con una división de bits ajustada para tarjetas de 16 GB.

## Cómo forjarlos

| Modelo | Scripts | Notas |
|---|---|---|
| Z-Image-Turbo | `scripts-transformer/z-image-turbo/convert/` | [La forja](forge.md) |
| Krea-2-Turbo | `scripts-transformer/krea-2-turbo/convert/` | la calibración se ejecuta con descarga a CPU en 16 GB |
| Qwen3.8-27B | `scripts-transformer/Qwen3.8-27B/convert/` | las recetas de `A3-S` y `A3-G16` publicadas no están incluidas |
| Qwen3-4B | `scripts-transformer/qwen3-4b/convert/` | necesita las capturas densas BF16 |
| Muse-Glimmer-1.5-30B | `scripts-transformer/Muse-Glimmer-1.5-30B/convert/` | [seis pasos numerados](forge.md#forjar-muse-glimmer-15-30b), el último (enrejado) opcional |
| Qwen3-VL-4B | ninguno | no forjado por estos scripts |

Los archivos forjados no están firmados; se cargan igual.
