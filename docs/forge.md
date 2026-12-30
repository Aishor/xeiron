<a href="../README.md">← README</a> · [English](#english) · [Español](#espanol)

<a id="english"></a>

# The forge: build your own `.xeiron`

The `.xeiron` files published on Hugging Face were made with the tools in this repository. You can rebuild them, or forge a different bit level, from the original model. The forge is the compiler that reads the original weights, quantizes them and writes the `.xeiron` container.

## What the forge does

1. **Calibration (once per model).** The original, dense model generates images for 32 calibration prompts. For every linear layer the forge records how strong the input signal is in each channel. This tells the quantizer which channels matter most for the output, not only for the weight itself.
2. **Quantization.** Each tensor is split into blocks of 256 weights. Every four neighbouring weights become two 2D points stored as an angle and a radius on a low-resolution grid, with a base value and an amplitude shared by the block (polar quantization on the flat Clifford torus; see the paper). Before that, a Hadamard rotation of 64 spreads the outliers.
3. **Bit allocation.** A *layer profile* (`models-work/Setup_files/layer_profile_*.json`) says how many bits each tensor gets, based on measured sensitivity, so important tensors get more. At 4 and 6 bits the recipe also uses an asymmetric split and nested rings, and the calibration weights the quantization error by the real signal (the *weighted encoder*).
4. **Writing.** The compiler writes the `.xeiron` file with a per-layer quality certificate (error and SQNR in dB) embedded in its index.

Recipes in this repository: **v4** for 4 and 6 bits (everything above) and **v2** for 8 bits (Hadamard rotation and sensitivity-based allocation only), run by `forge.bat`. The published image-model files (`A4-S` to `A8-S`) use the later **v5-gptq** recipe, which adds a GPTQ-style compensation by planes with the full input covariance of each block, a Hadamard rotation of 64 and act-order. It takes two steps per model, `calibrar-gptq.bat` (captures `H` for every block with the BF16 model) and `forja-gptq-lote.bat` (forges the nine variants `A4-S` to `A8-S` and `A4-L` to `A7-L`), with the bit maps in `models-work/Setup_files/lote_zit` and `lote_krea` (Krea-2-Turbo). `forge.bat` is the simpler path and does not reproduce the published files bit for bit.

## Requirements

- An NVIDIA GPU and the same environment as the rest of the repository (`setup.bat`).
- The original models in `models/`, with the scripts in `scripts-transformer/<model>/download/`.
- For Z-Image-Turbo, the text encoder as a single file: `models/text_encoders/qwen_3_4b.safetensors` (from `Comfy-Org/Z-Image-Turbo`, folder `split_files/text_encoders`). For Krea-2-Turbo it is already inside the model download (`models/Krea-2-Turbo/text_encoder/model.safetensors`).
- Disk space for the original model, the calibration data and the output files.

The calibration needs the dense model and generates images with it, so it is the heaviest step. Krea-2-Turbo in BF16 does not fit in 16 GB: its script runs with `--cpu-offload`, which is slow. If you already have a `.xeiron` of the model (for Krea-2-Turbo, at 8 bits) you can capture with it instead: set `XEIRON_CAPTURA` to its path before running `calibrar.bat`.

## Steps (Windows)

Replace `z-image-turbo` with `krea-2-turbo` for the other model.

```bat
scripts-transformer\z-image-turbo\download\DL-Z-Image-Turbo.bat
scripts-transformer\z-image-turbo\convert\calibrar.bat
scripts-transformer\z-image-turbo\convert\forge.bat
```

1. `DL-...bat` downloads the original model into `models/`.
2. `calibrar.bat` computes the embeddings of the 32 prompts in `models-work/custom_prompts/prompts-calib32.txt` and writes `models-work/calibracion/*_calib32_diag.pt`. These prompts are different from the evaluation prompts on purpose.
3. `forge.bat` forges 4, 6 and 8 bits into `models-export/<model>/`. The files are named `<model>_4b.xeiron`, `_6b.xeiron` and `_8b.xeiron`. Extra arguments go to the compiler (`nucleo/transformer/tools/compiler.py --help` lists them all).
4. Check a file with `scripts-transformer\z-image-turbo\convert\inspect_xeiron.bat models-export\z_image_turbo\z_image_turbo_4b.xeiron`. It prints the header, the integrity check and the quality certificate.

The compiler prints the average bits per weight of each file. The published names (`A4-S`, `A4-L`, ...) come from that number: `A<n>` is its integer part, and `S` and `L` are the lower and upper half of the step. Rename your files if you want the same convention. The tribunal looks for files with the published names, so rename yours that way before comparing; the other tools take the path of any `.xeiron`.

## Forging language models (Qwen3.8-27B and the Qwen3-4B text encoder)

Language models use the same compiler but another calibration: instead of generating images, the forge records the inputs of every linear layer on **text** (for the Qwen3-4B that feeds Z-Image-Turbo, on image prompts). The production recipe is a GPTQ-style compensation by planes with the full input covariance of each layer (`H`), a Hadamard rotation of 64, act-order, blocks of 256, asymmetric split, 8 nested rings and a weighted encoder; the embeddings and `lm_head` have no `H` and use the weighted encoder alone.

Scripts: `scripts-transformer/Qwen3.8-27B/convert/` and `scripts-transformer/qwen3-4b/convert/`. Bit maps and profiles: `models-work/Setup_files/` (`layer_profile_qwen3*.json` and the `*tensor_bits*` / `llm_bits_*` files they point to).

**Qwen3.8-27B**, in this order:

1. Get the text part of the model into `models/Qwen3.8-27B-text` (`nucleo/transformer/tools/extraer_qwen_texto.py`); the vision tower is forged from the full model, which the scripts expect in `models/Qwen3.8-27B-vision`.
2. Build a calibration text with one sample per line (`extraer_calib_texto.py` does it from a conversation dataset in Parquet) and forge a provisional `.xeiron` of the model with `compiler.py`, without calibration. It is only the activation provider: the BF16 model (about 54 GB) does not fit in 16 GB.
3. With that provisional file, capture the per-channel importance without rotation (`capturar_activaciones_llm_h.py`, which `forge_a3l_gptq.bat` and `forge_a4_a8.bat` read as `qwen3.8_27b_h_calib_sinrot.pt`) and the full `H` matrices (`capturar_h_llm_xeiron.py`, folder `models-work/calibracion/q27/H_calib`). The docstring of each tool has its command.
4. Forge the text: `forge_a3l_gptq.bat` (A3-L) and `forge_a4_a8.bat` (A4-S to A8-S, and A4-L).
5. Forge the MTP layer with `forge_mtp.bat` and the vision tower with `forge_vision.bat` (4, 6 and 8 bits, calibrated with 150 images and checked with 25 different ones).
6. `integrar_mtp_todas.bat` and `crear_unicos.bat` copy the bytes of text, MTP and vision into **one file** per variant and check that every tensor is identical to its source. See [Qwen3.8-27B](qwen3.8-27b.md).

**Qwen3-4B for Z-Image-Turbo:** `calibrar-h-imagen.bat` (image prompts; it forges a provisional file and captures the importance by itself), then `forge_a6s_a8s.bat` and `forge_nuevas.bat`. These two need the full `H` matrices of the dense BF16 model in `models-work/calibracion/H_llm_mix`, which `capturar_h_llm_completa.py` produces (its docstring has the command). At the end of each forge they call `publicar_variante_xeiron.py`, which moves the file to `models-export/` with the name read from its index, and `ppl_estilo_llama.py` for the perplexity.

**A bit map for a new model.** The per-tensor bit allocation (VBR) comes from measuring the sensitivity of each tensor: `sc_measure_z_image.py` and `sc_rfn_probe_z_image.py` (the latter with `sondas_pipeline.py`) measure it for diffusion models and `sc_measure_qwen_llm.py` for language models, and `sc_optimize_weightspace.py` and `sc_optimize_z_image_rings.py` turn the measurements into the `tensor_bits` files that the profiles point to. They are heavy GPU jobs and were not re-run from this repository.

What is **not** included or **not** verified for language models:

- The recipe of the published `A3-S` and `A3-G16` files is not among the scripts: only the bit maps of A3-L, A4-L and A4-S to A8-S are included.
- The perplexity checks (`ppl_estilo_llama.py`) need a text of your own: put it in `models-work/ppl/corpus_ppl.txt`. The text used for the published numbers is not in the repository, so you will not get exactly the same perplexity.
- The text encoder of Krea-2-Turbo (Qwen3-VL-4B) is not forged by these scripts.
- None of these scripts has been re-run from this repository, and the files they produce are unsigned.

For a complete step-by-step manual written as a prompt for an AI assistant, see [forge-master-prompt_eng.md](forge-master-prompt_eng.md).

## Forging Muse-Glimmer-1.5-30B

Scripts, in order: `scripts-transformer/Muse-Glimmer-1.5-30B/convert/`. They use the GPU 0 and skip what is already done. The original model goes in `models/Muse-Glimmer-1.5-30B` (`meta-models/Muse-Glimmer-1.5-30B` on Hugging Face).

| Step | What it does | You need |
|---|---|---|
| `1_calibrar.bat` | builds two separate sets of calibration text (1M tokens each), captures `H` for every layer with each one and adds them | the Parquet files of `eaddario/imatrix-calibration` in `models-work/calibracion_textos/eaddario`, `pip install pyarrow`, and about 315 GB of disk (105 GB once you delete the two partial captures) |
| `2_forjar_texto.bat A3-S` | text part, with the bit map of that variant (A2-S to A4-L) | step 1 |
| `3_forjar_vision.bat` | vision tower at 4 bits, with its own `H` | about 150 varied images of yours in `models-work/muse_vision/imagenes_calib` and, to check it, others in `imagenes_valid` |
| `4_forjar_borrador.bat` | DFlash-2 draft model at 3 bits | `meta-models/Muse-Glimmer-1.5-30B-assistant` in `models/` |
| `5_unir.bat A3-S` | copies text, vision and draft into one file. No GPU | steps 2 to 4 |
| `6_enrejado.bat A3-S` | optional: trellis version of that file, which is not modified | step 5 and 11 GB of free VRAM |

Steps 1 to 5 are the recipe of the published Muse files, which do not use the trellis. You will get a very similar file, not an identical one: 5 % of the calibration text and the calibration images of the published files are not distributed.

**The trellis step** (`forjar_enrejado_muse.py`) recompresses the 2, 3 and 4-bit matrices with the same bits, `H` and damping. Each pair of weights picks a point from a table of 256 or 4096, and part of the index comes from the previous pairs, so the same bits reach more values; a Viterbi search finds the best path of each block of 256. It is a published technique (Ungerboeck 1982, Marcellin and Fischer 1990, QTIP 2024) applied to the polar grid of XEIRON, with its own tables (`enrejado_tablas.json`). Text matrices also drop the block centre, so the file is slightly smaller. It resumes by layer. The result needs XEIRON 1.1 or later. [Animation 8 of the workshop](https://xeiron.dev/atlas/toroide_taller#s8) shows the idea at 3 and 4 bits; its error comes from a random block, not from a model, and animations 1 to 7 describe the 1.0 format.

`perfiles_vbr_muse.py` regenerates the bit maps, or makes one for another average.

## About signatures

The files published by the project are signed with the author's key, and the public key is in the README. **Your files are not signed**, and this repository does not include the signing tool. An unsigned `.xeiron` loads and runs exactly the same: the reader only notes that it has no signature, and `xeiron.py verificar` still checks its full integrity (hash of the index and of the data). A file of yours can never pass as one of the published files, because the signature will not match.

## What was tested

The compiler was run on a small synthetic model: it produced a valid `.xeiron` (version 1.0.0, 16 tensors, quality certificate, integrity check passed, no signature) that the reader opened without problems. The two-step forge of Z-Image-Turbo and Krea-2-Turbo through these exact scripts has **not** been re-run from this repository yet, so expect to adjust paths if something differs on your machine. For Muse-Glimmer, the trellis code gives byte for byte the same output as the code it comes from on small matrices, on CPU; the `.bat` files have not been run end to end.

---

<a id="espanol"></a>

# La forja: construye tu propio `.xeiron`

Los `.xeiron` publicados en Hugging Face se hicieron con las herramientas de este repositorio. Puedes reconstruirlos, o forjar otro nivel de bits, a partir del modelo original. La forja es el compilador que lee los pesos originales, los cuantiza y escribe el contenedor `.xeiron`.

## Qué hace la forja

1. **Calibración (una vez por modelo).** El modelo original, denso, genera imágenes con 32 prompts de calibración. Para cada capa lineal la forja registra qué intensidad tiene la señal de entrada en cada canal. Así el cuantizador sabe qué canales importan más para la salida, no solo para el peso.
2. **Cuantización.** Cada tensor se divide en bloques de 256 pesos. Cada cuatro pesos vecinos se convierten en dos puntos 2D guardados como ángulo y radio en una rejilla de baja resolución, con un valor base y una amplitud compartidos por el bloque (cuantización polar sobre el toroide plano de Clifford; ver el paper). Antes, una rotación de Hadamard de 64 reparte los valores atípicos.
3. **Reparto de bits.** Un *perfil de capas* (`models-work/Setup_files/layer_profile_*.json`) dice cuántos bits recibe cada tensor según su sensibilidad medida, así los tensores importantes reciben más. A 4 y 6 bits la receta usa además un reparto asimétrico y anillos anidados, y la calibración pondera el error de cuantización con la señal real (el *codificador ponderado*).
4. **Escritura.** El compilador escribe el `.xeiron` con un certificado de calidad por capa (error y SQNR en dB) embebido en su índice.

Recetas de este repositorio: **v4** para 4 y 6 bits (todo lo anterior) y **v2** para 8 bits (solo rotación de Hadamard y reparto por sensibilidad), que ejecuta `forge.bat`. Los ficheros publicados de los modelos de imagen (`A4-S` a `A8-S`) usan la receta posterior **v5-gptq**, que añade una compensación tipo GPTQ por planos con la covarianza completa de la entrada de cada bloque, rotación de Hadamard de 64 y act-order. Lleva dos pasos por modelo, `calibrar-gptq.bat` (captura la `H` de cada bloque con el modelo BF16) y `forja-gptq-lote.bat` (forja las nueve variantes `A4-S` a `A8-S` y `A4-L` a `A7-L`), con los mapas de bits en `models-work/Setup_files/lote_zit` y `lote_krea` (Krea-2-Turbo). `forge.bat` es el camino sencillo y no reproduce bit a bit los ficheros publicados.

## Requisitos

- Una GPU NVIDIA y el mismo entorno que el resto del repositorio (`setup.bat`).
- Los modelos originales en `models/`, con los scripts de `scripts-transformer/<modelo>/download/`.
- Para Z-Image-Turbo, el codificador de texto como un único fichero: `models/text_encoders/qwen_3_4b.safetensors` (de `Comfy-Org/Z-Image-Turbo`, carpeta `split_files/text_encoders`). En Krea-2-Turbo ya viene dentro de la descarga del modelo (`models/Krea-2-Turbo/text_encoder/model.safetensors`).
- Espacio en disco para el modelo original, los datos de calibración y los ficheros de salida.

La calibración necesita el modelo denso y genera imágenes con él, así que es el paso más pesado. Krea-2-Turbo en BF16 no cabe en 16 GB: su script usa `--cpu-offload`, que es lento. Si ya tienes un `.xeiron` del modelo (en Krea-2-Turbo, a 8 bits), puedes capturar con él: define `XEIRON_CAPTURA` con su ruta antes de ejecutar `calibrar.bat`.

## Pasos (Windows)

Cambia `z-image-turbo` por `krea-2-turbo` para el otro modelo.

```bat
scripts-transformer\z-image-turbo\download\DL-Z-Image-Turbo.bat
scripts-transformer\z-image-turbo\convert\calibrar.bat
scripts-transformer\z-image-turbo\convert\forge.bat
```

1. `DL-...bat` descarga el modelo original en `models/`.
2. `calibrar.bat` calcula los embeddings de los 32 prompts de `models-work/custom_prompts/prompts-calib32.txt` y escribe `models-work/calibracion/*_calib32_diag.pt`. Esos prompts son distintos de los de la evaluación a propósito.
3. `forge.bat` forja 4, 6 y 8 bits en `models-export/<modelo>/`. Los ficheros se llaman `<modelo>_4b.xeiron`, `_6b.xeiron` y `_8b.xeiron`. Los argumentos extra pasan al compilador (`nucleo/transformer/tools/compiler.py --help` los lista todos).
4. Comprueba un fichero con `scripts-transformer\z-image-turbo\convert\inspect_xeiron.bat models-export\z_image_turbo\z_image_turbo_4b.xeiron`. Muestra la cabecera, la comprobación de integridad y el certificado de calidad.

El compilador imprime el promedio de bits por peso de cada fichero. Los nombres publicados (`A4-S`, `A4-L`, ...) salen de ese número: `A<n>` es su parte entera, y `S` y `L` son la mitad inferior y la superior del escalón. Renombra tus ficheros si quieres la misma convención. El tribunal busca los ficheros con los nombres publicados, así que renombra los tuyos así antes de comparar; las demás herramientas aceptan la ruta de cualquier `.xeiron`.

## Forjar modelos de lenguaje (Qwen3.8-27B y el codificador de texto Qwen3-4B)

Los modelos de lenguaje usan el mismo compilador pero otra calibración: en vez de generar imágenes, la forja registra las entradas de cada capa lineal con **texto** (en el Qwen3-4B que alimenta a Z-Image-Turbo, con prompts de imagen). La receta de producción es una compensación tipo GPTQ por planos con la covarianza completa de la entrada de cada capa (`H`), rotación de Hadamard de 64, act-order, bloques de 256, reparto asimétrico, 8 anillos anidados y codificador ponderado; los embeddings y `lm_head` no llevan `H` y usan solo el codificador ponderado.

Scripts: `scripts-transformer/Qwen3.8-27B/convert/` y `scripts-transformer/qwen3-4b/convert/`. Mapas de bits y perfiles: `models-work/Setup_files/` (`layer_profile_qwen3*.json` y los ficheros `*tensor_bits*` / `llm_bits_*` a los que apuntan).

**Qwen3.8-27B**, por este orden:

1. Deja la parte de texto del modelo en `models/Qwen3.8-27B-text` (`nucleo/transformer/tools/extraer_qwen_texto.py`); la torre de visión se forja a partir del modelo completo, que los scripts esperan en `models/Qwen3.8-27B-vision`.
2. Prepara un texto de calibración con una muestra por línea (`extraer_calib_texto.py` lo hace a partir de un conjunto de conversaciones en Parquet) y forja con `compiler.py` un `.xeiron` provisional del modelo, sin calibración. Solo sirve de proveedor de activaciones: el modelo BF16 (unos 54 GB) no cabe en 16 GB.
3. Con ese fichero provisional, captura la importancia por canal sin rotar (`capturar_activaciones_llm_h.py`, que `forge_a3l_gptq.bat` y `forge_a4_a8.bat` leen como `qwen3.8_27b_h_calib_sinrot.pt`) y las matrices `H` completas (`capturar_h_llm_xeiron.py`, carpeta `models-work/calibracion/q27/H_calib`). La cabecera de cada herramienta tiene su comando.
4. Forja el texto: `forge_a3l_gptq.bat` (A3-L) y `forge_a4_a8.bat` (A4-S a A8-S, y A4-L).
5. Forja la capa MTP con `forge_mtp.bat` y la torre de visión con `forge_vision.bat` (4, 6 y 8 bits, calibrada con 150 imágenes y comprobada con 25 distintas).
6. `integrar_mtp_todas.bat` y `crear_unicos.bat` copian los bytes de texto, MTP y visión en **un solo fichero** por variante y comprueban que cada tensor es idéntico a su origen. Ver [Qwen3.8-27B](qwen3.8-27b.md#espanol).

**Qwen3-4B para Z-Image-Turbo:** `calibrar-h-imagen.bat` (prompts de imagen; forja un fichero provisional y captura la importancia por sí mismo), y después `forge_a6s_a8s.bat` y `forge_nuevas.bat`. Estos dos necesitan las matrices `H` completas del modelo BF16 denso en `models-work/calibracion/H_llm_mix`, que genera `capturar_h_llm_completa.py` (el comando está en su cabecera). Al terminar cada forja llaman a `publicar_variante_xeiron.py`, que mueve el fichero a `models-export/` con el nombre leído de su índice, y a `ppl_estilo_llama.py` para la perplejidad.

**Un mapa de bits para un modelo nuevo.** El reparto de bits por tensor (VBR) sale de medir la sensibilidad de cada tensor: `sc_measure_z_image.py` y `sc_rfn_probe_z_image.py` (este con `sondas_pipeline.py`) la miden en los modelos de difusión y `sc_measure_qwen_llm.py` en los de lenguaje, y `sc_optimize_weightspace.py` y `sc_optimize_z_image_rings.py` convierten las medidas en los ficheros `tensor_bits` a los que apuntan los perfiles. Son trabajos pesados de GPU y no se han repetido desde este repositorio.

Lo que **no** está o **no** se ha verificado en los modelos de lenguaje:

- La receta de los ficheros publicados `A3-S` y `A3-G16` no está entre los scripts: solo se incluyen los mapas de bits de A3-L, A4-L y A4-S a A8-S.
- Las comprobaciones de perplejidad (`ppl_estilo_llama.py`) necesitan un texto tuyo: ponlo en `models-work/ppl/corpus_ppl.txt`. El texto usado para las cifras publicadas no está en el repositorio, así que no obtendrás exactamente la misma perplejidad.
- El codificador de texto de Krea-2-Turbo (Qwen3-VL-4B) no se forja con estos scripts.
- Ninguno de estos scripts se ha vuelto a ejecutar desde este repositorio, y los ficheros que producen salen sin firmar.

Para un manual completo paso a paso, escrito como prompt para un asistente de IA, mira [forge-master-prompt_es.md](forge-master-prompt_es.md).

## Forjar Muse-Glimmer-1.5-30B

Scripts, por orden: `scripts-transformer/Muse-Glimmer-1.5-30B/convert/`. Usan la GPU 0 y saltan lo que ya está hecho. El modelo original va en `models/Muse-Glimmer-1.5-30B` (`meta-models/Muse-Glimmer-1.5-30B` en Hugging Face).

| Paso | Qué hace | Necesitas |
|---|---|---|
| `1_calibrar.bat` | prepara dos textos de calibración distintos (1 M de tokens cada uno), captura `H` de cada capa con cada uno y los suma | los Parquet de `eaddario/imatrix-calibration` en `models-work/calibracion_textos/eaddario`, `pip install pyarrow` y unos 315 GB de disco (105 GB cuando borres las dos capturas parciales) |
| `2_forjar_texto.bat A3-S` | parte de texto, con el reparto de bits de esa variante (A2-S a A4-L) | paso 1 |
| `3_forjar_vision.bat` | torre de visión a 4 bits, con su propia `H` | unas 150 imágenes variadas tuyas en `models-work/muse_vision/imagenes_calib` y, para comprobarla, otras en `imagenes_valid` |
| `4_forjar_borrador.bat` | modelo borrador DFlash-2 a 3 bits | `meta-models/Muse-Glimmer-1.5-30B-assistant` en `models/` |
| `5_unir.bat A3-S` | copia texto, visión y borrador en un solo fichero. Sin GPU | pasos 2 a 4 |
| `6_enrejado.bat A3-S` | opcional: versión con enrejado de ese fichero, que no se modifica | paso 5 y 11 GB de VRAM libres |

Los pasos 1 a 5 son la receta de los ficheros publicados de Muse, que no usan el enrejado. Obtendrás un fichero muy parecido, no idéntico: un 5 % del texto de calibración y las imágenes de calibración de los publicados no se distribuyen.

**El paso del enrejado** (`forjar_enrejado_muse.py`) recomprime las matrices de 2, 3 y 4 bits con los mismos bits, la misma `H` y la misma amortiguación. Cada pareja de pesos elige un punto de una tabla de 256 o 4096, y parte del índice sale de las parejas anteriores, así que los mismos bits alcanzan más valores; una búsqueda de Viterbi encuentra el mejor camino de cada bloque de 256. Es una técnica publicada (Ungerboeck 1982, Marcellin y Fischer 1990, QTIP 2024) aplicada a la rejilla polar de XEIRON, con tablas propias (`enrejado_tablas.json`). Las matrices de texto pierden además el centro de bloque, así que el fichero ocupa algo menos. Se reanuda por capas. El resultado necesita XEIRON 1.1 o posterior. La [animación 8 del taller](https://xeiron.dev/atlas/toroide_taller?lang=es#s8) enseña la idea a 3 y 4 bits; su error es de un bloque al azar, no de un modelo, y las animaciones 1 a 7 describen el formato 1.0.

`perfiles_vbr_muse.py` regenera los repartos de bits, o hace uno para otro promedio.

## Sobre las firmas

Los ficheros publicados por el proyecto están firmados con la clave del autor, y la clave pública está en el README. **Tus ficheros no van firmados**, y este repositorio no incluye la herramienta de firma. Un `.xeiron` sin firmar se carga y funciona exactamente igual: el lector solo anota que no tiene firma, y `xeiron.py verificar` sigue comprobando su integridad completa (hash del índice y de los datos). Un fichero tuyo nunca puede pasar por uno de los publicados, porque la firma no coincidirá.

## Qué se ha probado

El compilador se ejecutó sobre un modelo sintético pequeño: produjo un `.xeiron` válido (versión 1.0.0, 16 tensores, certificado de calidad, integridad correcta, sin firma) que el lector abrió sin problemas. La forja completa de Z-Image-Turbo y Krea-2-Turbo con estos scripts exactos **no** se ha vuelto a ejecutar desde este repositorio, así que puede que haya que ajustar rutas si algo difiere en tu máquina. En Muse-Glimmer, el código del enrejado da byte a byte lo mismo que el código del que sale, con matrices pequeñas y en CPU; los `.bat` no se han ejecutado de principio a fin.
