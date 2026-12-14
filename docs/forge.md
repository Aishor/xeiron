<a href="../README.md">← README</a> · [English](#english) · [Español](#espanol)

<a id="english"></a>

# The forge: build your own `.xeiron`

The `.xeiron` files published on Hugging Face were made with the tools in this repository. You can rebuild them, or forge a different bit level, from the original model. The forge is the compiler that reads the original weights, quantizes them and writes the `.xeiron` container.

## What the forge does

1. **Calibration (once per model).** The original, dense model generates images for 32 calibration prompts. For every linear layer the forge records how strong the input signal is in each channel. This tells the quantizer which channels matter most for the output, not only for the weight itself.
2. **Quantization.** Each tensor is split into blocks of 256 weights. Every four neighbouring weights become two 2D points stored as an angle and a radius on a low-resolution grid, with a base value and an amplitude shared by the block (polar quantization on the flat Clifford torus; see the paper). Before that, a Hadamard rotation of 64 spreads the outliers.
3. **Bit allocation.** A *layer profile* (`models-work/Setup_files/layer_profile_*.json`) says how many bits each tensor gets, based on measured sensitivity, so important tensors get more. At 4 and 6 bits the recipe also uses an asymmetric split and nested rings, and the calibration weights the quantization error by the real signal (the *weighted encoder*).
4. **Writing.** The compiler writes the `.xeiron` file with a per-layer quality certificate (error and SQNR in dB) embedded in its index.

Recipes in this repository: **v4** for 4 and 6 bits (everything above) and **v2** for 8 bits (sensitivity-based allocation only). Both are the ones used for the published files of Z-Image-Turbo and Krea-2-Turbo.

## Requirements

- An NVIDIA GPU and the same environment as the rest of the repository (`setup.bat`).
- The original models in `models/`, with the scripts in `scripts-transformer/<model>/download/`.
- For Z-Image-Turbo, the text encoder as a single file: `models/text_encoders/qwen_3_4b.safetensors` (from `Comfy-Org/Z-Image-Turbo`, folder `split_files/text_encoders`). For Krea-2-Turbo it is already inside the model download (`models/Krea-2-Turbo/text_encoder/model.safetensors`).
- Disk space for the original model, the calibration data and the output files.

The calibration needs the dense model and generates images with it, so it is the heaviest step. Krea-2-Turbo in BF16 does not fit in 16 GB: its script runs with `--cpu-offload`, which is slow. If you already have a `.xeiron` of Krea-2-Turbo at 8 bits you can capture with it instead: set `XEIRON_CAPTURA` to its path before running `calibrar.bat`.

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

## About signatures

The files published by the project are signed with the author's key, and the public key is in the README. **Your files are not signed**, and this repository does not include the signing tool. An unsigned `.xeiron` loads and runs exactly the same: the reader only notes that it has no signature, and `xeiron.py verificar` still checks its full integrity (hash of the index and of the data). A file of yours can never pass as one of the published files, because the signature will not match.

## What was tested

The compiler was run on a small synthetic model: it produced a valid `.xeiron` (version 1.0.0, 16 tensors, quality certificate, integrity check passed, no signature) that the reader opened without problems. The two-step forge of Z-Image-Turbo and Krea-2-Turbo through these exact scripts has **not** been re-run from this repository yet, so expect to adjust paths if something differs on your machine.

---

<a id="espanol"></a>

# La forja: construye tu propio `.xeiron`

Los `.xeiron` publicados en Hugging Face se hicieron con las herramientas de este repositorio. Puedes reconstruirlos, o forjar otro nivel de bits, a partir del modelo original. La forja es el compilador que lee los pesos originales, los cuantiza y escribe el contenedor `.xeiron`.

## Qué hace la forja

1. **Calibración (una vez por modelo).** El modelo original, denso, genera imágenes con 32 prompts de calibración. Para cada capa lineal la forja registra qué intensidad tiene la señal de entrada en cada canal. Así el cuantizador sabe qué canales importan más para la salida, no solo para el peso.
2. **Cuantización.** Cada tensor se divide en bloques de 256 pesos. Cada cuatro pesos vecinos se convierten en dos puntos 2D guardados como ángulo y radio en una rejilla de baja resolución, con un valor base y una amplitud compartidos por el bloque (cuantización polar sobre el toroide plano de Clifford; ver el paper). Antes, una rotación de Hadamard de 64 reparte los valores atípicos.
3. **Reparto de bits.** Un *perfil de capas* (`models-work/Setup_files/layer_profile_*.json`) dice cuántos bits recibe cada tensor según su sensibilidad medida, así los tensores importantes reciben más. A 4 y 6 bits la receta usa además un reparto asimétrico y anillos anidados, y la calibración pondera el error de cuantización con la señal real (el *codificador ponderado*).
4. **Escritura.** El compilador escribe el `.xeiron` con un certificado de calidad por capa (error y SQNR en dB) embebido en su índice.

Recetas de este repositorio: **v4** para 4 y 6 bits (todo lo anterior) y **v2** para 8 bits (solo reparto por sensibilidad). Son las usadas en los ficheros publicados de Z-Image-Turbo y Krea-2-Turbo.

## Requisitos

- Una GPU NVIDIA y el mismo entorno que el resto del repositorio (`setup.bat`).
- Los modelos originales en `models/`, con los scripts de `scripts-transformer/<modelo>/download/`.
- Para Z-Image-Turbo, el codificador de texto como un único fichero: `models/text_encoders/qwen_3_4b.safetensors` (de `Comfy-Org/Z-Image-Turbo`, carpeta `split_files/text_encoders`). En Krea-2-Turbo ya viene dentro de la descarga del modelo (`models/Krea-2-Turbo/text_encoder/model.safetensors`).
- Espacio en disco para el modelo original, los datos de calibración y los ficheros de salida.

La calibración necesita el modelo denso y genera imágenes con él, así que es el paso más pesado. Krea-2-Turbo en BF16 no cabe en 16 GB: su script usa `--cpu-offload`, que es lento. Si ya tienes un `.xeiron` de Krea-2-Turbo a 8 bits, puedes capturar con él: define `XEIRON_CAPTURA` con su ruta antes de ejecutar `calibrar.bat`.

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

## Sobre las firmas

Los ficheros publicados por el proyecto están firmados con la clave del autor, y la clave pública está en el README. **Tus ficheros no van firmados**, y este repositorio no incluye la herramienta de firma. Un `.xeiron` sin firmar se carga y funciona exactamente igual: el lector solo anota que no tiene firma, y `xeiron.py verificar` sigue comprobando su integridad completa (hash del índice y de los datos). Un fichero tuyo nunca puede pasar por uno de los publicados, porque la firma no coincidirá.

## Qué se ha probado

El compilador se ejecutó sobre un modelo sintético pequeño: produjo un `.xeiron` válido (versión 1.0.0, 16 tensores, certificado de calidad, integridad correcta, sin firma) que el lector abrió sin problemas. La forja completa de Z-Image-Turbo y Krea-2-Turbo con estos scripts exactos **no** se ha vuelto a ejecutar desde este repositorio, así que puede que haya que ajustar rutas si algo difiere en tu máquina.
