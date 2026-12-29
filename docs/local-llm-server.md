<a href="../README.md">← README</a> · [English](#english) · [Español](#espanol)

<a id="english"></a>

# Local LLM server

XEIRON includes a local server that loads `.xeiron` language models on your GPU and exposes them through four interfaces, so the tools you already use (editors, chat front-ends, agents) can talk to them:

| Interface | Path | Use it for |
|---|---|---|
| OpenAI-compatible | `/v1` (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) | Cline, Continue, the OpenAI SDKs and anything that lets you set a base URL |
| Ollama-compatible | `/api` (`/api/chat`, `/api/generate`, `/api/tags`, `/api/show`) | clients that speak the Ollama protocol |
| XEIRON native | `/xeiron` (models, load, unload, rescan, telemetry and its history, arena) | the panel and the MCP server |
| WebSocket | `/ws/chat` | streaming chat from your own code |

It supports tool calls (`tools` / `tool_calls`), streaming, cancelling a request from the client, and `stop` sequences. OpenAPI docs are served at `/docs` once the server is running.

## Start it

```bat
scripts-transformer\server\launch_server.bat
```

The first start takes about 35 s to load the default model, `Qwen3.8-27B-A3-G16`, which must be in `models-export/`. The log goes to `logs/`. Stop it with `Ctrl+C` in its window.

## Security

- By default it listens **only on `127.0.0.1`**: nobody else on your network can reach it.
- To open it to the network you must set **both** `XEIRON_HOST=0.0.0.0` **and** `XEIRON_API_KEY`. With a key defined, every route requires `Authorization: Bearer <key>` (`/health`, `/docs`, `/redoc`, `/openapi.json` and `/favicon.ico` stay open; the WebSocket also asks for it).
- Without a key, the server and the panel only accept a `Host` that is an IP address, a name without dots or a `.local`/`.localhost`/`.internal` name (protection against DNS rebinding); add other domain names with `XEIRON_HOSTS=name1,name2`. The WebSocket and every POST also reject pages from other origins.
- Only one server can run on a port at a time: a second start aborts at once.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `XEIRON_HOST` / `XEIRON_PORT` | `127.0.0.1` / `8080` | where it listens |
| `XEIRON_AUTO_LOAD` | `Qwen3.8-27B-A3-G16` | model loaded at start; empty = load on first request |
| `XEIRON_VARIANT` | `mtp-kv4` | decoding variant (table below) |
| `XEIRON_CTX` | `81920` | total context (prompt + answer) reserved in the cache |
| `XEIRON_MTP_K` | `2` | draft tokens per cycle in MTP (0 to 3) |
| `XEIRON_DEFAULT_MAX_TOKENS` | `8192` | when the client sends no `max_tokens` |
| `XEIRON_GEMM_INT8` | `1` | INT8 matrix product on tensor cores for prompt processing (not for decoding) |
| `XEIRON_PREFIX_CACHE` | `1` | reuse the processed prefix between turns (`0` turns it off) |
| `XEIRON_THINKING` | `0` | `1` turns on Qwen3 `<think>` reasoning (uses more tokens) |
| `XEIRON_API_KEY` | none | see Security |
| `XEIRON_MAX_VRAM_GB` | `15.0` | VRAM budget of the server |
| `XEIRON_REGISTRO` | `logs/servidor` | request log, one line per request without the texts; `off` disables it |

The defaults in this table are the ones `launch_server.bat` uses. If you run `python -m nucleo.transformer.server.main` yourself, some differ (for example `XEIRON_VARIANT` is `normal`).

Example: `set XEIRON_VARIANT=normal && scripts-transformer\server\launch_server.bat`.

**Tuning to your GPU (1.1.0).** The first time a model runs on a card, the engine measures which work split (threads per block and blocks per multiprocessor) is fastest for the text kernels, using a chain of the model's own matrices, and saves it in `models-work/autotune/gemv_cuda.json` under the card's name. Later starts read it without measuring. The measurement adds 1 to 3 s to that first start; don't use the GPU for anything else meanwhile. `XEIRON_AUTOTUNE_DIR` changes the folder. Only tested on an RTX 5070 Ti.

## Decoding variants

| Variant | What it is | When |
|---|---|---|
| `normal` | CUDA Graph, one token per step | any model |
| `mtp` | speculative decoding with the model's own MTP layer | Qwen3.8-27B, short context |
| `kv4` | attention KV cache in 4 bits (about 4x more context) and **prefix reuse** | Qwen3.8-27B |
| `mtp-kv4` (default) | both | Qwen3.8-27B, agents and long context |

MTP and KV4 exist only for Qwen3.8-27B; with another model the server warns and uses `normal`.

### Images and MTP chosen at load time (Qwen3.8-27B)

The four Qwen3.8-27B files carry text, the MTP layer and a vision tower. MTP and vision are chosen when the model is loaded, not by picking another file:

- **MTP:** the `variant` (`normal`, `kv4` without MTP; `mtp`, `mtp-kv4` with it), from `XEIRON_VARIANT` / `--variant`.
- **Vision:** `XEIRON_VISION` / `--vision` = `off` (default, no VRAM), `demanda` (weights in RAM, on the GPU only while encoding an image) or `residente` (always on the GPU). `XEIRON_VISION_MAX_PX` / `--vision-max-px` sets the largest image area (default 1048576, 1024 tokens).
- **Without restarting:** `POST /xeiron/load` with `model_id` and optionally `variant`, `vision` and `ctx`. If the model is already loaded with other options it reloads (409 if it is generating, 400 for a value that is not valid).
- **Sending images:** `image_url` parts with `data:image/...;base64,...` in the OpenAI API, or `images` (base64) in Ollama's `/api/chat`. Remote URLs and file paths are rejected (400); up to 32 images of 32 MB. Without vision, the image is replaced by a notice in the text. Video, `/api/generate` and the WebSocket do not take images.

`GET /v1/models` reports `has_mtp`, `has_vision` and the vision in use. Sizes, VRAM and quality: [Qwen3.8-27B](qwen3.8-27b.md).

**Prefix reuse** matters for agents: an agent resends its whole history each turn. The server keeps the state of the already processed prefix, so the next turn only processes what is new (1–2 s instead of about 10 s in the measured agent runs).

## Nemotron-Labs Cascade-3 30B-A3B

XEIRON has its own engine for this model (`nucleo/transformer/cascade3`): Mamba2, mixture-of-experts and attention layers. Text and tool calls only; no vision, no draft model and no 4-bit KV cache.

```bat
scripts-transformer\server\launch_server_auto.bat Nemotron-Labs-Cascade-3-30B-A3B-A3-S
```

- **It reasons by default.** Without reasoning it tends to invent the result instead of calling tools. The reasoning comes separately, in `reasoning_content`; turn it off in the model's settings or with `chat_template_kwargs: {"enable_thinking": false}`.
- If the client sends no temperature, the server uses 1.0 with top-p 0.95, as NVIDIA recommends. At low temperatures, used as an agent, it sometimes repeats the same call.
- On an RTX 5070 Ti (16 GB), Windows: the automatic context is 65,536 tokens (up to 102,400 by hand, reading more slowly) and A3-S peaks at about 15.3 GiB with the context full. With 32K tokens filled it reads at about 3,400 tokens/s and writes at about 180.
- The history is reused between turns: up to 6 copies of the Mamba state are kept in RAM (about 50 MB each).

## Muse-Glimmer-1.5-30B

Each `.xeiron` file carries the text model, the vision tower and a small draft model (DFlash-2); the server turns each part on according to the free VRAM. Variants: `A2-L`, `A3-S`, `A3-L`, `A4-S`, `A4-L`. Put the file in a subfolder of `models-export/` (for example `models-export/muse-glimmer-1.5-30b/`).

**Requirement:** the usual `.venv` from `setup.bat`; `requirements.txt` pins `transformers` 5.25.0, which includes `muse_glimmer`. If your environment has an older version, run `.venv\Scripts\python -m pip install -r requirements.txt`.

```bat
scripts-transformer\server\launch_server_auto.bat Muse-Glimmer-1.5-30B-A2-L
```

This sets `XEIRON_VARIANT`, `XEIRON_CTX` and `XEIRON_VISION` to `auto`: context, vision and draft come from the free memory of the card. To fix them, use `--ctx`, `--vision off|demanda|residente` and `--variant normal` (no draft) or `--variant dflash` (with draft).

On a 16 GB card (RTX 5070 Ti), with context 8192 and no vision:

| Variant | With draft |
|---|---|
| `A2-L`, `A3-S`, `A3-L` | fit (`A3-L` very tightly, 15,752 MiB) |
| `A4-S` | does not fit: it only loads with `"force": true` in `POST /xeiron/load` (text only, context 4096), overflows into system memory and is very slow |
| `A4-L` | does not fit: the server refuses to load it |

`A3-L` with draft, text only: context 32768 peaks at 15,318 MiB, 65536 at 15,798 MiB (very tight), 102400 does not fit. Draft and on-demand vision take turns in the same memory: when an image arrives, the vision tower is copied over the draft's weights, reads the image, and the draft is restored from RAM before the answer is written. Tested with images at context 32768: peaks of 15,314 MiB (`A3-L`), 14,100 MiB (`A3-S`) and 12,160 MiB (`A2-L`); `A3-L` also at 65536 (15,808 MiB, very tight). Reading an image takes about 1 s (2 s the first time), and the draft copy uses up to 1.2 GB of RAM.

## What was measured

All of this on **one RTX 5070 Ti (16 GB), Windows**; other cards and systems will differ.

- `Qwen3.8-27B-A3-G16` in `mtp-kv4` with context 81920: about **72 tokens/s** when streaming, **first token in 0.93 s**, 14.63 GiB loaded and a peak of 15.41 of 15.92 GiB.
- The test suite passes (149 passed, 4 skipped).
- A clean install with `setup.bat` works.

**Not tested yet:** Cline against this model, and speeds above the figures above.

## Limits

- One request at a time per model (static CUDA Graph, no batching): others wait in a queue.
- Images only with Qwen3.8-27B loaded with vision; otherwise they are replaced by a notice. No video.
- `tool_choice` forcing a specific function is not applied; the model decides.
- On a 16 GB GPU only one large model fits: loading another unloads the previous one.
- If a client rewrites the beginning of the history (for example when it condenses its context), that turn is processed again from scratch.
- Context ceiling on 16 GB: 122880 tokens was not viable (the memory overflowed and processing took over ten minutes).

## Using it from other tools

**Cline (VS Code), OpenAI-compatible provider:** base URL `http://127.0.0.1:8080/v1`, any API key (it is only checked if you set `XEIRON_API_KEY`), model `Qwen3.8-27B-A3-G16`, context window `72000` and temperature 0. There is also an Ollama-style route: provider "Ollama", base URL `http://127.0.0.1:8080`.

The model-side details, more limits and the measured figures are in [`scripts-transformer/server/README.md`](../scripts-transformer/server/README.md) (in Spanish).

See also: [MCP server, agent and panel](mcp-agent-panel.md) · [Qwen3-4B and Qwen3-VL-4B](text-encoders.md).

---

<a id="espanol"></a>

# Servidor local de LLM

XEIRON incluye un servidor local que carga modelos de lenguaje `.xeiron` en tu GPU y los expone con cuatro interfaces, para que las herramientas que ya usas (editores, interfaces de chat, agentes) puedan hablar con ellos:

| Interfaz | Ruta | Para qué |
|---|---|---|
| Compatible con OpenAI | `/v1` (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) | Cline, Continue, los SDK de OpenAI y todo lo que deje fijar una URL base |
| Compatible con Ollama | `/api` (`/api/chat`, `/api/generate`, `/api/tags`, `/api/show`) | clientes que hablan el protocolo de Ollama |
| Nativa de XEIRON | `/xeiron` (modelos, cargar, descargar, reescanear, telemetría y su historial, arena) | el panel y el servidor MCP |
| WebSocket | `/ws/chat` | chat en streaming desde tu propio código |

Admite llamadas a herramientas (`tools` / `tool_calls`), streaming, cancelar una petición desde el cliente y secuencias `stop`. Con el servidor en marcha, la documentación OpenAPI está en `/docs`.

## Arrancarlo

```bat
scripts-transformer\server\launch_server.bat
```

El primer arranque tarda unos 35 s en cargar el modelo por defecto, `Qwen3.8-27B-A3-G16`, que debe estar en `models-export/`. El registro va a `logs/`. Se para con `Ctrl+C` en su ventana.

## Seguridad

- Por defecto escucha **solo en `127.0.0.1`**: nadie más de tu red puede llegar a él.
- Para abrirlo a la red hay que definir **las dos cosas**: `XEIRON_HOST=0.0.0.0` **y** `XEIRON_API_KEY`. Con clave, todas las rutas exigen `Authorization: Bearer <clave>` (`/health`, `/docs`, `/redoc`, `/openapi.json` y `/favicon.ico` quedan abiertas; el WebSocket también la pide).
- Sin clave, el servidor y el panel solo admiten un `Host` que sea una IP, un nombre sin puntos o un nombre `.local`/`.localhost`/`.internal` (protección contra *DNS rebinding*); otros dominios se declaran con `XEIRON_HOSTS=nombre1,nombre2`. El WebSocket y cualquier POST además rechazan las webs de otro origen.
- Solo puede haber un servidor por puerto: un segundo arranque aborta al instante.

## Ajustes (variables de entorno)

| Variable | Por defecto | Qué hace |
|---|---|---|
| `XEIRON_HOST` / `XEIRON_PORT` | `127.0.0.1` / `8080` | dónde escucha |
| `XEIRON_AUTO_LOAD` | `Qwen3.8-27B-A3-G16` | modelo que carga al arrancar; vacío = lo carga en la primera petición |
| `XEIRON_VARIANT` | `mtp-kv4` | variante de decodificación (tabla de abajo) |
| `XEIRON_CTX` | `81920` | contexto total (prompt + respuesta) reservado en la caché |
| `XEIRON_MTP_K` | `2` | borradores por ciclo en MTP (0 a 3) |
| `XEIRON_DEFAULT_MAX_TOKENS` | `8192` | si el cliente no manda `max_tokens` |
| `XEIRON_GEMM_INT8` | `1` | producto de matrices INT8 en los tensor cores al procesar el prompt (no al decodificar) |
| `XEIRON_PREFIX_CACHE` | `1` | reutiliza el prefijo ya procesado entre turnos (`0` lo apaga) |
| `XEIRON_THINKING` | `0` | `1` activa el razonamiento `<think>` de Qwen3 (gasta más tokens) |
| `XEIRON_API_KEY` | ninguna | ver Seguridad |
| `XEIRON_MAX_VRAM_GB` | `15.0` | presupuesto de VRAM del servidor |
| `XEIRON_REGISTRO` | `logs/servidor` | registro de peticiones, una línea por petición sin los textos; `off` lo apaga |

Los valores por defecto de esta tabla son los de `launch_server.bat`. Si arrancas tú `python -m nucleo.transformer.server.main`, algunos cambian (por ejemplo, `XEIRON_VARIANT` es `normal`).

Ejemplo: `set XEIRON_VARIANT=normal && scripts-transformer\server\launch_server.bat`.

**Ajuste a tu tarjeta (1.1.0).** La primera vez que un modelo se ejecuta en una tarjeta, el motor mide qué reparto del trabajo (hilos por bloque y bloques por multiprocesador) es más rápido para los kernels de texto, con una cadena de matrices del propio modelo, y lo guarda en `models-work/autotune/gemv_cuda.json` con el nombre de la tarjeta. Los arranques siguientes lo leen sin medir. La medida añade de 1 a 3 s a ese primer arranque; no uses la GPU para otra cosa mientras tanto. `XEIRON_AUTOTUNE_DIR` cambia la carpeta. Solo probado en una RTX 5070 Ti.

## Variantes de decodificación

| Variante | Qué es | Cuándo |
|---|---|---|
| `normal` | CUDA Graph, un token por paso | cualquier modelo |
| `mtp` | decodificación especulativa con la capa MTP del propio modelo | Qwen3.8-27B, contexto corto |
| `kv4` | caché KV de atención a 4 bits (unas 4 veces más contexto) y **reutilización de prefijo** | Qwen3.8-27B |
| `mtp-kv4` (por defecto) | las dos | Qwen3.8-27B, agentes y contexto largo |

MTP y KV4 solo existen para Qwen3.8-27B; con otro modelo el servidor avisa y usa `normal`.

### Imágenes y MTP elegidos al cargar (Qwen3.8-27B)

Los cuatro ficheros del Qwen3.8-27B llevan texto, la capa MTP y una torre de visión. El MTP y la visión se eligen al cargar el modelo, no escogiendo otro fichero:

- **MTP:** la `variant` (`normal`, `kv4` sin MTP; `mtp`, `mtp-kv4` con él), con `XEIRON_VARIANT` / `--variant`.
- **Visión:** `XEIRON_VISION` / `--vision` = `off` (defecto, no ocupa VRAM), `demanda` (pesos en RAM, en la GPU solo mientras se codifica una imagen) o `residente` (siempre en la GPU). `XEIRON_VISION_MAX_PX` / `--vision-max-px` fija el área máxima de la imagen (defecto 1048576, 1024 tokens).
- **Sin reiniciar:** `POST /xeiron/load` con `model_id` y, si quieres, `variant`, `vision` y `ctx`. Si el modelo ya está cargado con otras opciones se recarga (409 si está generando, 400 si un valor no vale).
- **Enviar imágenes:** partes `image_url` con `data:image/...;base64,...` en la API de OpenAI, o `images` (base64) en el `/api/chat` de Ollama. Las URL remotas y las rutas de fichero se rechazan (400); hasta 32 imágenes de 32 MB. Sin visión, la imagen se sustituye por un aviso en el texto. El vídeo, `/api/generate` y el WebSocket no admiten imágenes.

`GET /v1/models` indica `has_mtp`, `has_vision` y la visión en uso. Tamaños, VRAM y calidad: [Qwen3.8-27B](qwen3.8-27b.md#espanol).

**La reutilización de prefijo** importa para los agentes: un agente reenvía todo su historial en cada turno. El servidor conserva el estado del prefijo ya procesado, así que el turno siguiente solo procesa lo nuevo (1–2 s en lugar de unos 10 s en las pruebas de agente medidas).

## Nemotron-Labs Cascade-3 30B-A3B

XEIRON tiene un motor propio para este modelo (`nucleo/transformer/cascade3`): capas Mamba2, de expertos y de atención. Solo texto y herramientas; sin visión, sin borrador y sin caché K/V a 4 bits.

```bat
scripts-transformer\server\launch_server_auto.bat Nemotron-Labs-Cascade-3-30B-A3B-A3-S
```

- **Razona por defecto.** Sin razonar tiende a inventarse el resultado en vez de llamar a las herramientas. El razonamiento llega aparte, en `reasoning_content`; se apaga en los ajustes del modelo o con `chat_template_kwargs: {"enable_thinking": false}`.
- Si el cliente no indica temperatura, el servidor usa 1,0 con top-p 0,95, lo que recomienda NVIDIA. Con temperaturas bajas, como agente, a veces repite la misma llamada.
- En una RTX 5070 Ti (16 GB), Windows: el contexto automático es de 65.536 tokens (hasta 102.400 a mano, leyendo más despacio) y el A3-S llega a unos 15,3 GiB de pico con el contexto lleno. Con 32K tokens llenos lee a unos 3.400 tokens/s y escribe a unos 180.
- Reutiliza el historial entre turnos: guarda en la RAM hasta 6 copias del estado Mamba (unos 50 MB cada una).

## Muse-Glimmer-1.5-30B

Cada fichero `.xeiron` lleva el modelo de texto, la torre de visión y un borrador pequeño (DFlash-2); el servidor activa cada parte según la VRAM libre. Variantes: `A2-L`, `A3-S`, `A3-L`, `A4-S`, `A4-L`. Pon el fichero en una subcarpeta de `models-export/` (por ejemplo `models-export/muse-glimmer-1.5-30b/`).

**Requisito:** el `.venv` habitual de `setup.bat`; `requirements.txt` fija `transformers` 5.25.0, que incluye `muse_glimmer`. Si tu entorno tiene una versión anterior, ejecuta `.venv\Scripts\python -m pip install -r requirements.txt`.

```bat
scripts-transformer\server\launch_server_auto.bat Muse-Glimmer-1.5-30B-A2-L
```

Pone `XEIRON_VARIANT`, `XEIRON_CTX` y `XEIRON_VISION` en `auto`: contexto, visión y borrador salen de la memoria libre de la tarjeta. Para fijarlos: `--ctx`, `--vision off|demanda|residente` y `--variant normal` (sin borrador) o `--variant dflash` (con borrador).

En una tarjeta de 16 GB (RTX 5070 Ti), con contexto 8192 y sin visión:

| Variante | Con borrador |
|---|---|
| `A2-L`, `A3-S`, `A3-L` | caben (`A3-L` muy justa, 15.752 MiB) |
| `A4-S` | no cabe: solo carga con `"force": true` en `POST /xeiron/load` (solo texto, contexto 4096), desborda a la memoria del sistema y va muy lenta |
| `A4-L` | no cabe: el servidor se niega a cargarla |

`A3-L` con borrador y solo texto: con contexto 32768 el pico es 15.318 MiB, con 65536 15.798 MiB (muy justo), 102400 no cabe. El borrador y la visión bajo demanda se turnan en la misma memoria: al llegar una imagen, la torre de visión se copia encima de los pesos del borrador, lee la imagen, y el borrador se restaura desde la RAM antes de escribir la respuesta. Probado con imágenes y contexto 32768: picos de 15.314 MiB (`A3-L`), 14.100 MiB (`A3-S`) y 12.160 MiB (`A2-L`); `A3-L` también con 65536 (15.808 MiB, muy justo). Leer una imagen tarda alrededor de 1 s (2 s la primera), y la copia del borrador ocupa hasta 1,2 GB de RAM.

## Qué se ha medido

Todo en **una RTX 5070 Ti (16 GB), Windows**; otras tarjetas y sistemas darán otros resultados.

- `Qwen3.8-27B-A3-G16` en `mtp-kv4` con contexto 81920: unos **72 tokens/s** en streaming, **primer token en 0,93 s**, 14,63 GiB cargados y un pico de 15,41 de 15,92 GiB.
- Las pruebas pasan (149 correctas, 4 saltadas).
- Una instalación limpia con `setup.bat` funciona.

**Sin probar todavía:** Cline contra este modelo, y velocidades superiores a las de arriba.

## Límites

- Una petición a la vez por modelo (CUDA Graph estático, sin batching): las demás esperan en cola.
- Imágenes solo con el Qwen3.8-27B cargado con visión; en otro caso se sustituyen por un aviso. Sin vídeo.
- `tool_choice` que fuerce una función concreta no se aplica; decide el modelo.
- En una GPU de 16 GB cabe un solo modelo grande: cargar otro descarga el anterior.
- Si el cliente reescribe el principio del historial (por ejemplo al condensar su contexto), ese turno se recalcula entero.
- Techo de contexto en 16 GB: con 122880 tokens no fue viable (la memoria desbordó y el procesado tardó más de diez minutos).

## Usarlo desde otras herramientas

**Cline (VS Code), proveedor compatible con OpenAI:** URL base `http://127.0.0.1:8080/v1`, cualquier clave (solo se comprueba si defines `XEIRON_API_KEY`), modelo `Qwen3.8-27B-A3-G16`, ventana de contexto `72000` y temperatura 0. También hay una ruta estilo Ollama: proveedor «Ollama», URL base `http://127.0.0.1:8080`.

Los detalles del modelo, más límites y las cifras medidas están en [`scripts-transformer/server/README.md`](../scripts-transformer/server/README.md).

Ver también: [Servidor MCP, agente y panel](mcp-agent-panel.md) · [Qwen3-4B y Qwen3-VL-4B](text-encoders.md).
