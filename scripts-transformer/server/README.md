# Servidor XEIRON (inferencia local)

Un único servidor que expone los modelos `.xeiron` por API **OpenAI** (`/v1`), Ollama (`/api`), XEIRON (`/xeiron`) y WebSocket.
Se arranca **siempre con el lanzador** de esta carpeta:

| Script | Qué hace |
|---|---|
| `launch_server.bat` | Servidor HTTP. Por defecto `Qwen3.8-27B-A3-G16` con todas las optimizaciones de producción. Log en `logs/xeiron_server_<fecha>.txt` |
| `launch_mcp.bat` | Servidor MCP (stdio) para agentes tipo Claude Code. Habla por HTTP con el servidor anterior y lo arranca solo si hace falta |
| `launch_panel.bat` | Panel web de monitorización (GPU, VRAM, tok/s, modelos) en `http://127.0.0.1:8765/` |
| `create_shortcut.bat` | Crea en el escritorio el acceso directo «XEIRON»: panel en su propia ventana y modelo encendido |

Parar el servidor: el botón de apagado del panel, `Ctrl+C` en su terminal si lo lanzaste a mano, o matar el proceso que escucha en el puerto 8080.

## Cline (VS Code) con el 27B local

1. `launch_server.bat` y esperar a `Modelo ... cargado` (~35 s la primera vez; el calentamiento de CUDA Graphs ya va incluido).
2. Cline → Settings:
   - **API Provider**: `OpenAI Compatible`
   - **Base URL**: `http://127.0.0.1:8080/v1`
   - **API Key**: cualquier texto (solo se valida si defines `XEIRON_API_KEY`)
   - **Model ID**: `Qwen3.8-27B-A3-G16` (o `qwen3.8-27b-vbr2p5-2b`, más pequeño y rápido)
   - **Context Window Size**: `72000` (81920 menos la respuesta máxima de 8192; si Cline pone la ventana más alta, no compactará a tiempo). `XEIRON_CTX` (81920) también aparece en `GET /v1/models` → `meta.context_window`
   - Temperatura 0 (determinista: es además la ruta más rápida con MTP)
3. Cline envía las herramientas (`read_file`, `execute_command`...) como `tools`; el servidor las pasa a la plantilla de Qwen3.8 y
   devuelve `tool_calls` de OpenAI. Funciona en streaming y sin streaming, con varias llamadas en un mismo turno.

**Alternativa: proveedor "Ollama" de Cline** (también soporta herramientas, mismo servidor):
- **API Provider**: `Ollama`, **Base URL**: `http://127.0.0.1:8080` (sin `/v1`), **Model**: `Qwen3.8-27B-A3-G16`
- **Model Context Window**: `72000`
- `/api/chat` entiende `tools`, devuelve `message.tool_calls` (argumentos como objeto), trata `num_predict` ausente o -1 como el
  máximo por defecto y `/api/show` anuncia `capabilities: ["completion", "tools"]` (Cline lo mira para activar las herramientas).
- Si Cline muestra `<tool_call>...` como texto en el chat, es que el servidor en marcha es una versión anterior a esta: reiníciala.

`Qwen3.8-27B-A3-G16` en RTX 5070 Ti (16 GB), `mtp-kv4` con contexto 81920 (medido 2026-12-04): 72 tok/s, 14.63 GiB cargado y pico de 15.41 de 15.92 GiB. Cline no se ha probado todavía con este modelo.

Medido en la misma tarjeta con el modelo anterior, Qwen3.8-27B VBR 3.0b, `mtp-kv4`:

| | |
|---|---|
| Decode | ~58 tok/s (greedy) |
| Prefill en frío | ~900-1200 tok/s (un prompt de agente de 11K tokens: ~9 s) |
| Turnos siguientes de un agente (prefijo reutilizado) | **1-2 s** en lugar de ~10 s (el historial no se recalcula) |
| VRAM | ~15 GB de 16.3 GB, pico 15.9 GB en un prefill de 92K |

## Nemotron-Labs Cascade-3 30B-A3B

```powershell
scripts-transformer\server\launch_server_auto.bat Nemotron-Labs-Cascade-3-30B-A3B-A3-S
```

Motor propio (`nucleo/transformer/cascade3`): 23 capas Mamba2, 23 de expertos y 6 de atención. Solo texto y herramientas;
sin borrador ni KV a 4 bits. **Razona por defecto**: sin razonar se inventa el resultado en vez de llamar a las herramientas. El razonamiento llega aparte, en
`reasoning_content`; se apaga con el ajuste «razonamiento» de la ficha del modelo o con `chat_template_kwargs: {"enable_thinking": false}`. Si el
cliente no indica temperatura usa 1,0 con top-p 0,95, lo que recomienda NVIDIA; con temperaturas bajas, como agente a veces repite la misma llamada. RTX 5070 Ti, por la API (2026-12-28): 13,53 GB, contexto automático de 65.536 tokens (hasta 102.400 a mano, leyendo más
despacio), pico de 15.624 MiB con el contexto lleno.

| | 30K tokens | 59K tokens |
|---|---|---|
| Lectura en frío | ~1.450 tok/s | ~1.290 tok/s |
| Escritura | ~140 tok/s | ~125 tok/s |
| Turno siguiente del mismo historial | 0,4 s | 0,5 s |

Reutiliza el historial entre turnos: guarda en la RAM hasta 6 copias del estado Mamba (~50 MB cada una).

## Variantes de decodificación

Las mismas que el chat de producción (`generate_qwen_xeiron.py`). Se eligen con `XEIRON_VARIANT` (o `--variant`):

| Variante | Qué es | Cuándo |
|---|---|---|
| `normal` | CUDA Graph, 1 token por paso | cualquier modelo |
| `mtp` | decodificación especulativa con la capa MTP del modelo | Qwen3.8-27B, contexto corto |
| `kv4` | cache KV de atención completa a 4 bits (~4x más contexto) y **reutilización de prefijo** | Qwen3.8-27B |
| `mtp-kv4` (defecto) | las dos | Qwen3.8-27B, agentes / contexto largo |

MTP y KV4 solo están implementados para Qwen3.8-27B; con otro modelo el servidor avisa y usa `normal`.
Techo práctico de contexto en 16 GB: con `Qwen3.8-27B-A3-G16`, 90112 en `mtp-kv4` (margen 0.37 GiB; más no se midió) y 98304 en `kv4`; ~100K con el VBR 3.0b.

## MTP y visión: mismo fichero, se eligen al cargar

Los ficheros únicos del 27B (`Qwen3.8-27B-A3-S`, `-A3-L`, `-A3-G16`, `-A4-S`) llevan dentro el texto, la capa MTP (4 bits) y la torre de
visión (4 bits). Lo que no se activa no ocupa VRAM.

| Parte | Al arrancar | Valores |
|---|---|---|
| MTP | `XEIRON_VARIANT` / `--variant` | `normal`, `kv4` (sin MTP) · `mtp`, `mtp-kv4` (con MTP) |
| Visión | `XEIRON_VISION` / `--vision` | `off` (defecto) · `demanda`: pesos en RAM, suben a la GPU solo mientras se codifica una imagen · `residente`: siempre en la GPU, ~0,3 s menos por imagen nueva |

También por modelo y sin reiniciar el servidor, con lo que se indique por encima de la configuración general:

```powershell
curl.exe -X POST http://127.0.0.1:8080/xeiron/load -H "Content-Type: application/json" -d '{\"model_id\":\"Qwen3.8-27B-A3-S\",\"variant\":\"mtp-kv4\",\"vision\":\"demanda\",\"ctx\":81920}'
```

Si el modelo ya está cargado con otras opciones, se recarga (409 si está generando). `GET /v1/models` indica en `meta` `has_mtp`, `has_vision` y
la `vision` en uso; `/api/show` de Ollama añade la capacidad `vision`.

**Enviar imágenes.** API de OpenAI: partes `image_url` con `data:image/...;base64,...` en mensajes de usuario o de herramienta. API de Ollama:
`images` (base64) en `/api/chat`. Detalles:

- Las URL remotas y las rutas de fichero se rechazan con HTTP 400: el servidor no sale a la red por el cliente. Máximo 32 imágenes de 32 MB.
- Cada imagen se ajusta a un máximo de `XEIRON_VISION_MAX_PX` píxeles (`--vision-max-px`, defecto 1048576 = 1024 tokens; 1 token = 32x32 píxeles).
- Funciona con `normal`, `mtp`, `kv4` y `mtp-kv4`, con CUDA Graph y con la reutilización de prefijo (las imágenes se identifican por su contenido).
- Una imagen repetida, como las del historial que reenvía un agente, no se vuelve a codificar (hasta 512 MB de vectores en RAM).
- Con la visión apagada, la imagen se sustituye por un aviso en el texto. Vídeo, `/api/generate` y el WebSocket no admiten imágenes.

Cómo está hecho: `nucleo/transformer/vision_runtime.py`. VRAM y calidad medidas: [Qwen3.8-27B](../../docs/qwen3.8-27b.md).

## Variables de entorno (todas con valor por defecto en el .bat)

| Variable | Defecto | |
|---|---|---|
| `XEIRON_HOST` / `XEIRON_PORT` | `127.0.0.1` / `8080` | `0.0.0.0` expone el servidor en la red: define también `XEIRON_API_KEY` |
| `XEIRON_AUTO_LOAD` | `Qwen3.8-27B-A3-G16` | modelo cargado al arrancar; si se vacía, se carga en la primera petición |
| `XEIRON_VARIANT` | `mtp-kv4` | ver tabla |
| `XEIRON_CTX` | `81920` | contexto total (prompt + respuesta) reservado en la cache |
| `XEIRON_VISION` | `off` | `demanda` o `residente` activan la entrada de imágenes si el fichero lleva visión |
| `XEIRON_VISION_MAX_PX` | `1048576` | área máxima de cada imagen |
| `XEIRON_MTP_K` | `2` | borradores MTP por ciclo (0..3) |
| `XEIRON_DEFAULT_MAX_TOKENS` | `8192` | si el cliente no indica `max_tokens` |
| `XEIRON_GEMM_INT8` | `1` | GEMM int8 en los tensor cores para el **prefill** (>16 tokens; el decode no cambia). `0` o `--no-gemm-int8` lo apagan. Capas de 7-8 bits siguen en bf16 (`XEIRON_GEMM_INT8_MAX_BITS=6`) |
| `XEIRON_PREFIX_CACHE` | `1` | `0` desactiva la reutilización del prefijo |
| `XEIRON_THINKING` | `0` | `1` activa el razonamiento `<think>` de Qwen3 (gasta tokens) |
| `XEIRON_API_KEY` | — | si existe, todas las rutas exigen `Authorization: Bearer <clave>`. `/health`, `/docs` y `/redoc` quedan abiertas. El WebSocket `/ws/chat` también la exige: en la cabecera o, desde un navegador, como `ws://host:8080/ws/chat?api_key=<clave>` (sin clave se cierra con el código 1008) |

Ejemplo: `set XEIRON_VARIANT=normal && launch_server.bat`. Los argumentos extra del .bat pasan al servidor (`--no-prefix-cache`, `--thinking`...).

## Cómo funciona lo que hace rápido al agente

- **Reutilización de prefijo** (`nucleo/transformer/tools/prefijo_cache.py`): un agente reenvía todo el historial en cada turno.
  Tras cada prefill se guarda en RAM fija el estado de las 48 capas de atención lineal (296 MB) y, como las posiciones de la
  cache KV a 4 bits solo dependen de los tokens anteriores, el turno siguiente restaura ese estado y procesa solo lo nuevo.
  Validado en GPU contra el prefill en frío: mismos tokens en todos los casos (`python -m nucleo.transformer.tools.probar_prefijo_cache`).
  Solo con `kv4`/`mtp-kv4`; el log del servidor muestra `[prefijo] esta petición: X/Y tokens de prompt reutilizados`.
- **Cancelar** una petición en el cliente aborta el decode de inmediato y libera el decodificador (la siguiente petición no espera).
- **Errores visibles**: un prompt más largo que el contexto devuelve HTTP 400 (o un evento `error` en streaming) en vez de una respuesta vacía.
- **`stop`** funciona sobre el texto (antes solo comparaba el primer token de la cadena de parada).
- **Latidos SSE** (`: keep-alive`) cada 10 s durante prefills largos para que ningún cliente cierre la conexión.

## MCP

`launch_mcp.bat` expone `xeiron_list_models`, `xeiron_chat`, `xeiron_tarea`, `xeiron_model_info`, `xeiron_load_model`, `xeiron_unload_model`,
`xeiron_telemetry` y `xeiron_generate_image` a agentes como Claude Code (config en `mcp_server/README.md`). Es un cliente HTTP del servidor de esta carpeta, así que usa
automáticamente la variante y el modelo cargados.
`xeiron_tarea` lee los archivos él mismo (el agente solo pasa rutas). `xeiron_tarea`, `xeiron_chat` y `xeiron_load_model`
arrancan el servidor si está apagado, salvo que falte VRAM libre (`XEIRON_AUTOARRANQUE=0` lo desactiva). Verificado con `mcp` 2.2 (ahí `FastMCP` pasó a `MCPServer`; el código intenta ambos nombres, 1.x sin probar).

## Límites conocidos

- Una petición a la vez por modelo (CUDA Graph estático, sin batching): las demás esperan en cola.
- Imágenes solo con la visión activada y un fichero que la lleve; si no, se sustituyen por un aviso. Vídeo no.
- Recargar un modelo en el mismo proceso deja ~160 MiB de VRAM ocupados cada vez; tras varias recargas conviene reiniciar el servidor.
- `tool_choice` que fuerce una función concreta no se aplica (el modelo decide).
- Un solo modelo LLM grande en GPU de 16 GB: cambiar de modelo descarga el anterior.
- Un solo servidor a la vez: un segundo arranque en el mismo puerto aborta al instante (dos cargas simultáneas del 27B se bloquean mutuamente).
- Si el cliente cambia el *principio* del historial (p. ej. Cline condensa el contexto), ese turno se recalcula entero.

## Contexto medido en RTX 5070 Ti (16 GB), Qwen3.8-27B VBR 3.0b, `mtp-kv4`

| `XEIRON_CTX` | Resultado |
|---|---|
| 65536 | cabe sobrado |
| 98304 | prompt de ~92K tokens: prefill 138 s, pico de VRAM 15.9 de 16.3 GB. Cabe, con poco margen |
| 122880 | **no viable**: con un prompt de ~110K el prefill pasó de 10 minutos (la VRAM desborda a memoria compartida) |

Con la reutilización de prefijo, los 138 s del prefill largo se pagan una vez; los turnos siguientes solo procesan lo nuevo.
Con `Qwen3.8-27B-A3-G16` el defecto es 81920 (tabla de límites en [Qwen3.8-27B](../../docs/qwen3.8-27b.md)). Poner en Cline una ventana de contexto **menor que `XEIRON_CTX` menos la respuesta máxima** para que compacte a tiempo.
Cancelar en el cliente interrumpe también un prefill en curso (entre trozos de 2048 tokens).
