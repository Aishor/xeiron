<a href="../README.md">← README</a> · [English](#english) · [Español](#espanol)

<a id="english"></a>

# MCP tool reference

The 14 tools of `mcp_server/server.py`. How to connect the server: [MCP, agent and panel](mcp-agent-panel.md). Parameters marked `=` are optional and show their default.

## Models

| Tool | Parameters | What it does |
|---|---|---|
| `xeiron_list_models` | none | lists `.xeiron` models: type, bits per weight, certified SQNR, size, loaded state, MTP and vision. Starts the server if it is off |
| `xeiron_model_info` | `model` | details of one model: bits per weight, average certified SQNR, size, SHA-256, architecture |
| `xeiron_load_model` | `model`, `variant=""`, `vision=""`, `ctx=0`, `perfil=""` | loads a language model; reloads it if the options change. `perfil`: `auto`, `rapido`, `contexto`, `imagenes`, `calidad` or your own. `model` also accepts `xeiron-light` / `xeiron-heavy`. `variant`: `normal`, `kv4`, `mtp`, `mtp-kv4`. `vision`: `off`, `demanda` (on demand), `residente`. Empty or 0 = the model's settings, or chosen from free VRAM |
| `xeiron_refinar` | `instruccion`, `archivos`, `salida=""`, `max_tokens=4096` | two passes: the light model drafts and the heavy one reviews it against the same files; the server switches models by itself |
| `xeiron_unload_model` | `model` | frees its VRAM |
| `xeiron_telemetry` | none | live GPU, VRAM, loaded models, average tokens per second |

## Using the model

| Tool | Parameters | What it does |
|---|---|---|
| `xeiron_chat` | `model`, `prompt`, `system`, `max_tokens=512`, `temperature=0.7`, `imagenes`, `razonar` | sends a prompt. `imagenes` is a list of image paths (needs vision). `razonar=true` lets the model think first |
| `xeiron_tarea` | `instruccion`, `archivos`, `salida=""`, `max_tokens=4096`, `temperature=0.2`, `model=""`, `incluir_imports=false`, `razonar=false` | runs a task on files without your agent reading them. With `salida`, the answer is saved to a new file |
| `xeiron_generate_image` | `prompt`, `model="z-image-turbo-4b"`, `steps=8`, `width=1024`, `height=1024` | **placeholder**: it does not generate anything yet, it only returns setup instructions for ComfyUI |

## Local agent

| Tool | Parameters | What it does |
|---|---|---|
| `xeiron_agente_lanzar` | `tarea`, `carpeta`, `modo="lectura"`, `permitir_comandos=false`, `max_pasos=20`, `esperar_s=0`, `model=""`, `url=""`, `modo_llamadas="auto"` | starts a job in the background and returns its id. `modo`: `lectura` (read only) or `edicion` (edit and create, never delete) |
| `xeiron_agente_estado` | `id_trabajo`, `esperar_s=0` | state and plan; can wait up to 300 s |
| `xeiron_agente_continuar` | `id_trabajo`, `mensaje`, `max_pasos=20`, `esperar_s=0`, `model=""`, `url=""` | follows up a finished job, keeping its conversation and permissions |
| `xeiron_agente_cancelar` | `id_trabajo` | stops after the current step |
| `xeiron_agente_informe` | `id_trabajo` | final report with the real diff and the commands run |

## Examples

What you can ask an agent once the server is connected:

- "List the xeiron models and tell me which ones have vision."
- "Load Qwen3.8-27B-A3-G16 with vision on demand and describe this image: `````<absolute path>`````."
- "Summarise `````<absolute path of a long log>````` in 5 points with the local model."
- "Launch a local agent in `<folder>` in edit mode to fix the failing test, then show me its report."

Always read the diff of an agent report and run the tests yourself: the model's answer is not verified.

---

<a id="espanol"></a>

# Referencia de herramientas MCP

Las 14 herramientas de `mcp_server/server.py`. Cómo conectar el servidor: [MCP, agente y panel](mcp-agent-panel.md). Los parámetros marcados con `=` son opcionales y muestran su valor predeterminado.

## Modelos

| Herramienta | Parámetros | Qué hace |
|---|---|---|
| `xeiron_list_models` | ninguno | lista los modelos `.xeiron`: tipo, bits por peso, SQNR certificado, tamaño, estado de carga, MTP y visión. Inicia el servidor si está apagado |
| `xeiron_model_info` | `model` | detalles de un modelo: bits por peso, SQNR certificado medio, tamaño, SHA-256 y arquitectura |
| `xeiron_load_model` | `model`, `variant=""`, `vision=""`, `ctx=0`, `perfil=""` | carga un modelo de lenguaje; lo recarga si cambian las opciones. `perfil`: `auto`, `rapido`, `contexto`, `imagenes`, `calidad` o uno propio. `model` admite también `xeiron-light` / `xeiron-heavy`. `variant`: `normal`, `kv4`, `mtp`, `mtp-kv4`. `vision`: `off`, `demanda` (bajo demanda), `residente`. Vacío o 0 = la ficha del modelo, o se elige según la VRAM libre |
| `xeiron_refinar` | `instruccion`, `archivos`, `salida=""`, `max_tokens=4096` | dos pasadas: el modelo ligero hace el borrador y el pesado lo revisa contra los mismos archivos; el servidor cambia de modelo solo |
| `xeiron_unload_model` | `model` | libera su VRAM |
| `xeiron_telemetry` | ninguno | GPU en vivo, VRAM, modelos cargados, tokens promedio por segundo |

## Uso del modelo

| Herramienta | Parámetros | Qué hace |
|---|---|---|
| `xeiron_chat` | `model`, `prompt`, `system`, `max_tokens=512`, `temperature=0.7`, `imagenes`, `razonar` | envía un prompt. `imagenes` es una lista de rutas de imágenes (requiere visión). `razonar=true` permite que el modelo piense primero |
| `xeiron_tarea` | `instruccion`, `archivos`, `salida=""`, `max_tokens=4096`, `temperature=0.2`, `model=""`, `incluir_imports=false`, `razonar=false` | ejecuta una tarea sobre archivos sin que tu agente los lea. Con `salida`, la respuesta se guarda en un nuevo archivo |
| `xeiron_generate_image` | `prompt`, `model="z-image-turbo-4b"`, `steps=8`, `width=1024`, `height=1024` | **pendiente**: todavía no genera nada, solo devuelve cómo preparar ComfyUI |

## Agente local

| Herramienta | Parámetros | Qué hace |
|---|---|---|
| `xeiron_agente_lanzar` | `tarea`, `carpeta`, `modo="lectura"`, `permitir_comandos=false`, `max_pasos=20`, `esperar_s=0`, `model=""`, `url=""`, `modo_llamadas="auto"` | inicia un trabajo en segundo plano y devuelve su id. `modo`: `lectura` (solo lectura) o `edicion` (editar y crear, nunca borrar) |
| `xeiron_agente_estado` | `id_trabajo`, `esperar_s=0` | estado y plan; puede esperar hasta 300 s |
| `xeiron_agente_continuar` | `id_trabajo`, `mensaje`, `max_pasos=20`, `esperar_s=0`, `model=""`, `url=""` | continúa un trabajo finalizado, manteniendo su conversación y permisos |
| `xeiron_agente_cancelar` | `id_trabajo` | detiene tras el paso actual |
| `xeiron_agente_informe` | `id_trabajo` | informe final con el diff real y los comandos ejecutados |

## Ejemplos

Lo que puedes pedir a un agente una vez conectado el servidor:

- «Lista los modelos de xeiron y dime cuáles tienen visión.»
- «Carga Qwen3.8-27B-A3-G16 con visión a demanda y describe esta imagen: `<ruta absoluta>`.»
- «Resume en 5 puntos con el modelo local `<ruta absoluta de un log largo>`.»
- «Lanza un agente local en `<carpeta>` en modo edición para arreglar el test que falla y enséñame su informe.»

Lee siempre el diff de un informe de agente y ejecuta las pruebas tú mismo: la respuesta del modelo no está verificada.
