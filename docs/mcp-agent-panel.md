<a href="../README.md">← README</a> · [English](#english) · [Español](#espanol)

<a id="english"></a>

# MCP server, local agent and panel

Three pieces that sit on top of the [local LLM server](local-llm-server.md). All of them live in `mcp_server/` and run on your machine.

| Piece | What it is | Start it |
|---|---|---|
| **MCP server** | exposes your local models as tools that an AI agent (Claude Code or any MCP client) can call | `scripts-transformer\server\launch_mcp.bat` |
| **Local coding agent** | a small agent that runs on your local model, works inside one folder and keeps a memory between jobs | through the MCP tools below |
| **Monitoring panel** | a web page with GPU, VRAM, tokens per second and the loaded models | `scripts-transformer\server\launch_panel.bat`, then open `http://127.0.0.1:8765` |

## Why use it

MCP (Model Context Protocol) is the standard way for an agent such as Claude Code to use outside tools. With this server, the agent can hand work to the model running on your own GPU: summarise long files, draft translations or READMEs, or give a small self-contained coding job to the local agent. The text of those files never has to pass through the cloud model: you give it paths, and only the answer comes back.

## Requirements

1. The XEIRON server running (`scripts-transformer\server\launch_server.bat`). If it is off, `xeiron_tarea`, `xeiron_chat` and `xeiron_load_model` try to start it, unless there is not enough free VRAM (`XEIRON_AUTOARRANQUE=0` turns this off).
2. Python dependencies: `pip install -e ".[server]"` or `pip install "mcp[cli]" httpx`.

## Connect it to an agent

Add this to your MCP client's configuration (for Claude Code, the project's `.mcp.json` or `claude mcp add`), with `cwd` set to the folder where you cloned this repository:

```json
{
  "mcpServers": {
    "xeiron": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "C:/path/to/xeiron",
      "env": { "XEIRON_SERVER_URL": "http://127.0.0.1:8080" }
    }
  }
}
```

### Install it as a Claude Desktop extension (`.mcpb`)

`mcp_server/mcpb/xeiron.mcpb` is a one-click bundle for Claude Desktop. It does not contain the models or the server: it is a small launcher that starts the MCP server of **your own clone of this repository**, so you need the repository and its `.venv` first (`setup.bat`).

1. Start the XEIRON server (`scripts-transformer\server\launch_server.bat`) or let the tools start it for you.
2. In Claude Desktop open **Settings → Extensions → Advanced settings → Install Extension…** and choose `mcp_server\mcpb\xeiron.mcpb` (double-clicking the file may also work).
3. When asked, set **XEIRON project folder** to the folder where you cloned the repository (the one that contains `mcp_server` and `.venv`) and **XEIRON server URL** to `http://127.0.0.1:8080`.
4. Enable the extension. The tools appear in the conversation tools menu.

If the launcher cannot find the project it prints a message saying so; the `XEIRON_RAIZ` variable can also point to it. The extension is Windows only.

**This route has not been tested yet**: the steps above follow the standard Claude Desktop extension flow, so a menu name may differ in your version. The bundle's manifest lists only 6 of the 14 tools; that list is informational, and the server itself exposes all 14 (not yet checked from Claude Desktop).

## The 14 tools

| Tool | What it does |
|---|---|
| `xeiron_list_models` | lists the `.xeiron` models with their quality certificate |
| `xeiron_model_info` | information about one model: bits per weight, average certified SQNR, size, SHA-256 and architecture |
| `xeiron_load_model` | loads a language model into VRAM (the 27B takes about 35 s the first time) |
| `xeiron_unload_model` | frees the VRAM of a loaded model |
| `xeiron_chat` | sends a prompt to a local model and returns the answer, with tokens per second and peak VRAM |
| `xeiron_tarea` | **delegates** a task on files: you pass paths and an instruction (summarise, extract, classify, draft), the server reads the files and returns only the answer |
| `xeiron_refinar` | two passes on files: the light model drafts, the heavy one reviews |
| `xeiron_telemetry` | live GPU, VRAM, loaded models and average tokens per second |
| `xeiron_generate_image` | placeholder: it does not generate anything yet, it only returns how to set up ComfyUI with the XEIRON plugin |
| `xeiron_agente_lanzar` | starts the local agent on a task, in the background |
| `xeiron_agente_estado` | state of an agent (running, finished, unfinished, blocked, cancelled, error) and its plan |
| `xeiron_agente_continuar` | continues a finished agent with a new instruction, keeping its conversation, plan and permissions |
| `xeiron_agente_cancelar` | asks the agent to stop after the current step |
| `xeiron_agente_informe` | final report: state, the real diff of the files it touched, the commands it ran and the model's answer |

`xeiron_generate_image` does not connect to ComfyUI yet.


### Loading with MTP and vision, and the settings file

`xeiron_load_model` accepts `variant` (`normal`, `kv4`, `mtp`, `mtp-kv4`), `vision` (`off`, `demanda`, `residente`) and `ctx`; `xeiron_chat` accepts `imagenes=[paths]` for models loaded with vision (the local connector reads each file and sends it in base64). The panel has MTP/KV and vision selectors next to "Load". See [Qwen3.8-27B](qwen3.8-27b.md).

All the settings (server, MCP, agent, panel) are in [`mcp_server/config.json`](../mcp_server/config.json). Each key is an environment variable of the same name; the priority is environment variable, then the file, then the default. `python mcp_server/ajustes.py --mostrar` shows the value of each setting and where it comes from. The API key does not go in that file: use `XEIRON_API_KEY`.
## The local agent

You give it a task, a folder and a mode. In `lectura` mode it only reads; in `edicion` mode it can also edit and create files; with `permitir_comandos` it may run tests (pytest, `py_compile`, read-only git), never anything that uses the GPU.

- **Tools it has:** plan, list a folder, find files, outline a file, search text, read a file; in edit mode edit, create and restore a file.
- **Keeps on track:** it warns itself after 6 reads without an edit, and when 70 % of the context is used it clears old tool results, and it stops as unfinished only if that is not enough (85 %).
- **Guard rails:** edits must match exactly one place; an edit that breaks the syntax of a `.py` or `.json` file is rejected; repeated identical calls or 5 errors in a row stop it; it cannot leave the folder or read secrets or `.git`.
- **Checked ending:** in edit mode it is challenged once if it changed nothing; with `permitir_comandos`, also if it did not test after its last change or the test failed. The report says whether the result was checked.
- **Always review it:** the report carries the real diff. The model's own answer is not verified: read the diff and run the tests yourself. The originals are kept in `logs/agente/<id>/originales/` so a bad change can be undone.
- **Persistent memory:** the agent can save lessons with `recordar` and drop them with `olvidar`. They are stored as one `.md` file per memory in `memoria/agente/` (not uploaded to git). A short index (up to 2000 characters) is injected at the start of each job. `XEIRON_AGENTE_MEMORIA=<folder>` changes the location and `off` disables it. This was checked on disk: an agent saved a memory and the file was there.

## The monitoring panel

A web page to use and watch the local server: chat, tasks, images, hardware and engine monitors, live attention, agents, orchestrators, statistics and model loading ([list of tabs](features.md#panel)). It listens on `127.0.0.1:8765` by default (`PANEL_HOST`, `PANEL_PORT`) and talks to the server through a small proxy, so the browser needs no extra setup.

It can also download the published models and run a benchmark. **Please [send us your result](../README.md#send-us-your-benchmark)**: it is only sent if you confirm it.

## What was tested

On one RTX 5070 Ti (16 GB), Windows: the MCP server and the panel work with the 27B model, and the agent with memory saved a memory that was then found on disk. **Not tested:** installing the `.mcpb` in Claude Desktop, and Cline against this server.

---

<a id="espanol"></a>

# Servidor MCP, agente local y panel

Tres piezas que se apoyan en el [servidor local de LLM](local-llm-server.md). Todas viven en `mcp_server/` y se ejecutan en tu máquina.

| Pieza | Qué es | Cómo arrancarla |
|---|---|---|
| **Servidor MCP** | expone tus modelos locales como herramientas que un agente de IA (Claude Code o cualquier cliente MCP) puede llamar | `scripts-transformer\server\launch_mcp.bat` |
| **Agente local de programación** | un agente pequeño que corre con tu modelo local, trabaja dentro de una carpeta y guarda memoria entre encargos | con las herramientas MCP de abajo |
| **Panel de monitorización** | una página web con GPU, VRAM, tokens por segundo y los modelos cargados | `scripts-transformer\server\launch_panel.bat` y abrir `http://127.0.0.1:8765` |

## Para qué sirve

MCP (Model Context Protocol) es la forma estándar en que un agente como Claude Code usa herramientas externas. Con este servidor, el agente puede pasar trabajo al modelo que corre en tu propia GPU: resumir archivos largos, redactar borradores de traducciones o READMEs, o dar un encargo pequeño y cerrado de programación al agente local. El texto de esos archivos no tiene que pasar por el modelo de la nube: le das rutas y solo vuelve la respuesta.

## Requisitos

1. El servidor XEIRON en marcha (`scripts-transformer\server\launch_server.bat`). Si está apagado, `xeiron_tarea`, `xeiron_chat` y `xeiron_load_model` intentan arrancarlo, salvo que falte VRAM libre (`XEIRON_AUTOARRANQUE=0` lo desactiva).
2. Dependencias de Python: `pip install -e ".[server]"` o `pip install "mcp[cli]" httpx`.

## Conectarlo a un agente

Añade esto a la configuración MCP de tu cliente (en Claude Code, el `.mcp.json` del proyecto o `claude mcp add`), con `cwd` apuntando a la carpeta donde clonaste este repositorio:

```json
{
  "mcpServers": {
    "xeiron": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "C:/ruta/a/xeiron",
      "env": { "XEIRON_SERVER_URL": "http://127.0.0.1:8080" }
    }
  }
}
```

### Instalarlo como extensión de Claude Desktop (`.mcpb`)

`mcp_server/mcpb/xeiron.mcpb` es un paquete de un clic para Claude Desktop. No contiene los modelos ni el servidor: es un pequeño lanzador que arranca el servidor MCP de **tu propia copia de este repositorio**, así que antes necesitas el repositorio y su `.venv` (`setup.bat`).

1. Arranca el servidor XEIRON (`scripts-transformer\server\launch_server.bat`) o deja que las herramientas lo arranquen.
2. En Claude Desktop abre **Configuración → Extensiones → Ajustes avanzados → Instalar extensión…** y elige `mcp_server\mcpb\xeiron.mcpb` (hacer doble clic en el fichero también puede funcionar).
3. Cuando te lo pida, indica en **Carpeta del proyecto XEIRON** la carpeta donde clonaste el repositorio (la que contiene `mcp_server` y `.venv`) y en **URL del servidor XEIRON** `http://127.0.0.1:8080`.
4. Activa la extensión. Las herramientas aparecen en el menú de herramientas de la conversación.

Si el lanzador no encuentra el proyecto, lo dice con un mensaje; la variable `XEIRON_RAIZ` también puede apuntar a él. La extensión es solo para Windows.

**Esta vía no se ha probado todavía**: los pasos siguen el flujo estándar de extensiones de Claude Desktop, así que el nombre de algún menú puede diferir en tu versión. El manifiesto del paquete lista solo 6 de las 14 herramientas; esa lista es informativa y el servidor expone las 14 (aún sin comprobar desde Claude Desktop).

## Las 14 herramientas

| Herramienta | Qué hace |
|---|---|
| `xeiron_list_models` | lista los modelos `.xeiron` con su certificado de calidad |
| `xeiron_model_info` | información de un modelo: bits por peso, SQNR certificado medio, tamaño, SHA-256 y arquitectura |
| `xeiron_load_model` | carga un modelo de lenguaje en VRAM (el 27B tarda unos 35 s la primera vez) |
| `xeiron_unload_model` | libera la VRAM de un modelo cargado |
| `xeiron_chat` | manda un prompt a un modelo local y devuelve la respuesta, con tokens por segundo y VRAM de pico |
| `xeiron_tarea` | **delega** una tarea sobre archivos: pasas rutas y una instrucción (resumir, extraer, clasificar, redactar), el servidor lee los archivos y devuelve solo la respuesta |
| `xeiron_refinar` | dos pasadas sobre archivos: el modelo ligero redacta, el pesado revisa |
| `xeiron_telemetry` | GPU, VRAM, modelos cargados y tokens por segundo medios, en vivo |
| `xeiron_generate_image` | pendiente: todavía no genera nada, solo devuelve cómo preparar ComfyUI con el plugin de XEIRON |
| `xeiron_agente_lanzar` | lanza el agente local con una tarea, en segundo plano |
| `xeiron_agente_estado` | estado de un agente (en curso, terminado, inacabado, bloqueado, cancelado, error) y su plan |
| `xeiron_agente_continuar` | sigue un agente terminado con una instrucción nueva, conservando su conversación, plan y permisos |
| `xeiron_agente_cancelar` | pide al agente que pare tras el paso en curso |
| `xeiron_agente_informe` | informe final: estado, el diff real de los archivos tocados, los comandos ejecutados y la respuesta del modelo |

`xeiron_generate_image` todavía no se conecta con ComfyUI.


### Cargar con MTP y visión, y el fichero de ajustes

`xeiron_load_model` admite `variant` (`normal`, `kv4`, `mtp`, `mtp-kv4`), `vision` (`off`, `demanda`, `residente`) y `ctx`; `xeiron_chat` admite `imagenes=[rutas]` para modelos cargados con visión (el conector local lee cada fichero y lo manda en base64). El panel tiene selectores de MTP/KV y visión junto a «Cargar». Ver [Qwen3.8-27B](qwen3.8-27b.md#espanol).

Todos los ajustes (servidor, MCP, agente, panel) están en [`mcp_server/config.json`](../mcp_server/config.json). Cada clave es una variable de entorno con su mismo nombre; la prioridad es variable de entorno, luego el fichero y luego el defecto. `python mcp_server/ajustes.py --mostrar` enseña el valor de cada ajuste y de dónde sale. La clave de API no va en ese fichero: usa `XEIRON_API_KEY`.
## El agente local

Le das una tarea, una carpeta y un modo. En modo `lectura` solo lee; en modo `edicion` puede además editar y crear archivos; con `permitir_comandos` puede ejecutar pruebas (pytest, `py_compile`, git de solo lectura), nunca nada que use la GPU.

- **Herramientas que tiene:** plan, listar una carpeta, buscar archivos, esquema de un archivo, buscar texto, leer un archivo; en modo edición, editar, crear y restaurar un archivo.
- **Se mantiene en el camino:** se avisa a sí mismo tras 6 lecturas sin editar, y al usar el 70 % del contexto vacía los resultados antiguos; solo para como inacabado si eso no basta (85 %).
- **Protecciones:** cada edición debe coincidir en un solo sitio; se rechaza la que rompa la sintaxis de un `.py` o `.json`; se para ante llamadas idénticas repetidas o 5 errores seguidos; no puede salir de la carpeta ni leer secretos o `.git`.
- **Final comprobado:** en modo edición se le objeta una vez si no cambió nada; con `permitir_comandos`, también si no probó tras su último cambio o si la prueba falló. El informe dice si el resultado quedó comprobado.
- **Revísalo siempre:** el informe lleva el diff real. La respuesta del propio modelo no está verificada: lee el diff y ejecuta tú las pruebas. Los originales quedan en `logs/agente/<id>/originales/` para deshacer un cambio malo.
- **Memoria permanente:** el agente puede guardar lecciones con `recordar` y quitarlas con `olvidar`. Se guardan como un `.md` por recuerdo en `memoria/agente/` (no se sube a git). Un índice corto (hasta 2000 caracteres) se inyecta al empezar cada encargo. `XEIRON_AGENTE_MEMORIA=<carpeta>` cambia la ruta y `off` la desactiva. Se comprobó en disco: un agente guardó un recuerdo y el archivo estaba ahí.

## El panel de monitorización

Una página web para usar y vigilar el servidor local: chat, tareas, imágenes, monitores del equipo y del motor, atención en vivo, agentes, orquestadores, estadísticas y carga de modelos ([lista de pestañas](features.md#panel)). Escucha por defecto en `127.0.0.1:8765` (`PANEL_HOST`, `PANEL_PORT`) y habla con el servidor mediante un pequeño proxy, así que el navegador no necesita nada más.

También descarga los modelos publicados y pasa un benchmark. **[Envíanos tu resultado](../README.md#send-us-your-benchmark)**: solo se envía si lo confirmas.

## Qué se ha probado

En una RTX 5070 Ti (16 GB), Windows: el servidor MCP y el panel funcionan con el modelo 27B, y el agente con memoria guardó un recuerdo que luego se encontró en disco. **Sin probar:** instalar el `.mcpb` en un cliente de escritorio, y Cline contra este servidor.
