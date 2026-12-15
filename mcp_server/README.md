# XEIRON — Servidor MCP para Agentes IA

## ¿Qué es?

Un servidor [MCP (Model Context Protocol)](https://modelcontextprotocol.io) que expone
los modelos .xeiron locales como **herramientas** invocables por agentes IA.

Esto permite que Claude Code, y cualquier otro agente compatible con MCP, pueda:

- **Listar modelos** con sus certificados de calidad (SQNR, bits/peso)
- **Generar texto** con modelos LLM cuantizados XEIRON
- **Consultar telemetría** (VRAM, tok/s, temperatura GPU)
- **Generar imágenes** (vía backend ComfyUI, cuando esté disponible)

## Herramientas disponibles

| Herramienta | Descripción |
|---|---|
| `xeiron_list_models` | Lista modelos .xeiron con certificado de calidad |
| `xeiron_model_info` | Información detallada de un modelo (arch, SQNR por capa) |
| `xeiron_load_model` / `xeiron_unload_model` | Carga un modelo de lenguaje en VRAM / lo descarga. Al cargar, opcionales `variant`, `vision` y `ctx` (recarga si ya estaba cargado con otras opciones) |
| `xeiron_chat` | Envía un prompt a un modelo LLM local y recibe la respuesta. `imagenes=[rutas]` adjunta imágenes (necesita visión activa) |
| `xeiron_tarea` | Delega una tarea sobre archivos: pasas rutas y una instrucción, el servidor los lee y devuelve solo la respuesta |
| `xeiron_telemetry` | Telemetría en vivo del servidor (GPU, VRAM, tok/s) |
| `xeiron_generate_image` | Pide una imagen a ComfyUI con el plugin de XEIRON (si ComfyUI no está en marcha, devuelve un error con instrucciones); no probada vía MCP |
| `xeiron_agente_lanzar` | Lanza un agente que planifica, busca, edita y prueba solo en una carpeta |
| `xeiron_agente_continuar` | Sigue un agente terminado con una instrucción nueva |
| `xeiron_agente_estado` / `xeiron_agente_informe` / `xeiron_agente_cancelar` | Estado (con el plan), informe con el diff real y parada |

### MTP y visión del Qwen3.8-27B

El 27B se distribuye en cuatro ficheros (`A3-S`, `A3-L`, `A3-G16`, `A4-S`), cada uno con texto + MTP + visión.
MTP y visión **no son variantes de fichero**: se eligen al cargar, y cambiarlas recarga el modelo (~25-45 s).

| Parámetro de `xeiron_load_model` | Valores | Notas |
|---|---|---|
| `variant` | `normal`, `kv4` (sin MTP) · `mtp`, `mtp-kv4` (con MTP) | defecto del servidor: `mtp-kv4` |
| `vision` | `off` · `demanda` · `residente` | `off` (defecto): la torre no ocupa VRAM. `demanda`: pesos en RAM, suben a la GPU solo al codificar una imagen (recomendada). `residente`: siempre en GPU, ~240 MiB más |
| `ctx` | tokens | `A4-S` solo cabe con ctx ~8192 en 16 GB; con visión residente, G16 y A3-L van muy justos a 81920 |

`xeiron_list_models` y `xeiron_model_info` indican si el fichero trae MTP y visión y, si está cargado, lo que quedó
activo. Errores del servidor: 409 = el modelo está generando (espera), 400 = valor no válido.

**Imágenes:** `xeiron_chat(..., imagenes=["/ruta/foto.png"])`. El conector, que es local, lee el fichero y lo
manda en base64 (el servidor rechaza URL remotas y rutas a propósito). Límite: 32 imágenes de 32 MB. Si el
modelo está cargado con `vision='off'`, el servidor las sustituye por un aviso y el modelo dice que no puede
verlas: el conector lo advierte en la respuesta.

**Variables del servidor** (las lee `launch_server.bat`, también cuando el MCP lo arranca solo): `XEIRON_VARIANT`,
`XEIRON_VISION` (`off|demanda|residente`) y `XEIRON_VISION_MAX_PX` (defecto 1048576 = 1024 tokens por imagen).
Equivalen a `--variant`, `--vision` y `--vision-max-px`. El panel (puerto 8765) tiene selectores de MTP/KV y
visión junto a «Cargar».

### Qué hace el agente

- **Herramientas:** `plan`, `list_dir`, `find_files`, `outline`, `search_text`, `read_file`; en modo edición
  `edit_file`, `create_file`, `restore_file`; con permiso, `run_command` (pytest, py_compile, git de lectura, sin GPU).
- **No divagar:** usa razonamiento, avisa tras 6 lecturas sin editar (a las 18 cierra las búsquedas), al
  alternar dos llamadas y de los pasos que quedan.
- **Contexto:** al 70 % de la ventana vacía los resultados antiguos en lugar de parar.
- **Final verificado:** objeta una vez si no cambió nada en modo edición, si no probó tras el último cambio o si la
  prueba falló. El informe dice si quedó comprobado.
- **Registro:** `logs/agente/<id>/` (pasos, conversación, originales). El agente no puede escribir en él.
- **Memoria permanente:** `recordar` / `olvidar` (en ambos modos) guardan lecciones en `memoria/agente/` (un `.md` por
  recuerdo más `INDICE.md`, que no se sube a git). El índice, de máximo 2000 caracteres, se inyecta al empezar el encargo
  y no cambia durante él (conserva la caché de prefijo); cada recuerdo, 1500. Si está llena da error y obliga a
  consolidar. El arnés comprueba en disco que el guardado ocurrió y lo anota en el informe. Rechaza marcas de
  herramienta. `XEIRON_AGENTE_MEMORIA=<carpeta>` cambia la ruta y `off` la desactiva.

## Ajustes (`config.json`)

[`mcp_server/config.json`](config.json) reúne todo lo configurable, agrupado en secciones. Cada clave es una variable
de entorno con su mismo nombre:

| Sección | Qué controla |
|---|---|
| `servidor` | host, puerto, modelo de arranque, variante MTP/KV, contexto, visión, límites de VRAM y tokens, cachés y fusiones |
| `mcp` | URL del servidor, autoarranque, VRAM libre mínima, espera de arranque, tope de `xeiron_tarea` |
| `agente` | carpetas de registros y de memoria (`off` desactiva la memoria) e intérprete de Python |
| `panel` | host, puerto, intervalo y historial |

- **Prioridad:** variable de entorno > `config.json` > defecto del código. `null` o `""` = usar el defecto.
- Las rutas relativas cuentan desde la carpeta del proyecto. Reinicia el servidor o el MCP tras editar.
- El MCP, el agente y el panel lo leen al importarse; `launch_server.bat` lo lee al arrancar (necesita `python` en el
  `PATH`; si no, se ignora y valen los defectos del `.bat`).
- Otro fichero: variable `XEIRON_MCP_CONFIG=<ruta>`. Ver lo que valdría cada ajuste y de dónde sale:
  `python mcp_server/ajustes.py --mostrar`.
- La clave de API no va en este fichero (se subiría a git): usa `XEIRON_API_KEY` en el entorno.

## Requisitos previos

1. **Servidor XEIRON corriendo** — el MCP se conecta al servidor HTTP principal:
   ```
   scripts-transformer\server\launch_server.bat
   ```

2. **Dependencias Python:**
   ```
   pip install "mcp[cli]" httpx
   ```

## Configuración para Claude Code

### Opción 1: Archivo de configuración MCP

Añade en `.claude/mcp_config.json` (en la raíz del proyecto):

```json
{
  "mcpServers": {
    "xeiron": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/ruta/a/xeiron",
      "env": {
        "XEIRON_SERVER_URL": "http://127.0.0.1:8080"
      }
    }
  }
}
```

### Opción 2: Configuración global

Si quieres que XEIRON esté disponible en **todos** tus proyectos de Claude Code,
añade la configuración en `~/.claude/mcp_config.json`.

## Configuración para Antigravity IDE

Añade en `.agents/mcp_config.json`:

```json
{
  "mcpServers": {
    "xeiron": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/ruta/a/xeiron"
    }
  }
}
```

## Integración con OpenAI-compat (camino alternativo)

Si prefieres usar XEIRON como endpoint OpenAI-compatible (sin MCP):

```bash
# En Claude Code:
set ANTHROPIC_BASE_URL=http://localhost:8080
set ANTHROPIC_AUTH_TOKEN=dummy
claude --model qwen3-4b-vbr-4b
```

> **Nota:** Esto requiere un proxy de traducción (LiteLLM o similar) entre
> el formato Anthropic Messages API y nuestro formato OpenAI. El camino MCP
> es más directo y da mejor experiencia para uso agéntico.

## Verificación

Para probar que el MCP funciona:

```bash
# Arrancar el servidor XEIRON primero
scripts-transformer\server\launch_server.bat

# En otra terminal, probar el MCP con el inspector
mcp dev mcp_server/server.py
```

Esto abre el MCP Inspector donde puedes invocar las herramientas interactivamente.
