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
| `xeiron_load_model` / `xeiron_unload_model` | Carga un modelo de lenguaje en VRAM / lo descarga |
| `xeiron_chat` | Envía un prompt a un modelo LLM local y recibe la respuesta |
| `xeiron_tarea` | Delega una tarea sobre archivos: pasas rutas y una instrucción, el servidor los lee y devuelve solo la respuesta |
| `xeiron_telemetry` | Telemetría en vivo del servidor (GPU, VRAM, tok/s) |
| `xeiron_generate_image` | Pide una imagen a ComfyUI con el plugin de XEIRON (si ComfyUI no está en marcha, devuelve un error con instrucciones); no probada vía MCP |
| `xeiron_agente_lanzar` | Lanza un agente que planifica, busca, edita y prueba solo en una carpeta |
| `xeiron_agente_continuar` | Sigue un agente terminado con una instrucción nueva |
| `xeiron_agente_estado` / `xeiron_agente_informe` / `xeiron_agente_cancelar` | Estado (con el plan), informe con el diff real y parada |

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
