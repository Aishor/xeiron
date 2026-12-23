<a href="../README.md">← README</a> · [English](#english) · [Español](#espanol)

<a id="english"></a>

# Features

One line per feature, with the page that explains it. "Not tested" means exactly that.

## Format and engine

| Feature | Details |
|---|---|
| Polar quantization on the flat Clifford torus, no learned codebook | [README](../README.md#how-it-works) |
| Adaptive bit allocation per tensor (VBR) | [The forge](forge.md) |
| `.xeiron` container with per-layer quality certificate (error, SQNR) | [The forge](forge.md) |
| Integrity check (hash) and Ed25519 signature of official files | [Verify your downloads](../scripts/verify-xeiron/README.md) |
| Decoding on the GPU during the matrix product (Triton kernels, INT8 GEMM) | [README](../README.md#how-it-works) |

## Image generation

| Feature | Details |
|---|---|
| Z-Image-Turbo and Krea-2-Turbo, variants `A4-S` to `A8-S` | [Models](models.md) |
| Command-line inference with a file menu (Windows; Linux experimental) | [Quick start](../README.md#quick-start-windows) |
| ComfyUI nodes and two workflows, with optional fused kernels | [ComfyUI plugin](../Plugin_ComfyUI/README.md) |
| Precomputed prompt embeddings | [README](../README.md#quick-start-windows) |
| Comparison tribunal against the original model and GGUF, with HTML report | [Check it yourself](../README.md#check-it-yourself) |

## Local LLM server

| Feature | Details |
|---|---|
| OpenAI-compatible, Ollama-style, native and WebSocket APIs | [Local LLM server](local-llm-server.md) |
| Streaming, tool calls, request cancelling, `stop` sequences | [Local LLM server](local-llm-server.md) |
| Speculative decoding with MTP and 4-bit KV cache (Qwen3.8-27B) | [Decoding variants](local-llm-server.md#decoding-variants) |
| Prefix reuse between agent turns | [Local LLM server](local-llm-server.md#decoding-variants) |
| Image input, vision `off` / on demand / resident (Qwen3.8-27B) | [Qwen3.8-27B](qwen3.8-27b.md) |
| Load and unload models without restarting | [Qwen3.8-27B](qwen3.8-27b.md) |
| API key, local-only listening by default, DNS rebinding and foreign-origin protection | [Security](local-llm-server.md#security) |
| Model arena (`POST /xeiron/arena`): same prompt on 2 to 5 models, one after another. No page of its own; not tested in these docs | OpenAPI docs at `/docs` |

## MCP and agents

| Feature | Details |
|---|---|
| 14 MCP tools: chat, delegate on files, load models, telemetry, agents (image generation is still a placeholder) | [MCP tool reference](mcp-tools.md) |
| Local coding agent: read or edit mode, optional tests, real diff in its report | [The local agent](mcp-agent-panel.md#the-local-agent) |
| Persistent agent memory | [The local agent](mcp-agent-panel.md#the-local-agent) |
| Setup for Claude Code, Codex and Antigravity | [MCP server README](../mcp_server/README.md) (in Spanish) |
| Claude Desktop bundle `.mcpb` (Windows; not tested) | [MCP, agent and panel](mcp-agent-panel.md) |
| One settings file for server, MCP, agent and panel | [`mcp_server/config.json`](../mcp_server/config.json) |

## Panel

Web page at `http://127.0.0.1:8765`. Besides GPU, VRAM, tokens per second and loaded models with history, it has these tabs ([details](../mcp_server/README.md), in Spanish):

| Tab | What it does |
|---|---|
| Chat | streaming, images, thinking on or off, history, isolated HTML/SVG preview |
| Models | start, stop and restart the server; load models with MTP/KV and vision |
| Agents | launch jobs, watch the steps, continue and cancel |
| Tasks | ask about files and schedule read-only tasks |
| Learning | skills the agent proposes after a job, and search in chats and reports |
| Settings | edit `config.json` with validation and backup |
| Statistics | tool and model usage per day, CSV download |

## Forge

| Feature | Details |
|---|---|
| Forge image models (recipes v2, v4 and v5-gptq) | [The forge](forge.md) |
| Forge Qwen3.8-27B (text, MTP, vision) and the Qwen3-4B text encoder | [The forge](forge.md) |
| Container tools: inspect, verify, migrate | `nucleo/transformer/tools/xeiron.py`, `inspect_xeiron.bat` |

---

<a id="espanol"></a>

# Características

Una línea por característica, con la página que la explica. "No probado" significa exactamente eso.

## Formato y motor

| Característica | Detalles |
|---|---|
| Cuantización polar en el toro de Clifford plano, sin libro de códigos aprendido | [README](../README.md#cómo-funciona) |
| Asignación adaptativa de bits por tensor (VBR) | [La forja](forge.md) |
| Contenedor `.xeiron` con certificado de calidad por capa (error, SQNR) | [La forja](forge.md) |
| Verificación de integridad (hash) y firma Ed25519 de archivos oficiales | [Verifica tus descargas](../scripts/verify-xeiron/README.md) |
| Decodificación en la GPU durante el producto de matrices (kernels Triton, GEMM INT8) | [README](../README.md#cómo-funciona) |

## Generación de imágenes

| Característica | Detalles |
|---|---|
| Z-Image-Turbo y Krea-2-Turbo, variantes `A4-S` a `A8-S` | [Modelos](models.md) |
| Inferencia desde línea de comandos con menú de archivos (Windows; Linux experimental) | [Inicio rápido](../README.md#inicio-rápido-windows) |
| Nodos de ComfyUI y dos flujos de trabajo, con kernels fusionados opcionales | [Plugin de ComfyUI](../Plugin_ComfyUI/README.md) |
| Embeddings de prompts precalculados | [README](../README.md#inicio-rápido-windows) |
| Tribunal de comparación contra el modelo original y GGUF, con informe HTML | [Compruébalo tú mismo](../README.md#compruébalo-tú-mismo) |

## Servidor LLM local

| Característica | Detalles |
|---|---|
| API compatible con OpenAI, estilo Ollama, nativa y WebSocket | [Servidor LLM local](local-llm-server.md) |
| Streaming, llamadas a herramientas, cancelación de solicitudes, secuencias `stop` | [Servidor LLM local](local-llm-server.md) |
| Decodificación especulativa con MTP y caché KV de 4 bits (Qwen3.8-27B) | [Variantes de decodificación](local-llm-server.md#decoding-variants) |
| Reutilización de prefijos entre turnos del agente | [Servidor LLM local](local-llm-server.md#decoding-variants) |
| Entrada de imagen, visión `off` / bajo demanda / residente (Qwen3.8-27B) | [Qwen3.8-27B](qwen3.8-27b.md) |
| Carga y descarga de modelos sin reiniciar | [Qwen3.8-27B](qwen3.8-27b.md) |
| Clave API, escucha solo local por defecto, protección contra DNS rebinding y orígenes externos | [Seguridad](local-llm-server.md#security) |
| Arena de modelos (`POST /xeiron/arena`): mismo prompt en 2 a 5 modelos, uno tras otro. Sin página propia; no probado en estos documentos | Documentación OpenAPI en `/docs` |

## MCP y agentes

| Característica | Detalles |
|---|---|
| 14 herramientas MCP: chat, delegación en archivos, carga de modelos, telemetría, agentes (la generación de imagen aún está pendiente) | [Referencia de herramientas MCP](mcp-tools.md) |
| Agente de codificación local: modo lectura o edición, pruebas opcionales, diff real en su informe | [El agente local](mcp-agent-panel.md#the-local-agent) |
| Memoria persistente del agente | [El agente local](mcp-agent-panel.md#the-local-agent) |
| Configuración para Claude Code, Codex y Antigravity | [README del servidor MCP](../mcp_server/README.md) (en español) |
| Paquete de Claude Desktop `.mcpb` (Windows; no probado) | [MCP, agente y panel](mcp-agent-panel.md) |
| Un archivo de configuración para servidor, MCP, agente y panel | [`mcp_server/config.json`](../mcp_server/config.json) |

## Panel

Página web en `http://127.0.0.1:8765`. Además de GPU, VRAM, tokens por segundo y modelos cargados con historial, tiene estas pestañas ([detalles](../mcp_server/README.md), en español):

| Pestaña | Qué hace |
|---|---|
| Chat | streaming, imágenes, pensamiento activado o desactivado, historial, vista previa aislada de HTML/SVG |
| Modelos | iniciar, detener y reiniciar el servidor; cargar modelos con MTP/KV y visión |
| Agentes | lanzar trabajos, ver los pasos, continuar y cancelar |
| Tareas | preguntar sobre archivos y programar tareas de solo lectura |
| Aprendizaje | habilidades que el agente propone tras un trabajo, y búsqueda en chats e informes |
| Ajustes | editar `config.json` con validación y copia de seguridad |
| Estadísticas | uso de herramientas y modelos por día, descarga CSV |

## Forja

| Característica | Detalles |
|---|---|
| Forja de modelos de imagen (recetas v2, v4 y v5-gptq) | [La forja](forge.md) |
| Forja de Qwen3.8-27B (texto, MTP, visión) y el codificador de texto Qwen3-4B | [La forja](forge.md) |
| Herramientas de contenedor: inspeccionar, verificar, migrar | `nucleo/transformer/tools/xeiron.py`, `inspect_xeiron.bat` |
