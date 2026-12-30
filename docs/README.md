<a href="../README.md">← README</a> · [English](#english) · [Español](#espanol)

<a id="english"></a>

# XEIRON documentation

Index of every page in this repository. Start with the [main README](../README.md) if you are new.

## Start here

| I want to... | Page |
|---|---|
| install and generate my first image | [Quick start](../README.md#quick-start-windows) |
| have an AI assistant install it for me | [AGENTS.md](../AGENTS.md) |
| see everything the project can do | [Features](features.md) |
| know which models are supported and what they need | [Models](models.md) |
| connect an AI agent through MCP | [MCP, agent and panel](mcp-agent-panel.md) |
| look up an MCP tool and its parameters | [MCP tool reference](mcp-tools.md) |

## Use

| Page | What is inside |
|---|---|
| [Local LLM server](local-llm-server.md) | APIs, security, environment variables, decoding variants, Cline |
| [MCP server, local agent and panel](mcp-agent-panel.md) | setup, the coding agent, the monitoring panel |
| [MCP tool reference](mcp-tools.md) | the 14 tools, one by one |
| [ComfyUI plugin](../Plugin_ComfyUI/README.md) | nodes and workflows (in Spanish) |
| [Verify your downloads](../scripts/verify-xeiron/README.md) | hash and signature checks (in Spanish) |
| [Installation report](install-report.md) | what it contains, where it goes and how to turn it off |

## Models

| Page | What is inside |
|---|---|
| [Models](models.md) | all supported models and their variants |
| [Qwen3.8-27B](qwen3.8-27b.md) | text, MTP and vision tower in one file |
| [Qwen3.8-27B tribunal](qwen3.8-27b-tribunal.md) | speed, text match and bit maps (in Spanish) |
| [Text encoders](text-encoders.md) | Qwen3-4B and Qwen3-VL-4B |

## Build your own files

| Page | What is inside |
|---|---|
| [The forge](forge.md) | calibration, quantization, bit allocation, writing `.xeiron` |
| [Forge master prompt](forge-master-prompt_eng.md) | the same process written as a prompt for an AI assistant ([Spanish](forge-master-prompt_es.md)) |

## Adding a page

When you add or change a feature, update its page and [Features](features.md) in the same commit. A new page also goes in this index. State what was measured and what was not tested.

---

<a id="espanol"></a>

# Documentación de XEIRON

Índice de todas las páginas de este repositorio. Si eres nuevo, empieza por el [README principal](../README.md).

## Empieza aquí

| Quiero... | Página |
|---|---|
| instalar y generar mi primera imagen | [Inicio rápido](../README.md#quick-start-windows) |
| que un asistente de IA me lo instale | [AGENTS.md](../AGENTS.md) (en inglés) |
| ver todo lo que puede hacer el proyecto | [Características](features.md) |
| saber qué modelos son compatibles y qué necesitan | [Modelos](models.md) |
| conectar un agente de IA a través de MCP | [MCP, agente y panel](mcp-agent-panel.md) |
| buscar una herramienta de MCP y sus parámetros | [Referencia de herramientas MCP](mcp-tools.md) |

## Uso

| Página | Contenido |
|---|---|
| [Servidor LLM local](local-llm-server.md) | APIs, seguridad, variables de entorno, variantes de decodificación, Cline |
| [Servidor MCP, agente local y panel](mcp-agent-panel.md) | configuración, el agente de codificación, el panel de monitorización |
| [Referencia de herramientas MCP](mcp-tools.md) | las 14 herramientas, una por una |
| [Plugin de ComfyUI](../Plugin_ComfyUI/README.md) | nodos y flujos de trabajo (en español) |
| [Verifica tus descargas](../scripts/verify-xeiron/README.md) | comprobaciones de hash y firma (en español) |
| [Informe de instalación](install-report.md#espanol) | qué contiene, adónde va y cómo desactivarlo |

## Modelos

| Página | Contenido |
|---|---|
| [Modelos](models.md) | todos los modelos compatibles y sus variantes |
| [Qwen3.8-27B](qwen3.8-27b.md) | texto, MTP y torre de visión en un solo archivo |
| [Tribunal del Qwen3.8-27B](qwen3.8-27b-tribunal.md) | velocidad, coincidencia de texto y mapas de bits (en español) |
| [Codificadores de texto](text-encoders.md) | Qwen3-4B y Qwen3-VL-4B |

## Crea tus propios archivos

| Página | Contenido |
|---|---|
| [La forja](forge.md) | calibración, cuantización, asignación de bits, escritura de `.xeiron` |
| [Prompt maestro de forja](forge-master-prompt_eng.md) | el mismo proceso escrito como un prompt para un asistente de IA ([Español](forge-master-prompt_es.md)) |

## Añadir una página

Cuando añadas o modifiques una característica, actualiza su página y [Características](features.md) en el mismo commit. Una página nueva también debe incluirse en este índice. Indica qué se midió y qué no se probó.

## Repository layout

| Folder | Contents |
|---|---|
| `nucleo/` | `.xeiron` reader, GPU kernels and inference tools |
| `scripts-transformer/` | per model: download, forge (`convert/`), inference, comparison tribunal and reports |
| `scripts/` | `.xeiron` verifier |
| `mcp_server/` | MCP server, local agent and monitoring panel |
| `docs/` | pages for the forge, the LLM server, MCP/agent/panel and text encoders |
| `Plugin_ComfyUI/` | ComfyUI nodes and workflows |
| `models/`, `models-export/` | where original models and `.xeiron` files go (not versioned) |
| `models-work/` | prompts and embeddings |
| `paper/`, `assets/` | the paper (PDF) and the images of this page |

The comparison tribunal generates images with the original model, GGUF quantizations and the `.xeiron` variants using the same prompts and seed, and measures how close each one is to the original.
