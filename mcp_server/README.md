# XEIRON — Servidor MCP para Agentes IA

## ¿Qué es?

Un servidor [MCP (Model Context Protocol)](https://modelcontextprotocol.io) que expone
los modelos .xeiron locales como **herramientas** invocables por agentes IA.

Esto permite que Claude Code, y cualquier otro agente compatible con MCP, pueda:

- **Listar modelos** con su firma, SQNR y bits/peso
- **Generar texto** con modelos LLM cuantizados XEIRON
- **Consultar telemetría** (VRAM, tok/s, temperatura GPU)
- **Generar imágenes** (vía ComfyUI: pendiente, todavía no conectado)

## Herramientas disponibles

| Herramienta | Descripción |
|---|---|
| `xeiron_list_models` | Lista modelos .xeiron y el estado de su firma |
| `xeiron_model_info` | Información de un modelo (bits/peso, SQNR medio, tamaño, SHA-256, arquitectura) |
| `xeiron_load_model` / `xeiron_unload_model` | Carga un modelo de lenguaje en VRAM / lo descarga. Al cargar, opcionales `variant`, `vision`, `ctx` y `perfil` (recarga si ya estaba cargado con otras opciones) |
| `xeiron_chat` | Envía un prompt a un modelo LLM local y recibe la respuesta. `imagenes=[rutas]` adjunta imágenes (necesita visión activa) |
| `xeiron_tarea` | Delega una tarea sobre archivos: pasas rutas y una instrucción, el servidor los lee y devuelve solo la respuesta |
| `xeiron_refinar` | Dos pasadas: el modelo ligero hace el borrador y el pesado lo revisa; el servidor cambia de modelo solo |
| `xeiron_telemetry` | Telemetría en vivo del servidor (GPU, VRAM, tok/s) |
| `xeiron_generate_image` | Pendiente: todavía no genera nada, solo devuelve cómo preparar ComfyUI con el plugin de XEIRON |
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
Equivalen a `--variant`, `--vision` y `--vision-max-px`. Son preferencias
comunes a todos los modelos: si con uno no caben, se reducen solas; `auto` deja decidir al servidor.

### Ficha de carga por modelo

Panel (puerto 8765) → Modelos → **Ajustes**. Contexto, visión, borrador, caché a 4 bits y razonamiento pueden ir en
automático o fijados a mano, con perfiles (`auto`, `rapido`, `contexto`, `imagenes`, `calidad` y los que guardes).

- **Automático:** al cargar mide la memoria libre de la tarjeta, deja un margen (256 MiB, o 768 si lleva la pantalla;
  `XEIRON_VRAM_RESERVA_MB` lo cambia) y elige lo mayor que quepa.
- **A mano:** se respeta. Si no cabe, no carga nada y dice qué sí cabría; se puede forzar (`force` en `/xeiron/load`).
- La estimación está ajustada con medidas de Muse-Glimmer y Qwen3.8-27B en una tarjeta de 16 GB. Con otros modelos es más gruesa: deja
  512 MiB más de margen y solo avisa.
- Se guarda en `models-export/fichas_modelos.json`, fuera de git.
- **Al responder:** razonamiento (y su nivel en Muse), temperatura, top-p y longitud máxima. Se aplican al guardar, sin recargar, y solo si el
  programa que pregunta no indica los suyos. En Qwen 27B se elige además cuántas palabras adelanta el borrador (esto sí recarga).
- **Caché de contexto de Muse** (`cache_kv`, o `XEIRON_KV_DTYPE` para todos): `bf16`, `int8`, `k8v4`, `int4`, `enr5` y `enr4`. Más pequeña = más
  contexto en la misma memoria. Con el motor 1.1 y una RTX 30 o posterior, en automático usa `enr5` con borrador.
- **Con el servidor apagado** también se pueden ver y cambiar: el panel lee los `.xeiron` sin usar la tarjeta (unos segundos la primera vez).

**Modelo ligero y pesado:** cualquier cliente puede pedir `xeiron-light` o `xeiron-heavy`. El servidor termina la
respuesta en curso, descarga un modelo y carga el otro (~20-35 s). Se eligen en el panel; en automático son el menor y
el mayor que caben, sin contar los de SQNR de pesos inferior a 12 dB. Rutas: `/xeiron/ficha/{modelo}`, `/xeiron/plan/{modelo}` y `/xeiron/roles`.

`scripts-transformer/server/launch_server_auto.bat [modelo]` arranca el servidor con todo en automático.

### Qué hace el agente

- **Herramientas:** `plan`, `list_dir`, `find_files`, `outline`, `search_text`, `read_file`; en modo edición
  `edit_file`, `create_file`, `restore_file`; con permiso, `run_command` (pytest, py_compile, git de lectura, sin GPU). En modo edición, `pytest` ejecuta el código que el propio agente escriba: la carpeta de
  trabajo limita sus herramientas de archivo, pero no es un aislamiento.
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
| `panel` | host, puerto, intervalo, historial y dirección de ComfyUI |

- **Prioridad:** variable de entorno > `config.json` > defecto del código. `null` o `""` = usar el defecto.
- Las rutas relativas cuentan desde la carpeta del proyecto. Reinicia el servidor o el MCP tras editar.
- El MCP, el agente y el panel lo leen al importarse; `launch_server.bat` lo lee al arrancar (necesita `python` en el
  `PATH`; si no, se ignora y valen los defectos del `.bat`).
- Otro fichero: variable `XEIRON_MCP_CONFIG=<ruta>`. Ver lo que valdría cada ajuste y de dónde sale:
  `python mcp_server/ajustes.py --mostrar`.
- La clave de API no va en este fichero (se subiría a git): usa `XEIRON_API_KEY` en el entorno.

## Abrir XEIRON como una aplicación (Windows)

`scripts-transformer/server/create_shortcut.bat` crea el acceso directo **XEIRON** en el escritorio (también desde el panel: Ajustes → Al abrir XEIRON).
Al abrirlo (`python -m mcp_server.app`):

- levanta el panel sin consola y lo enseña en su propia ventana (modo aplicación de Edge o Chrome; sin ellos, en el navegador);
- enciende el servidor en segundo plano, si hay `XEIRON_VRAM_LIBRE_MIN_MB` de memoria libre. Se quita en Ajustes.

Cuando es el conector MCP quien enciende el servidor (Claude, Codex…) se abre igual: sin terminales y con esa misma ventana, que no se repite si ya
está abierta. Para ver la salida del servidor en una terminal, lanza `launch_server.bat` a mano.

Cerrar la ventana no apaga nada. El botón de apagado de la cabecera apaga solo el modelo o cierra XEIRON entero.
Salidas: `logs/xeiron_server_*.txt` y `logs/panel_errores.txt`.

## Panel web

```powershell
python -m mcp_server.panel
```

Se abre en `http://127.0.0.1:8765`. El idioma (español o inglés) se elige arriba a la derecha y se recuerda en ese navegador; la
primera vez se toma el del navegador. Los textos están en `panel_web/idioma.js`: al añadir uno al panel, añade allí su línea.

Además de la monitorización:

| Pestaña | Qué hace |
|---|---|
| Chat | Streaming, imágenes (con la visión activada), ficheros de texto adjuntos, editar y repetir mensajes, plantillas, exportar, historial y vista previa aislada de HTML/SVG |
| Imágenes | Generar con ComfyUI y los flujos de `Plugin_ComfyUI/workflows` (ComfyUI abierto aparte) |
| Monitor | Lo que pasa ahora, en una sola página con bloques que se pliegan: la petición en curso y su contexto; la tarjeta y el equipo (GPU, VRAM, CPU, RAM, disco, red y qué ocupa cada programa); el modelo por dentro, capa a capa; y a qué tokens mira. Los dos últimos salen cerrados porque medir cuesta: solo se piden al abrirlos |
| Modelos | Arrancar, parar y reiniciar el servidor; cargar modelos eligiendo MTP/KV y visión |
| Agentes | Encargar trabajos, ver los pasos en vivo, continuar, cancelar, y ver o deshacer los cambios de cada fichero |
| Orquestadores | Conectar Hermes y OpenClaw al modelo local y a las herramientas MCP, encargarles tareas y ver su actividad |
| Tareas | Preguntar sobre ficheros (ruta o arrastrando) y programar tareas |
| Aprendizaje | Habilidades que el agente propone tras un encargo y búsqueda en chats e informes |
| Ajustes | Ajustes generales por grupos (`config.json`), con validación, copia de seguridad y reinicio del servidor |
| Estadísticas | Lo que ya ha pasado, por periodo y modelo: tokens, caché, velocidades, dispersión, horas de uso, agentes, energía y temperaturas; cada petición desde el arranque; CSV |

- Las órdenes y los datos de `/api/ia/` solo se aceptan desde esta máquina, con `Host` y `Origin` locales.
- **Bajar modelos** lista los `.xeiron` de la cuenta oficial en Hugging Face, dice si caben en la tarjeta (vacía) y los deja en
  `models-export/<repositorio>/`. Se comprueba el SHA-256 antes de darlos por buenos, se puede pausar y continuar, y nunca
  sustituye un fichero que ya exista. La memoria de cada modelo de lenguaje está en `modelos_publicados.json`: al publicar uno
  nuevo, añade su línea (si falta, se estima por el tamaño).
- **Benchmark** mide un modelo siempre en las mismas condiciones, con el contexto lleno contando la salida, en inglés, sin razonamiento
  y a temperatura 0. La prueba rápida llena 32K una vez sin borrador, con borrador, con imagen y con las dos cosas, y escribe 2.048 tokens
  de texto (y 2.048 de JSON con borrador). La completa repite 2 o 3 veces, escribe 8.192 de JSON y añade 64K. Además hace 12 comprobaciones con respuesta conocida (11 si el
  modelo no ve imágenes), que corrige el programa: sirven para saber si el fichero está entero, no para medir lo listo que es. El código
  que escribe el modelo no se ejecuta. Carga el modelo para cada prueba, anota lo que no cabe y al acabar deja lo que hubiera. Cada
  resultado es un JSON en `logs/benchmark/`, con lo que contestó. Textos y preguntas: `benchmark_textos.py`.
- **Benchmark en directo** se abre al lanzar la prueba: lo que escribe el modelo, la etapa y los monitores de la tarjeta.
- **Enviar reporte** manda un resultado a la hoja de Google de `PANEL_BENCHMARK_URL`, solo cuando el usuario lo confirma y tras enseñarle
  todo lo que sale. Vacío = sin envío. La hoja se monta con `benchmark_google/LEEME.md`.
- Los encargos lanzados desde el panel y las tareas programadas viven en el proceso del panel: si lo cierras, paran.
- Las tareas programadas van en solo lectura, sin comandos, y se omiten si el servidor está apagado.
- Una habilidad propuesta queda como borrador y no se usa hasta que la apruebas.
- Estadísticas en `logs/panel/estadisticas.db` (SQLite): nombre, fallo, duración y modelo, nunca el contenido.
  `XEIRON_ESTADISTICAS=off` las desactiva. Las peticiones salen de `logs/servidor/`, que escribe el servidor; las lecturas
  del equipo (una por minuto, 90 días) solo se toman con el panel abierto.
- La temperatura de la CPU se lee de MSI Afterburner si está abierto (o de LibreHardwareMonitor con su servidor web).
- La vista Atención necesita `XEIRON_MONITOR_ATENCION: true` y reiniciar el servidor. Solo calcula mientras la miras, y en
  automático gasta un 10 % del tiempo de generación; capturar cada 4 tokens la deja en un tercio.
- «Conectar a XEIRON» guarda una copia de la configuración del orquestador y no cambia su modelo por defecto salvo que
  lo marques. Hermes pide al menos 64.000 tokens de contexto.
- «Deshacer este cambio» devuelve el fichero a como estaba antes del encargo y guarda lo que había en `deshecho/`.
- Se guardan en `logs/panel/` (chats, subidas, programadas, copias de `config.json`) y `memoria/habilidades/`.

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

## Configuración para Codex (app de escritorio y CLI, Windows)

La app y la CLI comparten `%USERPROFILE%\.codex\config.toml`.

Prompts para que Codex lo recuerde y para probarlo: [`codex_prompts.md`](codex_prompts.md).

**Instalación rápida:** doble clic en [`instalar_codex.bat`](instalar_codex.bat). Detecta la carpeta del proyecto, añade el
bloque y guarda copia del `config.toml` anterior. Después reinicia Codex. A mano:

1. Pega al final de ese fichero el bloque de [`codex.ejemplo.toml`](codex.ejemplo.toml), con tu carpeta en lugar de
   `C:/ruta/a/xeiron`.
2. Cierra Codex del todo (también el icono de la bandeja) y vuelve a abrirlo.
3. Compruébalo con `codex mcp list` y pide en un hilo: «lista los modelos de xeiron».

Así Codex sigue usando su modelo y **delega** en el local con las herramientas `xeiron_*`. Para que lo haga sin
pedírselo, añade a tu `AGENTS.md`: «Para resumir o extraer datos de ficheros largos usa `xeiron_tarea` pasando rutas».

**Usar el modelo local como modelo principal de Codex todavía no se puede:** las versiones actuales de Codex solo
hablan la API Responses (`/v1/responses`) y el servidor XEIRON ofrece `/v1/chat/completions`.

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
