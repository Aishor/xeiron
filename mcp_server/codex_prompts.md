# Codex: recordar el modelo local y probarlo

Antes: ejecuta `instalar_codex.bat`, cierra Codex del todo y ábrelo de nuevo.

## 1. Prompt para que Codex lo recuerde (pégalo una sola vez)

```text
Añade al final de mi fichero AGENTS.md global (el de la carpeta .codex de mi usuario) la sección de abajo, sin
cambiar ni borrar nada de lo que ya tiene. Si ya existe una sección con ese título, actualízala en lugar de
duplicarla. Enséñame el resultado.

## Modelo local XEIRON (MCP xeiron)
- Para resumir documentos o logs de más de ~200 líneas, extraer o clasificar datos de varios ficheros y hacer
  borradores, usa xeiron_tarea pasando rutas absolutas. No leas antes los ficheros que vas a delegar.
- Para encargos de código pequeños y bien definidos, usa xeiron_agente_lanzar con carpeta absoluta y lo más
  pequeña posible; modo edición solo si hace falta. Revisa siempre el diff y ejecuta tú las pruebas.
- No delegues diagnóstico difícil, diseño ni ficheros con credenciales.
- Di que el resultado viene del modelo local y comprueba contra la fuente las cifras y nombres que uses.
- Si una herramienta devuelve error, dilo; no hagas la tarea en silencio.
```

## 2. Pruebas (un hilo nuevo, de una en una)

| Prompt | Qué debe pasar |
|---|---|
| `Lista los modelos de xeiron y dime cuáles traen visión.` | Llama a `xeiron_list_models`. Necesita el servidor encendido |
| `Carga Qwen3.8-27B-A3-G16 y dime qué variante, visión y contexto quedan.` | `xeiron_load_model`; arranca el servidor si hace falta (~1 min) |
| `Resume con el modelo local el fichero <ruta absoluta de un README largo> en 5 puntos.` | `xeiron_tarea` sin leer antes el fichero; el pie dice «Modelo local» |
| `Carga el modelo con visión a demanda y describe la imagen <ruta absoluta>.` | `xeiron_load_model(vision="demanda")` y `xeiron_chat(imagenes=[...])` |
| En un hilo nuevo: `Resume <ruta absoluta de un log largo>.` | Delega sin que se lo pidas: la memoria funciona |
