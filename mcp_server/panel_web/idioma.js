// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
// Licencia comercial: xeiron.forge@gmail.com

// Panel XEIRON — idioma (español / inglés). Se carga en <head>, antes que nada.
// El panel se escribe en español; aquí se traduce lo que llega a la página, también lo que manda el servidor.
// Texto nuevo en el panel = una línea nueva en TEXTOS («español|inglés»; {} vale por cualquier cosa y {n} por un número).
"use strict";
const IDIOMA = (() => {
const TEXTOS = `
Claro / oscuro|Light / dark
fijado en el .bat|set in the .bat
guardado|saved
Usar|Use
Vigilar|Monitor
Medir|Measure
Sistema|System
Resumen|Overview
Rendimiento por petición|Per-request performance
Agentes|Agents
Clave del fichero: {}|Key in the file: {}
Clave oficial de XEIRON: {}|Official XEIRON key: {}
La firma se comprueba al bajarlo|The signature is checked after download
✔ Verificado: oficial|✔ Verified: official
Firma oficial|Official signature
Firmado por otra clave|Signed with another key
Sin firmar|Unsigned
Firma no válida o fichero alterado|Invalid signature or altered file
Sin comprobar|Not checked
Firma oficial de XEIRON válida sobre el índice del fichero.|Valid official XEIRON signature over the file index.
Datos del modelo comprobados por SHA-256 en este equipo; desde entonces el fichero no ha cambiado de tamaño ni de fecha.|Model data checked by SHA-256 on this computer; since then the file size and date have not changed.
Los datos del modelo (los pesos) todavía no se han releído en este equipo: no se puede asegurar que estén intactos.|The model data (the weights) has not been re-read on this computer yet: there is no guarantee it is intact.
La firma es válida, pero no es de la clave oficial de XEIRON.|The signature is valid, but it is not from the official XEIRON key.
No es un modelo oficial: úsalo solo si te fías de quien te lo ha dado.|This is not an official model: use it only if you trust whoever gave it to you.
El fichero no lleva firma: no se puede saber quién lo ha hecho ni si es el que publicó XEIRON.|The file is not signed: there is no way to know who made it or whether it is the one XEIRON published.
El índice del fichero no coincide con su SHA-256: se ha modificado.|The file index does not match its SHA-256: it has been modified.
El tamaño del fichero no es el que declara su índice: está incompleto o se ha modificado.|The file size is not the one its index declares: it is incomplete or has been modified.
La firma no corresponde a este fichero.|The signature does not belong to this file.
No lo uses: bájalo otra vez de la fuente oficial.|Do not use it: download it again from the official source.
El fichero va firmado, pero a este Python le falta el paquete «cryptography» para comprobar la firma.|The file is signed, but this Python lacks the “cryptography” package to check the signature.
No se ha podido comprobar la firma de este fichero.|The signature of this file could not be checked.
El fichero no está en este equipo.|The file is not on this computer.
No se ha podido leer la cabecera del fichero ({}).|The file header could not be read ({}).
Reinicia el servidor para que compruebe la firma de este modelo.|Restart the server so it can check this model's signature.
Ese modelo no está en el disco de este equipo, así que no se puede comprobar.|That model is not on this computer's disk, so it cannot be checked.
El fichero que hay ahora en el disco no es el que se usó aquí.|The file now on disk is not the one used here.
Modelos|Models
Registros|Logs
Tareas|Tasks
Imágenes|Images
Equipo|Hardware
Motor|Engine
Atención|Attention
Orquestadores|Orchestrators
Aprendizaje|Learning
Estadísticas|Statistics
Ajustes|Settings
Servidor|Server
Conectando…|Connecting…
Modelo|Model
Generación|Generation
media de las {n} últimas|average of the last {n}
Medias de las últimas peticiones de este modelo|Averages over this model's latest requests
Caché K/V {}|K/V cache {}
Formato en que se guarda el contexto. bf16 es sin comprimir; los demás ocupan menos memoria.|Format used to store the context. bf16 is uncompressed; the others take less memory.
Borrador DFlash-2|DFlash-2 draft model
Borrador MTP|MTP draft model
Propone varios tokens de golpe y el modelo los comprueba: responde más rápido.|Proposes several tokens at once and the model checks them: faster answers.
Árbol de candidatos|Candidate tree
Sin árbol|No candidate tree
El borrador propone varios caminos a la vez en lugar de uno solo.|The draft model proposes several paths at once instead of just one.
Copia de texto|Text copying
Sin copia de texto|No text copying
Si la respuesta repite algo que ya está en la conversación, lo copia en bloque.|If the answer repeats something already in the conversation, it is copied in one go.
Visión fija|Vision always loaded
Visión a demanda|Vision on demand
Sin visión|No vision
A demanda: solo ocupa la tarjeta mientras lee una imagen. Fija: está siempre cargada.|On demand: it only takes up the card while reading an image. Always loaded: it stays there.
Razona|Thinking
Sin razonamiento|No thinking
Lo que hace si el programa que pregunta no dice nada.|What it does when the client does not say.
Reutiliza el prompt|Prompt reuse
Sin reutilizar el prompt|No prompt reuse
No vuelve a leer la parte de la conversación que ya había leído.|It does not reread the part of the conversation it has already read.
Chats en RAM|Chats in RAM
Sin chats en RAM|No chats in RAM
Guarda otras conversaciones en la RAM para volver a ellas sin releerlas.|Keeps other conversations in RAM so it can return to them without rereading.
Lectura INT8|INT8 reading
Lectura bf16|bf16 reading
Modo de cálculo al leer el prompt. INT8 es más rápido.|Compute mode used to read the prompt. INT8 is faster.
Tensor cores|Tensor cores
Sin tensor cores|No tensor cores
Usa los tensor cores de la tarjeta al comprobar el borrador.|Uses the card's tensor cores when checking the draft.
ahora mismo|right now
esperando el primer token|waiting for the first token
Primer token|First token
Tokens desde el arranque|Tokens since startup
Caché de prefijo|Prefix cache
Especulación MTP|MTP speculation
En espera|Queued
Petición en curso|Current request
Sin inferencia activa|No active inference
Memoria y uso de GPU (%)|GPU memory and usage (%)
Utilización|Utilization
Generación en vivo (tokens/s)|Live generation (tokens/s)
Potencia (W)|Power (W)
Temperatura (°C)|Temperature (°C)
Velocidad de prefill (tokens/s)|Prefill speed (tokens/s)
Velocidad de generación (tokens/s)|Generation speed (tokens/s)
Tiempo hasta el primer token (s)|Time to first token (s)
Tokens del prompt|Prompt tokens
Reutilizados|Reused
Procesados|Processed
Tokens generados|Generated tokens
VRAM pico al generar (GiB)|Peak VRAM while generating (GiB)
Peticiones|Requests
las más recientes primero|most recent first
Buscar modelo o fin|Search model or finish
Todas|All
Terminadas con fallo o cortadas|Ended with failure or cut short
Ninguna petición coincide.|No request matches.
Trabajos del agente|Agent jobs
pulsa una fila para ver el informe|click a row to see the report
Informe|Report
Elige un trabajo.|Choose a job.
Memoria del agente|Agent memory
Modelos .xeiron|.xeiron models
Actualizar|Refresh
Cerrar|Close
Ver registro|View log
Reintentar|Retry
Perfil|Profile
Al cambiarlo se quitan los ajustes a mano|Changing it clears the manual settings
Guardar|Save
Guardar y cargar|Save and load
Guardar y recargar|Save and reload
Guardar como perfil|Save as profile
Borrar este perfil|Delete this profile
Nombre del perfil|Profile name
Nombre del perfil nuevo|New profile name
Modelo ligero y modelo pesado|Light model and heavy model
Pide el modelo «xeiron-light» o «xeiron-heavy» desde cualquier programa y el servidor cambia solo al que toque.|Request the model “xeiron-light” or “xeiron-heavy” from any program and the server switches to the right one by itself.
Ligero|Light
Borradores y mucho contexto|Drafts and long context
Pesado|Heavy
Revisar y afinar|Reviewing and refining
Logs recientes (/logs)|Recent logs (/logs)
Filtrar líneas|Filter lines
Ajustar líneas|Wrap lines
Ninguna línea coincide.|No line matches.
Salidas recientes (/outputs)|Recent outputs (/outputs)
Eventos del panel|Panel events
cargas y descargas|loads and unloads
Historial en memoria hasta reiniciar. Nada sale de esta máquina sin que tú lo envíes.|History is kept in memory until restart. Nothing leaves this machine unless you send it.
Recogiendo datos…|Collecting data…
Este equipo no da esta lectura.|This computer does not provide this reading.
hace {}|{} ago
ahora|now
días|days
antiguas|older
recientes →|newer →
Sin peticiones todavía.|No requests yet.
Apagado|Off
Apagada|Off
Encendido|On
Encendida|On
apagado|off
apagada|off
encendido|on
Leyendo prompt|Reading prompt
Generando|Generating
generando|generating
Listo|Ready
Sin modelo|No model
El servidor no responde: solo se muestran los datos de la GPU.|The server is not responding: only GPU data is shown.
contexto {}|context {}
cargado|loaded
disponible|available
ninguno cargado|none loaded
ventilador {}|fan {}
de {n}|of {n}
petición en curso|current request
generados|generated
generados {}|generated {}
de prompt|prompt
petición|request
peticiones|requests
% reutilizado|% reused
solo con kv4|only with kv4
tok/ciclo|tok/cycle
borradores aceptados|drafts accepted
sin datos|no data
reinicia el servidor para verlo|restart the server to see it
peticiones esperando turno|requests waiting
nadie esperando|nobody waiting
Prompt {} tokens ({} reutilizados)|Prompt {} tokens ({} reused)
Prompt {} ({} reutilizados)|Prompt {} ({} reused)
contexto usado {}|context used {}
Contexto disponible: {} tokens|Available context: {} tokens
Potencia|Power
Temperatura|Temperature
Hora|Time
Acción|Action
Estado|Status
Sin eventos todavía.|No events yet.
En vivo|Live
Desconectado|Disconnected
reintentando|retrying
Prefill (tok/s)|Prefill (tok/s)
Generación (tok/s)|Generation (tok/s)
Primer token (s)|First token (s)
Generados|Generated
VRAM pico (GiB)|Peak VRAM (GiB)
Reutil.|Reused
1er token|1st token
Fin|Finish
Inicio|Home
Empezó|Started
Paso|Step
Modo|Mode
Tarea|Task
El agente todavía no ha hecho ningún trabajo.|The agent has not done any work yet.
La memoria del agente está desactivada (XEIRON_AGENTE_MEMORIA=off).|Agent memory is disabled (XEIRON_AGENTE_MEMORIA=off).
índice {} de {} caracteres|index {} of {} characters
Nombre|Name
Tipo|Type
Fecha|Date
Descripción|Description
Olvidar|Forget
El agente todavía no ha guardado nada.|The agent has not saved anything yet.
¿Borrar el recuerdo "{}"? No se puede deshacer.|Delete the memory "{}"? This cannot be undone.
Informe {}|Report {}
Tamaño|Size
Descargar|Unload
Cargar|Load
Cargar y chatear|Load and chat
Con los ajustes de su ficha|With the settings on its card
No hay modelos .xeiron disponibles.|No .xeiron models available.
Cargando…|Loading…
¿Cargarlo igualmente? Puede fallar o ir muy lento.|Load it anyway? It may fail or run very slowly.
Automático|Automatic
automático|automatic
Automático ({})|Automatic ({})
ninguno cabe|none fits
Contexto|Context
Tokens que caben entre lo que envías y la respuesta|Tokens available for what you send plus the reply
Visión|Vision
Para enviar imágenes|For sending images
Solo al usarla|Only when used
Siempre en la tarjeta|Always on the card
Borrador|Draft model
Acelera la respuesta a cambio de memoria|Speeds up replies at the cost of memory
Caché de contexto a 4 bits|4-bit context cache
Cuatro veces más contexto en la misma memoria|Four times more context in the same memory
Razonamiento|Reasoning
Piensa antes de responder: más lento|Thinks before replying: slower
Rápido|Fast
Contexto largo|Long context
Calidad|Quality
Cabe|Fits
No cabe|Does not fit
solo al usarla|only when used
residente|always loaded
demanda|on demand
Se cargaría con {} de contexto, visión {} y borrador {}.|It would load with {} of context, vision {} and draft model {}.
Unos {} GB de {} GB utilizables ahora mismo (estimación).|About {} GB of {} GB usable right now (estimate).
Unos {} GB (estimación).|About {} GB (estimate).
Ajustes de {}|Settings for {}
Según el perfil ({})|From the profile ({})
Según los ajustes generales ({})|From the general settings ({})
Cargado ahora: {}, visión {}, {}, {} GB en uso.|Loaded now: {}, vision {}, {}, {} GB in use.
Hay cambios sin aplicar.|There are changes not applied yet.
Escribe un nombre para el perfil.|Enter a name for the profile.
Fichero|File
Sin logs.|No logs.
Sin salidas.|No outputs.
＋ Chat nuevo|＋ New chat
Pensar antes de responder|Think before replying
Máx. tokens|Max tokens
Plantillas|Templates
Plantillas…|Templates…
Guardar lo escrito…|Save current text…
Borrar una…|Delete one…
Exportar|Export
Compactar|Compact
La conversación es demasiado corta para compactarla (menos de 6 mensajes).|The conversation is too short to compact (fewer than 6 messages).
Se resumirá la conversación y se abrirá un chat nuevo con el resumen. El original se conserva. ¿Seguir?|The conversation will be summarized and a new chat will open with the summary. The original is kept. Continue?
Compactación cancelada.|Compaction cancelled.
No se ha podido compactar la conversación.|The conversation could not be compacted.
Instrucciones de sistema|System instructions
Opcional|Optional
Escribe o arrastra aquí imágenes y ficheros de texto. Intro envía, Mayús+Intro salta de línea.|Type, or drop images and text files here. Enter sends, Shift+Enter adds a new line.
Parar|Stop
Enviar|Send
En cola|Queued
Quitar|Remove
Con adjuntos no se puede encolar: espera a que termine la respuesta.|With attachments it cannot be queued: wait for the reply to finish.
Tú|You
imagen adjunta|attached image
Vista previa|Preview
Copiar|Copy
Editar|Edit
Repetir|Retry
Habla con el modelo cargado. Las conversaciones se guardan en esta máquina.|Talk to the loaded model. Conversations are saved on this machine.
Se quitan los mensajes que vienen después. ¿Seguir?|The messages after this one will be removed. Continue?
Borrar|Delete
Sin conversaciones.|No conversations.
¿Borrar esta conversación? No se puede deshacer.|Delete this conversation? This cannot be undone.
{}: más de 1 MB. Usa la vista Tareas con su ruta.|{}: over 1 MB. Use the Tasks view with its path.
{} no es un fichero de texto.|{} is not a text file.
No se puede adjuntar {} (solo imágenes de hasta 32 MB, máximo 32).|Cannot attach {} (images only, up to 32 MB each, 32 at most).
No hay ningún modelo cargado: ve a Modelos y carga uno.|No model is loaded: go to Models and load one.
Pensando…|Thinking…
primer token {}|first token {}
empieza a los {} s|starts after {} s
cortado por máx. tokens|cut off by max tokens
Pregunta|Question
Respuesta|Answer
Escribe antes el texto de la plantilla.|Write the template text first.
Nombre de la plantilla|Template name
Nombre de la plantilla que quieres borrar|Name of the template to delete
Arrancar|Start
Reiniciar|Restart
Arrancando…|Starting…
En marcha|Running
¿Parar el servidor XEIRON? Se corta lo que esté generando.|Stop the XEIRON server? Anything it is generating will be cut off.
¿Reiniciar el servidor XEIRON?|Restart the XEIRON server?
Encargar un trabajo al agente|Give the agent a job
los encargos del panel se paran si cierras el panel|jobs started here stop if you close the panel
Qué debe conseguir y cómo se sabe que está hecho|What it must achieve and how to tell it is done
Carpeta absoluta (cuanto más pequeña, mejor)|Absolute folder (the smaller, the better)
Solo lectura|Read only
Puede editar|Can edit
Puede ejecutar pruebas y git de lectura|Can run tests and read-only git
Pasos|Steps
Habilidades:|Skills:
Habilidades|Skills
Elegir las que encajen|Pick the ones that fit
Proponer una habilidad al terminar|Propose a skill when finished
Lanzar|Launch
Pulsa un trabajo|Click a job
Cancelar|Cancel
Para medir varios seguidos, márcalos con Ctrl o Mayús.|To measure several in a row, select them with Ctrl or Shift.
Reanudar lote|Resume batch
Descartar lote|Discard batch
Lote a medias: modelos sin medir|Unfinished batch: models not measured
¿Descartar el lote a medias? Lo ya medido se conserva.|Discard the unfinished batch? What was already measured is kept.
Crear informe|Create report
Descargar el informe|Download the report
todavía no hay pruebas de esta versión con las que hacer el informe|there are no results from this version of the test to build a report from yet
no hay ningún lote a medias|there is no unfinished batch
Guardar como habilidad|Save as skill
Instrucción para continuar el trabajo elegido|Instruction to continue the chosen job
Continuar|Continue
Cambios en los ficheros|File changes
ficheros|files
este trabajo no cambió ningún fichero|this job did not change any file
nuevo|new
Deshacer este cambio|Undo this change
Está igual que antes del encargo.|Same as before the job.
¿Dejar {} como estaba antes del encargo? También se pierden los cambios que hayas hecho tú después (se guarda una copia).|Restore {} to how it was before the job? Any changes you made afterwards are lost too (a copy is kept).
Deshecho. Copia de lo que había: {}|Undone. Copy of the previous content: {}
Deshecho.|Undone.
Qué|What
Detalle|Detail
falló|failed
Sin pasos.|No steps.
ninguna todavía|none yet
El agente podrá modificar archivos de esa carpeta. ¿Lanzar?|The agent will be able to modify files in that folder. Launch?
Borrador «{}» creado: revísalo y apruébalo en Aprendizaje.|Draft “{}” created: review and approve it in Learning.
Tarea sobre ficheros|Task on files
el modelo los lee y responde|the model reads them and replies
Qué hacer: resumir, extraer, comparar, redactar…|What to do: summarize, extract, compare, write…
Rutas absolutas, una por línea. O arrastra ficheros de texto aquí.|Absolute paths, one per line. Or drop text files here.
Pensar (más lento)|Think (slower)
Ejecutar|Run
Sin resultado todavía.|No result yet.
Trabajando…|Working…
Tareas programadas|Scheduled tasks
solo lectura|read only
solo si el servidor está encendido|only if the server is on
con el panel abierto|with the panel open
Agente|Agent
A las|At
o cada|or every
a las {}|at {}
cada {}|every {}
Instrucción|Instruction
Agente: carpeta absoluta · Tarea: rutas separadas por ;|Agent: absolute folder · Task: paths separated by ;
Programar|Schedule
{}: más de 1 MB; pon su ruta en lugar de arrastrarlo.|{}: over 1 MB; enter its path instead of dropping it.
Cuándo|When
Último resultado|Last result
Pausar|Pause
Activar|Enable
No hay tareas programadas.|No scheduled tasks.
¿Borrar la tarea programada?|Delete the scheduled task?
Buscar en lo ya hecho|Search past work
chats, encargos del agente y habilidades|chats, agent jobs and skills
Al menos 3 caracteres|At least 3 characters
Buscar|Search
un borrador no se usa hasta que lo apruebas|a draft is not used until you approve it
Cuándo usarla, pasos y errores a evitar|When to use it, steps and mistakes to avoid
Guardar y aprobar|Save and approve
borrador|draft
aprobada|approved
Todavía no hay habilidades. Termina un encargo y pulsa «Guardar como habilidad».|No skills yet. Finish a job and click “Save as skill”.
¿Borrar esta habilidad?|Delete this skill?
Título|Title
Extracto|Excerpt
Nada encontrado.|Nothing found.
Guardar cambios|Save changes
(defecto)|(default)
Los lee launch_server.bat. Para abrirlo a la red: XEIRON_HOST 0.0.0.0 Y definir XEIRON_API_KEY.|Read by launch_server.bat. To open it to the network: XEIRON_HOST 0.0.0.0 AND set XEIRON_API_KEY.
servidor|server
agente|agent
Sin datos.|No data.
Libre|Free
Hacen falta al menos 3 puntos.|At least 3 points are needed.
primera capa|first layer
última capa|last layer
Temperatura CPU|CPU temperature
Disco|Disk
Red|Network
VRAM de la GPU 0: qué hay en cada zona|GPU 0 VRAM: what is in each zone
VRAM de la GPU 1|GPU 1 VRAM
RAM: qué hay en cada zona|RAM: what is in each zone
Carga de cada núcleo (%)|Load per core (%)
CPU y RAM (%)|CPU and RAM (%)
Temperaturas (°C)|Temperatures (°C)
Consumo de las GPU (W)|GPU power draw (W)
Uso de las GPU (%)|GPU usage (%)
Disco (MB/s)|Disk (MB/s)
Lee|Read
Escribe|Write
PCIe de la GPU 0 (MB/s)|GPU 0 PCIe (MB/s)
Recibe|Receive
Envía|Send
Memoria por programa|Memory by program
Discos|Disks
hilos|threads
leída de {}|read from {}
abre MSI Afterburner para verla|open MSI Afterburner to see it
en disco: {}|on disk: {}
no hay|none
MB/s recibe|MB/s receive
envía {}|send {}
lee|read
escribe {}|write {}
baja|down
sube {}|up {}
Hilo {}: {}|Thread {}: {}
Programa|Program
Procesos|Processes
Leyendo los procesos…|Reading processes…
Unidad|Drive
Usado|Used
Servidor XEIRON|XEIRON server
Conector MCP|MCP connector
Conector Basalt|Basalt connector
Trabajo de XEIRON|XEIRON job
Otros|Others
otros|others
Pesos|Weights
Grafos y cálculo|Graphs and compute
Reserva de PyTorch|PyTorch reserve
Controlador CUDA|CUDA driver
Otros programas|Other programs
Servidor: embeddings|Server: embeddings
Servidor: caché de prefijo|Server: prefix cache
Servidor: resto|Server: rest
Otros programas y sistema|Other programs and system
El servidor está apagado.|The server is off.
Contexto ocupado|Context in use
Trozos del contexto|Context chunks
Reutilizado|Reused
Leído|Read
Generado|Generated
Memoria por sección|Memory by section
KV-cache por capa (MiB)|KV cache per layer (MiB)
KV-cache|KV cache
Ocupado|In use
Reservado y libre|Reserved and free
Tiempo de cada trozo del prefill (ms)|Time per prefill chunk (ms)
El último trozo no se mide hasta que sale el primer token.|The last chunk is not measured until the first token comes out.
Tiempo de cada capa en el prefill (ms)|Time per layer in prefill (ms)
Se mide con esta vista abierta mientras se lee un prompt.|Measured while a prompt is being read with this view open.
Pesos de cada capa (MiB)|Weights per layer (MiB)
Normas|Norms
Bits por peso de cada capa|Bits per weight of each layer
Capas|Layers
Capa|Layer
capas|layers
No hay ningún modelo cargado.|No model is loaded.
más {} en RAM|plus {} in RAM
todo en VRAM|all in VRAM
{} con datos|{} with data
trozos de hasta {}|chunks of up to {}
sin prompt todavía|no prompt yet
{} (en RAM)|{} (in RAM)
Capa {}|Layer {}
ventana|sliding window
lineal|linear
Sin KV-cache.|No KV cache.
Tokens {} a {}: {} % ocupado|Tokens {} to {}: {} % in use
Tokens {} a {}|Tokens {} to {}
Tokens {}|Tokens {}
Los prompts de un solo trozo no dan tiempos por trozo.|Single-chunk prompts give no per-chunk times.
principio del prompt|start of the prompt
final|end
Manda un prompt con esta vista abierta.|Send a prompt with this view open.
KV formato|KV format
KV reservado|KV reserved
KV ocupado|KV in use
fijo|fixed
Sin capas.|No layers.
Cada casilla son {} tokens.|Each square is {} tokens.
en curso|in progress
última petición|last request
Ver|View
todas las capas|all layers
capa {}, por cabezas|layer {}, by head
capa {}|layer {}
Capturar|Capture
cada token|every token
Congelar|Freeze
Seguir en vivo|Resume live
Guardar imagen|Save image
Guardar datos|Save data
Momento|Moment
Cada columna es un tramo del contexto, del principio (izquierda) al token actual (derecha). Más intenso, más atención. En automático la captura frena la generación un 10 % aproximadamente; las demás opciones, bastante más.|Each column is a stretch of the context, from the beginning (left) to the current token (right). The stronger the color, the more attention. In automatic mode, capturing slows generation by about 10 %; the other options, considerably more.
A qué tokens mira más|Tokens it looks at most
Dispersión de la atención (bits de entropía)|Attention spread (bits of entropy)
Baja: mira a pocos tokens. Alta: reparte la atención.|Low: it looks at few tokens. High: attention is spread out.
Entropía media a lo largo de la respuesta|Average entropy along the reply
Entropía|Entropy
Para ver la atención, activa XEIRON_MONITOR_ATENCION en Ajustes y reinicia el servidor.|To see attention, enable XEIRON_MONITOR_ATENCION in Settings and restart the server.
Error: {}|Error: {}
momentos|moments
{} ms por captura|{} ms per capture
esperando a que el modelo genere|waiting for the model to generate
Deja esta vista abierta y pide algo al modelo desde el chat.|Leave this view open and ask the model something from the chat.
Token {} de la respuesta:|Token {} of the reply:
posición {}|position {}
media de las cabezas de cada capa|average over the heads of each layer
inicio|start
respuesta desde el {}|reply from {}
{} (respuesta)|{} (reply)
Posición|Position
lunes, {}|Monday, {}
martes, {}|Tuesday, {}
miércoles, {}|Wednesday, {}
jueves, {}|Thursday, {}
viernes, {}|Friday, {}
sábado, {}|Saturday, {}
domingo, {}|Sunday, {}
lunes|Monday
martes|Tuesday
miércoles|Wednesday
jueves|Thursday
viernes|Friday
sábado|Saturday
domingo|Sunday
completas|completed
cortadas por longitud|cut off by length
canceladas|cancelled
con error|with an error
Periodo|Period
Último día|Last day
Todo|All
todos|all
Precio kWh|Price per kWh
Usos|Usage
Tokens de entrada|Input tokens
Reutilizado de la caché|Reused from cache
Lectura ahorrada|Reading time saved
Tiempo de trabajo|Working time
Velocidad|Speed
Electricidad de las GPU|GPU electricity
Tokens de entrada por día|Input tokens per day
Leídos|Read
Tokens generados por día|Generated tokens per day
Peticiones por día|Requests per day
Horas de trabajo por día|Working hours per day
Matriz de dispersión|Scatter matrix
Datos|Data
equipo en vivo|live hardware
Cada punto es una petición o una lectura; el punto grande con borde es el último. En la diagonal, cómo se reparte cada medida.|Each dot is a request or a reading; the large outlined dot is the latest. The diagonal shows how each measurement is distributed.
Cuándo se usa (peticiones por hora)|When it is used (requests per hour)
Velocidad de generación (peticiones por tramo de tok/s)|Generation speed (requests per tok/s range)
Primer token (peticiones por tramo de segundos)|First token (requests per range of seconds)
Cómo acaban las peticiones|How requests end
velocidades: mediana|speeds: median
Trabajo de los agentes|Agent work
Pasos por encargo|Steps per job
Tokens por encargo|Tokens per job
Entrada|Input
Salida|Output
Herramientas del agente|Agent tools
Herramientas MCP y órdenes del panel|MCP tools and panel commands
Equipo a lo largo del periodo|Hardware over the period
Temperaturas máximas (°C)|Maximum temperatures (°C)
Uso (%)|Usage (%)
Memoria (GiB)|Memory (GiB)
servidas|served
% que antes|% vs. before
por petición|per request
tokens sin releer|tokens not re-read
estimado, por la caché de prefijo|estimated, from the prefix cache
leyendo y generando|reading and generating
mediana|median
del {} al {} en 8 de cada 10|{} to {} in 8 out of 10
9 de cada 10 en menos de {}|9 out of 10 in under {}
medida con el panel abierto|measured with the panel open
se mide desde ahora, con el panel abierto|measured from now on, with the panel open
Horas|Hours
De {} a {}|{} to {}
Final|Ending
Parte|Share
Sin peticiones en este periodo.|No requests in this period.
Tiempo|Time
Lectura|Reading
Desde|From
Veces|Times
Fallos|Failures
Tiempo medio|Average time
Último uso|Last used
Nada registrado en este periodo.|Nothing recorded in this period.
minutos medidos|minutes measured
se guarda una lectura por minuto con el panel abierto|one reading per minute is saved while the panel is open
Sin encargos en este periodo.|No jobs in this period.
Herramienta|Tool
Uso GPU 0 (%)|GPU 0 usage (%)
Consumo (W)|Power draw (W)
Temp. GPU (°C)|GPU temp. (°C)
Entrada (tokens)|Input (tokens)
Encargar una tarea|Give it a task
la hace el orquestador con sus herramientas y permisos, usando el modelo local|the orchestrator does it with its own tools and permissions, using the local model
Qué debe hacer|What it must do
Carpeta de trabajo absoluta (opcional)|Absolute working folder (optional)
Encargar|Assign
Conectar cualquier otro|Connect any other
copia y pega en su configuración|copy and paste into its configuration
en marcha|running
parado|stopped
no instalado|not installed
Cuando lo instales aparecerá aquí.|It will show up here once you install it.
usa el modelo local|uses the local model
sin el modelo local|without the local model
herramientas XEIRON|XEIRON tools
sin herramientas XEIRON|no XEIRON tools
sesiones|sessions
mensajes|messages
agentes trabajando|agents working
Llamadas|Calls
Usarlo por defecto|Use it by default
Conectar a XEIRON|Connect to XEIRON
Con|With
Modelo (cualquier cliente compatible con OpenAI)|Model (any OpenAI-compatible client)
Herramientas (cualquier cliente MCP)|Tools (any MCP client)
Sin salida todavía.|No output yet.
Carga antes un modelo: se conecta con el que esté cargado.|Load a model first: it connects using the loaded one.
Se añadirá {} y las herramientas XEIRON a la configuración de {}, y será su modelo por defecto.|{} and the XEIRON tools will be added to the {} configuration, and it will be its default model.
Se añadirá {} y las herramientas XEIRON a la configuración de {}.|{} and the XEIRON tools will be added to the {} configuration.
Se guarda una copia antes.|A copy is saved first.
¿Seguir?|Continue?
Copia: {}|Copy: {}
Generar una imagen|Generate an image
Describe la imagen (mejor en inglés)|Describe the image (English works best)
Qué evitar (solo en modelos con CFG)|What to avoid (only for models with CFG)
Ancho|Width
Alto|Height
Semilla|Seed
al azar|random
Generar|Generate
ComfyUI y el servidor XEIRON comparten la GPU: descarga antes el modelo de texto.|ComfyUI and the XEIRON server share the GPU: unload the text model first.
generando…|generating…
ComfyUI listo|ComfyUI ready
en espera|queued
en_curso|in progress
terminado|finished
bloqueado|blocked
cancelado|cancelled
inacabado|unfinished
error ({})|error ({})
lectura|read only
edicion|edit
convencion|convention
proyecto|project
referencia|reference
tarea|task
habilidad|skill
carpeta|folder
cargar|load
descargar|unload
panel: {}|panel: {}
arrancar servidor|start server
parar servidor|stop server
guardar ajustes|save settings
guardar habilidad|save skill
proponer habilidad|propose skill
programar tarea|schedule task
deshacer cambio del agente|undo agent change
conectar orquestador|connect orchestrator
encargo a orquestador|orchestrator job
generar imagen|generate image
cargar modelo|load model
descargar modelo|unload model
servidor parado (PID {})|server stopped (PID {})
no se pudo leer {}|could not read {}
{}: ajuste desconocido|{}: unknown setting
{} solo se cambia editando el fichero|{} can only be changed by editing the file
{}: contiene caracteres no permitidos|{}: contains characters that are not allowed
{}: uno de {}|{}: one of {}
{}: desde el panel solo direcciones locales|{}: only local addresses can be set from the panel
{}: true o false|{}: true or false
{}: entre {} y {}|{}: between {} and {}
{}: número no válido|{}: invalid number
{}: no se puede editar con seguridad; cámbialo a mano|{}: cannot be edited safely; change it by hand
no están en config.json: {}|not in config.json: {}
ruta fuera de la carpeta: {}|path outside the folder: {}
error: {}|error: {}
el servidor no responde ({}); arráncalo desde Modelos|the server is not responding ({}); start it from Models
identificador no válido|invalid identifier
faltan los mensajes|messages are missing
no hay ningún modelo cargado|no model is loaded
mensajes no válidos|invalid messages
no existe ese chat|that chat does not exist
solo se puede parar un servidor local en Windows|only a local server on Windows can be stopped
en ese puerto escucha otro programa: no lo toco|another program is listening on that port: leaving it alone
el servidor ya estaba apagado|the server was already off
no hay cambios|no changes
la habilidad necesita un nombre|the skill needs a name
la habilidad está vacía|the skill is empty
ese encargo aún no tiene informe|that job has no report yet
el servidor está apagado|the server is off
faltan la tarea y la carpeta|the task and the folder are missing
la carpeta debe ser absoluta y existir|the folder must be absolute and exist
falta el mensaje|the message is missing
falta la instrucción|the instruction is missing
añade algún fichero o ruta|add a file or path
no existe ese encargo|that job does not exist
el agente no tocó ese fichero|the agent did not touch that file
el encargo sigue en marcha: cancélalo antes|the job is still running: cancel it first
falta el original guardado|the saved original is missing
faltan el nombre o el tipo|the name or the type is missing
escribe al menos 3 caracteres|type at least 3 characters
tipo: agente o tarea|type: agent or task
faltan nombre, instrucción o carpeta/ficheros|name, instruction or folder/files missing
hora en formato HH:MM|time in HH:MM format
indica una hora o un intervalo de 5 minutos o más|enter a time or an interval of 5 minutes or more
taskkill falló|taskkill failed
config.json ilegible: corrígelo a mano|config.json is unreadable: fix it by hand
archivos no válidos|invalid files
este servidor no trae esta función: reinícialo con la versión nueva|this server does not have this feature: restart it with the new version
nvidia-smi no disponible: {}|nvidia-smi not available: {}
nvidia-smi falló|nvidia-smi failed
XEIRON no accesible en {}: {}|XEIRON not reachable at {}: {}
Respuesta no JSON: {}|Non-JSON response: {}
Fallo interno de sondeo: {}|Internal polling failure: {}
la memoria está desactivada|memory is disabled
Host no admitido (decláralo en XEIRON_HOSTS)|Host not allowed (declare it in XEIRON_HOSTS)
solo desde esta máquina|only from this machine
no existe ese agente|that agent does not exist
no existe ese recuerdo|that memory does not exist
no existe {}|{} does not exist
falta model_id|model_id is missing
ComfyUI rechazó el flujo: {}|ComfyUI rejected the workflow: {}
ComfyUI no responde en {}: ábrelo antes|ComfyUI is not responding at {}: open it first
PANEL_COMFYUI_URL debe apuntar a esta máquina|PANEL_COMFYUI_URL must point to this machine
flujo desconocido|unknown workflow
describe la imagen|describe the image
imagen no válida|invalid image
{} conectado a {}.|{} connected to {}.
Reinícialo para que lo cargue.|Restart it so it takes effect.
{}: no está instalado o no está en el PATH|{}: not installed or not in the PATH
Hermes pide al menos {} tokens de contexto y el modelo está cargado con {}|Hermes needs at least {} tokens of context and the model is loaded with {}
falló «{}»: {}|“{}” failed: {}
copia anterior: {}|previous copy: {}
carga antes un modelo: hace falta su nombre|load a model first: its name is needed
falta la tarea|the task is missing
En automático cabe con contexto {}, visión {}, borrador {}.|On automatic it fits with context {}, vision {}, draft model {}.
No cabe: hacen falta ~{} GB y hay {} GB utilizables.|Does not fit: it needs ~{} GB and {} GB are usable.
Ni en automático cabe: cierra programas que usen la tarjeta o elige un modelo de menos bits.|It does not fit even on automatic: close programs that use the card or choose a model with fewer bits.
Este modelo admite como mucho {} tokens de contexto.|This model supports at most {} tokens of context.
Este modelo no lleva visión: se carga solo con texto.|This model has no vision: it loads as text only.
Este modelo no lleva borrador: se carga sin especulación.|This model has no draft model: it loads without speculation.
La cache KV a 4 bits solo está validada en Qwen3.8-27B: se usa la normal.|The 4-bit KV cache is only validated on Qwen3.8-27B: the normal one is used.
Va muy justo de memoria: si otro programa usa la tarjeta, puede ir muy lento.|Memory is very tight: if another program uses the card, it may run very slowly.
Los valores por defecto del servidor no cabían con este modelo: se han reducido.|The server defaults did not fit with this model: they were reduced.
ajuste desconocido: {} (valen: {})|unknown setting: {} (valid: {})
perfil desconocido: {}|unknown profile: {}
rol desconocido: {} (ligero \\x7c pesado)|unknown role: {} (light \\x7c heavy)
nombre de perfil no válido: '{}'|invalid profile name: '{}'
'{}' no es un perfil propio|'{}' is not one of your profiles
ctx '{}' no es un número|ctx '{}' is not a number
variante '{}' no válida ({})|variant '{}' is not valid ({})
omitida: el servidor estaba apagado|skipped: the server was off
ruta desconocida|unknown path
sí|on
visión|vision
atención|attention
atencion|attention
salida|output
normas|norms
(sin nombre)|(unnamed)
no|off
lanzado|launched
{}: debe ser un objeto JSON|{}: must be a JSON object
No se encontró config.json compatible para {}.|No compatible config.json found for {}.
Solo se pueden cargar modelos LLM directamente.|Only LLM models can be loaded directly.
{} es de tipo '{}'.|{} is of type '{}'.
Formato inválido en {}: el contenido raíz debe ser un objeto JSON.|Invalid format in {}: the root must be a JSON object.
No se encontró directorio de modelos en: {}.|No model directory found at: {}.
Rutas probadas: {}.|Paths tried: {}.
ctx mínimo: {}|minimum ctx: {}
{} '{}' no válido ({} \\x7c auto)|{} '{}' is not valid ({} \\x7c auto)
Modelo no encontrado: {}|Model not found: {}
Modelo no encontrado en el registro: {}|Model not found in the registry: {}
Modelo no encontrado|Model not found
Modelo no está cargado: {}|Model is not loaded: {}
Error cargando modelo: {}|Error loading model: {}
{} no es un modelo de texto: no tiene ficha de carga.|{} is not a text model: it has no load card.
El modelo está generando: espera a que termine para descargarlo.|The model is generating: wait for it to finish before unloading it.
El modelo está generando: espera a que termine para cambiar sus opciones.|The model is generating: wait for it to finish before changing its options.
Arráncalo con launch_server_auto.bat.|Start it with launch_server_auto.bat.
{} sigue ocupado tras {} min: no se cambia de modelo.|{} is still busy after {} min: the model is not switched.
Falta de memoria con {} tokens de contexto: se ha reintentado con {}.|Out of memory with {} tokens of context: retried with {}.
La tarjeta ha quedado llena: puede desbordar a la memoria del sistema y ir muy lento.|The card is full: it may spill into system memory and run very slowly.
Baja el contexto o quita visión/borrador.|Lower the context or turn off vision/draft model.
Bajar modelos|Get models
Quitar de la tarjeta|Unload from the card
Modelos publicados de XEIRON|Published XEIRON models
Actualizar lista|Refresh list
Se bajan de la cuenta oficial de XEIRON en Hugging Face y se comprueba su SHA-256 antes de darlos por buenos.|They come from the official XEIRON account on Hugging Face and their SHA-256 is checked before they are accepted.
«Cabe» se calcula con la tarjeta vacía.|"Fits" assumes an empty card.
Más bits es más calidad y más memoria.|More bits means more quality and more memory.
Para chatear y programar|For chat and coding
Para generar imágenes|For generating images
Codificadores de texto (acompañan a los de imagen)|Text encoders (used together with the image models)
ficha y licencia|model page and license
No se sabe|Unknown
Cabe justo|Tight fit
hasta {n}K de contexto|up to {n}K of context
hasta {n}K de contexto, sin borrador|up to {n}K of context, without draft model
hasta {n}K de contexto, sin visión|up to {n}K of context, without vision
hasta {n}K de contexto, sin borrador, sin visión|up to {n}K of context, without draft model or vision
estimado por su tamaño|estimated from its size
Ya lo tienes|You have it
Tienes otra versión|You have another version
Hay un fichero con ese nombre y otro tamaño: no se sustituye|There is a file with that name and a different size: it is not replaced
Bajando|Downloading
Bajar|Download
Descartar|Discard
{n} GB ya bajados|{n} GB already downloaded
{n} GB libres en el disco|{n} GB free on disk
tarjeta de {n} GB|{n} GB card
En tu tarjeta|On your card
Sin modelos.|No models.
¿Borrar lo bajado a medias de {}?|Delete the partial download of {}?
{} no cabe en tu tarjeta.|{} does not fit on your card.
¿Bajarlo igualmente?|Download it anyway?
{n} GB de {n} GB|{n} GB of {n} GB
quedan {n}|{n} left
Revisando lo que ya estaba bajado…|Checking what was already downloaded…
Comprobando el SHA-256…|Checking the SHA-256…
Bajado y comprobado. Ya sale en Modelos.|Downloaded and checked. It now appears in Models.
En pausa: pulsa «Continuar» para seguir por donde iba.|Paused: press "Continue" to pick up where it left off.
Leyendo la lista de Hugging Face…|Reading the list from Hugging Face…
No se ha podido leer la lista. Comprueba la conexión a internet.|The list could not be read. Check your internet connection.
no se pudo leer la lista de Hugging Face: {}|could not read the Hugging Face list: {}
ese fichero no está entre los modelos publicados de XEIRON|that file is not one of the published XEIRON models
el servidor no permite continuar la descarga: descártala y empieza de nuevo|the server does not allow resuming the download: discard it and start again
han llegado más datos de los anunciados|more data arrived than announced
no se pudo escribir en el disco: {}|could not write to disk: {}
Hugging Face respondió {}|Hugging Face answered {}
la conexión falla una y otra vez ({}); lo bajado se conserva|the connection keeps failing ({}); what was downloaded is kept
conexión cortada|connection lost
el SHA-256 no coincide: el fichero llegó dañado y se ha borrado; vuelve a descargarlo|the SHA-256 does not match: the file arrived damaged and was deleted; download it again
este modelo necesita una versión más nueva de XEIRON (le falta: {}): actualiza XEIRON y vuelve a descargarlo|this model needs a newer version of XEIRON (missing: {}): update XEIRON and download it again
ya existe {} y no se sustituye|{} already exists and is not replaced
ya se está descargando {}: espera a que termine|{} is already downloading: wait for it to finish
ya tienes un fichero llamado {}: no se sustituye|you already have a file called {}: it is not replaced
no hay sitio en el disco: hacen falta {} GB y quedan {} GB|not enough disk space: {} GB needed and {} GB left
páusala antes de descartarla|pause it before discarding it
Mide el modelo que esté cargado: escribe un texto y un código, y lee un texto largo, cinco veces cada uno.|Measures the loaded model: it writes a text and some code, and reads a long text, five times each.
Suele tardar uno o dos minutos.|It usually takes one or two minutes.
No uses el modelo ni otros programas de la tarjeta mientras tanto.|Do not use the model or other programs on the card in the meantime.
tokens por segundo|tokens per second
mediana de las repeticiones|median of the repetitions
Calentando (no cuenta)… {} de {}|Warming up (not counted)… {} of {}
Escribiendo un texto… {} de {}|Writing a text… {} of {}
Escribiendo código… {} de {}|Writing code… {} of {}
Leyendo un texto largo… {} de {}|Reading a long text… {} of {}
Leer|Read
Prueba cancelada: no se guarda nada.|Test cancelled: nothing is saved.
Resultado fiable: las repeticiones se parecen.|Reliable result: the repetitions agree.
Listo para probar {}|Ready to test {}
Variante|Variant
Texto|Text
Código|Code
VRAM pico|Peak VRAM
dudoso|doubtful
Todavía no hay pruebas.|No tests yet.
Otro programa ha usado el servidor durante la prueba: repítela.|Another program used the server during the test: repeat it.
La tarjeta ya estaba trabajando antes de empezar: cierra lo que la use y repite.|The card was already busy before the test: close whatever uses it and repeat.
Las repeticiones salen muy distintas entre sí: toma el resultado como orientativo.|The repetitions differ a lot: take the result as a rough guide.
hay una descarga en marcha: espera a que termine para que no falsee la medida|a download is running: wait for it to finish so it does not distort the measurement
ya hay una prueba en marcha|a test is already running
el modelo está contestando a alguien: espera a que termine|the model is answering someone: wait for it to finish
el modelo ha contestado demasiado corto para medirlo|the model's answers were too short to measure
el servidor no responde: {}|the server does not respond: {}
bajar modelo|download model
Prueba rápida|Quick test
Prueba completa|Full test
Mide el modelo siempre igual, con el contexto lleno, para poder comparar tarjetas.|It always measures the model the same way, with the context full, so that cards can be compared.
La rápida llena 32K una vez sin borrador y con borrador, sin imagen y con imagen, y comprueba con preguntas que el modelo contesta bien.|The quick test fills 32K once without and with the draft model, without and with an image, and checks with questions that the model answers correctly.
La completa repite cada medida, añade 64K y tarda bastante más.|The full test repeats every measurement, adds 64K and takes much longer.
Medido una sola vez.|Measured only once.
Para un resultado más seguro, haz la completa.|For a more reliable result, run the full test.
Ver en directo|Watch live
Benchmark en directo|Live benchmark
Ver resultados|See results
Lo que escribe el modelo|What the model is writing
Calentamiento|Warm-up
Describir una imagen|Describe an image
Texto tras la imagen|Text after the image
Entender una imagen|Understand an image
Encontrar un dato|Find a fact
Unir dos datos lejanos|Combine two distant facts
Extraer datos a JSON|Extract data to JSON
Ordenar y quitar repetidos|Sort and remove duplicates
Cálculo en varios pasos|Multi-step arithmetic
Lógica|Logic
Función en Python|Python function
Seguir cuatro reglas|Follow four rules
Encontrar errores|Spot the errors
Usar una herramienta|Use a tool
Textos largos sin bucles|Long texts without loops
Contesta bien a todo: no hay señales de que el fichero esté dañado.|It answers everything correctly: there are no signs of a damaged file.
Fallan varias comprobaciones o escribe texto roto: el fichero puede estar dañado. Comprueba su firma o bájalo otra vez.|Several checks fail or it writes broken text: the file may be damaged. Check its signature or download it again.
Algún fallo suelto: puede pasar en modelos pequeños o muy comprimidos y no significa que el fichero esté dañado.|An isolated failure: it can happen with small or heavily compressed models and does not mean the file is damaged.
Correctas|Correct
correcta|correct
incorrecta|wrong
versión anterior|earlier version
Es de una versión anterior de la prueba: repítela para enviarla|It comes from an earlier version of the test: run it again to send it
ese resultado es de una versión anterior de la prueba: repítela para enviarla|that result comes from an earlier version of the test: run it again to send it
leyendo…|reading…
la petición ha fallado|the request failed
{n} tokens leídos · {n} escritos · {n} tok/s|{n} tokens read · {n} written · {n} tok/s
Etapa {n} de {n}|Stage {n} of {n}
Prueba terminada|Test finished
Prueba cancelada|Test cancelled
La prueba ha fallado|The test failed
No hay ninguna prueba en marcha|No test is running
cancelando…|cancelling…
comprobando que contesta bien|checking that it answers correctly
Escribe ahora|Writing now
Última lectura|Last read
Tokens por segundo|Tokens per second
Comprobaciones|Checks
Carga el modelo varias veces y al acabar deja lo que tuvieras.|It loads the model several times and, when it finishes, restores what you had.
No uses la tarjeta mientras tanto.|Do not use the card in the meantime.
Fichero JSON:|JSON file:
Resultados guardados|Saved results
Enviar reporte|Send report
Esto es todo lo que se envía a XEIRON, a una hoja de cálculo de Google.|This is everything that is sent to XEIRON, to a Google spreadsheet.
No lleva conversaciones, rutas ni datos personales.|It contains no conversations, paths or personal data.
Tu nombre o apodo (opcional)|Your name or nickname (optional)
Enviado|Sent
32K sin borrador|32K without draft
32K con borrador|32K with draft
64K sin borrador|64K without draft
64K con borrador|64K with draft
32K con visión|32K with vision
32K con borrador y visión|32K with draft and vision
medida|measured
no cabe|does not fit
no disponible|not available
Prueba|Test
Imagen|Image
tras la imagen: {n}|after the image: {n}
Sin borrador|Without draft
Con borrador|With draft
completa|full
rápida|quick
cargando el modelo|loading the model
midiendo|measuring
Dejando el modelo como estaba…|Restoring the model as it was…
Cancelando: termina la petición en curso…|Cancelling: the current request is finishing…
Prueba terminada y guardada.|Test finished and saved.
Elige un modelo y una prueba.|Choose a model and a test.
Arranca antes el servidor en Modelos.|Start the server in Models first.
El envío todavía no está configurado|Sending is not set up yet
¿Borrar este resultado?|Delete this result?
el servidor no ha dado la medida de la petición|the server did not report the request's measurement
no se ha podido llenar el contexto|the context could not be filled
no se ha podido medir nada: {}|nothing could be measured: {}
ninguna prueba cabe en la tarjeta|no test fits on the card
tipo de prueba desconocido|unknown type of test
elige un modelo de lenguaje de la lista|choose a language model from the list
reporte desconocido|unknown report
el envío de reportes no está configurado|sending reports is not set up
la dirección de envío tiene que empezar por https|the sending address must start with https
ese reporte ya está enviado|that report has already been sent
no se ha podido enviar: {}|it could not be sent: {}
no se ha aceptado el reporte: {}|the report was not accepted: {}
versión de reporte no admitida: actualiza XEIRON|unsupported report version: update XEIRON
demasiados reportes en esta hora: prueba más tarde|too many reports this hour: try later
ocupado: prueba en un momento|busy: try again in a moment
enviar reporte|send report
Preguntar|Ask
Pregunta algo al modelo…|Ask the model something…
Memoria de la tarjeta|Graphics card memory
Tarjeta gráfica|Graphics card
Velocidad de respuesta|Response speed
Peticiones desde el arranque|Requests since startup
{n} esperando turno|{n} waiting their turn
Qué puedes hacer|What you can do
Chatear|Chat
Preguntas, código e imágenes|Questions, code and images
Encargar un trabajo|Give the agent a job
El agente lee, edita y prueba en una carpeta|The agent reads, edits and tests in a folder
Trabajar con ficheros|Work with files
Resumir, extraer o comparar|Summarise, extract or compare
Generar imágenes|Generate images
Con ComfyUI abierto|With ComfyUI open
Ver cuáles caben en tu tarjeta|See which ones fit your card
Medir la velocidad|Measure the speed
Prueba rápida o completa|Quick or full test
Últimas conversaciones|Latest conversations
Ver todas|See all
Ver todos|View all
Últimos trabajos del agente|Latest agent jobs
Aquí saldrán tus conversaciones.|Your conversations will show up here.
Usarlo desde otros programas|Use it from other programs
Conectar agentes|Connect agents
Cualquier programa compatible con la API de OpenAI (Cline, Open WebUI…) funciona con estos dos datos:|Any program that works with the OpenAI API (Cline, Open WebUI…) only needs these two values:
Dirección|Address
Copiado|Copied
Encender|Turn on
Elegir modelo|Choose a model
Ver modelos para bajar|See models to download
Abrir el chat|Open the chat
Cambiar de modelo|Change model
Encendiendo|Starting
Cargando|Loading
Cargando {}…|Loading {}…
Cargando un modelo…|Loading a model…
El modelo se está cargando: espera a que termine.|The model is loading: wait until it finishes.
puede tardar alrededor de un minuto|it can take about a minute
Se está poniendo en la tarjeta. Mientras tanto el servidor no contesta; suele tardar menos de un minuto.|It is being placed on the card. Meanwhile the server does not answer; it usually takes less than a minute.
Encendiendo el modelo…|Starting the model…
Se está cargando en la tarjeta. Suele tardar alrededor de un minuto.|It is loading onto the card. It usually takes about a minute.
Sin modelos|No models
Empieza bajando un modelo|Start by downloading a model
Elige uno que quepa en tu tarjeta. Se guarda en este equipo y funciona sin conexión.|Choose one that fits your card. It is stored on this computer and works offline.
El modelo está apagado|The model is off
Enciéndelo para chatear, encargar trabajos o usarlo desde otros programas.|Turn it on to chat, give it jobs or use it from other programs.
Elige un modelo|Choose a model
El servidor está encendido, pero no hay ningún modelo en la tarjeta.|The server is on, but there is no model on the card.
{n}K de contexto|{n}K context
borrador encendido|draft model on
ve imágenes|sees images
El chat todavía está contestando: espera a que termine.|The chat is still answering: wait until it finishes.
El modelo está apagado: solo se muestran los datos de la tarjeta.|The model is off: only the graphics card data is shown.
El panel no responde. Si lo has cerrado, vuelve a abrir XEIRON.|The panel is not responding. If you closed it, open XEIRON again.
Ir a Inicio|Go to Home
Apagar|Turn off
Cerrar la ventana no apaga nada: el modelo sigue disponible para otros programas.|Closing the window does not turn anything off: the model stays available to other programs.
Apagar solo el modelo|Turn off the model only
Libera la tarjeta gráfica. El panel sigue abierto.|Frees the graphics card. The panel stays open.
Cerrar XEIRON|Close XEIRON
Apaga el modelo y el panel. Se paran los trabajos y descargas en marcha.|Turns off the model and the panel. Running jobs and downloads are stopped.
XEIRON está cerrado|XEIRON is closed
Ya puedes cerrar esta ventana. Para volver a abrirlo, usa su acceso directo.|You can close this window now. To open it again, use its shortcut.
no se ha podido parar el servidor: {}|the server could not be stopped: {}
Al abrir XEIRON|When XEIRON opens
Encender el modelo al abrir XEIRON con su acceso directo|Turn on the model when XEIRON is opened from its shortcut
Abrir también el panel al arrancar el servidor a mano|Also open the panel when the server is started by hand
En ese caso, mostrar su ventana|In that case, show its window
Crear acceso directo en el escritorio|Create a desktop shortcut
Acceso directo creado: {}|Shortcut created: {}
el acceso directo solo se crea en Windows|the shortcut can only be created on Windows
no se ha podido crear el acceso directo: {}|the shortcut could not be created: {}
Puerto del servidor|Server port
Modelo que se carga al encender|Model loaded when turned on
Contexto en tokens|Context in tokens
Palabras que adelanta el borrador|Tokens the draft model guesses ahead
Ver imágenes|Image input
Tamaño máximo de imagen, en píxeles|Maximum image size, in pixels
Longitud máxima de cada respuesta|Maximum length of each answer
Recordar lo ya leído entre preguntas|Remember what was already read between questions
Razonar antes de responder|Reason before answering
Lectura rápida del texto (int8)|Fast prompt reading (int8)
Permitir ver la atención en vivo|Allow live attention view
Dirección del servidor|Server address
Encender el modelo cuando otra IA lo pida|Turn on the model when another AI asks for it
Memoria libre necesaria para encender, en MB|Free memory needed to turn on, in MB
Espera máxima al encender, en segundos|Maximum wait when turning on, in seconds
Texto máximo por tarea, en caracteres|Maximum text per task, in characters
Carpeta de trabajos del agente|Agent job folder
Carpeta de memoria del agente|Agent memory folder
Python que usa el agente|Python used by the agent
Quién puede ver el panel|Who can see the panel
Puerto del panel|Panel port
Segundos entre lecturas|Seconds between readings
Lecturas que se recuerdan|Readings kept
Dirección de ComfyUI|ComfyUI address
Adónde se envían los reportes|Where reports are sent
Ajustes generales|General settings
Modelo de arranque|Startup model
Valores generales de los modelos|General model values
Valen para los modelos que no tengan los suyos. Lo que pongas en la ficha de un modelo manda sobre esto.|They apply to models that have none of their own. Whatever you set on a model's card takes priority.
Conexión|Connection
Para abrir el servidor a tu red hace falta además la variable de entorno XEIRON_API_KEY.|To open the server to your network you also need the XEIRON_API_KEY environment variable.
Avanzado|Advanced
Claude, Codex y otros programas conectados|Claude, Codex and other connected programs
«auto» = el mayor que quepa|“auto” = the largest that fits
Forma de generar|Generation mode
Los modelos que no la admiten usan la normal|Models that do not support it use the normal one
Automática|Automatic
Normal, sin borrador|Normal, no draft model
Borrador de Muse|Muse draft model
Borrador de Qwen 27B|Qwen 27B draft model
Caché a 4 bits (Qwen 27B)|4-bit cache (Qwen 27B)
Borrador y caché a 4 bits (Qwen 27B)|Draft model and 4-bit cache (Qwen 27B)
Cascade-3 razona siempre, salvo que lo apagues en su ficha|Cascade-3 always reasons unless you turn it off on its card
En tokens, si el programa que pregunta no la indica|In tokens, if the program asking does not set it
Quién puede usar el servidor|Who can use the server
Desde la red solo se ven el estado y los modelos|From the network, only the status and the models are visible
Solo este ordenador|Only this computer
Toda tu red|Your whole network
«off» la apaga|“off” turns it off
Solo Qwen 27B. También se puede elegir en su ficha|Qwen 27B only. You can also set it on its card
Las mayores se reducen|Larger ones are scaled down
Las conversaciones largas responden antes|Long conversations answer sooner
Unir operaciones para ir más rápido|Merge operations to run faster
Solo la familia Qwen3.5 y Qwen3.8|Qwen3.5 and Qwen3.8 family only
Para la página Atención|For the Attention page
Contexto de reserva|Fallback context
Con un valor distinto de 4096 sustituye al contexto automático|Any value other than 4096 replaces the automatic context
La que usan el panel y las herramientas|The one the panel and the tools use
Por seguridad, solo se cambia editando el fichero|For safety, it can only be changed by editing the file
Reiniciar el servidor|Restart the server
{} (no está en el disco)|{} (not on disk)
El de fábrica|Built-in default
Entre {} y {}|Between {} and {}
Fijado fuera del panel: {}|Set outside the panel: {}
Se guardan en|Saved in
Hay cambios sin guardar|There are unsaved changes
Quedará accesible desde toda tu red. Define antes XEIRON_API_KEY. ¿Continuar?|It will be reachable from your whole network. Set XEIRON_API_KEY first. Continue?
Guardado.|Saved.
Reinicia el servidor para aplicarlo.|Restart the server to apply it.
Se aplicará al encender.|It will apply when you turn it on.
Cierra y vuelve a abrir XEIRON, y los programas que lo usan, para aplicarlo.|Close and reopen XEIRON, and the programs that use it, to apply it.
¿Reiniciar el servidor XEIRON? Se corta lo que esté generando.|Restart the XEIRON server? Anything being generated will be cut off.
El servidor se está reiniciando: tarda alrededor de un minuto.|The server is restarting: it takes about a minute.
Vacío: la que tenga el modelo en su ficha, o 0,7|Empty: the one on the model's card, or 0.7
Vacío: la que tenga el modelo en su ficha, o 2048|Empty: the one on the model's card, or 2048
Más no siempre es más rápido: 2 es lo medido|More is not always faster: 2 is the measured value
Caché de contexto de Muse|Muse context cache
Más pequeña = más contexto en la misma memoria|Smaller = more context in the same memory
Memoria RAM para guardar conversaciones, en GB|RAM for saved conversations, in GB
Descargar el modelo tras estos minutos sin uso (0 = nunca)|Unload the model after this many idle minutes (0 = never)
Al volver a una conversación larga no hay que releerla. Muse, y Qwen 27B con la caché a 4 bits; 0 lo apaga|Going back to a long conversation needs no re-reading. Muse, and Qwen 27B with the 4-bit cache; 0 turns it off
Copiar texto que ya está en la conversación|Copy text already in the conversation
Acelera al repetir o editar un texto. Muse y Qwen 27B, con borrador|Faster when repeating or editing text. Muse and Qwen 27B, with the draft model
Usar los núcleos tensoriales con el borrador|Use tensor cores with the draft model
RTX 30 o posterior|RTX 30 or later
Transformar la caché antes de comprimirla|Transform the cache before compressing it
Solo para pruebas: apagarlo empeora la calidad|For testing only: turning it off lowers quality
Normal, 16 bits|Normal, 16-bit
8 bits|8-bit
8 y 4 bits|8 and 4-bit
5 bits, comprimida|5-bit, compressed
4 bits|4-bit
4 bits, comprimida|4-bit, compressed
Tamaño de la caché de contexto|Context cache size
Caché de contexto: {}.|Context cache: {}.
{n} chats en RAM|{} chats in RAM
{n} chats en RAM ({} GB)|{} chats in RAM ({} GB)
{n} tokens copiados|{} tokens copied
Este modelo no admite aquí la caché «{}»: se usa la automática.|This model does not support the “{}” cache here: the automatic one is used.
Este modelo no permite elegir el formato de la caché.|This model does not let you choose the cache format.
Con esta versión del motor, el borrador solo funciona con la caché normal: se carga sin borrador.|With this engine version the draft model only works with the normal cache: loading without it.
Para usar {} hay que reiniciar el servidor. Tarda alrededor de un minuto. ¿Seguir?|To use {} the server has to restart. It takes about a minute. Continue?
Reiniciando el servidor con {}.|Restarting the server with {}.
{} necesita otra versión de transformers: con la de este servidor iría sin su motor rápido y con 4K de contexto.|{} needs another version of transformers: with this server's it would run without its fast engine and with 4K of context.
{} necesita otra versión de transformers: la de este servidor no incluye '{}'.|{} needs another version of transformers: this server's does not include '{}'.
Reinicia el servidor con este modelo.|Restart the server with this model.
el servidor ya se está encendiendo: espera a que termine y cambia de modelo|the server is already starting: wait for it to finish, then change models
Nivel de razonamiento|Reasoning level
Con borrador y más de 32K hace falta más margen: al leer un texto largo se queda sin memoria.|With the draft model and more than 32K it needs more headroom: it runs out of memory when reading a long text.
Buscar modelo|Search models
ajustado|customised
Leyendo los modelos…|Reading the models…
Volver a los modelos|Back to models
Según el modelo|As set for the model
Sí|Yes
texto|text
imagen|image
codificador|encoder
Ningún modelo coincide.|No model matches.
Déjalo encendido: sin razonar, este modelo se inventa resultados en vez de usar las herramientas|Leave it on: without reasoning, this model makes up results instead of using the tools
Recomendada: 1. Con valores bajos puede entrar en bucle|Recommended: 1. Low values can make it loop
En tokens, contando lo que razona. Con menos de 12000 la respuesta puede quedar cortada o vacía|In tokens, including its reasoning. Below 12000 the answer may be cut off or empty
Cuánto piensa cuando el razonamiento está encendido|How much it thinks when reasoning is on
Nivel medio|Medium
Nivel máximo|Maximum
Nivel alto|High
0 = siempre la respuesta más probable; más alta, más variada|0 = always the most likely answer; higher is more varied
Descarta las palabras menos probables; 1 = ninguna|Drops the least likely words; 1 = none
Longitud máxima de la respuesta|Maximum answer length
En tokens|In tokens
Al cargar|When loading
Al responder|When answering
Se aplican al guardar, sin recargar el modelo. Si el programa que pregunta indica los suyos, valen los del programa.|They apply when you save, without reloading the model. If the program asking sets its own, those are used.
El servidor está apagado: lo que guardes se aplicará cuando cargues este modelo.|The server is off: what you save will apply when you load this model.
Hay un valor que no vale.|One of the values is not valid.
Ni siquiera con {} de contexto, visión {} y borrador {}.|Not even with {} of context, vision {} and draft model {}.
el servidor no contesta|the server is not answering
no se han podido leer los modelos: {}|the models could not be read: {}
{} '{}' no es un número|{} '{}' is not a number
{} % de la tarjeta · Cabe|{}% of the card · Fits
{} % de la tarjeta · Cabe justo|{}% of the card · Fits tightly
{} % de la tarjeta · No cabe|{}% of the card · Does not fit
¿Borrar el modelo {}?|Delete the model {}?
No se puede deshacer.|This cannot be undone.
Borrar del disco|Delete from disk
Lectura del prompt|Prompt reading
Qué está haciendo|What it is doing
la petición en curso, o la última|the current request, or the last one
Tarjeta gráfica y equipo|Graphics card and computer
memoria, uso, temperatura y consumo|memory, usage, temperature and power
VRAM de la GPU 0|GPU 0 VRAM
Memoria (%)|Memory (%)
{} libres|{} free
Temperatura leída de {}|Temperature read from {}
Abre MSI Afterburner para ver la temperatura|Open MSI Afterburner to see the temperature
El modelo por dentro|Inside the model
capa por capa; al abrirlo mide tiempos mientras lee un prompt|layer by layer; when open, it times prompt reading
Se mide con este bloque abierto mientras se lee un prompt.|Measured with this section open while a prompt is being read.
Manda un prompt con este bloque abierto.|Send a prompt with this section open.
A qué mira el modelo|What the model looks at
atención en vivo; abierto frena la generación alrededor de un 10 %|live attention; when open, generation is about 10 % slower
Deja este bloque abierto y pide algo al modelo desde el chat.|Keep this section open and ask the model something from the chat.
Totales y día a día|Totals and day by day
Petición a petición|Request by request
desde que arrancó el servidor; no depende del periodo|since the server started; does not depend on the period
Cómo se reparte|How it is distributed
a qué horas, a qué velocidad y cómo acaban|at what times, at what speed and how they end
encargos, herramientas y órdenes|jobs, tools and commands
Ver todo en el Monitor|See everything in the Monitor
Monitor|Monitor
`;
const EXACTOS = new Map(), PLANTILLAS = [];
for (const linea of TEXTOS.trim().split("\n")) {
  const [es, en] = linea.split("|").map(x => x.replaceAll("\\x7c", "|"));
  if (!/\{n?\}/.test(es)) { EXACTOS.set(es, en); continue; }
  PLANTILLAS.push([new RegExp("^" + es.replace(/[.*+?^$()|[\]\\]/g, "\\$&").replace(/\{n\}/g, "([\\d—].*)").replace(/\{\}/g, "(.+?)") + "$"), en]);
}
PLANTILLAS.sort((a, b) => b[0].source.length - a[0].source.length);      // primero la más concreta
// Exacto, plantilla y, si no, por trozos: «a · b», frases seguidas, «12 algo», «algo:» y «algo.»
function traducir(s) {
  const c = s.replace(/\s+/g, " ").trim();
  if (!c || !/[a-záéíóúñ]{2}|[A-Z]/i.test(c)) return s;
  const r = frase(c);
  return r === c ? s : /^\s*/.exec(s)[0] + r + /\s*$/.exec(s)[0];
}
function frase(c) {
  if (EXACTOS.has(c)) return EXACTOS.get(c);
  for (const [re, en] of PLANTILLAS) { const m = re.exec(c); if (m) { let i = 0; return en.replace(/\{n?\}/g, () => frase(m[++i])); } }
  for (const corte of [/(\s*·\s*)/, /(?<=\.)( )(?=[A-ZÁÉÍÓÚ¿«])/]) { const p = c.split(corte); if (p.length > 1) return p.map((x, i) => i % 2 || !x ? x : frase(x)).join(""); }
  let m = /^([\d.,—~+−-]+ (?:[KM] )?)(.+)$/.exec(c); if (m) return m[1] + frase(m[2]);
  m = /^([^:]+)(: [\d—].*)$/.exec(c); if (m) return frase(m[1]) + m[2];
  m = /^(.+)([:.])$/.exec(c); return m ? frase(m[1]) + m[2] : c;
}

// ── Aplicarlo a la página ── Lo que escribe la persona, el modelo o un fichero no se toca
const AJENO = "script,style,code,[data-notr],.msg .txt,.msg pre,#ch-lista [data-c],td.largo,#im-galeria,#ch-adj,#ta-adj,#at-top .mono,#at-titulo b,#ag-dif .mono,#ag-dif pre,#ag-hab label,option:not([value])";
const ATRIBUTOS = ["title", "placeholder", "aria-label", "alt"], vistos = new WeakMap();
const guardado = localStorage.getItem("xeiron.idioma");
let actual = guardado || ((navigator.language || "es").toLowerCase().startsWith("es") ? "es" : "en");
const T = s => actual === "en" ? traducir(s) : s;
function cambiar(nodo, clave, valor, pon, soloExacto) {
  let v = vistos.get(nodo); const puesto = v && v[clave];
  const es = puesto && puesto.en === valor ? puesto.es : valor;
  const nuevo = soloExacto && !EXACTOS.has(es.trim()) ? es : T(es);
  if (nuevo !== es) { if (!v) vistos.set(nodo, v = {}); v[clave] = { es, en: nuevo }; }
  if (nuevo !== valor) pon(nuevo);
}
function texto(n) {
  const p = n.parentElement; if (!p || !n.data.trim() || p.closest(AJENO + ",textarea")) return;
  cambiar(n, "t", n.data, v => n.data = v, !!p.closest("pre"));
}
function atributos(e) { if (e.closest(AJENO)) return; for (const a of ATRIBUTOS) if (e.hasAttribute(a)) cambiar(e, a, e.getAttribute(a), v => e.setAttribute(a, v)); }
function recorrer(raiz) {
  if (raiz.nodeType === 3) return texto(raiz);
  if (raiz.nodeType !== 1) return;
  atributos(raiz);
  const w = document.createTreeWalker(raiz, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
  while (w.nextNode()) w.currentNode.nodeType === 3 ? texto(w.currentNode) : atributos(w.currentNode);
}
new MutationObserver(lista => {
  if (actual !== "en") return;
  for (const m of lista) {
    if (m.type === "childList") m.addedNodes.forEach(recorrer);
    else if (m.type === "characterData") texto(m.target);
    else atributos(m.target);
  }
}).observe(document.documentElement, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ATRIBUTOS });
document.documentElement.lang = actual;
for (const f of ["confirm", "prompt"]) { const nativo = window[f].bind(window); window[f] = (m, ...r) => nativo(String(m).split("\n\n").map(T).join("\n\n"), ...r); }

return {
  T, get actual() { return actual; }, get region() { return actual === "en" ? "en-US" : "es-ES"; },
  poner(i) { actual = i === "en" ? "en" : "es"; localStorage.setItem("xeiron.idioma", actual); document.documentElement.lang = actual; recorrer(document.documentElement); },
};
})();
