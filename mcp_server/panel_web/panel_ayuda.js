// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Panel XEIRON — la explicación que sale al dejar el ratón sobre un dato, una tarjeta, un botón o una opción.
// Todas están aquí, en español y en inglés, y se buscan al pasar el ratón: vale igual para lo que se pinta después.
// Si el elemento (o uno que lo contiene) ya traía title, su texto sale debajo en la misma ventana.
"use strict";
(() => {
const REGLAS = [];      // [selector, español, inglés, solo]; con «solo» no se añade el title. Español puede ser una función (e) => [es, en]
const r = (sel, es, en, solo) => REGLAS.push([sel, es, en, solo]);
const tarjeta = (id, es, en) => r(`.card:has(#${id})`, es, en);
const titulo = (id, es, en) => r(`.panel-bar:has(+ #${id})`, es, en);          // en las gráficas, solo el título: así no tapa sus cifras
const columnas = (tabla, lista) => lista.forEach((c, i) => c && r(`${tabla} :is(th, td):nth-child(${i + 1})`, c[0], c[1]));
const campo = (k, es, en) => r(`.campo:has([data-k="${k}"])`, es, en);
const ficha = (k, es, en) => r(`.campo-ficha:has([data-k="${k}"])`, es, en);
/** Zonas de una barra de memoria: se reconocen por su nombre, en el idioma que esté puesto. */
const zonas = (id, lista) => r(`#${id} .zonas i, #${id} .zonas-ley span`, e => {
  const texto = e.getAttribute("title") || e.dataset.ayudaTitulo || e.textContent;
  const z = lista.find(([n]) => texto.trim().startsWith(IDIOMA.T(n)));
  return z ? [z[1], z[2]] : null;
});

// ── Cabecera, menú y avisos ──
r("#cab", "Estado del servidor y modelo cargado. Pulsa para ir a Inicio.", "Server state and loaded model. Click to go to Home.", true);
r("#tema", "Cambia entre el tema claro y el oscuro. Se recuerda en este navegador.", "Switches between light and dark theme. Remembered in this browser.", true);
r("#idioma", "Idioma del panel: español o inglés.", "Panel language: Spanish or English.");
r("#apagar-abrir", "Apagar: solo el modelo, o XEIRON entero.", "Shut down: only the model, or XEIRON altogether.", true);
const MENU = {
  inicio: ["Portada: estado del modelo, cifras principales y accesos.", "Home: model state, main figures and shortcuts."],
  monitor: ["En vivo: la petición en curso, la tarjeta, el equipo y el interior del modelo.", "Live: current request, graphics card, computer and inside the model."],
  chat: ["Conversar con el modelo cargado.", "Talk to the loaded model."],
  tareas: ["Pedir algo sobre ficheros y programar tareas.", "Ask something about files and schedule tasks."],
  imagenes: ["Generar imágenes con ComfyUI.", "Generate images with ComfyUI."],
  agentes: ["Encargar trabajos al agente y ver sus pasos, cambios e informes.", "Give jobs to the agent and see its steps, changes and reports."],
  orquestadores: ["Hermes, OpenClaw y otros programas que pueden usar el modelo local.", "Hermes, OpenClaw and other programs that can use the local model."],
  aprendizaje: ["Habilidades del agente y búsqueda en lo ya hecho.", "Agent skills and search through past work."],
  estadisticas: ["Totales, tendencias y detalle de las peticiones.", "Totals, trends and per-request detail."],
  benchmark: ["Medir la velocidad de un modelo siempre del mismo modo.", "Measure a model's speed, always the same way."],
  modelos: ["Modelos en el disco: cargar, ajustar, quitar y borrar.", "Models on disk: load, tune, unload and delete."],
  bajar: ["Descargar los modelos publicados de XEIRON.", "Download the published XEIRON models."],
  ajustes: ["Opciones generales del servidor, el panel y el agente.", "General options for server, panel and agent."],
  registros: ["Logs, ficheros de salida recientes y eventos del panel.", "Logs, recent output files and panel events."],
};
for (const [v, [es, en]] of Object.entries(MENU)) r(`#pestanas [data-v="${v}"]`, es, en);
r("#aviso-registro", "Abre Registros para ver qué ha pasado.", "Opens Logs to see what happened.");
r("#aviso-reintentar", "Vuelve a intentar la carga que ha fallado.", "Tries the failed load again.");
r("#aviso-cerrar", "Quita este aviso.", "Dismisses this notice.");
r("#caido-encender, [data-hacer=encender]", "Arranca el servidor y carga el modelo de arranque en la tarjeta.", "Starts the server and loads the startup model onto the card.");
r("#act", "Hora de la última lectura del estado (se pide cada 2 segundos).", "Time of the last status reading (requested every 2 seconds).");
r("[data-firma]", "Marca de firma del fichero del modelo. Pulsa para ver los detalles.", "Signature mark of the model file. Click to see the details.");
r("#firma-cerrar", "Cierra esta ventana.", "Closes this window.");

// ── Monitor: estado y petición en curso ──
r("#c-estado", "Qué hace el servidor ahora: apagado, cargando, sin modelo, listo, leyendo el prompt o generando.", "What the server is doing now: off, loading, no model, ready, reading the prompt or generating.");
r("#modelo", "Modelo cargado en la tarjeta.", "Model loaded on the card.");
r("#modelo-sub", "Variante cargada y contexto: los tokens que caben entre lo enviado y la respuesta.", "Loaded variant and context: the tokens that fit between what you send and the reply.");
r("#url", "Dirección del servidor XEIRON que está mirando el panel.", "Address of the XEIRON server this panel is watching.");
r("#mt-ahora > summary", "La petición en curso o, si no hay ninguna, la última. Pulsa para plegar el bloque.", "The current request or, if none, the last one. Click to fold the block.");
r("#toks-corta", "Generación: media de las últimas peticiones de este modelo (hasta 10, de los últimos 90 días). Tokens generados entre tiempo generando.", "Generation: average of this model's latest requests (up to 10, from the last 90 days). Tokens generated over time generating.", true);
r("#toks-larga", "La misma media de generación con hasta 100 peticiones. Solo sale si hay más que en la corta.", "The same generation average over up to 100 requests. Shown only if there are more than in the short one.", true);
r("#prefill-corta", "Lectura: media de las últimas peticiones de este modelo (hasta 10, de los últimos 90 días) con 512 tokens nuevos o más. Tokens nuevos entre tiempo hasta el primer token.", "Reading: average of this model's latest requests (up to 10, from the last 90 days) with 512 or more new tokens. New tokens over time to first token.", true);
r("#prefill-larga", "La misma media de lectura con hasta 100 peticiones. Solo sale si hay más que en la corta.", "The same reading average over up to 100 requests. Shown only if there are more than in the short one.", true);
r("#ttft-corta", "Tiempo medio hasta el primer token en las últimas peticiones de este modelo (hasta 10, de los últimos 90 días).", "Mean time to first token over this model's latest requests (up to 10, from the last 90 days).", true);
r("#ttft-larga", "El mismo tiempo medio con hasta 100 peticiones. Solo sale si hay más que en la corta.", "The same mean time over up to 100 requests. Shown only if there are more than in the short one.", true);
tarjeta("toks", "Tokens de respuesta por segundo. Mientras genera, lo producido entre las dos últimas lecturas del panel; en reposo, la última petición.", "Reply tokens per second. While generating, what was produced between the panel's last two readings; when idle, the last request.");
tarjeta("prefill", "Tokens del prompt leídos por segundo, sin contar los reutilizados. Mientras lee, la velocidad del último trozo medido.", "Prompt tokens read per second, not counting reused ones. While reading, the speed of the last timed chunk.");
tarjeta("ttft", "Segundos desde que el servidor empieza a atender la petición hasta el primer token de la respuesta. No incluye la espera en cola.", "Seconds from when the server starts handling the request to the first reply token. Queue waiting is not included.");
tarjeta("mtp", "Tokens que salen de media en cada ciclo con borrador (1 sería no ganar nada). Debajo, los tokens propuestos que se han aceptado y los copiados del texto.", "Average tokens produced per draft cycle (1 would mean no gain). Below, proposed tokens that were accepted and tokens copied from the text.");
tarjeta("cache", "Parte de los tokens de prompt, desde el arranque del servidor, que no hubo que volver a leer. Debajo, las peticiones que reutilizaron algo y los chats guardados en RAM.", "Share of prompt tokens, since the server started, that did not have to be read again. Below, requests that reused something and chats kept in RAM.");
tarjeta("cola", "Peticiones que esperan turno: el modelo atiende una cada vez.", "Requests waiting their turn: the model serves one at a time.");
tarjeta("tokens", "Tokens que ha escrito el servidor desde que arrancó. Debajo, los de entrada y las peticiones terminadas.", "Tokens written by the server since it started. Below, input tokens and finished requests.");
r(".panel-bar:has(#activa)", "Cuánto del contexto ocupa la petición en curso (prompt más respuesta). Cada casilla es un trozo: reutilizado, leído, generado o libre.", "How much of the context the current request uses (prompt plus reply). Each square is a chunk: reused, read, generated or free.");
r("#activa", "Fase de la petición en curso y segundos que lleva.", "Phase of the current request and seconds elapsed.");
r("#ctx-texto, .bar:has(#ctx-bar)", "Tokens del prompt y generados frente al contexto del modelo cargado.", "Prompt and generated tokens against the loaded model's context.");
titulo("g-toks", "Velocidad de generación en cada lectura del panel. Pasa el ratón por la gráfica para ver cada punto.", "Generation speed at each panel reading. Hover the chart to see each point.");

// ── Monitor: tarjeta y equipo ──
r("#mt-equipo > summary", "Memoria, uso, temperatura y consumo de las tarjetas y del equipo. Pulsa para abrir o plegar.", "Memory, load, temperature and power of the cards and the computer. Click to open or fold.");
for (const n of [0, 1]) tarjeta("eq-g" + n, `GPU ${n}: porcentaje de uso y temperatura. Debajo, consumo actual y límite, frecuencia y ventilador.`, `GPU ${n}: load percentage and temperature. Below, current and limit power, clock and fan.`);
tarjeta("eq-v0", "Memoria ocupada en la primera tarjeta por todos los programas, y la que queda libre.", "Memory used on the first card by all programs, and what is left free.");
tarjeta("eq-cpu", "Uso del procesador y, si se puede leer, su temperatura. Debajo, hilos y frecuencia.", "Processor load and, if it can be read, its temperature. Below, threads and clock.");
tarjeta("eq-ram", "Memoria principal usada y total. «En disco» es lo que Windows ha pasado al archivo de paginación.", "Main memory used and total. “On disk” is what Windows has moved to the page file.");
tarjeta("eq-pcie", "Datos que la GPU 0 recibe y envía por el bus PCIe, y el enlace actual (generación y carriles).", "Data GPU 0 receives and sends over the PCIe bus, and the current link (generation and lanes).");
tarjeta("eq-disco", "Velocidad de lectura y escritura en disco de todo el equipo.", "Disk read and write speed for the whole computer.");
tarjeta("eq-red", "Bajada y subida de red de todo el equipo.", "Network download and upload for the whole computer.");
titulo("eq-vram0", "Quién ocupa la memoria de la GPU 0.", "What is using GPU 0 memory.");
titulo("eq-zram", "Quién ocupa la memoria principal.", "What is using main memory.");
titulo("eq-h4", "Porcentaje de uso de las tarjetas y del procesador a lo largo del tiempo.", "Card and processor load percentage over time.");
titulo("eq-h1", "Porcentaje de memoria ocupada de la tarjeta y del equipo.", "Percentage of card and system memory in use.");
titulo("eq-h2", "Temperaturas de las tarjetas y del procesador.", "Card and processor temperatures.");
titulo("eq-h3", "Vatios que consume cada tarjeta. No es el consumo de todo el equipo.", "Watts drawn by each card. Not the whole computer's power.");
titulo("eq-h5", "Lectura y escritura en disco, en MB por segundo.", "Disk reads and writes, in MB per second.");
titulo("eq-h6", "Tráfico por el bus PCIe de la GPU 0.", "GPU 0 PCIe bus traffic.");
titulo("eq-nucleos", "Carga de cada hilo del procesador en la última lectura.", "Load of each processor thread at the last reading.");
titulo("eq-vram1", "Quién ocupa la memoria de la segunda tarjeta.", "What is using the second card's memory.");
columnas("#eq-proc", [["Programa que usa memoria.", "Program using memory."], ["Cuántos procesos suyos hay.", "How many processes it has."],
  ["Memoria principal que ocupan.", "Main memory they use."], ["Memoria de tarjeta gráfica que ocupan.", "Graphics card memory they use."]]);
columnas("#eq-discos", [["Unidad de disco.", "Disk drive."], ["Parte de la unidad ocupada.", "Share of the drive in use."], ["Espacio libre.", "Free space."], ["Capacidad total.", "Total capacity."]]);
zonas("eq-vram0", [
  ["Pesos", "Pesos del modelo cargado.", "Weights of the loaded model."],
  ["KV-cache", "Memoria reservada para el contexto de la conversación.", "Memory reserved for the conversation context."],
  ["Grafos y cálculo", "Memoria de trabajo de PyTorch para calcular.", "PyTorch working memory for computation."],
  ["Reserva de PyTorch", "Memoria que PyTorch tiene guardada para reutilizarla.", "Memory PyTorch keeps aside for reuse."],
  ["Controlador CUDA", "El resto de lo que ocupa el proceso del servidor: controlador y contexto de CUDA.", "The rest of the server process: CUDA driver and context."],
  ["Servidor XEIRON", "Todo lo que ocupa el proceso del servidor.", "Everything the server process uses."],
  ["Otros programas", "Memoria de la tarjeta usada por el resto de programas.", "Card memory used by other programs."],
  ["Libre", "Memoria sin ocupar.", "Unused memory."]]);
zonas("eq-zram", [
  ["Servidor: embeddings", "Parte del modelo que el servidor tiene en la memoria principal.", "Part of the model the server keeps in main memory."],
  ["Servidor: caché de prefijo", "Conversaciones guardadas en RAM para no releerlas.", "Conversations kept in RAM to avoid reading them again."],
  ["Servidor: resto", "El resto de la memoria del proceso del servidor.", "The rest of the server process memory."],
  ["Otros programas y sistema", "Memoria del resto de programas y de Windows.", "Memory of other programs and Windows."],
  ["Libre", "Memoria sin ocupar.", "Unused memory."]]);

// ── Monitor: el modelo por dentro ──
r("#mt-motor > summary", "Memoria y tiempos capa por capa. Mientras está abierto, mide los tiempos cuando se lee un prompt.", "Memory and timings layer by layer. While open, it times the layers when a prompt is read.");
tarjeta("mo-pesos", "Memoria de tarjeta que ocupan los pesos del modelo. Debajo, número de capas y lo que queda en RAM.", "Card memory used by the model weights. Below, number of layers and what stays in RAM.");
tarjeta("mo-kv", "Memoria reservada para la caché del contexto. Debajo, cuánta tiene datos, su formato y los chats guardados en RAM.", "Memory reserved for the context cache. Below, how much holds data, its format and the chats kept in RAM.");
tarjeta("mo-pre", "Velocidad de lectura del último prompt, sobre los trozos que se han cronometrado.", "Reading speed of the last prompt, over the chunks that were timed.");
titulo("mo-zonas", "Memoria repartida por partes del modelo y caché del contexto.", "Memory split by model part and context cache.");
titulo("mo-kvc", "Memoria de caché de cada capa: ocupada y reservada sin usar.", "Cache memory of each layer: used, and reserved but free.");
titulo("mo-tt", "Milisegundos que tardó cada trozo del último prompt.", "Milliseconds each chunk of the last prompt took.");
titulo("mo-tc", "Milisegundos que gasta cada capa al leer el prompt.", "Milliseconds each layer spends reading the prompt.");
titulo("mo-pc", "Memoria de los pesos de cada capa: atención, MLP y normas.", "Weight memory of each layer: attention, MLP and norms.");
titulo("mo-bc", "Bits que ocupa de media cada peso, capa por capa. Menos bits, menos memoria.", "Average bits per weight, layer by layer. Fewer bits, less memory.");
columnas("#mo-tabla", [["Número de capa.", "Layer number."], ["Tipo de atención de la capa: global, de ventana o lineal.", "Layer attention type: global, sliding window or linear."],
  ["Bits que ocupa de media cada peso.", "Average bits per weight."], ["Memoria de los pesos de la capa.", "Memory of the layer's weights."], ["Formato en que esa capa guarda el contexto.", "Format in which this layer stores the context."],
  ["Memoria de caché reservada para la capa.", "Cache memory reserved for the layer."], ["Parte de esa caché con tokens; «fijo» si no crece con el contexto.", "Share of that cache holding tokens; “fixed” if it does not grow with context."],
  ["Tiempo de la capa al leer el prompt; solo se mide con este bloque abierto.", "Layer time when reading the prompt; only measured with this block open."]]);

// ── Monitor: atención ──
r("#mt-atencion > summary", "Mapa en vivo de a qué tokens mira el modelo al escribir. Abierto, frena la generación.", "Live map of which tokens the model looks at while writing. Open, it slows generation.");
r("label:has(#at-capa)", "Ver la media de todas las capas o una sola capa separada por cabezas.", "See the average of all layers or a single layer split by heads.");
r("label:has(#at-cada)", "Cada cuántos tokens se toma una captura. Más capturas frenan más.", "How often a snapshot is taken. More snapshots slow things more.");
r("#at-parar", "Congela el mapa para mirarlo; vuelve a pulsar para seguir en vivo.", "Freezes the map so you can look; press again to go live.");
r("#at-png", "Descarga el mapa como imagen PNG.", "Downloads the map as a PNG image.");
r("#at-json", "Descarga los datos de esta captura en JSON.", "Downloads this snapshot's data as JSON.");
r("#at-barra", "Recorre las capturas guardadas (hasta 60).", "Scrubs through the stored snapshots (up to 60).");
r("#at-estado", "Capturas guardadas y lo que cuesta cada una.", "Stored snapshots and what each one costs.");
r("#at-titulo", "Token que se está viendo, su posición y la capa.", "Token being shown, its position and layer.");
titulo("at-top", "Los tokens anteriores que más atención reciben en este momento.", "Earlier tokens getting the most attention at this moment.");
columnas("#at-top", [["Posición del token en el contexto.", "Token position in the context."], ["Texto del token.", "Token text."], ["Parte de la atención que recibe.", "Share of attention it receives."]]);
titulo("at-ent", "Cuánto se reparte la atención en cada fila del mapa, en bits.", "How spread out attention is on each row of the map, in bits.");
titulo("at-hist", "Media de esa dispersión en cada captura de la respuesta.", "Mean of that spread at each snapshot of the reply.");

// ── Estadísticas ──
r("label:has(#es-dias)", "Periodo que resumen los totales, el reparto, los agentes y el equipo.", "Period covered by totals, distribution, agents and hardware.");
r("label:has(#es-modelo)", "Limita las cifras de peticiones a un modelo.", "Restricts request figures to one model.");
r("label:has(#es-kwh)", "Precio del kWh para calcular el coste de la electricidad.", "Price per kWh used to compute electricity cost.");
r("[data-csv=peticiones]", "Descarga las peticiones registradas en CSV.", "Downloads the recorded requests as CSV.");
r("[data-csv=usos]", "Descarga en CSV el uso de herramientas MCP y órdenes del panel.", "Downloads MCP tool and panel command usage as CSV.");
r("[data-csv=equipo]", "Descarga en CSV las lecturas del equipo (una por minuto).", "Downloads hardware readings (one per minute) as CSV.");
r("#es-totales > summary", "Cifras del periodo elegido y su evolución por días.", "Figures for the chosen period and their daily evolution.");
r("#es-peticiones > summary", "Cada petición desde que arrancó el servidor; no usa el periodo de arriba.", "Each request since the server started; ignores the period above.");
r("#es-reparto > summary", "A qué horas se usa, a qué velocidades y cómo acaban las peticiones.", "When it is used, at what speeds and how requests end.");
r("#es-agentes > summary", "Encargos del agente y uso de herramientas y órdenes.", "Agent jobs and use of tools and commands.");
r("#es-equipo > summary", "Temperatura, consumo, uso y memoria durante el periodo. Solo hay datos con el panel abierto.", "Temperature, power, load and memory over the period. Data only while the panel is open.");
tarjeta("es-n", "Peticiones servidas en el periodo. El porcentaje compara con el periodo anterior de igual duración.", "Requests served in the period. The percentage compares with the previous period of equal length.");
tarjeta("es-g", "Tokens escritos por los modelos en el periodo y media por petición.", "Tokens written by the models in the period and mean per request.");
tarjeta("es-p", "Tokens de prompt enviados en el periodo, contando los reutilizados.", "Prompt tokens sent in the period, reused ones included.");
tarjeta("es-r", "Parte de los tokens de entrada que salió de la caché y no hubo que leer.", "Share of input tokens that came from the cache and did not need reading.");
tarjeta("es-a", "Tiempo estimado que habría costado leer lo reutilizado, a la velocidad de cada petición. Solo cuenta las que leyeron 512 tokens nuevos o más.", "Estimated time reading the reused text would have taken, at each request's speed. Only counts requests that read 512 or more new tokens.");
tarjeta("es-h", "Suma de lo que duraron las peticiones, leyendo y generando.", "Total duration of requests, reading and generating.");
tarjeta("es-v", "Mediana de tokens por segundo al generar (peticiones con 16 tokens o más). El rango deja fuera el 10 % más lento y el 10 % más rápido.", "Median generation tokens per second (requests with 16 tokens or more). The range leaves out the slowest 10 % and fastest 10 %.");
tarjeta("es-t", "Mediana del tiempo hasta el primer token y el valor por debajo del que quedan 9 de cada 10.", "Median time to first token and the value 9 out of 10 stay under.");
tarjeta("es-w", "Energía de las tarjetas gráficas (no de todo el equipo), sumada de una lectura por minuto con el panel abierto, y su coste al precio indicado.", "Energy of the graphics cards (not the whole computer), summed from one reading per minute with the panel open, and its cost at the given price.");
titulo("es-d1", "Tokens de entrada de cada día: leídos y reutilizados.", "Input tokens per day: read and reused.");
titulo("es-d2", "Tokens generados cada día.", "Tokens generated each day.");
titulo("es-d3", "Peticiones de cada día.", "Requests per day.");
titulo("es-d4", "Horas que estuvo trabajando cada día.", "Hours it was working each day.");
titulo("es-modelos", "Resumen por modelo en el periodo. Las velocidades son medianas.", "Per-model summary for the period. Speeds are medians.");
columnas("#es-modelos", [["Modelo.", "Model."], ["Peticiones del periodo.", "Requests in the period."], ["Tokens de prompt.", "Prompt tokens."], ["Parte de la entrada que salió de la caché.", "Share of input that came from the cache."],
  ["Tokens generados.", "Generated tokens."], ["Tiempo leyendo y generando.", "Time reading and generating."], ["Mediana de tokens por segundo al generar.", "Median generation tokens per second."],
  ["Mediana de tokens por segundo al leer el prompt.", "Median prompt reading tokens per second."], ["Mediana del tiempo hasta el primer token.", "Median time to first token."]]);
titulo("b-prefill", "Velocidad de lectura del prompt de las últimas 60 peticiones.", "Prompt reading speed of the last 60 requests.");
titulo("b-decode", "Velocidad de generación de las últimas 60 peticiones.", "Generation speed of the last 60 requests.");
titulo("b-ttft", "Segundos hasta el primer token en las últimas 60 peticiones.", "Seconds to first token in the last 60 requests.");
titulo("b-prompt", "Tokens de cada prompt: reutilizados de la caché y leídos.", "Tokens of each prompt: reused from cache and read.");
titulo("b-gen", "Tokens generados en cada petición.", "Tokens generated in each request.");
titulo("b-vram", "Máxima memoria ocupada en la GPU 0, por todos los programas, mientras se generaba.", "Highest memory in use on GPU 0, by all programs, while generating.");
r("#pe-buscar", "Filtra la tabla por nombre de modelo o forma de acabar.", "Filters the table by model name or finish reason.");
r("#pe-fin", "Enseña todas las peticiones o solo las cortadas o fallidas.", "Shows all requests or only cut-off or failed ones.");
columnas("#sesiones", [["Hora de la petición.", "Time of the request."], ["Modelo que la atendió.", "Model that served it."], ["Tokens de entrada.", "Input tokens."], ["Tokens de entrada que no hubo que leer.", "Input tokens that did not need reading."],
  ["Tokens escritos por el modelo.", "Tokens written by the model."], ["Velocidad leyendo los tokens nuevos del prompt.", "Speed reading the new prompt tokens."], ["Velocidad al generar, sin contar el primer token.", "Generation speed, not counting the first token."],
  ["Segundos hasta el primer token.", "Seconds to first token."], ["Duración total.", "Total duration."], ["Cómo acabó: stop es normal; length, cortada por longitud.", "How it ended: stop is normal; length means cut off by length."]]);
titulo("es-matriz", "Cada medida frente a las demás, para ver cómo se relacionan.", "Each measure against the others, to see how they relate.");
r("label:has(#es-dis)", "Dibujar las peticiones del periodo o las lecturas recientes del equipo.", "Plot the period's requests or the recent hardware readings.");
titulo("es-calor", "Peticiones por día de la semana y hora.", "Requests by weekday and hour.");
titulo("es-hv", "Cuántas peticiones caen en cada tramo de velocidad.", "How many requests fall in each speed range.");
titulo("es-ht", "Cuántas peticiones caen en cada tramo de tiempo hasta el primer token.", "How many requests fall in each time-to-first-token range.");
r(".panel:has(#es-fin) .panel-bar", "Por qué terminaron las peticiones del periodo.", "Why the period's requests ended.");
columnas("#es-fin", [["Forma de acabar.", "How it ended."], ["Cuántas peticiones acabaron así.", "How many requests ended this way."], ["Porcentaje del total.", "Percentage of the total."]]);
titulo("es-ap", "Pasos que dio el agente en cada encargo.", "Steps the agent took on each job.");
titulo("es-at", "Tokens de entrada y salida de cada encargo.", "Input and output tokens of each job.");
r(".panel-bar:has(#es-ae)", "Herramientas que ha usado el agente y, arriba, cómo acabaron los encargos.", "Tools the agent used and, above, how jobs ended.");
columnas("#es-ah", [["Herramienta.", "Tool."], ["Veces usada.", "Times used."], ["Veces que falló, y porcentaje.", "Times it failed, and percentage."]]);
titulo("es-acciones", "Llamadas a las herramientas MCP y órdenes dadas desde el panel.", "Calls to MCP tools and commands issued from the panel.");
columnas("#es-acciones", [["Herramienta u orden.", "Tool or command."], ["Desde dónde se pidió.", "Where it was requested from."], ["Veces.", "Times."], ["Cuántas fallaron.", "How many failed."], ["Duración media.", "Mean duration."], ["Última vez.", "Last time."]]);
r("#es-eq-n", "Minutos con lectura guardada en el periodo.", "Minutes with a stored reading in the period.");
titulo("es-e1", "Temperatura más alta de cada tramo del periodo.", "Highest temperature in each stretch of the period.");
titulo("es-e2", "Vatios medios de las tarjetas.", "Mean card watts.");
titulo("es-e3", "Uso medio de procesador y tarjetas.", "Mean processor and card load.");
titulo("es-e4", "Memoria principal y de tarjeta usada.", "Main and card memory in use.");

// ── Agentes ──
r("#ag-tarea", "El encargo. Di qué debe conseguir y cómo se comprueba que está hecho.", "The job. Say what it must achieve and how to check it is done.");
r("#ag-plantilla, #ch-plantilla", "Textos guardados: elige uno, guarda lo escrito o borra uno.", "Saved texts: pick one, save what you typed or delete one.");
r("#ag-carpeta", "Carpeta en la que trabaja el agente.", "Folder the agent works in.");
r("#ag-modo", "Solo lectura: mira pero no cambia nada. Puede editar: modifica ficheros de la carpeta.", "Read only: looks but changes nothing. Can edit: modifies files in the folder.");
r("label:has(#ag-comandos)", "Deja que ejecute pruebas y órdenes de git que solo consultan.", "Lets it run tests and read-only git commands.");
r("label:has(#ag-pasos)", "Máximo de pasos antes de parar (de 1 a 60).", "Maximum steps before it stops (1 to 60).");
r("#ag-hab label", "Habilidad guardada que se le da al agente para este encargo.", "Saved skill given to the agent for this job.");
r("label:has(#ag-auto)", "El agente añade las habilidades que vea que sirven para el encargo.", "The agent adds the skills that look useful for the job.");
r("label:has(#ag-aprender)", "Al acabar, deja un borrador de habilidad para que lo revises.", "When done, leaves a skill draft for you to review.");
r("#ag-lanzar", "Empieza el trabajo. Se para si cierras el panel.", "Starts the job. It stops if you close the panel.");
r("#ag-cancelar", "Detiene el trabajo elegido.", "Stops the selected job.");
r("#ag-destilar", "Crea un borrador de habilidad a partir del trabajo elegido.", "Creates a skill draft from the selected job.");
r("#ag-mensaje, #ag-continuar", "Da una instrucción más y el trabajo elegido sigue.", "Give one more instruction and the selected job carries on.");
r("#ag-id", "Trabajo elegido.", "Selected job.");
r("#ag-dif-n", "Ficheros que cambió el trabajo elegido y su carpeta.", "Files changed by the selected job and its folder.");
r("#ag-dif summary", "Fichero cambiado, con líneas añadidas y quitadas. Pulsa para ver las diferencias.", "Changed file, with lines added and removed. Click to see the differences.");
r("[data-deshacer]", "Deja este fichero como estaba antes del encargo y guarda una copia de lo que hay.", "Puts this file back as it was before the job and keeps a copy of the current one.");
columnas("#ag-vivo", [["Número de paso.", "Step number."], ["Herramienta o tipo de paso.", "Tool or kind of step."], ["Lo que hizo o contestó.", "What it did or replied."]]);
columnas("#agentes", [["Cuándo empezó.", "When it started."], ["En curso, terminado, cancelado, bloqueado o con error.", "Running, finished, cancelled, blocked or failed."], ["Pasos dados de los permitidos.", "Steps taken out of those allowed."],
  ["Solo lectura o con edición.", "Read only or editing."], ["Tokens de entrada y de salida gastados.", "Input and output tokens spent."], ["El encargo. Pulsa la fila para ver pasos, cambios e informe.", "The job. Click the row to see steps, changes and report."]]);
r("#informe, .panel-bar:has(#informe-titulo)", "Informe final del trabajo elegido. Lo que afirma el modelo no está verificado.", "Final report of the selected job. What the model claims is not verified.");
r(".panel-bar:has(#mem-uso)", "Recuerdos que el agente guarda para otros encargos.", "Notes the agent keeps for later jobs.");
r("#mem-uso", "Espacio usado del índice de memoria y carpeta donde se guarda.", "Memory index space used and folder where it is stored.");
columnas("#memoria", [["Nombre del recuerdo.", "Note name."], ["Clase de recuerdo.", "Kind of note."], ["Fecha.", "Date."], ["De qué trata. Pulsa la fila para leerlo.", "What it is about. Click the row to read it."]]);
r("[data-olvidar]", "Borra este recuerdo. No se puede deshacer.", "Deletes this note. Cannot be undone.");

// ── Modelos, ficha y roles ──
r("#srv-estado", "Estado del servidor XEIRON.", "XEIRON server state.");
r("#srv-arrancar", "Enciende el servidor.", "Starts the server.");
r("#srv-parar", "Apaga el servidor: libera la tarjeta y corta lo que esté generando.", "Stops the server: frees the card and cuts any generation.");
r("#srv-reiniciar", "Apaga el servidor y lo vuelve a encender.", "Stops the server and starts it again.");
r("#mo-buscar", "Filtra los modelos por nombre.", "Filters models by name.");
r("#recargar", "Vuelve a pedir la lista de modelos.", "Requests the model list again.");
columnas("#modelos", [["Modelo en el disco. Las etiquetas dicen si está cargado o tiene ajustes propios, y su firma.", "Model on disk. The tags say whether it is loaded or has its own settings, and its signature."],
  ["Para qué sirve: texto, imagen o codificador.", "What it is for: text, image or encoder."], ["Bits que ocupa de media cada peso. Menos bits, menos memoria.", "Average bits per weight. Fewer bits, less memory."],
  ["Fidelidad de los pesos frente al original, según el certificado del fichero. Más alto es mejor.", "Weight fidelity to the original, per the file's certificate. Higher is better."],
  ["Tamaño del fichero. La barra dice qué parte de la tarjeta supone y si cabe.", "File size. The bar shows what share of the card it is and whether it fits."]]);
r("[data-orden]", "Pulsa para ordenar por esta columna; otra vez para invertir.", "Click to sort by this column; again to reverse.");
r("#modelos .vram", "Tamaño del fichero frente a la memoria de la tarjeta.", "File size against card memory.");
r("#modelos [data-a=ficha]", "Abre sus ajustes de carga y de respuesta.", "Opens its load and reply settings.");
r("#modelos [data-a=cargar]", "Carga el modelo en la tarjeta.", "Loads the model onto the card.");
r("#modelos [data-a=cargar-chat]", "Carga el modelo y abre el chat.", "Loads the model and opens the chat.", true);
r("#modelos [data-a=descargar]", "Libera la memoria de la tarjeta. El fichero sigue en el disco.", "Frees the card memory. The file stays on disk.");
r("#modelos [data-borrar]", "Borra el modelo del disco, tras pedir confirmación.", "Deletes the model from disk, after asking.");
r("#ficha-cerrar", "Vuelve a la lista sin guardar lo que no hayas guardado.", "Back to the list, discarding unsaved changes.");
r(".campo-ficha:has(#ficha-perfil)", "Conjunto de ajustes de partida. Cambiarlo quita los ajustes a mano.", "Starting set of settings. Changing it removes manual settings.");
ficha("ctx", "Tokens que caben entre lo que se envía y la respuesta. Más contexto, más memoria.", "Tokens that fit between input and reply. More context, more memory.");
ficha("vision", "Si puede leer imágenes, y si la parte de visión está siempre en la tarjeta o solo al usarla.", "Whether it can read images, and whether the vision part stays on the card or loads on use.");
ficha("borrador", "Un modelo pequeño propone tokens y el grande los comprueba: responde antes, ocupa más.", "A small model proposes tokens and the big one checks them: faster replies, more memory.");
ficha("kv4", "Guarda el contexto a 4 bits para que quepa más en la misma memoria.", "Stores the context in 4 bits so more fits in the same memory.");
ficha("cache_kv", "Formato de la caché de contexto. Cuanto menor, más contexto cabe.", "Context cache format. The smaller it is, the more context fits.");
ficha("borrador_k", "Cuántos tokens propone el borrador en cada paso.", "How many tokens the draft proposes at each step.");
ficha("razonamiento", "Si piensa antes de responder cuando el programa no indica nada.", "Whether it thinks before replying when the program does not say.");
ficha("esfuerzo", "Cuánto razona antes de contestar.", "How much it reasons before answering.");
ficha("temperatura", "Variedad de las respuestas: 0 elige siempre lo más probable.", "Variety of replies: 0 always picks the most likely.");
ficha("top_p", "Solo considera las opciones más probables hasta sumar esta probabilidad.", "Only considers the likeliest options until they add up to this probability.");
ficha("max_tokens", "Tope de tokens de cada respuesta.", "Token limit for each reply.");
r("#ficha-plan", "Cálculo de si cabe con estos ajustes y la memoria que ocuparía. Es una estimación.", "Whether it fits with these settings and the memory it would take. An estimate.");
r("#ficha-cargado", "Cómo está cargado ahora este modelo.", "How this model is loaded right now.");
r("#ficha-guardar", "Guarda los ajustes. Los de carga se aplican la próxima vez que se cargue.", "Saves the settings. Load settings apply next time it is loaded.");
r("#ficha-cargar", "Guarda y carga el modelo con estos ajustes.", "Saves and loads the model with these settings.");
r("#ficha-nombre, #ficha-nuevo", "Guarda estos ajustes como un perfil con nombre.", "Saves these settings as a named profile.");
r("#ficha-borrar", "Borra el perfil propio elegido.", "Deletes the selected custom profile.");
r(".campo-ficha:has(#rol-ligero)", "Modelo que responde cuando un programa pide «xeiron-light».", "Model that answers when a program asks for “xeiron-light”.");
r(".campo-ficha:has(#rol-pesado)", "Modelo que responde cuando un programa pide «xeiron-heavy».", "Model that answers when a program asks for “xeiron-heavy”.");

// ── Registros ──
r("#lo-buscar", "Enseña solo las líneas que contienen este texto.", "Shows only lines containing this text.");
r("label:has(#lo-ajuste)", "Parte las líneas largas en vez de desplazarlas de lado.", "Wraps long lines instead of scrolling sideways.");
r("#logs td", "Log reciente: nombre, fecha, tamaño y sus últimas 25 líneas. Se miran los 12 más nuevos.", "Recent log: name, date, size and its last 25 lines. The 12 newest are shown.");
r("[data-copiar-log]", "Copia las líneas que se ven.", "Copies the visible lines.");
columnas("#salidas", [["Fichero generado en /outputs (los 15 más recientes).", "File generated in /outputs (the 15 most recent)."], ["Fecha.", "Date."], ["Tamaño.", "Size."]]);
columnas("#eventos", [["Hora.", "Time."], ["Orden dada desde el panel.", "Command issued from the panel."], ["Modelo afectado.", "Model affected."], ["Si fue bien y el detalle.", "Whether it worked, and details."]]);

// ── Inicio ──
r("#in-portada .portada-estado", "Qué hace el servidor ahora.", "What the server is doing now.");
r("#in-titulo", "Modelo cargado, o lo que falta para empezar.", "Loaded model, or what is needed to start.");
r("#in-sub", "Contexto del modelo y si tiene borrador y visión, o la explicación del estado.", "Model context and whether it has draft and vision, or what the state means.");
r("[data-hacer=modelos], [data-hacer=ajustar]", "Abre Modelos para elegir cuál cargar.", "Opens Models to choose which one to load.");
r("[data-hacer=bajar]", "Abre la lista de modelos para descargar.", "Opens the list of models to download.");
r("[data-hacer=chat]", "Abre el chat con el modelo cargado.", "Opens the chat with the loaded model.");
r("#in-pregunta", "Escribe una pregunta y se abre un chat nuevo con ella.", "Type a question and a new chat opens with it.");
tarjeta("in-vram", "Memoria ocupada de la tarjeta, por todos los programas, sobre el total.", "Card memory in use, by all programs, out of the total.");
tarjeta("in-gpu", "Temperatura y porcentaje de uso de la tarjeta.", "Card temperature and load percentage.");
tarjeta("in-toks", "Tokens por segundo al generar: ahora mismo o, en reposo, la media de las últimas peticiones del modelo (hasta 100).", "Generation tokens per second: right now or, when idle, the mean of the model's latest requests (up to 100).");
tarjeta("in-pet", "Peticiones terminadas desde que arrancó el servidor, y cuántas esperan turno.", "Requests finished since the server started, and how many are waiting.");
r("[data-ir=monitor]", "Abre el Monitor con todos los datos en vivo.", "Opens the Monitor with all live data.");
for (const [v, [es, en]] of Object.entries(MENU)) r(`#v-inicio [data-ir="${v}"]`, es, en);
r("[data-chat]", "Abre esta conversación.", "Opens this conversation.");
r("[data-agente]", "Abre este trabajo del agente.", "Opens this agent job.");
r(".dato:has(#in-url)", "Dirección que debes poner en otros programas.", "Address to enter in other programs.");
r(".dato:has(#in-modelo)", "Nombre de modelo que deben pedir: el cargado o «xeiron-heavy».", "Model name they should ask for: the loaded one or “xeiron-heavy”.");
r("[data-copia=in-url], [data-copia=in-modelo]", "Copia el dato al portapapeles.", "Copies the value to the clipboard.");
r("#apagar-modelo", "Apaga el servidor del modelo; el panel sigue abierto.", "Stops the model server; the panel stays open.");
r("#apagar-todo", "Cierra el servidor y el panel, y para trabajos y descargas.", "Closes server and panel, and stops jobs and downloads.");
r("#apagar-no, #be-no", "No hacer nada y cerrar.", "Do nothing and close.");

// ── Chat ──
r("#ch-nuevo", "Empieza una conversación vacía.", "Starts an empty conversation.");
r("#ch-lista [data-c]", "Abre esta conversación.", "Opens this conversation.");
r("#ch-lista [data-x]", "Borra esta conversación.", "Deletes this conversation.", true);
r("label:has(#ch-razonar)", "Si el modelo razona antes de contestar en este chat.", "Whether the model reasons before answering in this chat.");
r("label:has(#ch-temp)", "Variedad de las respuestas: 0 elige siempre lo más probable.", "Variety of replies: 0 always picks the most likely.");
r("label:has(#ch-max)", "Tope de tokens de cada respuesta.", "Token limit for each reply.");
r("#ch-exportar", "Descarga la conversación en Markdown.", "Downloads the conversation as Markdown.");
r("#ch-compactar", "Resume la conversación (de 6 mensajes o más) y abre un chat nuevo con el resumen y los dos últimos mensajes.", "Summarizes the conversation (6 messages or more) and opens a new chat with the summary and the last two messages.");
r("#ch-estado, #ch-firma", "Información del modelo con el que hablas.", "Information about the model you are talking to.");
r("#ch-pie summary, #ch-sistema", "Indicaciones que el modelo tiene presentes en toda la conversación.", "Instructions the model keeps in mind for the whole conversation.");
r("#ch-texto", "Tu mensaje. Intro envía; Mayús+Intro salta de línea.", "Your message. Enter sends; Shift+Enter adds a line.");
r("#ch-ficheros, #ch-adj", "Adjuntar imágenes o ficheros de texto.", "Attach images or text files.");
r("#ch-cola [data-q]", "Quita este mensaje de la cola.", "Removes this message from the queue.");
r("#ch-cola", "Mensajes que se enviarán cuando termine la respuesta.", "Messages to be sent when the reply finishes.");
r("#ch-parar", "Corta la respuesta.", "Stops the reply.");
r("#ch-enviar", "Envía el mensaje; si el modelo está contestando, lo pone en cola.", "Sends the message; if the model is replying, queues it.");
r(".msg .quien", "Quién habla y, en las respuestas, cuándo empezó, su velocidad y si se cortó.", "Who is speaking and, for replies, when it started, its speed and whether it was cut off.");
r(".msg summary", "Lo que el modelo razonó antes de contestar.", "What the model reasoned before answering.");
r("[data-editar]", "Vuelve a escribir este mensaje; se quita lo que venía después.", "Rewrite this message; what came after is removed.");
r("[data-repetir]", "Pide otra respuesta.", "Asks for another reply.");
r("[data-copiar-todo]", "Copia el mensaje entero.", "Copies the whole message.");
r("[data-copiar]", "Copia este bloque de código.", "Copies this code block.");
r("[data-previa]", "Muestra el HTML o SVG aislado y sin red.", "Shows the HTML or SVG sandboxed and offline.");

// ── Tareas, imágenes y orquestadores ──
r("#ta-inst", "Qué debe hacer el modelo con los ficheros.", "What the model should do with the files.");
r("#ta-rutas", "Ficheros que leerá, una ruta por línea.", "Files it will read, one path per line.");
r("#ta-ficheros, #ta-adj", "Adjuntar ficheros de texto (hasta 1 MB cada uno).", "Attach text files (up to 1 MB each).");
r("label:has(#ta-razonar)", "El modelo razona antes de responder.", "The model reasons before replying.");
r("#ta-hacer", "Ejecuta la tarea con el modelo.", "Runs the task with the model.");
r("#ta-resp", "Respuesta del modelo. No está verificada.", "Model reply. Not verified.");
r("#pr-nombre", "Nombre de la tarea programada.", "Name of the scheduled task.");
r("#pr-tipo", "Tarea: el modelo lee ficheros. Agente: trabaja en una carpeta, solo leyendo.", "Task: the model reads files. Agent: works in a folder, read only.");
r("label:has(#pr-hora)", "Hora del día a la que se ejecuta.", "Time of day it runs.");
r("label:has(#pr-cada)", "O cada cuántos minutos se repite (mínimo 5).", "Or how often it repeats, in minutes (at least 5).");
r("#pr-inst", "Qué debe hacer cada vez.", "What it should do each time.");
r("#pr-donde", "Dónde trabaja: una carpeta o varias rutas.", "Where it works: a folder or several paths.");
r("#pr-guardar", "Guarda la tarea programada.", "Saves the scheduled task.");
columnas("#pr-lista", [["Nombre.", "Name."], ["Tarea o agente.", "Task or agent."], ["Cuándo se ejecuta.", "When it runs."], ["Lo último que devolvió.", "What it last returned."]]);
r("#pr-lista [data-activa]", "Detiene o reanuda esta tarea.", "Pauses or resumes this task.");
r("#pr-lista [data-borrar]", "Borra esta tarea programada.", "Deletes this scheduled task.");
r("#im-estado", "Estado de ComfyUI e imágenes en espera.", "ComfyUI state and images waiting.");
r("#im-prompt", "Descripción de la imagen.", "Description of the image.");
r("#im-neg", "Lo que no quieres que aparezca; solo en modelos con CFG.", "What you do not want to appear; CFG models only.");
r("#im-flujo", "Flujo de ComfyUI: el modelo de imagen que se usa.", "ComfyUI workflow: the image model used.");
r("label:has(#im-an)", "Ancho en píxeles.", "Width in pixels.");
r("label:has(#im-al)", "Alto en píxeles.", "Height in pixels.");
r("label:has(#im-pa)", "Pasos de generación; vacío usa los del flujo.", "Sampling steps; empty uses the workflow's.");
r("label:has(#im-se)", "Con la misma semilla y ajustes sale la misma imagen.", "Same seed and settings give the same image.");
r("#im-ir", "Genera la imagen.", "Generates the image.");
r("#im-galeria a", "Abre la imagen a tamaño completo.", "Opens the image full size.");
r("#or-lista .panel-bar", "Programa agente detectado y si está en marcha.", "Detected agent program and whether it is running.");
r("#or-lista .tag", "Estado de la conexión de este programa con XEIRON.", "State of this program's connection to XEIRON.");
r("#or-lista table:has(th:nth-child(4)) :is(th, td)", "Lo que este programa ha gastado por modelo: llamadas y tokens de entrada y salida.", "What this program has used per model: calls and input and output tokens.");
r("#or-lista table :is(th, td)", "Tareas de este programa: título, estado y agente.", "Tasks of this program: title, state and agent.");
r("label:has([data-pd])", "Al conectar, dejar el modelo local como el suyo por defecto.", "When connecting, make the local model its default.");
r("[data-conectar]", "Añade el modelo cargado y las herramientas XEIRON a su configuración, guardando antes una copia.", "Adds the loaded model and the XEIRON tools to its configuration, saving a copy first.");
r("#or-tarea", "Tarea que hará el orquestador.", "Task for the orchestrator.");
r("#or-cual", "Qué programa la hace.", "Which program does it.");
r("#or-carpeta", "Carpeta en la que trabaja.", "Folder it works in.");
r("#or-enviar", "Envía la tarea.", "Sends the task.");
columnas("#or-trabajos", [["Cuándo empezó.", "When it started."], ["Programa que la hace.", "Program doing it."], ["Estado.", "State."], ["La tarea. Pulsa la fila para ver su salida.", "The task. Click the row to see its output."], ["Duración, o cancelar si sigue.", "Duration, or cancel if still running."]]);
r("[data-cancela]", "Detiene esta tarea.", "Stops this task.");
r("#or-frag summary", "Configuración para pegar en otro programa.", "Configuration to paste into another program.");
r("[data-copia=openai], [data-copia=mcp], [data-copia=openclaw]", "Copia este fragmento.", "Copies this snippet.");

// ── Aprendizaje ──
r("#bu-q, #bu-ir", "Busca en chats, encargos del agente y habilidades.", "Searches chats, agent jobs and skills.");
columnas("#bu-res", [["De dónde sale.", "Where it comes from."], ["Título. Pulsa para abrirlo.", "Title. Click to open it."], ["Fragmento encontrado.", "Matching excerpt."]]);
columnas("#ha-lista", [["Habilidad. Pulsa para editarla.", "Skill. Click to edit it."], ["Un borrador no se usa hasta aprobarlo.", "A draft is not used until approved."]]);
r("#ha-nombre", "Nombre de la habilidad.", "Skill name.");
r("#ha-texto", "Instrucciones que recibirá el agente.", "Instructions the agent will receive.");
r("#ha-guardar", "Guarda la habilidad y la deja lista para usarse.", "Saves the skill and makes it ready to use.");
r("#ha-borrar", "Borra la habilidad con ese nombre.", "Deletes the skill with that name.");

// ── Bajar modelos ──
r("#ba-pausar", "Pausa la descarga; luego se puede continuar.", "Pauses the download; you can resume it later.");
r("#ba-refrescar", "Vuelve a leer la lista de Hugging Face.", "Reads the Hugging Face list again.");
r("#ba-texto, #ba-marcha .bar", "Avance de la descarga: bajado, velocidad y tiempo que queda.", "Download progress: downloaded, speed and time left.");
r("#ba-nota", "Espacio libre en disco y memoria de tu tarjeta.", "Free disk space and your card's memory.");
columnas("#ba-lista", [["Modelo publicado y su firma.", "Published model and its signature."], ["Tamaño de la descarga.", "Download size."], ["Si cabe en tu tarjeta estando vacía.", "Whether it fits your card when empty."]]);
r("[data-ba=bajar]", "Descarga el modelo y comprueba su SHA-256.", "Downloads the model and checks its SHA-256.");
r("[data-ba=descartar]", "Borra lo bajado a medias.", "Deletes the partial download.");

// ── Benchmark ──
r("#be-modelo", "Modelos que se van a medir. Con Ctrl o Mayús marcas varios.", "Models to measure. Use Ctrl or Shift to select several.");
r("[data-be-ir=rapida]", "Una medida con 32K de contexto, sin y con borrador, sin y con imagen, más preguntas de comprobación.", "One measurement with 32K of context, without and with draft, without and with image, plus check questions.");
r("[data-be-ir=completa]", "Repite cada medida y añade 64K. Tarda bastante más.", "Repeats each measurement and adds 64K. Takes much longer.");
r("#be-vivo", "Ver lo que está escribiendo el modelo durante la prueba.", "Watch what the model writes during the test.");
r("#be-parar, #vi-parar", "Cancela la prueba; no se guarda nada.", "Cancels the test; nothing is saved.");
r("#be-seguir", "Mide los modelos que quedaban del lote.", "Measures the remaining models of the batch.");
r("#be-olvidar", "Olvida el lote; lo ya medido se conserva.", "Drops the batch; what was measured is kept.");
r("#be-texto, #be-marco", "Qué prueba está haciendo y cuánto lleva.", "Which test is running and how far along it is.");
r("#be-titulo, #be-equipo", "Modelo medido y equipo en el que se midió.", "Measured model and the computer it ran on.");
r("#be-avisos", "Si las repeticiones se parecen lo bastante para fiarse.", "Whether repetitions agree well enough to trust.");
const CIFRA = " Mediana, y debajo mínimo y máximo.", CIFRA_EN = " Median, with minimum and maximum below.";
columnas("#be-pruebas", [["Contexto lleno y si usa borrador o imagen.", "Filled context and whether draft or image is used."], ["Si se pudo medir; pasa el ratón por la etiqueta para ver el motivo.", "Whether it could be measured; hover the tag for the reason."],
  ["Tokens por segundo escribiendo texto." + CIFRA, "Tokens per second writing text." + CIFRA_EN], ["Tokens por segundo escribiendo JSON (código en pruebas antiguas)." + CIFRA, "Tokens per second writing JSON (code in old tests)." + CIFRA_EN],
  ["Tokens por segundo leyendo el prompt." + CIFRA, "Tokens per second reading the prompt." + CIFRA_EN], ["Milisegundos en procesar la imagen." + CIFRA, "Milliseconds to process the image." + CIFRA_EN], ["Máxima memoria de tarjeta ocupada.", "Peak card memory in use."]]);
r("#be-salud", "Preguntas con respuesta conocida para comprobar que el modelo contesta bien.", "Questions with known answers to check the model replies correctly.");
r(".cuerpo:has(> #be-fichero)", "Dónde se ha guardado el resultado.", "Where the result was saved.");
r("#be-informe", "Crea un informe HTML con los resultados guardados.", "Builds an HTML report with the saved results.");
r("#be-informe-ver, #be-informe-ruta", "Informe creado.", "Report created.");
columnas("#be-tabla", [["Cuándo se midió.", "When it was measured."], ["Modelo y firma.", "Model and signature."], ["Prueba rápida o completa.", "Quick or full test."], ["Tokens por segundo generando texto a 32K sin borrador.", "Tokens per second generating text at 32K without draft."],
  ["Tokens por segundo generando texto a 32K con borrador.", "Tokens per second generating text at 32K with draft."], ["Tokens por segundo leyendo el prompt a 32K sin borrador.", "Tokens per second reading the prompt at 32K without draft."], ["Preguntas de comprobación acertadas.", "Check questions answered correctly."]]);
r("[data-be=ver]", "Enseña el detalle de este resultado.", "Shows this result in detail.");
r("[data-be=enviar]", "Envía el resultado a XEIRON; antes ves exactamente qué se envía.", "Sends the result to XEIRON; you first see exactly what is sent.");
r("[data-be=borrar]", "Borra este resultado.", "Deletes this result.");
r("#be-json", "Todo lo que se va a enviar.", "Everything that will be sent.");
r("label:has(#be-nombre)", "Nombre o apodo que acompaña al reporte; puede quedar vacío.", "Name or nickname sent with the report; may be left empty.");
r("#be-si", "Envía el reporte.", "Sends the report.");
r("#vi-volver", "Vuelve a la tabla de resultados.", "Back to the results table.");
r("#vi-etapa, #vi-cab .vi-via", "Etapa de la prueba y avance.", "Test stage and progress.");
r("#vi-tiempo", "Porcentaje hecho y tiempo transcurrido.", "Percentage done and time elapsed.");
r("#vi-term", "Lo que el modelo escribe durante la prueba.", "What the model writes during the test.");
const vivo = (id, es, en) => r(`#vi-nums > div:has(#${id})`, es, en);
vivo("vi-toks", "Tokens por segundo de la petición en curso.", "Tokens per second of the current request.");
vivo("vi-leer", "Velocidad de lectura de la última petición que leyó más de 5000 tokens.", "Reading speed of the last request that read more than 5000 tokens.");
vivo("vi-texto", "Tokens por segundo de la última medida de texto.", "Tokens per second of the last text measurement.");
vivo("vi-json", "Tokens por segundo de la última medida de JSON.", "Tokens per second of the last JSON measurement.");
vivo("vi-gpu", "Porcentaje de uso de la tarjeta.", "Card load percentage.");
vivo("vi-temp", "Temperatura de la tarjeta.", "Card temperature.");
vivo("vi-w", "Consumo de la tarjeta.", "Card power draw.");
vivo("vi-vram", "Memoria de tarjeta usada y total, en GiB.", "Card memory used and total, in GiB.");
vivo("vi-ctx", "Tokens de la petición en curso frente al contexto.", "Tokens of the current request against the context.");
r(".caja:has(#vi-g)", "Velocidad de generación durante la prueba.", "Generation speed during the test.");
r("#vi-lista", "Preguntas de comprobación: acertadas, falladas o pendientes.", "Check questions: passed, failed or pending.");

// ── Ajustes ──
r("label:has(#cfg-encender)", "Al abrir XEIRON con su acceso directo, carga el modelo solo.", "When XEIRON is opened from its shortcut, loads the model by itself.");
r("label:has(#cfg-activar)", "Si arrancas el servidor a mano, abre también este panel.", "If you start the server by hand, also start this panel.");
r("label:has(#cfg-navegador)", "En ese caso, además abre la ventana del panel.", "In that case, also open the panel window.");
r("#cfg-acceso", "Crea en el escritorio un acceso directo a XEIRON.", "Creates a XEIRON shortcut on the desktop.");
r("#aj-guardar", "Guarda los ajustes cambiados.", "Saves the changed settings.");
r("#aj-reiniciar", "Reinicia el servidor para aplicar los cambios.", "Restarts the server to apply the changes.");
r("#aj-nota", "Si quedan cambios por guardar o aplicar.", "Whether changes remain to be saved or applied.");
campo("XEIRON_AUTO_LOAD", "Modelo que se pone en la tarjeta al encender el servidor.", "Model put on the card when the server starts.");
campo("XEIRON_AUTOARRANQUE", "Si otro programa usa una herramienta de XEIRON con el servidor apagado, se enciende solo.", "If another program uses a XEIRON tool while the server is off, it starts by itself.");
campo("XEIRON_CTX", "Tokens de contexto con que se cargan los modelos sin ajuste propio.", "Context tokens for models without their own setting.");
campo("XEIRON_VARIANT", "Con o sin borrador y caché reducida, para los modelos que lo admiten.", "With or without draft and reduced cache, for models that support it.");
campo("XEIRON_VISION", "Si los modelos cargan la parte que lee imágenes, y cuándo.", "Whether models load the image-reading part, and when.");
campo("XEIRON_THINKING", "Si razonan antes de responder cuando nadie dice otra cosa.", "Whether they reason before replying unless told otherwise.");
campo("XEIRON_KV_DTYPE", "Formato en que Muse guarda el contexto.", "Format in which Muse stores the context.");
campo("XEIRON_PREFIJO_RAM_GB", "Memoria principal reservada para conversaciones aparcadas.", "Main memory set aside for parked conversations.");
campo("XEIRON_DESCARGA_MIN", "Libera la tarjeta tras este rato sin peticiones.", "Frees the card after this long without requests.");
campo("XEIRON_DEFAULT_MAX_TOKENS", "Tope de respuesta cuando el programa no pide otro.", "Reply limit when the program does not ask for another.");
campo("XEIRON_HOST", "Si el servidor acepta conexiones solo de este equipo o de la red.", "Whether the server accepts connections from this computer only or the network.");
campo("XEIRON_PORT", "Puerto en el que escucha el servidor.", "Port the server listens on.");
campo("PANEL_HOST", "Si el panel se puede ver solo en este equipo o desde la red.", "Whether the panel can be seen only here or from the network.");
campo("PANEL_PORT", "Puerto en el que escucha el panel.", "Port the panel listens on.");
campo("PANEL_COMFYUI_URL", "Dónde está ComfyUI, para la vista Imágenes.", "Where ComfyUI is, for the Images view.");
campo("XEIRON_AGENTE_LOGS", "Dónde se guardan los trabajos del agente.", "Where agent jobs are stored.");
campo("XEIRON_AGENTE_MEMORIA", "Dónde guarda el agente sus recuerdos.", "Where the agent keeps its notes.");
campo("XEIRON_TAREA_MAX_CARACTERES", "Límite de texto que admite una tarea sobre ficheros.", "Text limit for a file task.");
campo("XEIRON_MTP_K", "Cuántos tokens propone el borrador de Qwen 27B en cada paso.", "How many tokens the Qwen 27B draft proposes per step.");
campo("XEIRON_VISION_MAX_PX", "Las imágenes mayores se reducen antes de leerlas.", "Larger images are shrunk before reading.");
campo("XEIRON_PREFIX_CACHE", "Reutiliza lo ya leído de una conversación.", "Reuses what was already read of a conversation.");
campo("XEIRON_REPETICION", "Con borrador, propone en bloque texto que ya está en la conversación.", "With a draft, proposes whole runs of text already in the conversation.");
campo("XEIRON_TENSOR", "Usa los tensor cores de la tarjeta al comprobar el borrador.", "Uses the card's tensor cores when checking the draft.");
campo("XEIRON_KV_TRANSF", "Transforma la caché antes de comprimirla. Apagarlo empeora la calidad.", "Transforms the cache before compressing it. Turning it off lowers quality.");
campo("XEIRON_GEMM_INT8", "Cálculo en enteros de 8 bits al leer el prompt.", "8-bit integer math when reading the prompt.");
campo("XEIRON_FUSION_Q35", "Junta operaciones en la familia Qwen para ganar velocidad.", "Merges operations in the Qwen family for speed.");
campo("XEIRON_MONITOR_ATENCION", "Permite el mapa de atención del Monitor.", "Enables the attention map in the Monitor.");
campo("XEIRON_MAX_SEQ_LEN", "Contexto de reserva del servidor.", "Server fallback context.");
campo("XEIRON_VRAM_LIBRE_MIN_MB", "Memoria de tarjeta que debe haber libre para encender el servidor automáticamente.", "Free card memory required to start the server automatically.");
campo("XEIRON_ESPERA_ARRANQUE_S", "Cuánto se espera a que el servidor arranque antes de darlo por fallido.", "How long to wait for the server to start before giving up.");
campo("XEIRON_SERVER_URL", "Dirección a la que se conectan el panel y las herramientas.", "Address the panel and tools connect to.");
campo("PANEL_INTERVALO", "Cada cuánto lee el panel el estado.", "How often the panel reads the status.");
campo("PANEL_HISTORIAL", "Cuántas lecturas guarda el panel para las gráficas en vivo.", "How many readings the panel keeps for the live charts.");
campo("XEIRON_AGENTE_PYTHON", "Intérprete de Python con el que el agente ejecuta pruebas.", "Python interpreter the agent uses to run tests.");
campo("PANEL_BENCHMARK_URL", "Dirección a la que se envían los reportes del benchmark.", "Address benchmark reports are sent to.");
r("#aj-campos .campo", "Ajuste añadido a mano en el fichero de configuración.", "Setting added by hand to the configuration file.");

// ── Títulos de apartado y lo demás ──
const TITULOS = [
  ["Encargar un trabajo al agente", "El agente lee, edita y prueba en una carpeta según lo que pidas.", "The agent reads, edits and tests in a folder as you ask."],
  ["Trabajos del agente", "Encargos hechos y en curso.", "Past and running jobs."],
  ["En vivo", "Pasos del trabajo elegido según ocurren.", "Steps of the selected job as they happen."],
  ["Cambios en los ficheros", "Lo que el trabajo elegido ha modificado.", "What the selected job modified."],
  ["Al abrir XEIRON", "Qué pasa al arrancar XEIRON.", "What happens when XEIRON starts."],
  ["Ajustes generales", "Opciones guardadas para servidor, panel y agente.", "Saved options for server, panel and agent."],
  ["Modelo de arranque", "Qué se carga al encender.", "What gets loaded on start."],
  ["Valores generales de los modelos", "Lo que usan los modelos sin ajuste propio.", "Used by models without their own settings."],
  ["Conexión", "Direcciones y puertos.", "Addresses and ports."],
  ["Agente", "Carpetas y límites del agente.", "Agent folders and limits."],
  ["Buscar en lo ya hecho", "Búsqueda en chats, encargos y habilidades.", "Search across chats, jobs and skills."],
  ["Habilidades", "Instrucciones guardadas que se dan al agente.", "Saved instructions given to the agent."],
  ["Modelos publicados de XEIRON", "Lista de la cuenta oficial en Hugging Face.", "List from the official Hugging Face account."],
  ["Benchmark", "Mide la velocidad de un modelo siempre del mismo modo.", "Measures a model's speed, always the same way."],
  ["Resultados guardados", "Medidas hechas en este equipo.", "Measurements made on this computer."],
  ["Peticiones", "Una fila por petición desde que arrancó el servidor.", "One row per request since the server started."],
  ["Generar una imagen", "Usa ComfyUI, que comparte la tarjeta con el modelo.", "Uses ComfyUI, which shares the card with the model."],
  ["Qué puedes hacer", "Accesos a las vistas principales.", "Shortcuts to the main views."],
  ["Últimas conversaciones", "Chats recientes.", "Recent chats."],
  ["Últimos trabajos del agente", "Encargos recientes.", "Recent agent jobs."],
  ["Usarlo desde otros programas", "Datos para conectar programas compatibles con la API.", "Details to connect API-compatible programs."],
  ["Servidor", "El servidor que tiene el modelo en la tarjeta.", "The server that holds the model on the card."],
  ["Modelos .xeiron", "Modelos que hay en el disco.", "Models on disk."],
  ["Modelo ligero y modelo pesado", "Qué modelo responde a cada nombre genérico.", "Which model answers to each generic name."],
  ["Memoria por programa", "Programas que más memoria usan.", "Programs using the most memory."],
  ["Discos", "Espacio de las unidades.", "Drive space."],
  ["Capas", "Una fila por capa del modelo.", "One row per model layer."],
  ["Encargar una tarea", "La hace Hermes u OpenClaw con sus herramientas.", "Done by Hermes or OpenClaw with their tools."],
  ["Conectar cualquier otro", "Configuración para otros programas.", "Configuration for other programs."],
  ["Logs recientes (/logs)", "Últimas líneas de los ficheros de log.", "Last lines of the log files."],
  ["Salidas recientes (/outputs)", "Ficheros generados hace poco.", "Recently generated files."],
  ["Eventos del panel", "Cargas y descargas hechas desde el panel.", "Loads and unloads made from the panel."],
  ["Tarea sobre ficheros", "El modelo lee los ficheros y responde.", "The model reads the files and replies."],
  ["Tareas programadas", "Se repiten solas, sin cambiar nada; solo con el servidor encendido y el panel abierto.", "Run on their own, changing nothing; only with server on and panel open."],
];
r("h2", e => {
  const texto = e.textContent.trim();
  const t = TITULOS.find(([n]) => texto === n || texto === IDIOMA.T(n));
  return t ? [t[1], t[2]] : null;
});
r("#mo-trozos-n", "Reparto del contexto en trozos: cuántos son de prompt y cuántos generados.", "Context split into chunks: how many are prompt and how many generated.");
r("#ba-lista .tag", "Este modelo ya está en tu disco.", "This model is already on your disk.");
r("#be-tabla .tag", "Este resultado ya se envió a XEIRON.", "This result was already sent to XEIRON.");
r("#be-lote-texto", "Modelos de la última tanda que quedaron sin medir.", "Models of the last batch left unmeasured.");
r("#aj-campos summary", "Opciones que rara vez hace falta cambiar.", "Options you rarely need to change.");
r("#logs th", "Fichero de log y sus últimas líneas.", "Log file and its last lines.");

r("#eq-vram1 .zonas i, #eq-vram1 .zonas-ley span", "Memoria de la segunda tarjeta que ocupa cada programa, o la que queda libre.", "Second card memory used by each program, or what is left free.");
r("#mo-zonas .zonas i, #mo-zonas .zonas-ley span", "Memoria de una parte del modelo, o de la caché del contexto (KV).", "Memory of one part of the model, or of the context cache (KV).");
r("#ba-lista h2", "Modelo base; en la tabla, sus variantes.", "Base model; the table lists its variants.");
r("#ba-lista :is(th, td):last-child", "Bajarlo, o si ya lo tienes.", "Download it, or whether you already have it.");
r("#modelos :is(th, td):last-child", "Acciones sobre este modelo.", "Actions for this model.");
r("#be-tabla :is(th, td):last-child", "Acciones sobre este resultado.", "Actions for this result.");
r("#memoria :is(th, td):last-child", "Olvidar este recuerdo.", "Forget this note.");

r("#eq-zram .zonas i, #eq-zram .zonas-ley span", "Memoria principal que usa esta parte o este programa.", "Main memory used by this part or program.");

// ── La ventana ──
const estilo = document.createElement("style");
estilo.textContent = `#ayuda-globo{position:fixed;inset:auto;margin:0;overflow:visible;max-width:min(340px,calc(100vw - 16px));padding:8px 11px;border-radius:9px;border:1px solid var(--line);background:var(--surface);color:var(--ink);font-size:12.5px;line-height:1.45;font-weight:400;text-transform:none;letter-spacing:normal;white-space:pre-line;pointer-events:none;box-shadow:0 8px 24px rgba(0,0,0,.35)}
#ayuda-globo span{display:block;margin-top:5px;color:var(--muted)}`;
document.head.appendChild(estilo);
const globo = document.createElement("div");
globo.id = "ayuda-globo"; globo.popover = "manual"; globo.setAttribute("role", "tooltip"); globo.setAttribute("data-notr", "");
document.body.appendChild(globo);

let clave = "", espera = 0, x = 0, y = 0, quitados = [];
// Mientras sale la ventana se apartan los title, para que el navegador no enseñe encima el suyo
function apartar(e) {
  for (; e && e !== document.body; e = e.parentElement) {
    const t = e.getAttribute("title"); if (t === null) continue;
    e.dataset.ayudaTitulo = t; e.removeAttribute("title"); quitados.push(e);
  }
}
function devolver() {
  for (const e of quitados) { if (!e.hasAttribute("title")) e.setAttribute("title", e.dataset.ayudaTitulo); delete e.dataset.ayudaTitulo; }
  quitados = [];
}
function explicacion(e) {
  let propio = "";
  for (; e && e !== document.body; e = e.parentElement) {
    propio ||= e.getAttribute("title") || "";
    for (const [sel, es, en, solo] of REGLAS) {
      if (!e.matches(sel)) continue;
      const par = typeof es === "function" ? es(e) : [es, en];
      if (par) return { texto: par[IDIOMA.actual === "en" ? 1 : 0], extra: solo ? "" : propio };
    }
  }
  return propio ? { texto: propio, extra: "" } : null;
}
function ocultar() { clearTimeout(espera); clave = ""; if (globo.matches(":popover-open")) globo.hidePopover(); }
function cerrar() { ocultar(); devolver(); }
function ensenar(info) {
  globo.textContent = info.texto;
  if (info.extra && info.extra !== info.texto) { const s = document.createElement("span"); s.textContent = info.extra; globo.appendChild(s); }
  if (globo.matches(":popover-open")) globo.hidePopover();
  globo.showPopover();                                     // se vuelve a abrir para quedar por encima de un diálogo abierto después
  const w = globo.offsetWidth, h = globo.offsetHeight;
  globo.style.left = Math.max(8, Math.min(x + 12, innerWidth - w - 8)) + "px";
  globo.style.top = Math.max(8, y + 20 + h > innerHeight ? y - h - 12 : y + 20) + "px";
}
function apuntar(objetivo) {
  devolver();
  const info = objetivo instanceof Element ? explicacion(objetivo) : null;
  if (!info) return ocultar();
  apartar(objetivo);
  const nueva = info.texto + "\n" + info.extra;
  if (nueva === clave) return;                              // sigue sobre lo mismo (o se ha repintado debajo): no parpadea
  const abierta = globo.matches(":popover-open");
  ocultar(); clave = nueva;
  espera = setTimeout(() => ensenar(info), abierta ? 60 : 450);
}
document.addEventListener("pointerover", ev => { if (ev.pointerType === "touch") return; x = ev.clientX; y = ev.clientY; apuntar(ev.target); });
document.addEventListener("pointermove", ev => { x = ev.clientX; y = ev.clientY; }, { passive: true });
document.addEventListener("focusin", ev => { if (!ev.target.matches(":focus-visible")) return; const c = ev.target.getBoundingClientRect(); x = c.left; y = c.bottom - 12; apuntar(ev.target); });
document.addEventListener("focusout", cerrar);
document.documentElement.addEventListener("pointerleave", cerrar);
// Antes de que actúe un clic o una tecla, cada title vuelve a su sitio (la ventana de la firma lo usa)
for (const ev of ["pointerdown", "keydown", "scroll"]) addEventListener(ev, cerrar, true);
})();
