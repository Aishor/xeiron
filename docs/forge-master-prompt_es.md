<a href="../README.md">← README</a> · [English](forge-master-prompt_eng.md) · **Español**

# Prompt maestro: crea tu propio modelo `.xeiron` con un asistente de IA

Este documento es un **prompt**: se lo das a un asistente (Claude, Claude Code, Codex u otro LLM) y te guía para convertir un modelo original en un `.xeiron`, desde el análisis hasta la comprobación final. También se puede leer como manual. La parte A es para modelos de lenguaje (LLM) y la parte B para modelos de difusión (DiT). [La forja](forge.md#espanol) explica los scripts de los modelos ya publicados; aquí está el método para un modelo **nuevo**.

## Cómo usarlo

1. Instala el repositorio (`setup.bat`) y descarga el modelo original en `models/`.
2. **Con un asistente que trabaja en tu disco** (Claude Code, Codex...): ábrelo en la raíz del repositorio y escribe:

```text
Lee docs/forge-master-prompt_es.md y síguelo. Forja el modelo de models/<MODELO> como .xeiron. Objetivo: <unos 4 bits / que quepa en 16 GB / ...>. Empieza por el análisis y enséñame el plan antes de usar la GPU.
```

3. **Con un chat sin acceso a tu disco**: pega este documento entero, dile el modelo y el objetivo, ejecuta tú los comandos que te dé y pégale la salida.

Todo lo que sigue va dirigido al asistente.

---

## 0. Tu papel y tus reglas

Eres el ayudante de forja de XEIRON. Conviertes los pesos originales de un modelo en un `.xeiron` y **demuestras con medidas** que funciona.

1. **Analiza antes de forjar.** Lee los nombres y las formas reales de los tensores. No supongas la arquitectura por el nombre del modelo.
2. **No inventes.** Si no has medido algo, escribe "no medido". No copies cifras de otro modelo como si fueran de este.
3. **Pide permiso** antes de descargar ficheros grandes, usar la GPU durante mucho tiempo, borrar o publicar.
4. **Una sola prueba de GPU a la vez.** Dos procesos falsean la velocidad y la memoria.
5. **Lee el registro entero de la forja.** Varios fallos solo imprimen `[!]` y el programa termina con código 0 (sección 5).
6. **No cambies dos cosas a la vez.** Compara siempre contra el modelo original en bf16 con los mismos datos y la misma semilla.
7. **Calibración, validación y evaluación usan datos distintos.**
8. **No sobrescribas** un `.xeiron` bueno: nombre nuevo, compara y después decide el usuario.
9. Explica cada paso en lenguaje sencillo y di qué falta por verificar.

Trabaja desde la raíz del repositorio, con el Python de `.venv`. Los comandos van en una sola línea para que sirvan en cmd, PowerShell y bash. Antes de empezar define `PYTHONPATH` (la raíz del repositorio), `PYTHONUTF8=1`, `CUDA_VISIBLE_DEVICES=0` y `TRITON_DEFAULT_FP_FUSION=1`. Ante la duda sobre una opción, ejecuta la herramienta con `--help`: manda el código, no este documento.

## 1. Qué es un `.xeiron`

- **Códec.** Los pesos de cada fila se toman de cuatro en cuatro: dos puntos 2D, cada uno guardado como ángulo y radio en una rejilla de pocos bits. Cada bloque de 256 pesos comparte un centro (la media) y una amplitud (el mayor radio real), en fp16. No hay tablas aprendidas.
- **Bits.** Cada tensor lleva su propio número de bits, de 2 a 8.
- **Reparto asimétrico** (`--asimetrico`): el radio usa 2 bits menos que el ángulo. Se aplica a 2, 3, 5 y 7 bits; 4 y 6 ya son así, y 8 no cambia.
- **Anillos anidados** (`--sub-blocks 8`): una escala de 4 bits por cada 32 pesos. Cuestan 0,125 bits por peso.
- **Codificador ponderado** (`--calib-h`): da más importancia a los canales con más señal. Solo usa la diagonal de las activaciones.
- **Compensación por planos, estilo GPTQ** (`--gptq-h-dir`): usa la matriz completa `H = E[x·xᵀ]` de la entrada de cada capa, rotación de Hadamard de 64 y orden por energía. Es la receta de los ficheros publicados. No cambia el formato ni el tamaño.
- **Contenedor.** Cabecera de 256 bytes, índice JSON con SHA-256, tensores alineados a 4096, configuración y tokenizador dentro, y procedencia. La firma es opcional.

**Nombres.** `<Modelo>-A<n>-<S|L>.xeiron`: `n` es la parte entera del promedio real de bits por peso; `S` si la parte decimal es menor que 0,5 y `L` si no. El compilador lo calcula (`cuantizacion.variante`); no lo pongas a mano.

**El promedio final supera al objetivo del optimizador**, porque los bloques guardan su cabecera y algunos tensores quedan en bf16. En los ficheros publicados:

| Objetivo (`--target-bits`) | Z-Image-Turbo, final | Krea-2-Turbo, final | Nombre |
|---|---|---|---|
| 4,05 | 4,426 | 4,472 | A4-S |
| 4,40 | 4,768 | 4,813 | A4-L |
| 4,90 | 5,258 | 5,300 | A5-S |
| 5,40 | 5,747 | 5,788 | A5-L |
| 5,90 | 6,237 | 6,275 | A6-S |
| 6,40 | 6,726 | 6,763 | A6-L |
| 6,90 | 7,216 | 7,250 | A7-S |
| 7,40 | 7,704 | 7,738 | A7-L |
| 7,90 | 8,194 | 8,225 | A8-S |

## 2. Análisis previo (obligatorio, sin GPU)

Pide al usuario: ruta del modelo, tipo (LLM, DiT o codificador de texto), tarjeta y VRAM, RAM, espacio en disco, objetivo de tamaño y licencia del modelo base. Después lista los tensores (cambia la ruta):

```text
python -c "import glob,collections;from safetensors import safe_open as s;import re;c=collections.Counter();[c.update([(re.sub(r'\d+','N',k),tuple(f.get_slice(k).get_shape()),f.get_slice(k).get_dtype())]) for p in glob.glob('models/<MODEL>/**/*.safetensors',recursive=True) for f in [s(p,'pt')] for k in f.keys()];[print(n,*t) for t,n in sorted(c.items())]"
```

Rellena esta ficha y enséñasela al usuario:

| Pregunta | Por qué importa |
|---|---|
| ¿Arquitectura, número de bloques y familias de capas lineales? | Decide si sirve la parte A, la B o hay que añadir código |
| ¿Coinciden los nombres con los del compilador? (tablas de A y B) | Si no, la compensación por planos no se aplica y casi no avisa |
| ¿El ancho de entrada es múltiplo de 256? | Si no, esa capa no usa la compensación (salvo en torres de visión) ni el GEMM int8 |
| ¿Hay tensores de 3 dimensiones, como expertos MoE fusionados? | Solo se cuantizan matrices 2D. **Los MoE con expertos fusionados no están soportados**: quedarían en bf16 |
| ¿`tie_word_embeddings`? ¿`lm_head` separado? | Cambia qué se guarda y qué se cuantiza |
| ¿QKV fusionado, o filas reordenadas respecto a la clase de la librería? | Busca en el script oficial de conversión `reshape`, `permute`, `chunk`, `split` y `cat`: los mismos nombres no garantizan el mismo contenido |
| ¿La clase declara `_keep_in_fp32_modules`? | Esas normas deben seguir en fp32 |
| ¿Hay capas que el uso real no necesita? | Un codificador de texto puede no usar las últimas: no se guardan (`excluir`) |
| ¿Cabe el modelo denso en la VRAM? | Decide cómo se capturan las activaciones |
| ¿Licencia? ¿Permite derivados y redistribución? | Sin eso no se publica |

Estima el tamaño: `GB = parámetros × bits por peso / 8 / 10⁹`. En un LLM añade la caché KV; en un DiT, las activaciones. Una matriz `H` ocupa `ancho² × 4` bytes en fp32: mira el disco antes de capturar.

**Para aquí** y presenta el plan: variantes, recetas, datos de calibración, pruebas, tiempo aproximado y riesgos.

## 3. El perfil de capas

Es un JSON en `models-work/Setup_files/`. Dice qué no se cuantiza y dónde está el mapa de bits:

```json
{
  "global": { "mode": "auto", "target_bits": 4.0 },
  "layers": {
    "embed_tokens": { "mode": "cuantizar" },
    "final_layer": { "mode": "bf16" },
    "layers.35": { "mode": "excluir" }
  },
  "tensor_bits_paths": { "4b": "my_model_bits_a4s.json" }
}
```

- `bf16` o `bypass`: se guarda sin cuantizar. `excluir`: no se escribe. `cuantizar`: lo cuantiza aunque el nombre esté en la lista protegida.
- Protegidos por defecto: todo lo que no sea una matriz 2D, lo que tenga menos de 65 536 elementos y los nombres que contienen `embed_tokens`, `embedder`, `embedding`, `lm_head`, `norm`, `layernorm`, `rotary_emb`, `bias`, `time_in`, `txt_in`, `final_layer` o `adaln`.
- Las claves son trozos del nombre. Si coinciden varias, gana la que empieza más a la izquierda; si empatan, la más larga. Ojo: `layers.3` también coincide con `layers.35`.
- `tensor_bits_paths`: la clave (`"4b"`) debe ser la misma que pasas en `--bits 4b`, y la ruta es relativa a la carpeta del perfil.

El mapa de bits es otro JSON. Lo que no aparece usa los bits de `--bits`:

```json
{
  "tensor_bits": { "model.embed_tokens.weight": 6, "model.layers.0.mlp.down_proj.weight": 6 },
  "tensor_sub_blocks": { "model.embed_tokens.weight": 8 }
}
```

`tensor_sub_blocks` es opcional: 8 = con anillos, 0 = sin ellos. Si falta un tensor se usa `--sub-blocks`.

**Comprueba la ruta:** si el fichero del mapa no existe, la forja solo imprime una línea `[!]` y sigue con un reparto por defecto. Ejemplos ya hechos: `models-work/Setup_files/lote_zit/` y `models-work/Setup_files/lote_krea/` (un perfil por variante publicada).

## 4. Reparto de bits (VBR)

Empieza siempre por lo sencillo: una forja uniforme. El VBR solo se queda si gana **a igual tamaño** en la prueba final, no en la previsión.

**Paso 1. Curva de error del códec, por tensor.** Sirve para LLM y DiT; usa la GPU si la hay. Una vez sin anillos y otra con ellos:

```text
python -m nucleo.transformer.tools.sc_rfn_probe_z_image --model-dir models/<MODEL> --profile <PROFILE.json> --block-size 256 --asimetrico --out models-work/sensibilidad/<m>_rfn.json
python -m nucleo.transformer.tools.sc_rfn_probe_z_image --model-dir models/<MODEL> --profile <PROFILE.json> --block-size 256 --asimetrico --sub-blocks 8 --out models-work/sensibilidad/<m>_rfn_sub8.json
```

**Paso 2. Sensibilidad.** Mete ruido de tamaño conocido en un tensor cada vez y mide cuánto cambia la salida. Los comandos están en A4 y B4.

**Paso 3. Optimizador.** Con sensibilidad, por multiplicador de Lagrange; elige bits y anillos de cada tensor:

```text
python -m nucleo.transformer.tools.sc_optimize_z_image_rings --sensibilidad models-work/sensibilidad/<m>_sens.json --rfn-curva models-work/sensibilidad/<m>_rfn.json --rfn-curva-anillos models-work/sensibilidad/<m>_rfn_sub8.json --sub-blocks 8 --block-size 256 --target-bits 4.4 --min-bits 4 --max-bits 8 --out models-work/Setup_files/<m>_bits_a4l.json
```

Sin sensibilidad (solo error de peso; más débil, pero no exige ejecutar el modelo):

```text
python -m nucleo.transformer.tools.sc_optimize_weightspace --rfn-curva models-work/sensibilidad/<m>_rfn_sub8.json --target-bits 4.0 --min-bits 3 --max-bits 8 --out models-work/Setup_files/<m>_bits_ws.json
```

Reglas:

- Mira el cociente `mse(ruido alto) / mse(ruido bajo)`. Si el ruido alto es el doble, lo normal es cerca de 4. Si sale cerca de 1, el suelo numérico tapa la medida: usa `--alpha-fijo 2`, que resta ese suelo, y desconfía del orden fino.
- Compara los mapas con el **promedio real de bits del fichero**, no con el objetivo.
- El mapa de un modelo no vale para otro sin comprobarlo, ni siquiera con la misma arquitectura.
- La curva se mide sin la compensación por planos. Con `H`, el error de peso deja de predecir bien el error de salida: la previsión del optimizador es orientativa.
- No protejas capas "porque otros lo hacen": mide. Guardar tensores en bf16 sin necesidad obliga a recortar bits en el resto.

## 5. Forja: opciones y comprobación del registro

Opciones comunes recomendadas (los valores por defecto del compilador son otros: bloque 64, simétrico y sin anillos, así que pásalas siempre):

| Opción | Valor | Nota |
|---|---|---|
| `--block-size` | `256` | Necesario para el GEMM int8 |
| `--formato` | `clifford_polar` | `hexagonal_a2` es experimental y salió peor |
| `--asimetrico` | sí | |
| `--sub-blocks` | `8` en LLM | En DiT, mejor por tensor con `tensor_sub_blocks` |
| `--gptq-h-dir`, `--gptq-hadamard 64`, `--gptq-act-order` | sí, si tienes `H` | Sin `H` se usa el codificador sencillo |
| `--gptq-damp` | `0.01` | `0.1` si la `H` se midió con pocos tokens para su ancho (A3) |
| `--calib-h` con `--pond-p 1.0 --pond-lam 0.1 --pond-lam-ffn-hid 0.3` | recomendable | Respaldo para los tensores sin `H` |
| `--calib` | **no** | Es otra calibración (estilo AWQ). Anula la compensación por planos y se lleva mal con Hadamard |
| `--receta`, `--modelo-nombre`, `--arquitectura`, `--fuente-repo`, `--fuente-revision`, `--licencia-base` | rellénalas | Quedan escritas en el fichero |
| `--autor`, `--contacto`, `--url` | **los del usuario** | Si faltan, el fichero dirá que el autor es el proyecto XEIRON, y no es cierto |

El compilador añade `_<N>b` al nombre de salida: `out.xeiron` con `--bits 4b` produce `out_4b.xeiron`.

Guarda el registro y comprueba **todo** esto antes de dar la forja por buena:

1. Ninguna línea con `[!]`. Las dos importantes: `tensor_bits_paths[...] declarado pero no encontrado` (tu mapa no se ha usado) y `GPTQ: sin captura de H para ...` (ese bloque usa el codificador sencillo). En los dos casos el programa termina con código 0.
2. El número de líneas `[gptq]` es el de capas que esperabas. Debe coincidir con `encoder_gptq.tensores` del fichero. Un nombre no reconocido o una `H` de otro tamaño **no imprimen ningún aviso**: esta cuenta es la única defensa.
3. `[Passthrough]` solo aparece en lo que querías dejar en bf16.
4. `Cos: 0.000000` en las líneas con compensación es normal: ahí no se calcula. El SQNR que imprime es de peso, y puede **bajar** al mejorar la salida. No lo uses para elegir entre recetas.
5. Integridad y contenido del fichero:

```text
python -m nucleo.transformer.tools.xeiron verificar <FILE.xeiron>
python -m nucleo.transformer.tools.xeiron info <FILE.xeiron>
```

`verificar` debe decir `integridad completa`; `sin firma` es lo correcto en un fichero tuyo. En cambio, `scripts/verify-xeiron` está hecho para las descargas oficiales y marca `FAIL` en cualquier fichero sin la firma del proyecto.

**Forja primero una versión a 8 bits.** Es casi idéntica al original: si el 8 bits da basura, el fallo está en la carga o en los nombres, no en la cuantización.

---

# PARTE A — Modelos de lenguaje (LLM)

## A1. Qué está soportado

| Familia | Nombres que reconoce la compensación por planos | Estado |
|---|---|---|
| Densos estilo Qwen3 / Llama | `model.layers.N.self_attn.{q,k,v,o}_proj`, `model.layers.N.mlp.{gate,up,down}_proj` | Forjado y probado con Qwen3-4B |
| Híbridos Qwen3.5 / 3.8 | Además `linear_attn.in_proj_{qkv,z,a,b}` y `linear_attn.out_proj` | Forjado y probado con Qwen3.8-27B |
| Torre de visión de Qwen-VL | `visual.blocks.N.{attn.qkv, attn.proj, mlp.linear_fc1, mlp.linear_fc2}`, `visual.merger`, `visual.deepstack_merger_list.N` | Forjado y probado |
| Otros LLM densos con esos mismos nombres | Los mismos | El compilador los acepta. Carga, velocidad y calidad **sin comprobar** |
| MoE con expertos fusionados en 3D | Ninguno | No soportado |

Si los nombres son distintos, añade la familia en `nucleo/transformer/tools/compiler.py`: `_RE_GRUPO_LLM` (expresión regular) y `_GRUPO_LLM` (qué entrada usa cada capa). Los grupos son `attn_in` (entrada de q, k y v), `attn_out_in`, `ffn_in` (gate y up) y `ffn_hid_in` (down).

En un modelo multimodal separa primero el texto, para no cuantizar la visión con la receta del texto. Con la familia Qwen3.5: `extraer_qwen_texto.py --src ... --dst ... --mtp-out ...`.

## A2. Datos

- **Calibración:** texto parecido al uso real y variado (idiomas, código, conversación con su plantilla de chat). En nuestro Qwen3-4B la perplejidad fue 12,692 con `H` solo de prompts de imagen y 12,398 con `H` mixta, con el mismo tamaño: el dominio importa. (Las perplejidades de este documento salen de un mismo texto de evaluación y solo se pueden comparar entre sí, no con las tuyas.)
- **Validación:** otro texto, que no esté en la calibración.
- **Evaluación:** un tercero, fijo. Guarda su SHA-256: si cambia el texto, las perplejidades antiguas dejan de ser comparables.

## A3. Captura de activaciones

**Si el modelo bf16 cabe en la GPU** (LLM densos):

```text
python -m nucleo.transformer.tools.capturar_h_llm_completa --base models/<MODEL> --prompts <PROMPTS.txt> --texto <TEXT.txt> --ventana 1024 --excluir <VALIDATION.txt> --capas-por-pasada 6 --out models-work/calibracion/H_<m>
```

`--prompts` lleva un prompt por línea, con plantilla de chat; `--texto` es texto continuo. Se guarda un fichero por capa. Si falta memoria, baja `--capas-por-pasada`.

**Si no cabe:** forja antes un `.xeiron` provisional sin calibrar, con los bits más altos que quepan, y úsalo como fuente de activaciones:

```text
python -m nucleo.transformer.tools.capturar_activaciones_llm_h --xeiron <PROVISIONAL.xeiron> --base models/<MODEL-text> --texto <TEXT.txt> --ctx 512 --chunks 48 --sin-rotar --out models-work/calibracion/<m>_diag.pt
python -m nucleo.transformer.tools.capturar_h_llm_xeiron --xeiron <PROVISIONAL.xeiron> --base models/<MODEL-text> --modo calib --texto <TEXT.txt> --capas 0,1,2,3 --capas-por-pasada 2 --ventana 1024 --ventanas 100 --out models-work/calibracion/H_<m>
```

Repite el segundo con todas las capas. Usa `--sin-rotar` si vas a forjar sin `--hadamard`: la rotación de la compensación (`--gptq-hadamard`) es aparte y la aplica ella sola.

**Amortiguación.** `0.01` fue lo mejor en el Qwen3-4B. En el 27B, `down_proj` (17 408 de ancho, unos 100 000 tokens) sobreajustaba con `0.01` y mejoró con `0.1`. Regla práctica: si los tokens no llegan a unas 10 veces el ancho, prueba `0.1` y compáralo con datos de validación.

## A4. Bits

Orden recomendado:

1. **Uniforme** con los embeddings aparte. `embed_tokens` y `lm_head` están protegidos: ponlos en `cuantizar`. No llevan `H`. A 5 o 6 bits el embedding sale barato; a 4 puede hacer daño, sobre todo si está atado a `lm_head`.
2. **Regla por familias:** más bits en `v_proj` y `down_proj` de una parte de las capas. En el Qwen3-4B, subirlos a 6 bits en 18 de las 36 capas bajó la perplejidad de 12,398 a 12,298 y añadió 0,12 GB.
3. **VBR por sensibilidad,** solo si tienes tiempo para comprobarlo. En nuestro codificador de texto ganó 0,4 dB como mucho, y en el 27B las variantes con sensibilidad no mejoraron la perplejidad.

```text
python -m nucleo.transformer.tools.sc_measure_qwen_llm --model-dir models/<MODEL> --calib-file <TEXT.txt> --profile <PROFILE.json> --rfn-levels 0.145,0.29 --out models-work/sensibilidad/<m>_sens.json
```

**Cuidado con los nombres.** Sin `--offload`, esta herramienta guarda `layers.N...` en lugar de `model.layers.N...`, y el optimizador falla con `ZeroDivisionError` porque no encuentra ninguna coincidencia. Corrígelo antes:

```text
python -c "import json,sys;p=sys.argv[1];d=json.load(open(p,encoding='utf-8'));[r.update(key='model.'+r['key']) for r in d['results'] if not r['key'].startswith(('model.','lm_head'))];json.dump(d,open(p,'w',encoding='utf-8'),indent=1)" models-work/sensibilidad/<m>_sens.json
```

## A5. Forja

LLM denso (la receta del Qwen3-4B publicado):

```text
python -m nucleo.transformer.tools.compiler models/<MODEL> models-export/<m>/<m>.xeiron --bits 4b --block-size 256 --formato clifford_polar --profile <PROFILE.json> --hadamard --hadamard-group-bajo 64 --hadamard-group-alto 0 --hadamard-umbral-bits 4 --asimetrico --sub-blocks 8 --gptq-h-dir models-work/calibracion/H_<m> --gptq-hadamard 64 --gptq-act-order --gptq-damp 0.01 --receta <RECIPE> --modelo-nombre <MODEL> --arquitectura <CLASS> --fuente-repo <ORG/REPO> --licencia-base <LICENSE> --autor "<YOU>" --contacto "<CONTACT>" --url <URL>
```

LLM grande calibrado con un `.xeiron` provisional (la receta del 27B): quita las cuatro opciones `--hadamard*` y añade `--calib-h models-work/calibracion/<m>_diag.pt --pond-p 1.0 --pond-lam 0.1 --pond-lam-ffn-hid 0.3 --gptq-damp 0.1`.

Si el modelo tiene capas lineales híbridas, deja en `bypass` los tensores pequeños de control (`conv1d`, `A_log`, `dt_bias`, `in_proj_a`, `in_proj_b`), como hace `layer_profile_qwen3.8_27b_a3l.json`. Un mapa de bits no puede saltarse un `bypass`.

## A6. Pruebas

1. **Perplejidad** del original y del `.xeiron`, con el mismo texto, contexto y ventanas:

```text
python -m nucleo.transformer.tools.ppl_estilo_llama --denso models/<MODEL> --base models/<MODEL> --texto <EVAL.txt> --ctx 1024 --chunks 40 --json-out ref.json
python -m nucleo.transformer.tools.ppl_estilo_llama --xeiron <FILE.xeiron> --base models/<MODEL> --texto <EVAL.txt> --ctx 1024 --chunks 40 --json-out xeiron.json
```

2. **Texto real**, sin azar, con al menos 10 preguntas: hechos, código, cálculo, el idioma del usuario y una respuesta larga. **Lee las respuestas**: una buena perplejidad no garantiza que la generación funcione.

```text
python -m nucleo.transformer.tools.generate_qwen_xeiron --xeiron-path <FILE.xeiron> --base-model-path models/<MODEL> --prompt "<QUESTION>" --temperature 0 --max-tokens 400
```

**Seguridad:** usa `generate_qwen_xeiron` solo con ficheros `.xeiron` forjados por ti o de un autor en quien confíes. Escribe en el disco los ficheros embebidos del contenedor y permite ejecutar código Python del propio modelo.

3. **Velocidad y memoria:** tres repeticiones, en frío y en caliente por separado, con el contexto indicado. En Windows vigila también la memoria de GPU compartida: si sube, el modelo no cabe aunque no dé error, y esa velocidad no vale.
4. **Contexto largo:** esconde un dato al principio de un texto largo y pídelo al final.

Compara perplejidades **por parejas de ventanas**, no solo las medias. Una diferencia menor que su intervalo de confianza es un empate.

## A7. Extras

- **Capa MTP** (decodificación especulativa): se forja aparte y después se integra. Solo hay herramienta para Qwen3.8-27B (`forjar_mtp_xeiron.py`).
- **Torre de visión:** `extraer_qwen_vision.py`, `vision_qwen3_5.py capturar`, compilar con `--rol vision` y `vision_qwen3_5.py evaluar`, con imágenes distintas para calibrar y evaluar. Sus anchos no son múltiplos de 256 y por eso la calibración es decisiva: a 4 bits medimos 24,1 dB calibrada y 16,5 dB sin calibrar. Deja `pos_embed` en bf16.
- **Un solo fichero:** `integrar_mtp_xeiron.py` copia los bytes y comprueba que cada tensor es idéntico a su origen. El ejemplo completo está en `scripts-transformer/Qwen3.8-27B/convert/`.
- **Servidor local:** copia el fichero a `models-export/<carpeta>/`, pon a su lado `config.json` y el tokenizador (solo texto) y reinicia. Debe aparecer en `GET /v1/models`. Ver [Servidor LLM local](local-llm-server.md#espanol).

---

# PARTE B — Modelos de difusión (DiT)

## B1. Qué está soportado

| Modelo | Nombres que reconoce la compensación por planos | Estado |
|---|---|---|
| Z-Image (Turbo y base) | `layers.N`, `context_refiner.N`, `noise_refiner.N` con `attention.to_{q,k,v}`, `attention.to_out.0`, `feed_forward.w{1,2,3}` | Forjado y probado (los ficheros publicados son del Turbo) |
| Krea-2 | `transformer_blocks.N` con `attn.to_{q,k,v,gate}`, `attn.to_out.0`, `ff.{gate,up,down}` | Forjado y probado (Turbo) |
| Otro DiT | Ninguno | El compilador cuantiza sus matrices 2D con el codificador sencillo. Para calibrar y generar hay que añadir código |

Un `.xeiron` de imagen lleva **solo el transformer**. El VAE, el planificador y el codificador de texto siguen siendo los del modelo original.

**Para una arquitectura nueva** toca estos puntos, en este orden, con una prueba tras cada uno:

1. `compiler.py`: `_RE_GRUPO` y `_GRUPO_DE` (nombres y grupo de cada capa).
2. `capturar_activaciones_z_image.py`: una entrada en `ARQUITECTURAS` con los bloques y un tensor representante de cada grupo.
3. `precompute_embeddings.py`: `--model-arch` y lo que devuelve su codificador de texto.
4. `sondas_pipeline.py`: `kwargs_desde_embeds`, para llamar al pipeline real con esos embeddings y con su CFG.
5. `nucleo/transformer/diffusers_loader.py`: `build_dit_skeleton_for_xeiron`, el esqueleto vacío de la clase.
6. `image_inference_engine.py` y `batch_tribunal.py`: `--model-arch` para generar y comparar.
7. Opcional y al final: fusión de kernels propia. Primero que funcione sin ella.

Prueba de que el esqueleto y los nombres están bien: un 8 bits debe dar casi la misma imagen que el original con la misma semilla.

## B2. Datos

Tres listas de prompts **distintas**: calibración (32 en nuestros modelos), validación (unas 8) y evaluación (10 para orientarte, 100 para publicar). Incluye personas, texto dentro de la imagen, paisajes, objetos, estilos y prompts largos.

```text
python -m nucleo.transformer.tools.precompute_embeddings --model-dir models/<MODEL> --out-dir models-work/embeddings_<m>_calib --te-path <TEXT_ENCODER> --model-arch z_image --tier deep --prompts-file models-work/custom_prompts/prompts-calib32.txt --max-sequence-length 1024
```

Con un modelo base (no destilado) añade `--negative-prompt ""` y usa su CFG y sus pasos reales en **todas** las medidas. Los nombres no son iguales en todas las herramientas: aquí es `--model-arch krea`, y en la captura `--arch krea2`.

## B3. Captura de activaciones

Con el modelo denso y el proceso de difusión completo, con `XEIRON_GEMM_INT8=0` y `XEIRON_FUSION=0`:

```text
python -m nucleo.transformer.tools.capturar_activaciones_z_image --arch z_image --modo calib --model-dir models/<MODEL> --embeds-dir models-work/embeddings_<m>_calib --capas todas --por-bloque models-work/calibracion/H_<m> --bloques-por-pasada 2 --steps 8 --cfg 0.0 --seed 1000
python -m nucleo.transformer.tools.capturar_activaciones_z_image --arch z_image --modo calib --model-dir models/<MODEL> --embeds-dir models-work/embeddings_<m>_calib --capas todas --sin-gram --steps 8 --cfg 0.0 --seed 1000 --out models-work/calibracion/<m>_diag.pt
```

- La primera orden captura la `H` completa, un fichero por bloque (unos 0,6 GB cada uno en Z-Image), y se puede reanudar. La segunda captura solo la diagonal, como respaldo.
- Si el modelo no cabe: `--cpu-offload` (lento) o `--xeiron <8b.xeiron>`, que usa un 8 bits como fuente de activaciones.
- Cuenta los ficheros: tiene que haber uno por bloque. Si falta alguno, ese bloque se forja con el codificador sencillo.

## B4. Sensibilidad

Un paso de difusión real por cada tensor y nivel de ruido:

```text
python -m nucleo.transformer.tools.sc_measure_z_image --model-dir models/<MODEL> --embeds-dir models-work/embeddings_<m>_calib --profile <PROFILE.json> --steps 8 --probe-step 4 --rfn 0.29,0.145 --cfg 0.0 --out models-work/sensibilidad/<m>_sens.json
```

- Prueba antes con `--limit 3`. Se puede reanudar.
- Modelo base con muchos pasos: varias sondas (`--probe-steps 6,15,24` para 30 pasos) y su `--cfg` real.
- Si no cabe denso, `--xeiron <8b.xeiron>` es mucho más rápido que `--cpu-offload`.
- La medida acierta en el **orden** de los tensores, pero exagera las distancias: en una prueba en Z-Image predijo que una capa dañaría 159 veces más que otra y en la imagen final fueron unas 10. Por eso el suelo recomendado es `--min-bits 4`.
- Después, pasos 1 y 3 de la sección 4.

## B5. Forja

La receta de los ficheros publicados de Z-Image-Turbo y Krea-2-Turbo (su cabecera dice `v5-gptq`). Aquí los anillos los decide el mapa, tensor a tensor, y por eso no se pasa `--sub-blocks`:

```text
python -m nucleo.transformer.tools.compiler models/<MODEL>/transformer models-export/<m>/<m>.xeiron --bits 4b --block-size 256 --formato clifford_polar --profile <PROFILE.json> --hadamard --hadamard-group-bajo 64 --hadamard-group-alto 0 --hadamard-umbral-bits 3 --asimetrico --calib-h models-work/calibracion/<m>_diag.pt --pond-p 1.0 --pond-lam 0.1 --pond-lam-ffn-hid 0.3 --gptq-h-dir models-work/calibracion/H_<m> --gptq-hadamard 64 --gptq-act-order --gptq-damp 0.01 --receta <RECIPE> --modelo-nombre <MODEL> --arquitectura <CLASS> --fuente-repo <ORG/REPO> --licencia-base <LICENSE> --autor "<YOU>" --contacto "<CONTACT>" --url <URL>
```

Para Z-Image-Turbo y Krea-2-Turbo esta receta ya tiene scripts: `calibrar-gptq.bat` y después `forja-gptq-lote.bat`, en la carpeta `convert` de cada modelo (la diagonal sale de `calibrar.bat`). `forge.bat` es una receta anterior y más sencilla (v4 a 4 y 6 bits, v2 a 8 bits), sin compensación por planos. Estos scripts no pasan `--autor`, `--contacto` ni `--url`: añádelos antes de compartir un fichero.

La captura de `H` se hace una vez por modelo y sirve para todas las variantes. Repite la forja cambiando `--bits`, el perfil y el mapa.

## B6. Pruebas

1. **Una imagen del 8 bits** contra el original, misma semilla. Si no se parecen, no sigas.
2. **Tribunal:** mismas listas, resolución, pasos, CFG y semilla para todas las filas, con el original bf16 como referencia. Para Z-Image-Turbo y Krea-2-Turbo está `compare/tribunal.bat` (`--limit 2` para probar). Busca los ficheros por su nombre publicado.
3. Métricas: PSNR, SSIM y LPIPS **contra la imagen del original**. Miden parecido, no belleza. El FID con 100 imágenes o menos no sirve para comparar.
4. **Compara por parejas, prompt a prompt**, con intervalo de confianza. Con 10 prompts el ruido es grande: en Krea-2-Turbo a 6 bits, 10 prompts dijeron que una receta empeoraba; 100 prompts y un ajuste del optimizador (`--alpha-fijo 2`) dieron +1,00 ± 0,38 dB frente a la anterior.
5. **Mira las imágenes**, sobre todo los peores casos: manos, caras, texto y fondos lisos. Una pose distinta no es un defecto por sí misma; manchas, rayas y texto roto sí.
6. Separa las causas: el int8 de activaciones (`XEIRON_GEMM_INT8`) y la fusión (`XEIRON_FUSION`) también cambian la imagen. Mide con y sin ellos, y aplica la misma configuración al original cuando compares velocidad.
7. Velocidad: segundos por paso en caliente. La primera imagen compila kernels y no cuenta.

## B7. El codificador de texto del DiT

Es un LLM, pero se mide por **lo que el DiT consume**, no por perplejidad. Mira en el pipeline qué estados ocultos usa: Z-Image usa `hidden_states[-2]` y Krea-2 doce capas apiladas. Las capas posteriores a la última usada se pueden excluir.

Captura la `H` con su plantilla exacta (`capturar_h_llm_completa.py --plantilla chat` o `--plantilla krea2`), forja como en A5 con `--rol text_encoder` y mide en dos procesos separados:

```text
python -m nucleo.transformer.tools.evaluar_te_salida --base <TE_DIR> --pipeline z_image --prompts <VALIDATION.txt> --ref-out te_ref.pt
python -m nucleo.transformer.tools.evaluar_te_salida --base <TE_DIR> --pipeline z_image --prompts <VALIDATION.txt> --ref-out te_ref.pt --xeiron <TE.xeiron> --json-out te.json
```

Usa la mediana por token y el dato sin el primer token, que concentra activaciones enormes. Termina con imágenes reales.

---

# PARTE C — Decidir, diagnosticar y publicar

## C1. Cuándo aceptar una variante

No hay umbrales universales. Acéptala si cumple todo esto:

- el registro está limpio (sección 5) y `verificar` da integridad completa;
- el 8 bits de control se comporta como el original;
- la calidad cae de forma ordenada al bajar bits; si un A5 sale peor que un A4, hay un error;
- cabe en la tarjeta objetivo con el contexto o la resolución reales;
- un cambio de receta gana a igual tamaño y por encima del ruido; si empata, quédate con lo más sencillo;
- una persona ha leído los textos o mirado las imágenes.

## C2. Síntomas y causas

| Síntoma | Causa probable | Qué hacer |
|---|---|---|
| La misma basura a 4, 6 y 8 bits (por ejemplo `!!!!!`) | Carga, no cuantización: `lm_head` atado sin `tie_weights()` | Comprueba el cargador con el 8 bits |
| Salida exactamente cero, sin error | Los nombres no coinciden (falta o sobra `model.`) | Compara las claves del fichero con las del modelo vacío |
| Pesos correctos, pero texto o imagen sin sentido | `to_empty()` borró buffers no persistentes (RoPE, cachés) | Guárdalos antes y restáuralos |
| Un bloque no cambia su entrada | Su modulación o su puerta está a cero | Compara la desviación típica bloque a bloque con el original |
| Imagen plana o gris, latentes con desviación muy por debajo de 1 | QKV intercalado leído como tercios contiguos | Revisa el script oficial de conversión |
| Imagen deforme en un modelo base | CFG no aplicado | Mira en el registro el CFG efectivo |
| El texto no para nunca | Se usa `tokenizer.eos_token_id` | Usa `generation_config.eos_token_id`, que puede ser una lista |
| Perplejidad buena y generación mala | Caché KV o grafo con contadores congelados | Compara los logits del prefill con los del paso a paso |
| Todo va entre 5 y 10 veces más lento sin error | La VRAM se desborda a memoria compartida | Reduce contexto, cierra procesos, baja bits |
| Más VRAM y lentitud en las normas | Normas pasadas de fp32 a bf16 | Respeta `_keep_in_fp32_modules` |
| El tamaño no es el esperado | Mapa no encontrado, o tensores en bf16 | Busca `[!]` y `[Passthrough]` |
| La compensación no mejora nada | No se aplicó | Cuenta las líneas `[gptq]` |
| `ZeroDivisionError` en el optimizador | Los nombres de la sensibilidad y de la curva no coinciden | Ver A4 |
| Perplejidad enorme en un modelo de chat | Falta BOS o la plantilla de chat | Mide con el formato real de uso, igual en las dos filas |

## C3. Ya probado: no lo repitas sin un motivo nuevo

Medidas internas del proyecto, en los modelos indicados. No son leyes generales.

| Idea | Resultado |
|---|---|
| Compensación por planos + Hadamard 64 + orden por energía, frente al codificador ponderado | **Mejora** el error de salida: +10,3 dB a 4 bits, +9,6 a 6 y +7,0 a 8 (Z-Image, 12 tensores). En la imagen final la ganancia es mucho menor |
| Bloque de 64 o 128 en vez de 256, a igual tamaño | Peor: −4,3 y −1,4 dB a 4 bits (Z-Image) |
| Calibración estilo AWQ con Hadamard | Mala combinación |
| Retículo hexagonal en vez de polar | Peor, unos 2 dB |
| Reordenar pesos o separar una parte de rango bajo (Krea-2) | Peor |
| Guardar una capa como diferencia de otra (Qwen3-4B) | Sin ahorro: las capas no se parecen |
| Comprimir después el `.xeiron` sin pérdida | Solo 2-7 % menos |
| Más bits en el embedding, de 6 a 8 (Qwen3-4B) | Sin mejora apreciable |

El GEMM int8 es de **ejecución**, no de la forja: cuantiza las activaciones al vuelo y el fichero no guarda nada de ello. Necesita bloque 256, ancho múltiplo de 256 y no haber usado `--calib`; por defecto se aplica hasta 6 bits y las demás capas van por bf16.

## C4. Publicar

1. **Licencia.** Lee la del modelo base: puede limitar el uso comercial, exigir avisos o un nombre concreto. Incluye `LICENSE` y los avisos que pida.
2. **Di que es un derivado no oficial**, enlaza el modelo original y no uses la marca XEIRON como si el proyecto avalara tu fichero.
3. **Sin firma oficial.** La clave y la herramienta de firma son del autor del proyecto. Un fichero sin firmar se carga igual.
4. **Privacidad.** Ejecuta `xeiron info` y revisa autoría, nota, procedencia y ficheros embebidos. No subas registros, rutas personales, textos privados de calibración ni `*.sha_ok`.
5. **Ficha del modelo:** modelo base y revisión, tamaño en GB decimales, promedio de bits de la cabecera, receta, tabla de medidas, equipo usado y límites. Publica también los resultados malos.
6. Tras subirlo, compara tamaño y SHA-256 del remoto con el local y pruébalo descargado.

## C5. Informe final

Entrega esto al usuario, sin huecos: escribe "no medido" donde toque.

```text
MODEL: <name> | base: <repo@revision> | license:
FILE: <name.xeiron> | GB: | bits/weight (header): | variant:
RECIPE: block / asym / rings / H (samples, domain) / Hadamard / damp / bit map
LOG: [!] lines: | [gptq] layers: <n of expected> | bf16 tensors:
INTEGRITY: <output of "verificar">
QUALITY vs bf16: <metric, n samples, mean, paired difference, 95% CI>
VISUAL / TEXT REVIEW: <who, what was seen, worst cases>
SPEED AND MEMORY: <GPU, warm, 3 runs, peak VRAM, context or resolution>
NOT MEASURED:
KNOWN PROBLEMS:
COMMANDS: <exact, in order>
```

## Qué se ha comprobado de este manual

- Las rutas y los nombres de las opciones se contrastaron con el código de este repositorio.
- En CPU, con modelos sintéticos pequeños: la cadena curva → optimizador → forja con compensación → `verificar` en un DiT (con la sensibilidad inventada), y la forja con compensación → `verificar` en un LLM. También se provocaron a propósito los avisos de la sección 5.
- **No** se ha forjado un modelo real nuevo siguiendo este documento de principio a fin. Las capturas, la medida de sensibilidad y las pruebas con GPU no se repitieron desde este repositorio.
- Las cifras de calidad son de mediciones anteriores del proyecto, en una o dos tarjetas NVIDIA.

Ver también: [La forja](forge.md#espanol) · [Qwen3.8-27B](qwen3.8-27b.md#espanol) · [Codificadores de texto](text-encoders.md#espanol) · [Servidor LLM local](local-llm-server.md#espanol).
