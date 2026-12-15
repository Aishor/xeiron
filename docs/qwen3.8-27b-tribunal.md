# Tribunal Qwen3.8-27B: variantes XEIRON (2026-12-15)

RTX 5070 Ti 16 GB, Windows 11. Sin GGUF ni llama.cpp ni bf16 (unos 54 GB, no cabe). Cifras propias en una sola máquina; las comparaciones independientes son bienvenidas.

## Ficheros y perplejidad

| Variante | Tamano (GB) | bits/peso | MTP | Perplejidad (ctx 1024, 40 ventanas) |
|---|---|---|---|---|
| A3-S | 11,78 | 3,384 | 4b | 5,631 |
| A3-L | 13,07 | 3,756 | 4b | 5,471 |
| A3-G16 | 13,21 | 3,797 | 4b | 5,458 |
| A4-S | 14,83 | 4,263 | 4b | 5,393 |

## Velocidad de generacion (tok/s)

Media de las corridas por punto (n), con minimo-maximo. **NO CABE**: la prueba llena la VRAM o pasa a memoria compartida; su velocidad no cuenta.

| Variante | Modo | Contexto | tok/s | min-max | n | VRAM usada (GB) |
|---|---|---|---|---|---|---|
| A3-S | mtp | 3000 | 84,5 | 84,2-84,8 | 3 | 14,8 |
| A3-S | mtp | 8000 | 62,8 | 62,8-62,9 | 3 | 16,8 |
| A3-S | mtp-kv4 | 3000 | 113,6 | 113,0-114,1 | 3 | 14,4 |
| A3-S | mtp-kv4 | 32000 | 100,4 | 100,2-100,7 | 3 | 14,3 |
| A3-L | mtp | 3000 | 87,6 | 87,5-87,8 | 3 | 16,1 |
| A3-L | mtp | 8000 | NO CABE | | 3 | 17,1 |
| A3-L | mtp-kv4 | 3000 | 109,7 | 109,5-109,9 | 3 | 15,7 |
| A3-L | mtp-kv4 | 32000 | 95,6 | 95,4-95,8 | 3 | 15,7 |
| A3-G16 | mtp | 3000 | 92,8 | 92,6-93,0 | 3 | 16,2 |
| A3-G16 | mtp | 8000 | NO CABE | | 3 | 17,1 |
| A3-G16 | mtp-kv4 | 3000 | 116,3 | 116,1-116,5 | 3 | 15,8 |
| A3-G16 | mtp-kv4 | 32000 | 88,5 | 88,5-88,5 | 3 | 15,8 |
| A4-S | mtp | 3000 | 88,0 | 87,8-88,1 | 3 | 17,1 |
| A4-S | mtp | 8000 | NO CABE | | 3 | 17,1 |
| A4-S | mtp-kv4 | 3000 | 111,2 | 111,1-111,4 | 3 | 17,1 |
| A4-S | mtp-kv4 | 8000 | 100,9 | 100,8-100,9 | 3 | 17,0 |
| A4-S | mtp-kv4 | 32000 | NO CABE | | 3 | 17,1 |

## Texto: diez preguntas frente al modo normal (greedy)

Mide si MTP y la cache de 4 bits cambian la respuesta respecto al modo normal del mismo fichero, no la calidad frente a una referencia. Un texto no identico no es un texto peor.

| Variante | Modo | Identicos | Prefijo comun medio | Similitud de palabras (F1) |
|---|---|---|---|---|
| A3-S | mtp | 6/10 | 68 % | 92 % |
| A3-S | kv4 | 2/10 | 39 % | 86 % |
| A3-S | mtp-kv4 | 3/10 | 47 % | 90 % |
| A3-L | mtp | 5/10 | 65 % | 88 % |
| A3-L | kv4 | 5/10 | 75 % | 92 % |
| A3-L | mtp-kv4 | 3/10 | 56 % | 86 % |
| A3-G16 | mtp | 6/10 | 66 % | 87 % |
| A3-G16 | kv4 | 4/10 | 60 % | 85 % |
| A3-G16 | mtp-kv4 | 4/10 | 48 % | 80 % |
| A4-S | mtp | 7/10 | 84 % | 98 % |
| A4-S | kv4 | 4/10 | 58 % | 94 % |
| A4-S | mtp-kv4 | 3/10 | 56 % | 85 % |

## Mapa de cuantizacion

Bits de cada tensor de peso, leidos de la cabecera de cada fichero. Cada celda cuenta en cuantas capas el tipo de tensor usa ese numero de bits. Las normas y los parametros pequenos se guardan sin cuantizar y no salen. La cola MTP y la torre de vision van a 4 bits.

### A3-S (3,384 bpw)

Pesos por bits: 2 bits 1,6 % · 3 bits 85,5 % · 4 bits 12,3 % · 5 bits 0,6 %

| Tipo de tensor | 2 bits | 3 bits | 5 bits | SQNR medio (dB) |
|---|---|---|---|---|
| linear_attn.in_proj_qkv | 0 capas | 48 capas | 0 capas | 14,2 |
| linear_attn.in_proj_z | 0 capas | 48 capas | 0 capas | 14,2 |
| linear_attn.out_proj | 0 capas | 48 capas | 0 capas | 13,7 |
| mlp.down_proj | 0 capas | 64 capas | 0 capas | 13,6 |
| mlp.gate_proj | 1 capas | 63 capas | 0 capas | 13,9 |
| mlp.up_proj | 4 capas | 60 capas | 0 capas | 13,6 |
| self_attn.k_proj | 0 capas | 0 capas | 16 capas | 26,2 |
| self_attn.o_proj | 0 capas | 16 capas | 0 capas | 13,8 |
| self_attn.q_proj | 0 capas | 16 capas | 0 capas | 14,2 |
| self_attn.v_proj | 0 capas | 0 capas | 16 capas | 26,2 |

- cola MTP: 4 bits, SQNR 21,1 dB
- lm_head.weight: 4 bits, SQNR 20,6 dB
- model.embed_tokens.weight: 4 bits, SQNR 21,0 dB
- torre de visión: 4 bits, SQNR 18,6 dB

### A3-L (3,756 bpw)

Pesos por bits: 2 bits 1,3 % · 3 bits 48,9 % · 4 bits 49,2 % · 5 bits 0,5 % · 6 bits 0,2 %

| Tipo de tensor | 2 bits | 3 bits | 4 bits | 5 bits | 6 bits | SQNR medio (dB) |
|---|---|---|---|---|---|---|
| linear_attn.in_proj_qkv | 0 capas | 36 capas | 12 capas | 0 capas | 0 capas | 15,7 |
| linear_attn.in_proj_z | 0 capas | 36 capas | 12 capas | 0 capas | 0 capas | 15,7 |
| linear_attn.out_proj | 0 capas | 36 capas | 12 capas | 0 capas | 0 capas | 15,2 |
| mlp.down_proj | 0 capas | 32 capas | 32 capas | 0 capas | 0 capas | 16,6 |
| mlp.gate_proj | 1 capas | 31 capas | 32 capas | 0 capas | 0 capas | 16,9 |
| mlp.up_proj | 3 capas | 30 capas | 31 capas | 0 capas | 0 capas | 16,6 |
| self_attn.k_proj | 0 capas | 0 capas | 0 capas | 12 capas | 4 capas | 27,7 |
| self_attn.o_proj | 0 capas | 12 capas | 4 capas | 0 capas | 0 capas | 15,3 |
| self_attn.q_proj | 0 capas | 12 capas | 4 capas | 0 capas | 0 capas | 15,8 |
| self_attn.v_proj | 0 capas | 0 capas | 0 capas | 12 capas | 4 capas | 27,7 |

- cola MTP: 4 bits, SQNR 21,1 dB
- lm_head.weight: 4 bits, SQNR 20,6 dB
- model.embed_tokens.weight: 4 bits, SQNR 21,0 dB
- torre de visión: 4 bits, SQNR 18,6 dB

### A3-G16 (3,797 bpw)

Pesos por bits: 2 bits 1,3 % · 3 bits 44,8 % · 4 bits 53,3 % · 5 bits 0,5 % · 6 bits 0,2 %

| Tipo de tensor | 2 bits | 3 bits | 4 bits | 5 bits | 6 bits | SQNR medio (dB) |
|---|---|---|---|---|---|---|
| linear_attn.in_proj_qkv | 0 capas | 36 capas | 12 capas | 0 capas | 0 capas | 15,7 |
| linear_attn.in_proj_z | 0 capas | 36 capas | 12 capas | 0 capas | 0 capas | 15,7 |
| linear_attn.out_proj | 0 capas | 36 capas | 12 capas | 0 capas | 0 capas | 15,2 |
| mlp.down_proj | 0 capas | 32 capas | 32 capas | 0 capas | 0 capas | 16,6 |
| mlp.gate_proj | 1 capas | 31 capas | 32 capas | 0 capas | 0 capas | 16,9 |
| mlp.up_proj | 3 capas | 30 capas | 31 capas | 0 capas | 0 capas | 16,6 |
| self_attn.k_proj | 0 capas | 0 capas | 0 capas | 12 capas | 4 capas | 27,7 |
| self_attn.o_proj | 0 capas | 0 capas | 16 capas | 0 capas | 0 capas | 19,8 |
| self_attn.q_proj | 0 capas | 0 capas | 16 capas | 0 capas | 0 capas | 20,3 |
| self_attn.v_proj | 0 capas | 0 capas | 0 capas | 12 capas | 4 capas | 27,7 |

- cola MTP: 4 bits, SQNR 21,1 dB
- lm_head.weight: 4 bits, SQNR 20,6 dB
- model.embed_tokens.weight: 4 bits, SQNR 21,0 dB
- torre de visión: 4 bits, SQNR 18,6 dB

### A4-S (4,263 bpw)

Pesos por bits: 4 bits 100,0 %

| Tipo de tensor | 4 bits | SQNR medio (dB) |
|---|---|---|
| linear_attn.in_proj_qkv | 48 capas | 20,2 |
| linear_attn.in_proj_z | 48 capas | 20,2 |
| linear_attn.out_proj | 48 capas | 19,7 |
| mlp.down_proj | 64 capas | 19,6 |
| mlp.gate_proj | 64 capas | 20,0 |
| mlp.up_proj | 64 capas | 20,0 |
| self_attn.k_proj | 16 capas | 20,3 |
| self_attn.o_proj | 16 capas | 19,8 |
| self_attn.q_proj | 16 capas | 20,3 |
| self_attn.v_proj | 16 capas | 20,3 |

- cola MTP: 4 bits, SQNR 21,1 dB
- lm_head.weight: 4 bits, SQNR 20,6 dB
- model.embed_tokens.weight: 4 bits, SQNR 21,0 dB
- torre de visión: 4 bits, SQNR 18,6 dB


## Sin medir

- Calidad frente a una referencia (KL, acierto del primer token): no hay bf16 en la maquina.
- Contexto de 64K a 100K con estos ficheros.
- Firma Ed25519 de los ficheros.
