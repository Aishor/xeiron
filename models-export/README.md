# models-export

Ficheros `.xeiron` (no se versionan). Un subdirectorio por modelo:

- `z-image-turbo-xeiron/Z-Image-Turbo-<variante>.xeiron`
- `krea-2-turbo-xeiron/Krea-2-Turbo-<variante>.xeiron`
- `qwen3-4b-xeiron/Qwen3-4B-A4-L.xeiron` (text encoder de Z-Image-Turbo)

Variantes del transformer: A4-S, A4-L, A5-S, A5-L, A6-S, A6-L, A7-S, A7-L (solo Z-Image-Turbo y Krea-2-Turbo, según se publiquen) y A8-S.
`A<n>` es la parte entera de los bits medios por peso; `S` y `L`, la mitad baja o alta del escalón.
