# scripts-transformer

Scripts `.bat` por modelo (`z-image-turbo/`, `krea-2-turbo/`). Cada uno tiene:

- `download/`: descarga el modelo base completo de Hugging Face.
- `inference/`: genera imágenes con el `.xeiron` que elijas en un menú.
- `compare/`: tribunal que compara contra el modelo base y GGUF.
- `reports/`: informe HTML del tribunal.
- `utils/`: precálculo de embeddings.

Requieren haber ejecutado `setup.bat` y tener los modelos en `models/` y `models-export/`.

Cada `.sh` de Linux es autónomo, como los `.bat`: si cambias algo común, cámbialo en los dos modelos.

`Muse-Glimmer-1.5-30B/convert/` solo tiene la forja, en pasos numerados: ver [docs/forge.md](../docs/forge.md#forjar-muse-glimmer-15-30b).
