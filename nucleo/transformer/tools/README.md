# tools

Herramientas de línea de comandos.

- `batch_tribunal.py`: genera lotes de imágenes y los compara (PSNR, SSIM, LPIPS, FID) con el modelo base y GGUF.
- `image_inference_engine.py`: motor de inferencia de imagen.
- `precompute_embeddings.py`: precalcula embeddings de texto.
- `inspect_xeiron.py`: inspecciona un `.xeiron`.
- `compare_mse.py`: error por tensor (MSE, SQNR, coseno) de un `.xeiron` o GGUF frente al modelo denso, en espacio de peso.
- `load_gguf.py`, `dequant_gguf_gpu.py`: lectura de GGUF para comparar.
- `quality_metrics.py`, `resource_monitor.py`, `metadatos_png.py`: métricas, telemetría y metadatos de las imágenes.
