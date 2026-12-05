# transformer

Inferencia de los modelos de difusión.

- `diffusers_loader.py`: monta el transformer de diffusers desde un `.xeiron` (esqueleto en `meta` + capas cuantizadas).
- `xeiron_loader_onthefly.py`: inyecta las capas cuantizadas.
- `fusion_z_image.py`, `fusion_krea2.py`: kernels Triton fusionados (`XEIRON_FUSION=0` los apaga).
- `flux_z_image_pipeline.py`: pipeline de Z-Image.
- `atencion_sdpa.py`, `MDL.py`: atención y bucle de muestreo.
- `Code_Triton/`, `Code_Cpp/`, `tools/`, `Module_Image/`: ver su README.
