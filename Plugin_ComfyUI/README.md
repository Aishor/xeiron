# Plugin ComfyUI — XEIRON

Nodos de ComfyUI para generar imagen con modelos `.xeiron` (Z-Image-Turbo y
Krea-2-Turbo) sin necesitar el checkpoint base del transformer. El transformer
se carga cuantizado desde el `.xeiron`.

- [`nodes.py`](nodes.py): `XeironLoader`, `XeironSampler`, `XeironVAEDecode`.
- [`workflows/`](workflows/): `Xeiron_ZImage_t2i.json` y `Xeiron_Krea2_t2i.json`
  (*Workflow → Open* en ComfyUI).

## Instalación

Este repositorio completo se instala como un nodo personalizado de ComfyUI.

1. Clónalo dentro de `custom_nodes`:

```bat
cd <ComfyUI>\custom_nodes
git clone https://github.com/Aishor/xeiron
```

2. Instala las dependencias con el Python que usa tu ComfyUI (`torch` ya lo trae ComfyUI):

```bat
<ComfyUI>\python_embeded\python.exe -m pip install -r custom_nodes\xeiron\requirements.txt
```

3. Copia los `.xeiron` a `ComfyUI\models\checkpoints\` y carga el text encoder según el modelo (los workflows usan las variantes `A4-S`):
   - **Z-Image-Turbo:** `Z-Image-Turbo-A4-S.xeiron` y el text encoder `Z-Image-Turbo-TextEncoder-A4-L.xeiron` (repositorio `qwen3-4b-z-image-turbo-textencoder-xeiron`), con el nodo `XEIRON CLIP Loader`. Este nodo necesita además la carpeta del modelo base `Qwen3-4B` (tokenizer y config) en `models/Qwen3-4B`, o la ruta que indiques en `base_model_path`.
   - **Krea-2-Turbo:** `Krea-2-Turbo-A4-S.xeiron`; el text encoder se carga con el `CLIPLoader` de ComfyUI (tipo `krea2`, `krea2_qwen3vl_4b_bf16.safetensors`).

   El VAE lo carga ComfyUI con su nodo habitual.
4. Reinicia ComfyUI y abre un grafo de `Plugin_ComfyUI/workflows/`. Los nodos aparecen en la categoría *Xeiron*.

Para desarrollar, en lugar de clonar puedes enlazar el repo con una *junction* en `custom_nodes`. Si lo tienes en otro sitio y copias solo `Plugin_ComfyUI`, define la variable de entorno `XEIRON_ROOT` con la ruta del repositorio.

## Opciones del cargador

- `int8_gemm`, `int8_group`, `int8_max_bits`: GEMM int8 en tensor cores.
- `fusion`: **con fusión** usa los kernels Triton fusionados de Z-Image o Krea2; **sin fusión** (por defecto) usa el
  forward estándar de diffusers. Se puede alternar sin reiniciar ComfyUI. La imagen cambia ligeramente por redondeo
  (una semilla, A4-S: 46 dB PSNR en Z-Image-Turbo y 33 dB en Krea-2-Turbo). Si falla, el cargador avisa y sigue sin
  fusión; `XEIRON_FUSION=0` impide activarla.
