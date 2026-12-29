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

3. Copia los `.xeiron` a `ComfyUI\models\checkpoints\` (también se buscan en `diffusion_models` y `text_encoders`) y carga el text encoder según el modelo (los workflows usan las variantes `A4-S`):
   - **Z-Image-Turbo:** `Z-Image-Turbo-A4-S.xeiron` y el text encoder `Z-Image-Turbo-TextEncoder-A4-L.xeiron` (repositorio `qwen3-4b-z-image-turbo-textencoder-xeiron`), con el nodo `XEIRON CLIP Loader`. El tokenizer y la configuración van dentro del `.xeiron`: no hace falta el modelo base.
   - **Krea-2-Turbo:** `Krea-2-Turbo-A4-S.xeiron`; el workflow carga el text encoder con el `CLIPLoader` de ComfyUI (tipo `krea2`, `krea2_qwen3vl_4b_bf16.safetensors`). También vale el `XEIRON CLIP Loader` con `Krea-2-Turbo-TextEncoder-A4-L.xeiron` y `arch=krea2`.

   El VAE lo carga ComfyUI con su nodo habitual.
4. Reinicia ComfyUI y abre un grafo de `Plugin_ComfyUI/workflows/`. Los nodos aparecen en la categoría *Xeiron*.

Para desarrollar, en lugar de clonar puedes enlazar el repo con una *junction* en `custom_nodes`. Si lo tienes en otro sitio y copias solo `Plugin_ComfyUI`, define la variable de entorno `XEIRON_ROOT` con la ruta del repositorio.

## Qué se puede conectar

`XeironLoader` devuelve un `MODEL` normal de ComfyUI:

- **Muestreadores:** `KSampler`, `SamplerCustomAdvanced` (img2img, inpaint, varias condiciones, vista previa) o `XeironSampler`. Para los modelos Turbo: `euler` + `simple`, 8 pasos, `cfg 1`.
- **LoRA:** `LoraLoaderModelOnly` o `LoraLoader`, encadenables. Admite LoRA, LoKr y LoHa. Se suma al calcular cada capa, sin tocar los pesos cuantizados, y cambiar la fuerza no recarga el modelo.
- **ControlNet de Z-Image:** `ModelPatchLoader` → `Apply Fun ControlNet`, entre el cargador y el muestreador.

No admite DoRA, LoRA programadas por pasos, fusión de modelos (`ModelMerge*`), imágenes de referencia ni ControlNet en Krea-2: avisa en consola o da un error claro.

## Opciones del cargador

- `low_vram`: deja los bloques en RAM y los sube a la GPU de uno en uno. Desactivado, ComfyUI decide cuántos caben.
- `int8_gemm`, `int8_group`, `int8_max_bits`: GEMM int8 en tensor cores. Déjalo activado: es la ruta rápida.
- `fusion`: **activada** por defecto; usa los kernels Triton fusionados de Z-Image o Krea2. Desactivada, el forward estándar
  de diffusers. La imagen cambia ligeramente por redondeo (una semilla, A4-S: 46 dB PSNR en Z-Image-Turbo y 33 dB en
  Krea-2-Turbo). `XEIRON_FUSION=0` impide activarla.

## Medidas

RTX 5070 Ti, Windows, 1024×1024, 8 pasos, con fusión. Solo el muestreo; la primera imagen tarda más (lectura del disco y compilación de kernels).

| Modelo | Normal | `low_vram` |
|---|---|---|
| Z-Image-Turbo A4-S y A4-L | 3,8 s | sin medir |
| Krea-2-Turbo A4-L | 8,1 s | 15,1 s, unos 4,2 GiB de GPU en uso |

Con `low_vram` la imagen sale idéntica. Probado con una LoRA sintética; falta una LoRA descargada y el ControlNet con su modelo real.

`tests/test_plugin_comfyui.py` compara el `MODEL` con el nativo de ComfyUI (modelos diminutos, CPU); se ejecuta con el Python de ComfyUI.
