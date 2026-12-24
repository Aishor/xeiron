# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
vision_runtime.py
===============================================================================
Entrada de imagenes para Qwen3.5/3.8 cuando el .xeiron lleva la torre de vision integrada (claves `visual.*`, integrar_mtp_xeiron.py
--tipo vision). Se conecta al modelo de texto YA cargado sin tocar los decodificadores (DecodificadorGrafo, DecodificadorMTP, kv4):

  1. IDENTIFICADORES. Cada vector de imagen recibe un id propio >= BASE_ID derivado del contenido: (huella de la imagen << 20) | indice.
     El embedding los reconoce y devuelve el vector de vision. Como el id depende de la imagen, la cache de prefijo (prefijo_cache.py,
     que compara ids) reutiliza un historial con la misma imagen y nunca confunde dos imagenes distintas.
  2. POSICIONES. Los decodificadores numeran los tokens en linea (esa posicion es tambien el hueco de la cache KV). Con imagenes el RoPE
     de Qwen es 3D (t, alto, ancho) y avanza menos que el numero de tokens. `rotary_emb` traduce hueco -> (t, h, w) con una tabla en
     GPU que se rellena antes de cada prompt. La tabla es estatica, asi que vale dentro de los CUDA Graphs; sin imagenes es la identidad.

Modos: "demanda" (pesos en RAM, suben a la GPU solo para codificar: 0 GB fijos; con borrador DFlash-2 usan su sitio y luego se lo
devuelven, ver prestamo_vram.py) y "residente" (siempre en la GPU).
===============================================================================
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

BASE_ID = 1 << 40
BITS_INDICE = 20
MODOS = ("off", "demanda", "residente")
MAX_IMAGENES = 32
MAX_BYTES_IMAGEN = 32 * 2 ** 20
MAX_PIXELES_ORIGEN = 100_000_000          # tope antes de decodificar (bombas de descompresion)
MAX_CACHE_BYTES = 512 * 2 ** 20           # vectores de imagen guardados en RAM entre peticiones


class ErrorImagen(ValueError):
    """Imagen no valida o peticion con imagenes que no se puede atender (HTTP 400)."""


def decodificar_base64(dato: str) -> bytes:
    """`data:image/...;base64,XXXX` o base64 a secas. Las URL remotas no se descargan (el servidor no sale a la red por el cliente)."""
    if not isinstance(dato, str) or not dato:
        raise ErrorImagen("imagen vacia")
    if dato.startswith("data:"):
        cab, _, dato = dato.partition(",")
        if ";base64" not in cab:
            raise ErrorImagen("la imagen debe ir como data:image/...;base64,")
    elif "://" in dato[:16]:
        raise ErrorImagen("solo se admiten imagenes en base64 (data:image/...;base64,...), no URL remotas ni rutas")
    if len(dato) > MAX_BYTES_IMAGEN * 4 // 3 + 8:
        raise ErrorImagen(f"imagen de mas de {MAX_BYTES_IMAGEN // 2 ** 20} MB")
    try:
        return base64.b64decode(dato, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ErrorImagen(f"base64 no valido: {e}") from None


def medida_ajustada(alto: int, ancho: int, factor: int, min_px: int, max_px: int) -> Tuple[int, int]:
    """Multiplos de `factor` mas cercanos con el area en [min_px, max_px], conservando la proporcion (regla de Qwen2-VL)."""
    if max(alto, ancho) / min(alto, ancho) > 200:
        raise ErrorImagen("proporcion de la imagen mayor que 200:1")
    h, w = max(factor, round(alto / factor) * factor), max(factor, round(ancho / factor) * factor)
    if h * w > max_px:
        b = math.sqrt(alto * ancho / max_px)
        h, w = max(factor, math.floor(alto / b / factor) * factor), max(factor, math.floor(ancho / b / factor) * factor)
    elif h * w < min_px:
        b = math.sqrt(min_px / (alto * ancho))
        h, w = math.ceil(alto * b / factor) * factor, math.ceil(ancho * b / factor) * factor
    return h, w


@dataclass
class ImagenPreparada:
    huella: int                            # 42 bits, nunca 0
    pixeles: torch.Tensor                  # parches en CPU
    grid: Tuple[int, int, int]             # (t, h, w) en parches
    n_tokens: int


def posiciones_3d(longitud: int, tramos: Sequence[Tuple[int, int, int, int]], fusion: int) -> Tuple[torch.Tensor, int]:
    """tramos: (inicio, t, h, w) de cada imagen, en orden. Devuelve (posiciones [3, longitud], desfase): el token generado en el hueco
    i >= longitud va en la posicion i + desfase. Equivale a Qwen3_5Model.get_rope_index con imagenes."""
    partes, hueco, sig = [], 0, 0
    for ini, t, h, w in tramos:
        n = ini - hueco
        if n:
            partes.append((torch.arange(n) + sig).expand(3, n))
            sig += n
        gh, gw = h // fusion, w // fusion
        a, b, c = torch.meshgrid(torch.arange(t), torch.arange(gh), torch.arange(gw), indexing="ij")
        partes.append(torch.stack([a, b, c]).reshape(3, -1) + sig)
        sig += max(gh, gw)
        hueco = ini + t * gh * gw
    n = longitud - hueco
    if n:
        partes.append((torch.arange(n) + sig).expand(3, n))
        sig += n
    return torch.cat(partes, 1), sig - longitud


class _Torre(nn.Module):
    """Los nombres de modulo coinciden con las claves del .xeiron (`visual.*`)."""

    def __init__(self, vc):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
        self.visual = Qwen3_5VisionModel._from_config(vc, dtype=torch.bfloat16)


def info_vision(xeiron: str) -> Optional[Dict[str, Any]]:
    """Ficha `vision_integrada` del .xeiron (configuracion, preprocesado, ids especiales), o None si no lleva vision."""
    from nucleo.common.reader import XeironReader
    r = XeironReader(str(xeiron), verify_sha256=False)
    try:
        return (r.cuantizacion or {}).get("vision_integrada")
    finally:
        r.close()


def cargar_torre(xeiron: str, info: Dict[str, Any], device: str = "cuda") -> nn.Module:
    from accelerate import init_empty_weights
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from nucleo.common.reader import XeironReader
    from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar, cargar_modelo
    vc = Qwen3_5VisionConfig(**{k: v for k, v in info["vision_config"].items() if k != "model_type"})
    with init_empty_weights():
        m = _Torre(vc)
    r = XeironReader(str(xeiron), verify_sha256=False)
    faltan = [n for n, _ in m.named_parameters() if not r.has_tensor(n)]
    r.close()
    if faltan:
        raise RuntimeError(f"faltan {len(faltan)} tensores de vision en {xeiron}: {faltan[:3]}")
    cargar_modelo(m, str(xeiron), device=device, verify_sha=False)
    for mod in m.modules():
        for n, b in list(mod._buffers.items()):      # inv_freq y demas, calculados en CPU
            if b is not None and b.device.type != torch.device(device).type:
                mod._buffers[n] = b.to(device)
        if isinstance(mod, LinearCliffordPolar):
            mod.sin_gemm_int8 = True                  # ruta bf16: la calidad medida es la de esa ruta
    m.requires_grad_(False)
    return m.eval()


def _huella(im) -> int:
    huella = int.from_bytes(hashlib.sha256(f"{im.width}x{im.height}".encode() + im.tobytes()).digest()[:8], "big") >> 22
    return huella | (1 << 41)                                                   # id >= BASE_ID y < 2^62 siempre


class VisionQwen35:
    prestamo = None              # PrestamoVRAM del borrador, si lo hay: la torre ocupa su VRAM mientras codifica

    def __init__(self, modelo, xeiron: str, max_len: int, modo: str = "demanda", max_pixeles: int = 1024 * 1024, device: str = "cuda"):
        if modo not in ("demanda", "residente"):
            raise ValueError(f"modo de vision '{modo}' no valido")
        self.info = info_vision(xeiron)
        if not self.info:
            raise RuntimeError(f"{xeiron} no lleva torre de vision")
        self.m, self.modo, self.dev, self.max_len = modelo, modo, torch.device(device), int(max_len)
        p, vc = self.info["preprocesador"], self.info["vision_config"]
        self.parche, self.fusion = int(vc["patch_size"]), int(vc["spatial_merge_size"])
        self.factor = self.parche * self.fusion
        self.min_px = int(p["size"]["shortest_edge"])
        self.max_px = max(self.min_px, min(int(p["size"]["longest_edge"]), int(max_pixeles)))
        self.id_imagen = int(self.info["image_token_id"])
        from transformers import Qwen2VLImageProcessor
        self.proc = Qwen2VLImageProcessor(patch_size=self.parche, merge_size=self.fusion, temporal_patch_size=vc["temporal_patch_size"],
                                          image_mean=p["image_mean"], image_std=p["image_std"], do_resize=False)
        self.torre = cargar_torre(xeiron, self.info, device)
        if modo == "demanda":
            self.torre.to("cpu")
            torch.cuda.empty_cache()
        self._vec: "OrderedDict[int, torch.Tensor]" = OrderedDict()
        self._en_uso: set = set()
        self._lineal = True
        self.tabla = torch.arange(self.max_len + 64, device=self.dev).expand(3, -1).contiguous()
        self._instalar()

    # ---- conexion con el modelo de texto ---------------------------------------------------------------
    def _instalar(self) -> None:
        emb, rot = self.m.get_input_embeddings(), self.m.model.rotary_emb
        self._orig = (emb.forward, rot.forward)
        emb_orig, rot_orig = self._orig

        def emb_forward(ids):
            mask = ids >= BASE_ID
            if not bool(mask.any()):
                return emb_orig(ids)
            out = emb_orig(ids.masked_fill(mask, self.id_imagen)).clone()
            out[mask] = self._vectores(ids[mask].tolist()).to(out.device, out.dtype)
            return out

        def rot_forward(x, position_ids):
            lin = position_ids if position_ids.ndim == 2 else position_ids[0]
            return rot_orig(x, self.tabla.index_select(1, lin.reshape(-1)).view(3, *lin.shape))

        emb.forward, rot.forward = emb_forward, rot_forward

    def desinstalar(self) -> None:
        self.m.get_input_embeddings().forward, self.m.model.rotary_emb.forward = self._orig
        self.torre = self.prestamo = None
        self._vec.clear()

    def _vectores(self, ids: List[int]) -> torch.Tensor:
        sal, i = [], 0
        while i < len(ids):
            h, k = ids[i] >> BITS_INDICE, ids[i] & ((1 << BITS_INDICE) - 1)
            j = i + 1
            while j < len(ids) and ids[j] == ids[i] + (j - i):
                j += 1
            sal.append(self._vec[h][k:k + j - i])
            i = j
        return torch.cat(sal)

    # ---- por peticion ------------------------------------------------------------------------------------
    def preparar(self, datos: bytes) -> ImagenPreparada:
        """Decodifica, ajusta y trocea una imagen (CPU)."""
        from PIL import Image
        im = self._leer(datos)
        h, w = medida_ajustada(im.height, im.width, self.factor, self.min_px, self.max_px)
        if (w, h) != im.size:
            im = im.resize((w, h), Image.BICUBIC)
        r = self.proc(images=[im], return_tensors="pt")
        grid = tuple(int(v) for v in r["image_grid_thw"][0])
        return ImagenPreparada(_huella(im), r["pixel_values"], grid, grid[0] * grid[1] * grid[2] // self.fusion ** 2)

    @staticmethod
    def _leer(datos: bytes):
        """Bytes -> PIL RGB, orientada y sin transparencia."""
        from PIL import Image, ImageOps
        try:
            im = Image.open(io.BytesIO(datos))
            if im.width * im.height > MAX_PIXELES_ORIGEN:
                raise ErrorImagen(f"imagen de {im.width}x{im.height}: demasiado grande")
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:      # transparente -> fondo blanco
                im = im.convert("RGBA")
                fondo = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(fondo, im)
            im = im.convert("RGB")
        except ErrorImagen:
            raise
        except Exception as e:
            raise ErrorImagen(f"no se pudo leer la imagen: {type(e).__name__}") from None
        return im

    def expandir(self, ids: List[int], imagenes: Sequence[ImagenPreparada]) -> Tuple[List[int], torch.Tensor, int]:
        """Sustituye cada <|image_pad|> por los ids de su imagen. Devuelve (ids, posiciones 3D, desfase)."""
        huecos = sum(1 for t in ids if t == self.id_imagen)
        if huecos != len(imagenes):
            raise ErrorImagen(f"{huecos} huecos de imagen en el prompt y {len(imagenes)} imagenes")
        sal, tramos, it = [], [], iter(imagenes)
        for t in ids:
            if t != self.id_imagen:
                sal.append(t)
                continue
            im = next(it)
            tramos.append((len(sal), *im.grid))
            base = im.huella << BITS_INDICE
            sal.extend(range(base, base + im.n_tokens))
        pos, desfase = posiciones_3d(len(sal), tramos, self.fusion)
        return sal, pos, desfase

    @torch.no_grad()
    def activar(self, imagenes: Sequence[ImagenPreparada], posiciones: Optional[torch.Tensor], desfase: int) -> float:
        """Antes de generar, en el hilo de inferencia: codifica las imagenes que falten y fija las posiciones. Devuelve segundos de GPU."""
        self._en_uso = {i.huella for i in imagenes}
        faltan = list({i.huella: i for i in imagenes if i.huella not in self._vec}.values())
        t0 = time.perf_counter()
        prestar = self.modo == "demanda" and self.prestamo is not None
        if faltan:
            try:
                if prestar:
                    self.prestamo.ocupar(self.torre)
                elif self.modo == "demanda":
                    self.torre.to(self.dev)
                for im in faltan:
                    v = self._codificar(im)
                    if v.shape[0] != im.n_tokens or not bool(torch.isfinite(v).all()):
                        raise RuntimeError("la torre de vision devolvio una salida no valida")
                    self._vec[im.huella] = v.to("cpu", torch.bfloat16)
                    del v
            except torch.OutOfMemoryError:
                raise ErrorImagen("sin VRAM para codificar la imagen: baja --ctx o --vision-max-px") from None
            finally:
                if prestar:
                    self.prestamo.devolver()
                elif self.modo == "demanda":
                    self.torre.to("cpu")
                torch.cuda.empty_cache()
        for h in self._en_uso:
            self._vec.move_to_end(h)
        while sum(v.nbytes for v in self._vec.values()) > MAX_CACHE_BYTES and next(iter(self._vec)) not in self._en_uso:
            self._vec.popitem(last=False)
        self.fijar_posiciones(posiciones, desfase)
        return time.perf_counter() - t0

    def _codificar(self, im: ImagenPreparada) -> torch.Tensor:
        g = torch.tensor([im.grid], device=self.dev)
        return self.torre.visual(im.pixeles.to(self.dev, torch.bfloat16), grid_thw=g).pooler_output

    def fijar_posiciones(self, posiciones: Optional[torch.Tensor], desfase: int) -> None:
        if posiciones is None:
            if not self._lineal:
                self.tabla.copy_(torch.arange(self.tabla.shape[1]).expand(3, -1))
                self._lineal = True
            return
        n = posiciones.shape[1]
        nueva = (torch.arange(self.tabla.shape[1]) + desfase).expand(3, -1).clone()
        nueva[:, :n] = posiciones
        self.tabla.copy_(nueva)
        self._lineal = False


class VisionMuse(VisionQwen35):
    """Muse-Glimmer: las posiciones son de una dimension (no hay tabla RoPE) y el prompt lleva <|image_start|> N*<|patch|>
    <|image_end|> por imagen. La plantilla deja un solo <|patch|> por imagen; aqui se expande."""

    def __init__(self, modelo, tokenizer, xeiron: str, max_len: int, modo: str = "demanda", max_pixeles: int = 1024 * 1024,
                 device: str = "cuda"):
        if modo not in ("demanda", "residente"):
            raise ValueError(f"modo de vision '{modo}' no valido")
        self.info = info_vision(xeiron)
        if not self.info:
            raise RuntimeError(f"{xeiron} no lleva torre de vision")
        self.m, self.modo, self.dev, self.max_len = modelo, modo, torch.device(device), int(max_len)
        from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor
        p = {k: v for k, v in self.info["preprocesador"].items() if k != "image_processor_type"}
        lado = p["patch_size"] * p["merge_size"]
        p["max_image_tokens"] = max(1, min(int(p["max_image_tokens"]), int(max_pixeles) // (lado * lado)))
        self.merge = int(p["merge_size"])
        self.proc = MuseGlimmerImageProcessor(**p)
        self.id_imagen, self.id_ini, self.id_fin = (tokenizer.convert_tokens_to_ids(t)
                                                    for t in ("<|patch|>", "<|image_start|>", "<|image_end|>"))
        self.torre = cargar_torre_muse(xeiron, self.info, device)
        if modo == "demanda":
            self.torre.to("cpu")
            torch.cuda.empty_cache()
        self._vec, self._en_uso = OrderedDict(), set()
        self._instalar()

    def _instalar(self) -> None:
        emb = self.m.get_input_embeddings()
        self._orig = emb_orig = emb.forward

        def emb_forward(ids):
            mask = ids >= BASE_ID
            if not bool(mask.any()):
                return emb_orig(ids)
            out = emb_orig(ids.masked_fill(mask, self.id_imagen)).clone()
            out[mask] = self._vectores(ids[mask].tolist()).to(out.device, out.dtype)
            return out

        emb.forward = emb_forward

    def desinstalar(self) -> None:
        self.m.get_input_embeddings().forward = self._orig
        self.torre = self.prestamo = None
        self._vec.clear()

    def preparar(self, datos: bytes) -> ImagenPreparada:
        im = self._leer(datos)
        r = self.proc(images=[im], return_tensors="pt")
        grid = tuple(int(v) for v in r["image_grid_thw"][0])
        return ImagenPreparada(_huella(im), r["pixel_values"], grid, grid[0] * grid[1] * grid[2] // self.merge ** 2)

    def expandir(self, ids: List[int], imagenes: Sequence[ImagenPreparada]) -> Tuple[List[int], None, int]:
        huecos = sum(1 for t in ids if t == self.id_imagen)
        if huecos != len(imagenes):
            raise ErrorImagen(f"{huecos} huecos de imagen en el prompt y {len(imagenes)} imagenes")
        sal, it = [], iter(imagenes)
        for t in ids:
            if t != self.id_imagen:
                sal.append(t)
                continue
            im = next(it)
            base = im.huella << BITS_INDICE
            sal.extend([self.id_ini, *range(base, base + im.n_tokens), self.id_fin])
        return sal, None, 0

    def _codificar(self, im: ImagenPreparada) -> torch.Tensor:
        g = torch.tensor([im.grid], device=self.dev)
        h = self.torre.visual(im.pixeles.to(self.dev, torch.bfloat16), grid_thw=g).last_hidden_state
        v = self.torre.visual.head["projection"](self.torre.visual.adapter(h))
        return self.torre.norma(v)

    def fijar_posiciones(self, posiciones, desfase: int) -> None:
        pass


def cargar_torre_muse(xeiron: str, info: Dict[str, Any], device: str = "cuda") -> nn.Module:
    from accelerate import init_empty_weights
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerRMSNorm
    from nucleo.common.reader import XeironReader
    from nucleo.transformer.Code_Triton.dequantizer import LinearCliffordPolar, cargar_modelo
    from nucleo.transformer.tools.vision_muse import TorreMuse
    cfg = MuseGlimmerConfig(**{k: v for k, v in info["config"].items() if k != "model_type"})
    with init_empty_weights():
        m = TorreMuse(cfg)
    r = XeironReader(str(xeiron), verify_sha256=False)
    faltan = [n for n, _ in m.named_parameters() if not r.has_tensor(n)]
    r.close()
    if faltan:
        raise RuntimeError(f"faltan {len(faltan)} tensores de vision en {xeiron}: {faltan[:3]}")
    cargar_modelo(m, str(xeiron), device=device, verify_sha=False)
    for mod in m.modules():
        for n, b in list(mod._buffers.items()):
            if b is not None and b.device.type != torch.device(device).type:
                mod._buffers[n] = b.to(device)
        if isinstance(mod, LinearCliffordPolar):
            mod.sin_gemm_int8 = True
    m.norma = MuseGlimmerRMSNorm(eps=cfg.text_config.rms_norm_eps, with_scale=False)
    m.requires_grad_(False)
    return m.eval()
