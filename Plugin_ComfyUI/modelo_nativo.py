# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Plugin_ComfyUI / modelo_nativo.py
===============================================================================
Envuelve el transformer XEIRON (diffusers + capas LinearCliffordPolar) como un MODEL de verdad de ComfyUI.

Con esto valen los nodos nativos y de terceros que reciben MODEL: KSampler, SamplerCustomAdvanced, LoraLoader /
LoraLoaderModelOnly, ModelSamplingAuraFlow, img2img, máscara de inpaint, varias condiciones, vistas previas, cancelar...
y la gestión de memoria de ComfyUI puede descargarlo a RAM.

LoRA: los pesos empaquetados no se pueden modificar sin volver a cuantizar, así que la LoRA se SUMA en el forward:
    y = capa(x) + fuerza * (alpha/rango) * (x @ down^T) @ up^T
Equivale a fusionarla en el peso, sin error de recuantización, y quitarla o cambiar la fuerza no recarga el modelo.

VRAM: los bloques principales que no caben se quedan en RAM y suben a la GPU solo mientras se ejecutan.
===============================================================================
"""
from __future__ import annotations

import contextlib
import copy
import importlib
import logging

import torch
import torch.nn.functional as F

import comfy.conds
import comfy.ldm.common_dit
import comfy.model_base
import comfy.model_management
import comfy.patcher_extension
import comfy.supported_models
import comfy.utils
from comfy.model_patcher import ModelPatcher
from comfy.patcher_extension import PatcherInjection, WrappersMP
from comfy.weight_adapter.base import WeightAdapterBase

from . import gestor_vram
from .forward_directo import forward_krea, forward_z_image

PREFIJO = "diffusion_model."
PREFIJO_MODULO = "transformer."          # el transformer de diffusers cuelga de model.diffusion_model.transformer
BLOQUES = {"z_image": "layers", "krea": "transformer_blocks"}


# ---- ajustes globales de los kernels (int8, fusión) por modelo -------------------------------------------------------------------
_AJUSTE_ACTIVO = None                    # el int8 y la fusión son globales del proceso: se reponen al cambiar de modelo


def aplicar_ajustes(clave, arch, int8, fusion):
    """Deja int8 y fusión como los pidió el cargador de ESTE modelo. Con dos cargadores en el mismo grafo, antes mandaba el último."""
    global _AJUSTE_ACTIVO
    estado = (clave, arch, tuple(sorted(int8.items())), bool(fusion))
    if estado == _AJUSTE_ACTIVO:
        return
    from .nodes import aplicar_int8
    aplicar_int8(**int8)
    nombre = {"z_image": "fusion_z_image", "krea": "fusion_krea2"}.get(arch)
    if nombre:
        try:
            m = importlib.import_module(f"nucleo.transformer.{nombre}")
            if fusion:
                m.activar()
            else:
                m.desactivar()
        except Exception as e:
            logging.warning(f"[XEIRON] Fusión no disponible, se sigue sin ella: {e!r}")
    _AJUSTE_ACTIVO = estado


# ---- ControlNet de Z-Image ------------------------------------------------------------------------------------------------------
PARCHES_ZIMAGE = ("noise_refiner", "double_block")               # los que pone el nodo nativo del Fun ControlNet de Z-Image


class ParchesPorBloque:
    """Ejecuta los parches por bloque de ComfyUI (Fun ControlNet) sobre el transformer de diffusers mientras dura un forward.

    Traduce lo que cambia entre los dos: la secuencia es [imagen, texto] en diffusers y [texto, imagen] en ComfyUI, y el RoPE va en
    complejos en vez de matrices de giro 2x2. `txt` no existe todavía en noise_refiner (diffusers refina el texto después): va None."""

    def __init__(self, transformer, x, transformer_options):
        self.x, self.opciones = x, dict(transformer_options)
        self.parches = transformer_options.get("patches", {})
        self.total, self.n_img, self.entrada, self.pe = len(transformer.layers), None, None, None
        self.asas = []
        for tipo, bloques in (("noise_refiner", transformer.noise_refiner), ("double_block", transformer.layers)):
            for i, b in enumerate(bloques):
                self.asas.append(b.register_forward_hook(lambda m, args, out, tipo=tipo, i=i: self._tras_bloque(tipo, i, args, out)))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for a in self.asas:
            a.remove()

    def _tras_bloque(self, tipo, i, args, out):
        entrada, _, giros, vec = args[:4]
        if self.n_img is None:
            self.n_img = out.shape[1]                            # tokens de imagen con su relleno a múltiplo de 32
        n = self.n_img
        if i == 0:                                               # ComfyUI da siempre la entrada del PRIMER bloque de cada tramo
            self.entrada = entrada[:, :n]
            g = giros[:, :n]
            c, s = g.real.float(), g.imag.float()
            self.pe = torch.stack([c, -s, s, c], dim=-1).unflatten(-1, (2, 2)).unsqueeze(2)
        op = {**self.opciones, "block_index": i, "total_blocks": self.total, "block_type": "double"}
        for p in self.parches.get(tipo, []):
            d = {"img": out[:, :n], "img_input": self.entrada, "txt": None if tipo == "noise_refiner" else out[:, n:], "pe": self.pe,
                 "vec": vec, "x": self.x, "block_index": i, "transformer_options": op}
            if tipo == "noise_refiner":
                d["block_type"] = tipo
            r = p(d)                                             # suele sumar sobre `img` en el sitio y no devolverlo
            if r.get("img") is not None:
                out[:, :n] = r["img"]
            if r.get("txt") is not None:
                out[:, n:] = r["txt"]
        return out


# ---- diffusion_model ------------------------------------------------------------------------------------------------------------
class TransformerXeiron(torch.nn.Module):
    """diffusion_model que ve ComfyUI: traduce su convención de forward a la de los transformers de diffusers."""

    def __init__(self, arch, transformer, int8=None, fusion=False):
        super().__init__()
        self.arch = arch
        self.transformer = transformer
        self.dtype = torch.bfloat16
        self.int8 = int8 or {}
        self.fusion = fusion
        self._avisado = False

    def preparar(self):
        aplicar_ajustes(id(self), self.arch, self.int8, self.fusion)

    def forward(self, x, timesteps, context=None, control=None, transformer_options={}, **kwargs):
        return comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward, self,
            comfy.patcher_extension.get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options),
        ).execute(x, timesteps, context, control, transformer_options, **kwargs)

    def _comprobar(self, control, transformer_options, kwargs):
        for k in ("ref_latents", "siglip_feats"):
            if kwargs.get(k):
                raise RuntimeError("XEIRON: este modelo no admite imágenes de referencia (ReferenceLatent / CLIP Vision). "
                                   "Quita ese nodo del conditioning.")
        usados = PARCHES_ZIMAGE if self.arch == "z_image" else ()
        otros = [k for k, v in transformer_options.get("patches", {}).items() if v and k not in usados]
        otros += [k for k, v in transformer_options.get("patches_replace", {}).items() if v]
        if not self._avisado and (control is not None or otros):
            self._avisado = True
            logging.warning(f"[XEIRON] El workflow modifica partes del modelo que XEIRON no admite y se ignoran: {otros or 'ControlNet clásico'}.")

    def _forward(self, x, timesteps, context=None, control=None, transformer_options={}, attention_mask=None, **kwargs):
        self._comprobar(control, transformer_options, kwargs)
        self.preparar()
        forma5 = x.shape if x.ndim == 5 else None
        if forma5 is not None:                                   # [B,C,T,H,W] -> [B*T,C,H,W]
            if forma5[2] != 1:
                raise RuntimeError(f"XEIRON: latente con {forma5[2]} fotogramas; estos modelos generan una sola imagen.")
            x = x[:, :, 0]
        h, w = x.shape[-2:]
        x = comfy.ldm.common_dit.pad_to_patch_size(x, (2, 2))
        if self.arch == "krea":
            v = forward_krea(self.transformer, x, context, timesteps)
        else:
            hay = any(transformer_options.get("patches", {}).get(k) for k in PARCHES_ZIMAGE)
            with ParchesPorBloque(self.transformer, x, transformer_options) if hay else contextlib.nullcontext():
                v = -forward_z_image(self.transformer, x, context, timesteps, mask=attention_mask)
        v = v[..., :h, :w]
        return v.unsqueeze(2) if forma5 is not None else v


# ---- model_base -----------------------------------------------------------------------------------------------------------------
class _MixinXeiron:
    """Parte común: construye el BaseModel de ComfyUI sin crear la red nativa y publica las claves que entienden las LoRA."""
    bytes_lora = 0

    def memory_required(self, *a, **k):
        return super().memory_required(*a, **k) + self.bytes_lora

    def _montar(self, diffusion_model, info):
        self.diffusion_model = diffusion_model
        self.xeiron_info = info
        self._mapa, self._claves = _mapa_claves(self, diffusion_model)

    def state_dict(self, *a, **k):
        # Claves nativas de ComfyUI + claves de diffusers, sin datos (device meta): model_lora_keys_unet las usa para reconocer
        # los nombres de las LoRA. Los pesos reales están empaquetados y no se exportan como safetensors.
        return dict(self._claves)


class ZImageXeiron(_MixinXeiron, comfy.model_base.Lumina2):
    pass


class Krea2Xeiron(_MixinXeiron, comfy.model_base.Krea2):
    pass


def _mapa_claves(modelo, dm):
    """(mapa, claves). mapa: clave que puede traer una LoRA -> [(módulo diffusers, 'weight'|'bias', (inicio, largo) | None)], donde
    (inicio, largo) es el tramo de filas del peso nativo que corresponde a ese módulo (qkv nativo = to_q + to_k + to_v)."""
    cfg = modelo.model_config.unet_config
    fn = comfy.utils.krea2_to_diffusers if dm.arch == "krea" else comfy.utils.z_image_to_diffusers
    modulos = dict(dm.transformer.named_modules())
    mapa, claves = {}, {}

    def forma(mod, hoja):
        if hasattr(mod, "in_features"):
            return (mod.out_features, mod.in_features) if hoja == "weight" else (mod.out_features,)
        t = getattr(mod, hoja, None)
        return tuple(t.shape) if t is not None else None

    for k_dif, destino in fn(cfg, output_prefix=PREFIJO).items():
        nombre, _, hoja = k_dif.rpartition(".")
        mod = modulos.get(nombre)
        if hoja not in ("weight", "bias") or mod is None or isinstance(mod, torch.nn.ModuleList):
            continue
        fm = forma(mod, hoja)
        if fm is None or (hoja == "bias" and getattr(mod, "bias", None) is None):
            continue
        nativa, tramo = (destino, None) if isinstance(destino, str) else (destino[0], (destino[1][1], destino[1][2]))
        entrada = (nombre, hoja, tramo)
        if entrada not in mapa.setdefault(nativa, []):
            mapa[nativa].append(entrada)
        fn_forma = fm if tramo is None else (max(tramo[0] + tramo[1], claves[nativa].shape[0] if nativa in claves else 0),) + fm[1:]
        claves[nativa] = torch.empty(fn_forma, device="meta")
        mapa.setdefault(PREFIJO + k_dif, [(nombre, hoja, None)])
        claves.setdefault(PREFIJO + k_dif, torch.empty(fm, device="meta"))
    return mapa, claves


def _resolver_destino(mapa, clave):
    """clave de add_patches ('k' o ('k', (dim, inicio, largo))) -> [(módulo, hoja, tramo de la SALIDA de la LoRA)]."""
    if isinstance(clave, str):
        return mapa.get(clave, [])
    if len(clave) > 2 and clave[2] is not None:
        return []
    dim, ini, largo = clave[1]
    return [(m, h, None) for m, h, t in mapa.get(clave[0], []) if dim == 0 and t == (ini, largo)]


# ---- LoRA -----------------------------------------------------------------------------------------------------------------------
def _es_lora_simple(p):
    return isinstance(p, WeightAdapterBase) and p.name == "lora" and p.weights[3] is None and p.weights[4] is None and p.weights[5] is None


def parche_admitido(p, hoja):
    """None si se puede aplicar en el forward; si no, el motivo."""
    if isinstance(p, WeightAdapterBase):
        if hoja != "weight":
            return "adaptador sobre un bias"
        if p.name == "lora":
            if p.weights[4] is not None:
                return "DoRA (necesita la norma del peso original)"
            if p.weights[3] is not None or p.weights[5] is not None:
                return "LoRA de convolución o con cambio de forma"
            return None
        if p.name == "lokr":
            return "LoKr con DoRA" if p.weights[8] is not None else ("LoKr de convolución" if p.weights[7] is not None else None)
        if p.name == "loha":
            return "LoHa con DoRA" if p.weights[7] is not None else ("LoHa de convolución" if p.weights[5] is not None else None)
        return f"formato {p.name}"
    if isinstance(p, tuple) and len(p) == 2 and p[0] == "diff" and len(p[1]) == 1:
        return None
    return f"parche {p[0] if isinstance(p, tuple) else type(p).__name__}"


class SumaLora:
    """Forward hook de una capa: suma todas las LoRA que le tocan. Las simples se juntan en un único par de matrices."""

    def __init__(self, entradas, device, dtype=torch.bfloat16):
        down, up, self.otros, self.densos, self.bias, self.base = [], [], [], [], None, 1.0
        for fuerza, parche, fuerza_modelo, hoja, tramo in entradas:
            if hoja == "weight":
                self.base *= fuerza_modelo
            if fuerza == 0:
                continue
            if isinstance(parche, tuple):
                d = parche[1][0].to(device=device, dtype=torch.float32) * fuerza
                d = d if tramo is None else d[tramo[0]:tramo[0] + tramo[1]]
                if hoja == "bias":
                    self.bias = d if self.bias is None else self.bias + d
                else:
                    self.densos.append(d.to(dtype))
            elif _es_lora_simple(parche):
                u, d, alpha = parche.weights[:3]
                esc = fuerza * (float(alpha) / d.shape[0] if alpha is not None else 1.0)
                u = u.flatten(1).to(device=device, dtype=torch.float32)
                u = u if tramo is None else u[tramo[0]:tramo[0] + tramo[1]]
                down.append(d.flatten(1).to(device=device, dtype=torch.float32))
                up.append(u * esc)
            else:
                a = copy.copy(parche)                            # el adaptador lo comparten los clones: no tocar el original
                a.weights = tuple(w.to(device) if torch.is_tensor(w) else w for w in parche.weights)
                a.multiplier, a.is_conv, a.conv_dim, a.kw_dict = fuerza, False, 0, {}
                self.otros.append((a, tramo))
        self.down = torch.cat(down).to(dtype) if down else None
        self.up = torch.cat(up, dim=1).to(dtype) if up else None

    def __call__(self, modulo, args, salida):
        x = args[0]
        y = salida if self.base == 1.0 else salida * self.base
        if self.down is not None:
            y = y + F.linear(F.linear(x.to(self.down.dtype), self.down), self.up).to(y.dtype)
        for d in self.densos:
            y = y + F.linear(x.to(d.dtype), d).to(y.dtype)
        for a, tramo in self.otros:
            s = a.h(x, y)
            y = y + (s if tramo is None else s[..., tramo[0]:tramo[0] + tramo[1]]).to(y.dtype)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y


# ---- memoria --------------------------------------------------------------------------------------------------------------------
class Traslado:
    """Mueve tensores entre RAM y GPU sin deshacer lo que comparten.

    En los .xeiron con enrejado todas las capas usan la MISMA tabla_enr, y `centers` son vistas de un único bloque de ceros. Con
    `module.to()` cada capa se quedaría con su copia, y el motor, que compara tabla_enr por identidad para fusionar capas, dejaría de
    hacerlo. Aquí hay una copia por dispositivo de cada almacenamiento compartido, y vistas iguales son el mismo objeto."""

    def __init__(self, modelo):
        usos = {}
        for d, n in self._sitios(modelo):
            p = self._ptr(d[n])
            if p:
                usos[p] = usos.get(p, 0) + 1
        self.grupos = {}                                         # puntero -> {device: (tensor 1D con todo el almacenamiento, {vista: tensor})}
        self.compartidos = {p for p, k in usos.items() if k > 1}

    @staticmethod
    def _ptr(t):
        return 0 if t is None or t.is_meta else t.untyped_storage().data_ptr()

    @staticmethod
    def _sitios(modulo, fuera=()):
        if id(modulo) in fuera:
            return
        for d in (modulo._parameters, modulo._buffers):
            for n, t in d.items():
                if t is not None:
                    yield d, n
        for h in modulo.children():
            yield from Traslado._sitios(h, fuera)

    def mover(self, t, device):
        g = self._mover(t.detach(), device)
        return torch.nn.Parameter(g, requires_grad=False) if isinstance(t, torch.nn.Parameter) else g

    def _mover(self, t, device):
        p = self._ptr(t)
        if p not in self.compartidos:
            return t.to(device)
        copias = self.grupos.setdefault(p, {})
        if t.device not in copias:
            copias[t.device] = (torch.empty(0, dtype=t.dtype, device=t.device).set_(t.untyped_storage()), {})
        if device not in copias:
            entero = copias[t.device][0].to(device)
            copias[device] = (entero, {})
            if self._ptr(entero):                                # la copia pertenece al mismo grupo, para el viaje de vuelta
                self.grupos[self._ptr(entero)] = copias
                self.compartidos.add(self._ptr(entero))
        entero, vistas = copias[device]
        if entero.dtype != t.dtype:
            return t.to(device)
        clave = (t.storage_offset(), tuple(t.shape), t.stride())
        if clave not in vistas:
            vistas[clave] = entero.as_strided(t.shape, t.stride(), t.storage_offset())
        return vistas[clave]

    def mover_modulo(self, modulo, device, fuera=()):
        """modulo.to(device) sin tocar los submódulos cuyo id está en `fuera`."""
        for d, n in list(self._sitios(modulo, fuera)):
            if d[n].device != device:
                d[n] = self.mover(d[n], device)

    def soltar(self, device):
        """Olvida las copias de `device`. Hay que olvidar también su puntero: el asignador puede dárselo a otro tensor."""
        for copias in list({id(c): c for c in self.grupos.values()}.values()):
            if device in copias and len(copias) > 1:
                p = self._ptr(copias.pop(device)[0])
                self.grupos.pop(p, None)
                self.compartidos.discard(p)

    def bytes(self, modulo, total=False):
        """Bytes propios de un módulo; los compartidos solo cuentan (una vez) con total=True."""
        propios, comunes = 0, {}
        for d, n in self._sitios(modulo):
            p = self._ptr(d[n])
            if p in self.compartidos:
                comunes[p] = d[n].untyped_storage().nbytes()
            else:
                propios += d[n].nelement() * d[n].element_size()
        return propios + (sum(comunes.values()) if total else 0)


class PrestamoGPU:
    """Bloque que vive en RAM: antes de su forward sus tensores suben a la GPU y al terminar se sueltan (la copia de RAM no se toca)."""

    def __init__(self, bloque, device, traslado=None):
        self.device, self.guardado = device, []
        self.traslado = traslado or Traslado(bloque)
        self.sitios = [(d, n) for m in bloque.modules() for d in (m._parameters, m._buffers) for n in d]
        self.asas = [bloque.register_forward_pre_hook(self.subir), bloque.register_forward_hook(self.bajar, always_call=True)]

    def subir(self, *_):
        for d, n in self.sitios:
            t = d[n]
            if t is None or t.device == self.device:
                continue
            self.guardado.append((d, n, t))
            d[n] = self.traslado.mover(t, self.device)

    def bajar(self, *_):
        for d, n, t in self.guardado:
            d[n] = t
        self.guardado = []

    def quitar(self):
        self.bajar()
        for a in self.asas:
            a.remove()


class CajaModulo(torch.nn.Module):
    """Contenedor para un módulo de transformers (su `.device` es de solo lectura y ModelPatcher necesita escribirlo)."""

    def __init__(self, modulo):
        super().__init__()
        self.modulo = modulo
        self.device = None


class XeironPatcher(ModelPatcher):
    """ModelPatcher para módulos con capas XEIRON: mueve buffers (ComfyUI solo mueve `parameters`) y descarga por bloques."""

    def __init__(self, model, load_device, offload_device, size=0, weight_inplace_update=False, fast_disk=False):
        if not hasattr(model, "xeiron_traslado"):
            model.xeiron_traslado = Traslado(model)
        super().__init__(model, load_device, offload_device, size=size or model.xeiron_traslado.bytes(model, total=True),
                         weight_inplace_update=weight_inplace_update, fast_disk=fast_disk)
        if not hasattr(model, "xeiron_prestamos"):
            model.xeiron_prestamos = {}                          # índice de bloque -> PrestamoGPU (compartido por los clones)

    def bloques(self):
        return []

    def presupuesto(self, bytes_):
        return bytes_

    def _soltar_prestamos(self):
        for p in self.model.xeiron_prestamos.values():
            p.quitar()
        self.model.xeiron_prestamos.clear()

    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        with self.use_ejected():
            m, total, bloques = self.model, self.model_size(), self.bloques()
            self._soltar_prestamos()
            tam = [m.xeiron_traslado.bytes(b) for b in bloques]
            hueco = self.presupuesto(1e32 if full_load or not lowvram_model_memory else lowvram_model_memory)
            residentes = len(bloques)
            if hueco < total and bloques:
                libre = hueco - (total - sum(tam)) - max(tam)    # el resto del modelo y el bloque prestado siempre están en la GPU
                residentes = 0
                for t in tam:
                    if libre < t:
                        break
                    libre -= t
                    residentes += 1
            fuera = set()
            for i, b in enumerate(bloques):
                if i >= residentes:
                    fuera.add(id(b))
                    m.xeiron_traslado.mover_modulo(b, self.offload_device)
            m.xeiron_traslado.mover_modulo(m, device_to, fuera)
            for i in range(residentes, len(bloques)):
                m.xeiron_prestamos[i] = PrestamoGPU(bloques[i], device_to, m.xeiron_traslado)
            m.model_lowvram = residentes < len(bloques)
            m.device = device_to
            m.model_loaded_weight_memory = total - sum(tam[residentes:])
            m.model_offload_buffer_memory = max(tam) if m.model_lowvram else 0
            m.current_weight_patches_uuid = self.patches_uuid
            if m.model_lowvram:
                logging.info(f"[XEIRON] Carga parcial: {residentes}/{len(bloques)} bloques en la GPU "
                             f"({m.model_loaded_weight_memory / 1024**3:.2f} de {total / 1024**3:.2f} GiB); el resto sube al usarse.")
            for cb in self.get_all_callbacks(comfy.patcher_extension.CallbacksMP.ON_LOAD):
                cb(self, device_to, lowvram_model_memory, force_patch_weights, full_load)

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        with self.use_ejected():
            m, bloques, liberado = self.model, self.bloques(), 0
            for i in range(len(bloques) - 1, -1, -1):
                if liberado >= memory_to_free:
                    break
                if i in m.xeiron_prestamos:
                    continue
                liberado += m.xeiron_traslado.bytes(bloques[i])
                m.xeiron_traslado.mover_modulo(bloques[i], device_to)
                m.xeiron_prestamos[i] = PrestamoGPU(bloques[i], self.load_device, m.xeiron_traslado)
            if liberado:
                m.model_lowvram = True
                m.model_loaded_weight_memory -= liberado
                m.model_offload_buffer_memory = max(m.xeiron_traslado.bytes(b) for b in bloques)
            return liberado

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights:
            self._soltar_prestamos()
            if device_to is not None:
                tr = self.model.xeiron_traslado
                tr.mover_modulo(self.model, torch.device(device_to))
                if torch.device(device_to) != self.load_device:
                    tr.soltar(self.load_device)
        super().unpatch_model(device_to, unpatch_weights)


class XeironModelPatcher(XeironPatcher):
    """MODEL de ComfyUI con LoRA sumada en el forward."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.loras = {}                                          # módulo diffusers -> [(fuerza, parche, fuerza_modelo, hoja, tramo)]
        self.set_injections("xeiron_lora", [PatcherInjection(inject=_poner_loras, eject=_quitar_loras)])

    def bloques(self):
        dm = self.model.diffusion_model
        return list(getattr(dm.transformer, BLOQUES[dm.arch]))

    def presupuesto(self, bytes_):
        return 0.1 if self.model.xeiron_info.get("low_vram") else bytes_

    def clone(self, *a, **k):
        n = super().clone(*a, **k)
        n.loras = {m: list(v) for m, v in self.loras.items()}
        return n

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        aplicadas, rechazos = set(), {}
        lineales = {n for n, m in self.model.diffusion_model.transformer.named_modules() if hasattr(m, "in_features")}
        with self.use_ejected():
            for clave, parche in patches.items():
                destinos = _resolver_destino(self.model._mapa, clave)
                if not destinos:
                    continue
                motivo = next((r for r in (parche_admitido(parche, h) if m in lineales else "capa que no es lineal"
                                           for m, h, _ in destinos) if r), None)
                if motivo:
                    rechazos[motivo] = rechazos.get(motivo, 0) + 1
                    continue
                for modulo, hoja, tramo in destinos:
                    self.loras.setdefault(modulo, []).append((strength_patch, parche, strength_model, hoja, tramo))
                aplicadas.add(clave)
        for motivo, n in rechazos.items():
            logging.warning(f"[XEIRON] {n} parches de la LoRA no se aplican: {motivo}.")
        if aplicadas:
            logging.info(f"[XEIRON] LoRA: {len(aplicadas)} parches aplicados con fuerza {strength_patch}.")
        elif patches:
            logging.warning("[XEIRON] La LoRA no ha modificado ninguna capa.")
        return list(aplicadas)

    def hacer_sitio(self):
        """Antes de que ComfyUI calcule cuánto cabe: la VRAM que ocuparán las LoRA se suma a la memoria de inferencia."""
        self.model.bytes_lora = sum(t.nelement() * 2 for es in self.loras.values() for e in es
                                    for t in (e[1].weights if isinstance(e[1], WeightAdapterBase) else e[1][1]) if torch.is_tensor(t))
        gestor_vram.asegurar(self.model_size() - self.loaded_size() + self.model.bytes_lora)

    # Lo que exige el peso denso original no tiene sentido con pesos empaquetados: mejor un error claro que un resultado falso.
    def get_key_patches(self, filter_prefix=None):
        raise RuntimeError("XEIRON: no se pueden fusionar ni extraer modelos .xeiron (ModelMerge*, ModelSave, extracción de LoRA): "
                           "los pesos están cuantizados. Las LoRA sí se pueden aplicar.")

    model_state_dict = get_key_patches
    state_dict_for_saving = get_key_patches

    def add_hook_patches(self, *a, **k):
        raise RuntimeError("XEIRON: las LoRA programadas por pasos o por condición (Create Hook LoRA) no están soportadas; "
                           "usa LoraLoaderModelOnly.")


def _quitar_loras(patcher):
    for asa in patcher.model.__dict__.pop("xeiron_asas", []):
        asa.remove()


def _poner_loras(patcher):
    _quitar_loras(patcher)
    tr = patcher.model.diffusion_model.transformer
    asas = []
    for nombre, entradas in getattr(patcher, "loras", {}).items():
        asas.append(tr.get_submodule(nombre).register_forward_hook(SumaLora(entradas, patcher.load_device, patcher.model.diffusion_model.dtype)))
    patcher.model.__dict__["xeiron_asas"] = asas


# ---- construcción ----------------------------------------------------------------------------------------------------------------
def _config_comfy(arch, transformer, shift):
    if arch == "krea":
        cfg = comfy.supported_models.Krea2({"image_model": "krea2", "layers": len(transformer.transformer_blocks),
                                            "disable_unet_model_creation": True})
    else:
        c = transformer.config
        cfg = comfy.supported_models.ZImage({"image_model": "lumina2", "dim": c.dim, "n_layers": c.n_layers,
                                             "n_refiner_layers": c.n_refiner_layers, "disable_unet_model_creation": True})
    if shift is not None:
        cfg.sampling_settings = {**cfg.sampling_settings, "shift": float(shift)}
    cfg.set_inference_dtype(torch.bfloat16, None)
    return cfg


def crear_model_patcher(arch, transformer, info, shift=None, int8=None, fusion=False, load_device=None, offload_device=None):
    """transformer ya cargado (en RAM) -> MODEL de ComfyUI."""
    transformer.requires_grad_(False)
    transformer.eval()
    cfg = _config_comfy(arch, transformer, shift)
    modelo = (Krea2Xeiron if arch == "krea" else ZImageXeiron)(cfg)
    modelo._montar(TransformerXeiron(arch, transformer, int8=int8, fusion=fusion), {**info, "arch": arch})
    mm = comfy.model_management
    mp = XeironModelPatcher(modelo, load_device or mm.get_torch_device(), offload_device or torch.device("cpu"))

    def antes_de_muestrear(ejecutor, model, *a, **k):
        model.hacer_sitio()
        return ejecutor(model, *a, **k)

    comfy.patcher_extension.add_wrapper_with_key(WrappersMP.PREPARE_SAMPLING, "xeiron_vram", antes_de_muestrear,
                                                 mp.model_options, is_model_options=True)
    return mp


def patcher_de_modulo(modulo, ya_en=None):
    """Patcher para un módulo suelto (text encoder) que ComfyUI puede bajar a RAM. `ya_en`: device donde ya está cargado."""
    caja = CajaModulo(modulo)
    mp = XeironPatcher(caja, comfy.model_management.get_torch_device(), torch.device("cpu"))
    if ya_en is not None and torch.device(ya_en).type == mp.load_device.type:
        caja.device = mp.load_device
        caja.model_loaded_weight_memory = mp.model_size()
    return mp
