# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Plugin de ComfyUI: el MODEL de XeironLoader frente al modelo nativo de ComfyUI con los mismos pesos (modelos diminutos, en CPU).

No usa la GPU ni ficheros .xeiron. Necesita ComfyUI y su Python:
    ComfyUI-Easy-Install\\python_embeded\\python.exe -m pytest tests/test_plugin_comfyui.py
COMFYUI_DIR indica la carpeta de ComfyUI si no está en ../ComfyUI-Easy-Install/ComfyUI."""
import json
import logging
import os
import sys
from pathlib import Path

import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
COMFY = Path(os.environ.get("COMFYUI_DIR", RAIZ.parent / "ComfyUI-Easy-Install" / "ComfyUI"))
if not (COMFY / "comfy").is_dir():
    pytest.skip("ComfyUI no encontrado (COMFYUI_DIR)", allow_module_level=True)
pytest.importorskip("comfy_aimdo", reason="ejecutar con el Python de ComfyUI")
torch.cuda.is_available = lambda: False
torch.cuda.device_count = lambda: 0
sys.path[:0] = [str(COMFY), str(RAIZ)]
import comfy.cli_args  # noqa: E402
comfy.cli_args.args.cpu = True
import comfy.lora  # noqa: E402
import comfy.model_base  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.supported_models  # noqa: E402
import comfy.utils  # noqa: E402

from Plugin_ComfyUI import modelo_nativo as mn  # noqa: E402
from Plugin_ComfyUI import nodes as pn  # noqa: E402

CPU = torch.device("cpu")
DIM_TXT, CAPAS_TXT = 64, 3


def _rellenar(m):
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * (0.05 if p.ndim > 1 else 0.3))


def _copiar(nativo, dif, mapa, extra):
    s, d = nativo.state_dict(), dif.state_dict()
    for k in d:
        o = mapa.get(k) or extra(k)
        t = s[o] if isinstance(o, str) else s[o[0]].narrow(*o[1])
        d[k] = t.reshape(d[k].shape).clone()
    dif.load_state_dict(d)


def _krea_extra(k):
    for a, b in (("text_fusion.", "txtfusion."), ("transformer_blocks.", "blocks."), ("scale_shift_table", "mod.lin"), (".norm1.weight", ".prenorm.scale"),
                 (".norm2.weight", ".postnorm.scale"), ("norm_q.weight", "qknorm.qnorm.scale"), ("norm_k.weight", "qknorm.knorm.scale"),
                 ("img_in.", "first."), ("time_embed.linear_1", "tmlp.0"), ("time_embed.linear_2", "tmlp.2"), ("time_mod_proj", "tproj.1"),
                 ("txt_in.norm.weight", "txtmlp.0.scale"), ("txt_in.linear_1", "txtmlp.1"), ("txt_in.linear_2", "txtmlp.3"),
                 ("final_layer.mod.lin", "last.modulation.lin"), ("final_layer.norm.weight", "last.norm.scale"), ("final_layer.linear", "last.linear")):
        k = k.replace(a, b)
    return k


def _pareja(arch):
    from diffusers import Krea2Transformer2DModel, ZImageTransformer2DModel
    if arch == "krea":
        uc = dict(image_model="krea2", features=256, channels=16, patch=2, layers=2, heads=2, kvheads=1, txtlayers=CAPAS_TXT, txtdim=DIM_TXT,
                  txtheads=2, txtkvheads=2, dtype=torch.float32)
        cfg = comfy.supported_models.Krea2(uc)
        cfg.set_inference_dtype(torch.float32, None)
        nat = comfy.model_base.Krea2(cfg)
        s = nat.diffusion_model.state_dict()
        dif = Krea2Transformer2DModel(
            in_channels=64, num_layers=2, num_refiner_text_blocks=2, num_attention_heads=2, num_key_value_heads=1, text_hidden_dim=DIM_TXT,
            rope_theta=1000.0, axes_dims_rope=[32, 48, 48], attention_head_dim=128, intermediate_size=s["blocks.0.mlp.gate.weight"].shape[0],
            num_layerwise_text_blocks=2, num_text_layers=CAPAS_TXT, text_intermediate_size=s["txtfusion.refiner_blocks.0.mlp.gate.weight"].shape[0],
            text_num_attention_heads=2, text_num_key_value_heads=2, timestep_embed_dim=256, norm_eps=1e-5)
        mapa = comfy.utils.krea2_to_diffusers(uc)
    else:
        uc = dict(image_model="lumina2", patch_size=2, in_channels=16, dim=1152, n_layers=2, n_refiner_layers=1, n_heads=12, n_kv_heads=12,
                  axes_dims=[32, 32, 32], axes_lens=[1536, 512, 512], rope_theta=256.0, ffn_dim_multiplier=8 / 3, qk_norm=True, cap_feat_dim=DIM_TXT,
                  z_image_modulation=True, time_scale=1000.0, pad_tokens_multiple=32, dtype=torch.float32)
        cfg = comfy.supported_models.ZImage(uc)
        cfg.set_inference_dtype(torch.float32, None)
        nat = comfy.model_base.Lumina2(cfg)
        dif = ZImageTransformer2DModel(all_f_patch_size=[1], all_patch_size=[2], axes_dims=[32, 32, 32], axes_lens=[1536, 512, 512],
                                       cap_feat_dim=DIM_TXT, dim=1152, in_channels=16, n_heads=12, n_kv_heads=12, n_layers=2, n_refiner_layers=1,
                                       norm_eps=1e-5, qk_norm=True, rope_theta=256.0, t_scale=1000.0)
        mapa = comfy.utils.z_image_to_diffusers(uc)
    _rellenar(nat.diffusion_model)
    _copiar(nat.diffusion_model, dif, mapa, _krea_extra)
    a = comfy.model_patcher.ModelPatcher(nat, CPU, CPU)
    b = mn.crear_model_patcher(arch, dif, {"path": "x", "shift": 3.0}, load_device=CPU, offload_device=CPU,
                               int8=dict(int8_gemm=False, int8_group=64, int8_max_bits=6))
    b.model.diffusion_model.dtype = torch.float32
    return a, b


@pytest.fixture(params=["z_image", "krea"])
def pareja(request):
    return (request.param, *_pareja(request.param))


def _cond(arch, n, semilla):
    d = DIM_TXT * (CAPAS_TXT if arch == "krea" else 1)
    return [[torch.randn(1, n, d, generator=torch.Generator().manual_seed(semilla)), {}]]


def _muestrear(arch, mp, cfg=1.0, denoise=1.0, lote=1, latente=None, mascara=None, tam=(16, 24), pasos=3, sampler="euler"):
    lat = latente if latente is not None else torch.zeros(lote, 16, *tam)
    lat = comfy.sample.fix_empty_latent_channels(mp, lat)
    ruido = comfy.sample.prepare_noise(lat, 7)
    return comfy.sample.sample(mp, ruido, pasos, cfg, sampler, "simple", _cond(arch, 11, 1), _cond(arch, 5, 2), lat, denoise=denoise,
                               noise_mask=mascara, disable_pbar=True, seed=7)


def _iguales(x, y, tol=2e-3):
    err = ((x.float() - y.float()).norm() / y.float().norm()).item()
    assert err < tol, f"error relativo {err:.2e}"


def test_ksampler_igual_que_el_nativo(pareja):
    arch, nat, xei = pareja
    _iguales(_muestrear(arch, xei), _muestrear(arch, nat))
    _iguales(_muestrear(arch, xei, cfg=4.0, lote=2, sampler="dpmpp_2m"), _muestrear(arch, nat, cfg=4.0, lote=2, sampler="dpmpp_2m"))
    _iguales(_muestrear(arch, xei, tam=(17, 23)), _muestrear(arch, nat, tam=(17, 23)))          # tamaño impar: relleno y recorte


def test_img2img_e_inpaint(pareja):
    arch, nat, xei = pareja
    base = torch.randn(1, 16, 16, 24)
    m = torch.zeros(1, 1, 16, 24)
    m[..., 12:] = 1
    _iguales(_muestrear(arch, xei, latente=base, denoise=0.5, mascara=m), _muestrear(arch, nat, latente=base, denoise=0.5, mascara=m))


def _r(*f, s=0.2):
    return torch.randn(*f) * s


def _loras(arch):
    """nombre -> LoRA en los formatos que circulan; las formas son las de los modelos diminutos."""
    if arch == "krea":
        k = "transformer_blocks.0.attn"
        return {
            "diffusers": {f"transformer.{k}.to_q.lora_A.weight": _r(4, 256), f"transformer.{k}.to_q.lora_B.weight": _r(256, 4),
                          f"transformer.{k}.to_out.0.lora_A.weight": _r(4, 256), f"transformer.{k}.to_out.0.lora_B.weight": _r(256, 4)},
            "nativa_kohya": {"lora_unet_blocks_1_attn_wk.lora_down.weight": _r(4, 256), "lora_unet_blocks_1_attn_wk.lora_up.weight": _r(128, 4),
                             "lora_unet_blocks_1_attn_wk.alpha": torch.tensor(2.0)},
            "lokr": {f"diffusion_model.{k}.to_v.lokr_w1": _r(4, 4), f"diffusion_model.{k}.to_v.lokr_w2": _r(32, 64, s=0.05)},
        }
    a = "layers.0.attention"
    return {
        "diffusers": {f"diffusion_model.{a}.{p}.{x}.weight": _r(*f) for p in ("to_q", "to_k", "to_v", "to_out.0")
                      for x, f in (("lora_A", (4, 1152)), ("lora_B", (1152, 4)))},
        "nativa_qkv": {"lora_unet_layers_1_attention_qkv.lora_down.weight": _r(4, 1152), "lora_unet_layers_1_attention_qkv.lora_up.weight": _r(3456, 4),
                       "lora_unet_layers_1_attention_qkv.alpha": torch.tensor(2.0)},
        "lokr_qkv": {f"diffusion_model.{a}.qkv.lokr_w1": _r(12, 4), f"diffusion_model.{a}.qkv.lokr_w2_a": _r(288, 4), f"diffusion_model.{a}.qkv.lokr_w2_b": _r(4, 288),
                     f"diffusion_model.{a}.qkv.alpha": torch.tensor(4.0)},
        "loha": {f"diffusion_model.layers.0.feed_forward.w1.hada_{x}": _r(*f, s=0.4) for x, f in
                 (("w1_a", (3072, 4)), ("w1_b", (4, 1152)), ("w2_a", (3072, 4)), ("w2_b", (4, 1152)))},
        "diff": {"diffusion_model.layers.0.adaLN_modulation.0.diff": _r(4608, 256, s=0.05), "diffusion_model.layers.0.adaLN_modulation.0.diff_b": _r(4608)},
        "refinador": {"diffusion_model.context_refiner.0.feed_forward.w2.lora_A.weight": _r(4, 3072),
                      "diffusion_model.context_refiner.0.feed_forward.w2.lora_B.weight": _r(1152, 4)},
    }


def test_lora_igual_que_fusionada_en_el_nativo(pareja):
    """El LoraLoader estándar sobre XEIRON da lo mismo que ComfyUI fusionando la LoRA en el peso denso."""
    arch, nat, xei = pareja
    base = _muestrear(arch, xei, pasos=2)
    todas_n, todas_x = nat, xei
    for nombre, lora in _loras(arch).items():
        n, _ = comfy.sd.load_lora_for_models(nat, None, lora, 0.8, 0)
        x, _ = comfy.sd.load_lora_for_models(xei, None, lora, 0.8, 0)
        rx = _muestrear(arch, x, pasos=2)
        assert (rx - base).norm() / base.norm() > 1e-2, f"{nombre}: la LoRA no cambia nada"
        _iguales(rx, _muestrear(arch, n, pasos=2))
        todas_n, _ = comfy.sd.load_lora_for_models(todas_n, None, lora, 0.5, 0)
        todas_x, _ = comfy.sd.load_lora_for_models(todas_x, None, lora, 0.5, 0)
    _iguales(_muestrear(arch, todas_x, pasos=2), _muestrear(arch, todas_n, pasos=2))                  # encadenadas
    assert torch.equal(_muestrear(arch, xei, pasos=2), base), "el modelo sin LoRA ha quedado modificado"


def test_lora_no_admitida_avisa(caplog):
    _, xei = _pareja("z_image")
    k = "diffusion_model.layers.0.attention.to_q"
    dora = {f"{k}.lora_A.weight": _r(4, 1152), f"{k}.lora_B.weight": _r(1152, 4), f"{k}.dora_scale": _r(1152, 1)}
    with caplog.at_level(logging.WARNING):
        x, _ = comfy.sd.load_lora_for_models(xei, None, dora, 1.0, 0)
    assert "DoRA" in caplog.text and "NOT LOADED" in caplog.text and not x.loras
    with pytest.raises(RuntimeError, match="fusionar"):
        xei.get_key_patches()


def test_carga_parcial_y_descarga():
    _, xei = _pareja("z_image")
    m, bloque = xei.model, xei.model.xeiron_traslado.bytes(xei.bloques()[0])
    ref = _muestrear("z_image", xei, pasos=2)
    xei.detach()
    xei.partially_load(CPU, xei.model_size() - 1)                  # falta 1 byte: cabe el bloque prestado y ninguno residente más
    assert m.model_lowvram and m.model_loaded_weight_memory == xei.model_size() - bloque * len(m.xeiron_prestamos)
    xei.detach()
    xei.partially_load(CPU, 1e32)
    assert not m.model_lowvram and not m.xeiron_prestamos
    assert xei.partially_unload(CPU, 1) == bloque and list(m.xeiron_prestamos) == [1]
    _iguales(_muestrear("z_image", xei, pasos=2), ref, 1e-6)


def test_traslado_conserva_lo_compartido():
    """Como en los .xeiron con enrejado: una tabla común y vistas del mismo bloque de ceros. meta hace de «GPU»."""
    tabla, ceros, meta = torch.arange(8), torch.zeros(100), torch.device("meta")
    red = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(3))
    for i, c in enumerate(red):
        c.register_buffer("tabla", tabla, persistent=False)
        c.register_buffer("centros", ceros[:10 + (i > 0)])
    tr = mn.Traslado(red)
    propios = 3 * (16 + 4) * 4
    assert tr.bytes(red) == propios and tr.bytes(red, total=True) == propios + 8 * 8 + 100 * 4
    pesos = [c.weight for c in red]
    tr.mover_modulo(red, meta, fuera={id(red[2])})
    assert red[0].tabla is red[1].tabla and red[0].tabla.is_meta and red[2].tabla is tabla
    assert red[0].weight.is_meta and isinstance(red[0].weight, torch.nn.Parameter) and red[2].weight is pesos[2]
    p = mn.PrestamoGPU(red[2], meta, tr)                          # el bloque prestado reutiliza la copia común
    p.subir()
    assert red[2].tabla is red[0].tabla and red[2].centros is red[1].centros and red[2].centros.shape == (11,)
    p.quitar()
    assert red[2].tabla is tabla and red[2].weight is pesos[2]
    tr.soltar(meta)
    assert all(meta not in c for c in tr.grupos.values())


def test_prestamo_sube_y_restaura():
    """Con device meta como «GPU»: el forward ve los tensores prestados y al salir (también con error) vuelven los de RAM."""
    lin = torch.nn.Linear(4, 4)
    lin.register_buffer("b", torch.ones(3))
    w, b, vistos = lin.weight, lin.b, []
    lin.forward = lambda x: vistos.append((lin.weight.device.type, lin.b.device.type)) or 1 / 0
    p = mn.PrestamoGPU(lin, torch.device("meta"))
    with pytest.raises(ZeroDivisionError):
        lin(None)
    assert vistos == [("meta", "meta")] and lin.weight is w and lin.b is b
    p.quitar()
    assert not lin._forward_pre_hooks and not lin._forward_hooks


# ---- ControlNet de Z-Image --------------------------------------------------------------------------------------------------------
class _Vae:
    """VAE de mentira: cada celda de 8x8 px es la media de color repetida en 16 canales."""

    def spacial_compression_encode(self):
        return 8

    def encode(self, img):
        x = torch.nn.functional.avg_pool2d(img.movedim(-1, 1).float(), 8)
        return x.repeat(1, 6, 1, 1)[:, :16] * torch.linspace(-1, 1, 16).view(1, -1, 1, 1)


def _controlnet(refinador, extra=0):
    from comfy.ldm.lumina.controlnet import ZImage_Control
    m = ZImage_Control(dim=1152, n_heads=12, n_kv_heads=12, n_control_layers=2, refiner_control=refinador, additional_in_dim=extra,
                       dtype=torch.float32, operations=comfy.ops.disable_weight_init)
    _rellenar(m)
    # El nodo reparte las capas de control entre los 30 bloques del modelo real; con 30 declaradas, los 2 del diminuto reciben una cada uno
    m.control_layers = torch.nn.ModuleList(list(m.control_layers) + [m.control_layers[1]] * 28)
    m.n_control_layers = 30
    return comfy.model_patcher.ModelPatcher(m, CPU, CPU)


@pytest.mark.parametrize("refinador,inpaint", [(False, False), (True, False), (True, True)])
def test_controlnet_igual_que_el_nativo(refinador, inpaint):
    from comfy_extras.nodes_model_patch import ZImageFunControlnet
    nat, xei = _pareja("z_image")
    cn, vae = _controlnet(refinador, 17 if inpaint else 0), _Vae()
    img = torch.rand(1, 128, 192, 3, generator=torch.Generator().manual_seed(5))
    k = dict(image=img, strength=0.7)
    if inpaint:
        m = torch.zeros(1, 128, 192)
        m[..., 96:] = 1
        k.update(inpaint_image=1 - img, mask=m)
    base = _muestrear("z_image", xei, pasos=2)
    n, x = (ZImageFunControlnet().diffsynth_controlnet(mp, cn, vae, **k)[0] for mp in (nat, xei))
    rx = _muestrear("z_image", x, pasos=2)
    assert (rx - base).norm() / base.norm() > 1e-2, "el ControlNet no cambia nada"
    _iguales(rx, _muestrear("z_image", n, pasos=2))
    _iguales(_muestrear("z_image", x, pasos=2, cfg=3.0, lote=2), _muestrear("z_image", n, pasos=2, cfg=3.0, lote=2))
    # solo en la primera parte del muestreo, y encima una LoRA
    k["end_percent"] = 0.4
    lora = _loras("z_image")["nativa_qkv"]
    n, x = (comfy.sd.load_lora_for_models(ZImageFunControlnet().diffsynth_controlnet(mp, cn, vae, **k)[0], None, lora, 1.0, 0)[0] for mp in (nat, xei))
    _iguales(_muestrear("z_image", x), _muestrear("z_image", n))
    assert torch.equal(_muestrear("z_image", xei, pasos=2), base), "quedan ganchos del ControlNet en el modelo"
    if not refinador:                                                                                  # también con XeironSampler
        s = _xsampler("z_image", xei)
        x = ZImageFunControlnet().diffsynth_controlnet(xei, cn, vae, **{**k, "end_percent": 1.0})[0]
        assert (_xsampler("z_image", x) - s).norm() / s.norm() > 1e-2


# ---- XeironSampler ----------------------------------------------------------------------------------------------------------------
def _xsampler(arch, mp, **k):
    a = dict(model=mp, positive=_cond(arch, 11, 1), negative=_cond(arch, 5, 2), latent_image={"samples": torch.zeros(1, 16, 16, 24)}, seed=3,
             steps=3, cfg=1.0, show_telemetry=False)
    a.update(k)
    return pn.XeironSampler().sample(**a)[0]["samples"]


def test_xeiron_sampler(pareja, monkeypatch):
    arch, nat, xei = pareja
    base = _xsampler(arch, xei)
    # La misma trayectoria con el sampler nativo, partiendo del mismo ruido y las mismas sigmas
    sig = pn.build_sigmas("model_default", pn._scheduler_de(arch, 1.15 if arch == "krea" else 3.0), arch, 3, 16, 24).float()
    g = torch.Generator().manual_seed(3)
    ruido = torch.randn(1, 16, 16, 24, generator=g, dtype=torch.bfloat16).float()
    lat = comfy.sample.fix_empty_latent_channels(nat, torch.zeros(1, 16, 16, 24))
    ref = comfy.sample.sample_custom(nat, ruido.reshape(lat.shape), 1.0, comfy.samplers.sampler_object("euler"), sig, _cond(arch, 11, 1),
                                     _cond(arch, 5, 2), lat, disable_pbar=True, seed=3)
    _iguales(base, ref.reshape(base.shape), 2e-2)                                                      # XeironSampler pasa x en bf16
    # el shift pedido no se queda pegado al modelo
    if arch == "z_image":
        otro = _xsampler(arch, xei, scheduler_shift=8.0)
        assert not torch.equal(otro, base)
        from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
        assert torch.equal(_xsampler(arch, ModelSamplingAuraFlow().patch_aura(xei, 8.0)[0]), otro)      # el nodo nativo de shift también vale
    assert torch.equal(_xsampler(arch, xei), base)
    # el CFG actúa también con lotes, y cada imagen del lote sale distinta
    dos = {"samples": torch.zeros(2, 16, 16, 24)}
    con, sin = _xsampler(arch, xei, latent_image=dos, cfg=5.0), _xsampler(arch, xei, latent_image=dos)
    assert (con - sin).norm() / sin.norm() > 1e-2 and not torch.equal(con[0], con[1])
    # img2img: con poco denoise el resultado se parece al latente de entrada
    ent = {"samples": torch.randn(1, 16, 16, 24)}
    cerca, lejos = ((_xsampler(arch, xei, latent_image=ent, denoise=d) - ent["samples"]).norm() for d in (0.1, 1.0))
    assert cerca < 0.6 * lejos
    # LoRA también por este camino
    x, _ = comfy.sd.load_lora_for_models(xei, None, _loras(arch)["diffusers"], 1.0, 0)
    assert (_xsampler(arch, x) - base).norm() / base.norm() > 1e-2
    with pytest.raises(RuntimeError, match="XeironLoader"):
        _xsampler(arch, nat)


# ---- cargador ---------------------------------------------------------------------------------------------------------------------
class _Lector:
    def __init__(self, claves, config=None):
        self._c, self._cfg = claves, config or {}

    def keys(self):
        return self._c

    def config_embebida(self):
        return {k: json.dumps(v) for k, v in self._cfg.items()}


def test_esqueleto_segun_el_fichero(monkeypatch):
    from diffusers import ZImageTransformer2DModel
    conf = dict(pn.CONFIG_POR_DEFECTO["z_image"], n_layers=3)
    with torch.device("meta"):
        claves = list(ZImageTransformer2DModel(**conf).state_dict())
    cfg = {"transformer/config.json": {"_class_name": "ZImageTransformer2DModel", **conf}}
    monkeypatch.setattr(pn, "XeironReader", lambda p, verify_sha256: lector)
    lector = _Lector(claves, cfg)
    m, arch, _ = pn.build_dit_skeleton_for_xeiron("renombrado_krea.xeiron", "krea")                     # manda el contenido, no el nombre
    assert arch == "z_image" and len(m.layers) == 3
    lector = _Lector(claves[:-1], cfg)
    with pytest.raises(ValueError, match="faltan 1 pesos"):
        pn.build_dit_skeleton_for_xeiron("a.xeiron")
    lector = _Lector(["model.embed_tokens.weight"])
    with pytest.raises(ValueError, match="XeironCLIPLoader"):
        pn.build_dit_skeleton_for_xeiron("a.xeiron")


def test_mu_de_krea_como_la_pipeline_oficial():
    from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift
    raw = {"destilado": False, "scheduler": {}}
    for h, w in ((128, 128), (96, 160), (192, 192)):
        assert pn.mu_krea(raw, h, w) == pytest.approx(calculate_shift(h * w // 4, 256, 6400, 0.5, 1.15))
        assert pn.mu_krea({"destilado": True}, h, w) == 1.15
