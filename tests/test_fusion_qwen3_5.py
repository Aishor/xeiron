# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Tests unitarios de equivalencia numerica para nucleo/transformer/fusion_qwen3_5.py."""
from __future__ import annotations

import copy
import pytest
import torch
from transformers import StaticCache
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5RMSNorm

from nucleo.transformer import fusion_qwen3_5 as fq35


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requiere GPU CUDA")


def test_rms1p_y_add_rms1p_equivalen_hf():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    D, eps = 512, 1e-6
    norm = Qwen3_5RMSNorm(D, eps=eps).to(device=dev, dtype=torch.bfloat16).eval()
    norm.weight.data.normal_(0.0, 0.2)

    x = torch.randn(2, 3, D, device=dev, dtype=torch.bfloat16)
    y = torch.randn(2, 3, D, device=dev, dtype=torch.bfloat16)

    with torch.no_grad():
        ref_n = norm(x)
        got_n = fq35.rms1p(x, norm.weight, eps)
        assert torch.allclose(got_n, ref_n, atol=1e-2, rtol=1e-2)

        ref_h = x + y
        ref_an = norm(ref_h)
        got_h, got_an = fq35.add_rms1p(x, y, norm.weight, eps)
        assert torch.equal(got_h, ref_h)
        assert torch.allclose(got_an, ref_an, atol=1e-2, rtol=1e-2)


def test_gdn_paso_1_token_equivale_hf_todas_las_cabezas():
    pytest.importorskip("fla", reason="requiere flash-linear-attention")
    torch.manual_seed(42)
    dev = torch.device("cuda")
    cfg = Qwen3_5TextConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        linear_num_key_heads=2,
        linear_num_value_heads=8,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"],
    )

    fq35.desactivar()
    try:
        mod_ref = Qwen3_5GatedDeltaNet(cfg, 0).to(device=dev, dtype=torch.bfloat16).eval()
        # Pesos no triviales en A_log y dt_bias para probar decaimiento real
        with torch.no_grad():
            mod_ref.A_log.uniform_(-2.0, 1.0)
            mod_ref.dt_bias.uniform_(-0.5, 0.5)
        mod_fus = copy.deepcopy(mod_ref).to(device=dev, dtype=torch.bfloat16).eval()

        cache_ref = StaticCache(config=cfg, max_cache_len=32)
        cache_fus = StaticCache(config=cfg, max_cache_len=32)

        x_prefill = torch.randn(1, 6, 256, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            o_pre_ref = mod_ref(x_prefill, cache_params=cache_ref)
            o_pre_fus = mod_fus(x_prefill, cache_params=cache_fus)
            assert torch.allclose(o_pre_fus, o_pre_ref, atol=1e-2, rtol=1e-2)

        fq35.activar()
        for paso in range(4):
            x_tok = torch.randn(1, 1, 256, device=dev, dtype=torch.bfloat16)
            with torch.no_grad():
                # Referencia HF sin fusion
                fq35.desactivar()
                o_ref = mod_ref(x_tok, cache_params=cache_ref)
                # Camino fusionado (_gdn_paso)
                fq35.activar()
                o_fus = fq35._gdn_paso(mod_fus, x_tok, cache_fus)
                assert o_fus is not None, f"_gdn_paso devolvio None en paso {paso}"

            assert o_fus.shape == o_ref.shape
            assert torch.allclose(o_fus, o_ref, atol=2e-2, rtol=2e-2), (
                f"Paso {paso}: max_diff={(o_fus - o_ref).abs().max().item()}"
            )
            assert torch.allclose(
                cache_fus.layers[0].conv_states[0],
                cache_ref.layers[0].conv_states[0],
                atol=1e-2,
                rtol=1e-2,
            )
            assert torch.allclose(
                cache_fus.layers[0].recurrent_states[0],
                cache_ref.layers[0].recurrent_states[0],
                atol=2e-2,
                rtol=2e-2,
            )
    finally:
        fq35.desactivar()


@pytest.mark.parametrize("T", [2, 3, 4])
def test_gdn_paso_multi_equivale_hf_y_estados_mtp(T: int):
    torch.manual_seed(123 + T)
    dev = torch.device("cuda")
    cfg = Qwen3_5TextConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        linear_num_key_heads=2,
        linear_num_value_heads=8,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"],
    )

    fq35.desactivar()
    try:
        mod_ref = Qwen3_5GatedDeltaNet(cfg, 0).to(device=dev, dtype=torch.bfloat16).eval()
        with torch.no_grad():
            mod_ref.A_log.uniform_(-2.0, 1.0)
            mod_ref.dt_bias.uniform_(-0.5, 0.5)
        mod_fus = copy.deepcopy(mod_ref).to(device=dev, dtype=torch.bfloat16).eval()
        mod_fus._parcheado_mtp = True

        cache_ref = StaticCache(config=cfg, max_cache_len=32)
        cache_fus = StaticCache(config=cfg, max_cache_len=32)

        x_pre = torch.randn(1, 5, 256, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            _ = mod_ref(x_pre, cache_params=cache_ref)
            _ = mod_fus(x_pre, cache_params=cache_fus)

        # Paso multi-token
        x_multi = torch.randn(1, T, 256, device=dev, dtype=torch.bfloat16)
        outs_ref = []
        estados_ref = []
        with torch.no_grad():
            for t in range(T):
                outs_ref.append(mod_ref(x_multi[:, t:t + 1], cache_params=cache_ref))
                if t < T - 1:
                    estados_ref.append(cache_ref.layers[0].recurrent_states[0].clone())
            o_ref = torch.cat(outs_ref, dim=1)

            fq35.activar()
            o_fus = fq35._gdn_paso_multi(mod_fus, x_multi, cache_fus)
            assert o_fus is not None

        assert o_fus.shape == o_ref.shape
        assert torch.allclose(o_fus, o_ref, atol=2e-2, rtol=2e-2), (
            f"T={T}: max_diff={(o_fus - o_ref).abs().max().item()}"
        )
        assert torch.allclose(
            cache_fus.layers[0].conv_states[0],
            cache_ref.layers[0].conv_states[0],
            atol=1e-2,
            rtol=1e-2,
        )
        assert torch.allclose(
            cache_fus.layers[0].recurrent_states[0],
            cache_ref.layers[0].recurrent_states[0],
            atol=2e-2,
            rtol=2e-2,
        )
        assert len(mod_fus._estados_tras) == T - 1
        for j in range(T - 1):
            assert torch.allclose(mod_fus._estados_tras[j], estados_ref[j], atol=2e-2, rtol=2e-2)
    finally:
        fq35.desactivar()


@pytest.mark.parametrize("T", [1, 2, 3, 4])
def test_proy_ba_beta_g_equivale_linear_y_beta_g(T: int):
    import torch.nn.functional as F
    import triton

    torch.manual_seed(7 + T)
    dev = torch.device("cuda")
    D, HV = 5120, 48
    x = torch.randn(T, D, device=dev, dtype=torch.bfloat16)
    wb = torch.randn(HV, D, device=dev, dtype=torch.bfloat16) * 0.02
    wa = torch.randn(HV, D, device=dev, dtype=torch.bfloat16) * 0.02
    alog = torch.empty(HV, device=dev, dtype=torch.float32).uniform_(-2.0, 1.0)
    dtb = torch.empty(HV, device=dev, dtype=torch.float32).uniform_(-0.5, 0.5)

    with torch.no_grad():
        b_ref = F.linear(x, wb)
        a_ref = F.linear(x, wa)
        beta_ref = b_ref.sigmoid().reshape(-1)
        g_ref = (-alog.exp() * F.softplus(a_ref.float() + dtb)).reshape(-1)

        beta_got = torch.empty(T * HV, dtype=torch.bfloat16, device=dev)
        g_got = torch.empty(T * HV, dtype=torch.float32, device=dev)
        fq35._proy_ba_beta_g_kernel[(2 * HV,)](
            x, wb, wa, alog, dtb, beta_got, g_got,
            D=D, HV=HV, T=T, BLOCK_K=min(1024, triton.next_power_of_2(D)), num_warps=4,
        )

    assert torch.allclose(beta_got, beta_ref, atol=1e-2, rtol=1e-2)
    assert torch.allclose(g_got, g_ref, atol=2e-2, rtol=2e-2)
