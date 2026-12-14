# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Tests unitarios para FWHT-256 y via rapida fusionada de kv_q4 (T <= 4)."""
from __future__ import annotations

import ctypes
import pytest
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, apply_rotary_pos_emb

from nucleo.transformer.Code_Cpp.kv_q4 import CacheKVq4, HD, _kernel, _p
from nucleo.transformer.Code_Cpp.nvrtc_engine import launch_kernel


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requiere GPU CUDA")


def test_fwht256_equivale_matmul_h():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    cache = CacheKVq4(1, 4, 64, dev, grupo=6)
    x = torch.randn(12, HD, device=dev, dtype=torch.bfloat16)
    ref = x @ cache.H
    got = torch.empty_like(x)
    args = [ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(got.data_ptr())]
    launch_kernel(
        _kernel("kv_q4_fwht256_bf16"),
        (12, 1, 1),
        (HD, 1, 1),
        [_p(z) for z in args],
    )
    torch.cuda.synchronize()
    assert torch.allclose(got, ref, atol=2e-2, rtol=2e-2), f"max_diff={(got - ref).abs().max().item()}"


@pytest.mark.parametrize("T", [1, 2, 3, 4])
def test_atender_qkv_fusionado_equivale_referencia(T: int):
    torch.manual_seed(10 + T)
    dev = torch.device("cuda")
    NKV, G, LMAX, ROT = 4, 6, 128, 64
    NQ = NKV * G
    eps = 1e-6

    c_ref = CacheKVq4(1, NKV, LMAX, dev, grupo=G)
    c_fus = CacheKVq4(1, NKV, LMAX, dev, grupo=G)

    # Prellenar 20 posiciones identicas en ambas caches
    pos0 = torch.tensor([0], dtype=torch.long, device=dev)
    k0 = torch.randn(20, NKV, HD, device=dev, dtype=torch.bfloat16)
    v0 = torch.randn(20, NKV, HD, device=dev, dtype=torch.bfloat16)
    c_ref.escribir(0, k0, v0, pos0)
    c_fus.escribir(0, k0, v0, pos0)

    q_norm = Qwen3_5RMSNorm(HD, eps=eps).to(device=dev, dtype=torch.bfloat16).eval()
    k_norm = Qwen3_5RMSNorm(HD, eps=eps).to(device=dev, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        q_norm.weight.normal_(0.0, 0.2)
        k_norm.weight.normal_(0.0, 0.2)

    q_proj = torch.randn(1, T, NQ * HD * 2, device=dev, dtype=torch.bfloat16)
    k_proj = torch.randn(1, T, NKV * HD, device=dev, dtype=torch.bfloat16)
    v_proj = torch.randn(1, T, NKV * HD, device=dev, dtype=torch.bfloat16)
    ang = torch.randn(1, T, ROT, device=dev, dtype=torch.float32)
    cos = ang.cos().to(torch.bfloat16)
    sin = ang.sin().to(torch.bfloat16)
    pos = torch.tensor([20], dtype=torch.long, device=dev)

    with torch.no_grad():
        # Referencia
        q, gate = torch.chunk(q_proj.view(1, T, NQ, HD * 2), 2, dim=-1)
        gate = gate.reshape(1, T, -1)
        q_r = q_norm(q).transpose(1, 2)
        k_r = k_norm(k_proj.view(1, T, NKV, HD)).transpose(1, 2)
        v_r = v_proj.view(1, T, NKV, HD).transpose(1, 2)
        q_r, k_r = apply_rotary_pos_emb(q_r, k_r, cos, sin)
        c_ref.escribir(0, k_r[0].transpose(0, 1).contiguous(), v_r[0].transpose(0, 1).contiguous(), pos)
        o_ref = c_ref.atender(0, q_r[0].transpose(0, 1).contiguous(), pos)
        att_ref = o_ref.to(torch.bfloat16).reshape(1, T, -1) * torch.sigmoid(gate)

        # Fusionado
        att_fus = c_fus.atender_qkv_fusionado(
            0, q_proj, k_proj, v_proj, q_norm.weight, k_norm.weight, eps, cos, sin, pos,
        )
        torch.cuda.synchronize()

    assert torch.allclose(att_fus, att_ref, atol=3e-2, rtol=3e-2), (
        f"T={T}: max_diff={(att_fus - att_ref).abs().max().item()}"
    )
    assert (c_fus.kc[:, :, :20 + T] == c_ref.kc[:, :, :20 + T]).float().mean().item() > 0.99
    assert (c_fus.vc[:, :, :20 + T] == c_ref.vc[:, :, :20 + T]).float().mean().item() > 0.99
