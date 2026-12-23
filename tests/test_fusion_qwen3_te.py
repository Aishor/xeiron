# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Pruebas de los kernels de fusion_qwen3_te.py frente a las operaciones de transformers (formas de Qwen3-4B, 512 tokens)."""
from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requiere CUDA")


@pytest.fixture(scope="module")
def F():
    from nucleo.transformer import fusion_qwen3_te
    return fusion_qwen3_te


@pytest.fixture(scope="module")
def M():
    from transformers.models.qwen3 import modeling_qwen3
    return modeling_qwen3


def _norma(M, dim):
    n = M.Qwen3RMSNorm(dim, eps=1e-6).to("cuda").to(torch.bfloat16)
    n.weight.data = torch.rand(dim, device="cuda").to(torch.bfloat16) + 0.5
    return n


def _cerca(a, b, tol=0.02):
    assert float((a.float() - b.float()).abs().max()) <= tol * max(1.0, float(b.float().abs().max()))


def test_rms_y_add_rms(F, M):
    torch.manual_seed(0)
    x = (torch.randn(512, 2560, device="cuda") * 3).to(torch.bfloat16)
    x[0, :8] *= 500                                  # canales masivos
    y = torch.randn(512, 2560, device="cuda").to(torch.bfloat16)
    n = _norma(M, 2560)
    _cerca(F.rms(x, n.weight, 1e-6), n(x))
    h, nn_ = F.add_rms(x, y, n.weight, 1e-6)
    _cerca(h, x + y)
    _cerca(nn_, n(x + y))


def test_silu_mul(F):
    torch.manual_seed(0)
    a = (torch.randn(512, 9728, device="cuda") * 2).to(torch.bfloat16)
    b = torch.randn(512, 9728, device="cuda").to(torch.bfloat16)
    _cerca(F.silu_mul(a, b), torch.nn.functional.silu(a) * b)


@pytest.mark.parametrize("H", [32, 8])
def test_qk_norm_rope(F, M, H):
    torch.manual_seed(0)
    D, T = 128, 512
    q = (torch.randn(T, H * D, device="cuda") * 2).to(torch.bfloat16)
    qn = _norma(M, D)
    pos = torch.arange(T, device="cuda")[None]
    inv = 1.0 / (1e6 ** (torch.arange(0, D, 2, device="cuda").float() / D))
    fr = (inv[None, :, None] @ pos[:, None, :].float()).transpose(1, 2)
    emb = torch.cat((fr, fr), dim=-1)
    cos, sin = emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)
    ref = qn(q.view(1, T, H, D)).transpose(1, 2)
    cq, _ = M.apply_rotary_pos_emb(ref, ref, cos, sin)
    _cerca(F.qk_norm_rope(q, qn.weight, cos, sin, 1, T, H, 1e-6), cq)


def test_activar_exige_transformers_fijado(F, monkeypatch):
    """Con otra version de transformers la fusion se desactiva (avisando) en vez de generar texto sin sentido."""
    import transformers
    monkeypatch.setattr(transformers, "__version__", "5.99.0")
    monkeypatch.delenv("XEIRON_FUSION_LLM", raising=False)
    F.desactivar()
    with pytest.warns(RuntimeWarning, match="fusion desactivada"):
        assert F.activar() is False
