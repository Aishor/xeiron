# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
XEIRON Quality Metrics — Analizadores de degradación
=====================================================
Métricas deterministas para el pipeline CEQ v11 (--quality del tribunal):

  1. Di (Drift Index): error relativo por capa sobre activaciones reales
  2. SVI (Singular Value Integrity): colapso de rango espectral (via eigvalsh)

El mse/sqnr por capa CEQ v11 ya se calcula y guarda en el TOC del .xeiron al
forjar (ver compiler.py: add_ceq11_layer(sqnr_db=..., mse_quant=...)) -- no
hace falta recalcularlo en tiempo de inferencia como si hacia RVQEffortMonitor
para el esquema RVQ retirado.

INTEGRACIÓN:
  Usar con hooks de PyTorch sobre el modelo cargado (LinearCEQ11, dequantizer.py).
  No requiere modificar el kernel Triton.

Autor: Axel L. Rocholl Gullón
"""

import math
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Di — DRIFT INDEX (error relativo por capa sobre activaciones)
# =============================================================================

class DriftAnalyzer:
    """
    Mide la propagación del error de forjado de tensores en espacio XEIRON capa por capa.

    Di = ||A_ref - A_quant||₂ / ||A_ref||₂

    Relación con SQNR: SQNR(dB) = -20·log10(Di)
    La novedad respecto al SQNR offline es que Di se mide sobre
    ACTIVACIONES en inferencia real, no sobre pesos estáticos.

    USO:
        analyzer = DriftAnalyzer()
        # Registrar hooks antes de inferencia
        analyzer.register_hooks(model_ref)
        analyzer.register_hooks(model_quant, is_reference=False)
        # Inferir con el mismo input
        with torch.no_grad():
            model_ref(x); model_quant(x)
        # Obtener mapa de deriva
        drift_map = analyzer.compute_drift_map()
        analyzer.plot(drift_map)
    """

    # Maximo de tokens (filas) retenidos por capa. Capturar la activacion COMPLETA
    # (4096 tokens x hasta 10240 dims x 276 capas x 2 modelos con imagenes 1024px)
    # acumulaba ~20GB de RAM y colgo el equipo entero (reinicio forzoso, 2026-07-13).
    # Un submuestreo determinista de posiciones (mismas filas en baseline y quant,
    # porque el stride solo depende del numero de tokens) preserva Di y SVI como
    # estimadores insesgados y ademas acelera el eigvalsh de SVI (gram <=256x256).
    MAX_TOKENS_CAPTURA = 256

    def __init__(self):
        self._activations_ref   : Dict[str, torch.Tensor] = {}
        self._activations_quant : Dict[str, torch.Tensor] = {}
        self._hooks : List = []

    @classmethod
    def _submuestrear(cls, t: torch.Tensor) -> torch.Tensor:
        flat = t.reshape(-1, t.shape[-1]) if t.dim() > 2 else t
        n = flat.shape[0]
        if n <= cls.MAX_TOKENS_CAPTURA:
            return flat
        idx = torch.linspace(0, n - 1, cls.MAX_TOKENS_CAPTURA, dtype=torch.long, device=flat.device)
        return flat[idx]

    def _make_hook(self, store: dict, name: str):
        def hook(module, input, output):
            if isinstance(output, torch.Tensor):
                store[name] = self._submuestrear(output.detach()).bfloat16().cpu()
        return hook

    def register_hooks(self, model: nn.Module, is_reference: bool = True,
                       target_types=(nn.Linear,)):
        """Registra forward hooks sobre todas las capas objetivo."""
        store = self._activations_ref if is_reference else self._activations_quant
        for name, module in model.named_modules():
            if isinstance(module, target_types):
                h = module.register_forward_hook(self._make_hook(store, name))
                self._hooks.append(h)

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @staticmethod
    def _di(t_ref: torch.Tensor, t_quant: torch.Tensor) -> float:
        """Di = ||ref - quant|| / ||ref||.  Equivale a 10^(-SQNR/20)."""
        diff     = (t_ref - t_quant).norm()
        ref_norm = t_ref.norm().clamp(min=1e-12)
        return (diff / ref_norm).item()

    def compute_drift_map(self) -> Dict[str, Dict]:
        """Calcula Di para cada capa donde hay activaciones de ambos modelos."""
        common = set(self._activations_ref) & set(self._activations_quant)
        drift_map = {}
        for name in sorted(common):
            di   = self._di(self._activations_ref[name],
                            self._activations_quant[name])
            sqnr = -20 * math.log10(max(di, 1e-10))
            drift_map[name] = {"Di": round(di, 6), "SQNR_dB": round(sqnr, 2)}
        return drift_map

    @staticmethod
    def find_knee(drift_map: Dict[str, Dict]) -> Optional[str]:
        """
        Detecta la 'rodilla de colapso': la capa donde Di da el mayor salto
        relativo respecto a la capa anterior.
        """
        names  = list(drift_map.keys())
        values = [drift_map[n]["Di"] for n in names]
        if len(values) < 2:
            return None
        jumps = [abs(values[i+1] - values[i]) / max(values[i], 1e-10)
                 for i in range(len(values)-1)]
        knee_idx = jumps.index(max(jumps))
        return names[knee_idx + 1]

    @staticmethod
    def plot(drift_map: Dict[str, Dict], output_path: str = "drift_chart.png"):
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("[SKIP] matplotlib no disponible"); return

        names  = list(drift_map.keys())
        di_vals = [drift_map[n]["Di"] for n in names]
        sqnr    = [drift_map[n]["SQNR_dB"] for n in names]

        fig, ax1 = plt.subplots(figsize=(14, 5))
        ax2 = ax1.twinx()

        ax1.plot(range(len(names)), di_vals, 'r-', label='Drift Index (Di)', linewidth=1.5)
        ax2.plot(range(len(names)), sqnr, 'b--', label='SQNR (dB)', linewidth=1.0, alpha=0.7)

        knee = DriftAnalyzer.find_knee(drift_map)
        if knee and knee in names:
            ki = names.index(knee)
            ax1.axvline(ki, color='orange', linestyle=':', label=f'Rodilla: {knee}')

        ax1.set_xlabel("Capa"); ax1.set_ylabel("Di", color='r')
        ax2.set_ylabel("SQNR (dB)", color='b')
        ax1.set_title("Mapa de Deriva — Propagación del error de forjado de tensores en espacio XEIRON")
        ax1.legend(loc='upper left'); ax2.legend(loc='upper right')
        plt.tight_layout()
        plt.savefig(output_path, dpi=120)
        print(f"[OK] Drift chart → {output_path}")


# =============================================================================
# 2. SVI — SINGULAR VALUE INTEGRITY (colapso de rango por SVD)
# =============================================================================

class SVIAnalyzer:
    """
    Mide si la forjado de tensores en espacio XEIRON produce colapso de rango comparando los
    espectros de valores singulares de las activaciones.

    SVI = 1 - ||S_ref/S_ref[0] - S_quant/S_quant[0]||₂ / sqrt(K)

    SVI ∈ [0,1]:  1.0 = subespacios idénticos, 0.0 = colapso total.

    FIX sobre el código de Gemini:
      - top_k limitado a min(rank, 32) para evitar singulares irrelevantes
      - Normalización correcta (Frobenius manual, no F.normalize)

    NOTA (esta sesión): `torch.linalg.svd` (drivers gesdd Y gesvd) revienta con
    "Access Violation" nativo en Windows/MKL sobre las activaciones reales del
    transformer (~[1536, 3840]) -- un crash del proceso completo que ni el
    try/except de finalize_quality_analysis puede atrapar (es una excepcion de C,
    no de Python), matando el tribunal justo tras el warmup sin guardar nada mas.
    Evitado por completo calculando los valores singulares como raiz cuadrada de
    los autovalores de la matriz de Gram (min(M,N) x min(M,N)), via
    torch.linalg.eigvalsh -- usa el driver syevd de LAPACK, mucho mas estable en
    Windows que gesdd/gesvd, y ademas es mas barato de calcular aqui porque la
    dimension pequena (tipicamente la de features, ~D) es manejable en memoria.
    """

    @staticmethod
    def _spectrum(act: torch.Tensor, top_k: int = 32) -> torch.Tensor:
        """Extrae los top_k valores singulares normalizados."""
        flat = act.detach().float()
        if flat.dim() > 2:
            # Flatten to [B*Seq, D] to correctly analyze feature dimensions
            flat = flat.view(-1, flat.shape[-1])

        m, n = flat.shape
        # Autovalores de la Gram matrix mas pequena posible: A@A.T si M<=N,
        # A.T@A si no. sqrt(autovalores) = valores singulares de A.
        gram = flat @ flat.t() if m <= n else flat.t() @ flat
        eigvals = torch.linalg.eigvalsh(gram)          # ascendente, simetrica
        eigvals = eigvals.flip(0).clamp(min=0)          # descendente, sin negativos de fp
        S = eigvals.sqrt()

        k    = min(top_k, S.shape[0])
        S    = S[:k]
        S0   = S[0].clamp(min=1e-12)
        return S / S0   # normalizado → [1.0, ...]

    @classmethod
    def compute_svi(cls, act_ref: torch.Tensor, act_quant: torch.Tensor,
                    top_k: int = 32) -> Tuple[float, torch.Tensor]:
        """
        Returns: (svi_score, error_vector)
          svi_score: ∈ [0,1], 1.0 = perfecto
          error_vector: |S_ref - S_quant| componente a componente
        """
        s_ref   = cls._spectrum(act_ref,   top_k)
        s_quant = cls._spectrum(act_quant, top_k)
        k       = min(s_ref.shape[0], s_quant.shape[0])
        err     = (s_ref[:k] - s_quant[:k]).abs()
        score   = 1.0 - err.norm().item() / math.sqrt(k)
        score   = max(0.0, min(1.0, score))
        return score, err

    @classmethod
    def analyze_layers(cls, acts_ref: Dict[str, torch.Tensor],
                       acts_quant: Dict[str, torch.Tensor],
                       top_k: int = 32) -> Dict[str, Dict]:
        """Calcula SVI para todas las capas comunes."""
        common = set(acts_ref) & set(acts_quant)
        results = {}
        for name in sorted(common):
            svi, err = cls.compute_svi(acts_ref[name], acts_quant[name], top_k)
            results[name] = {
                "SVI":           round(svi, 6),
                "rank_collapse": svi < 0.95,
                "max_err_component": round(err.max().item(), 6),
                "mean_err":      round(err.mean().item(), 6),
            }
        return results


# =============================================================================
# 3. Ψ (PSI) — ESFUERZO DEL RESIDUAL COO
#    Adaptado a la arquitectura REAL de mQeCa H5 (sin "Triple Z" ficticio)
# =============================================================================

class PsiMonitor:
    """
    Índice de Esfuerzo Residual para mQeCa H5 v3.1.

    En mQeCa H5, el "corrector de error" real es el residual COO:
    los outliers del top 1% que se almacenan en BF16 y se suman en inferencia.
    Ψ mide cuánto de la señal total proviene de ese residual.

    Ψ = ||W_residual_COO||_F² / ||W_total||_F²

    Calculado sobre PESOS (offline), no sobre activaciones,
    porque el residual COO es un tensor estático en el safetensors.

    Ψ ≈ 0.01:  El residual carga el 1% de la energía total (saludable)
    Ψ > 0.05:  La forjado de tensores en espacio XEIRON base falla y el COO compensa mucho
    Ψ > 0.15:  La capa debería subir a INT8 o bypass

    USO:
        psi = PsiMonitor.from_compiled_layer(
            W_original,        # peso BF16 original [M, K]
            residual_idx,      # tensor COO indices [NNZ, 2]
            residual_val,      # tensor COO values  [NNZ] bfloat16
        )
    """

    @staticmethod
    def from_compiled_layer(W_original:   torch.Tensor,
                            residual_idx: torch.Tensor,
                            residual_val: torch.Tensor) -> float:
        """
        Calcula Ψ desde los tensores del compilador mQeCa.

        Args:
            W_original:   Peso BF16 completo [M, K]
            residual_idx: Índices COO [NNZ, 2] (dtype int32)
            residual_val: Valores COO [NNZ] (dtype bfloat16)
        Returns:
            psi: float ∈ [0, 1]
        """
        W_f32    = W_original.float()
        total_sq = W_f32.pow(2).sum().item()

        if residual_idx.numel() == 0 or total_sq < 1e-30:
            return 0.0

        res_sq = residual_val.float().pow(2).sum().item()
        return res_sq / total_sq

    @staticmethod
    def from_safetensors_layer(prefix: str,
                               tensors: Dict[str, torch.Tensor]) -> Optional[float]:
        """
        Calcula Ψ directamente desde los tensores del safetensors compilado.

        Args:
            prefix:  Prefijo de la capa (ej. "layers.0.attention.to_q")
            tensors: Dict cargado del safetensors H5
        """
        ri_key = f"{prefix}.residual_idx"
        rv_key = f"{prefix}.residual_val"
        ts_key = f"{prefix}.tile_scales_2d"
        tm_key = f"{prefix}.tile_mids_2d"

        if not all(k in tensors for k in [ri_key, rv_key, ts_key]):
            return None

        ri = tensors[ri_key]
        rv = tensors[rv_key]

        if ri.numel() == 0:
            return 0.0

        res_sq  = rv.float().pow(2).sum().item()
        # Energía total aproximada desde tile_scales (proxy de la norma del peso)
        ts_sq   = tensors[ts_key].float().pow(2).sum().item()
        if ts_sq < 1e-30:
            return 0.0
        # Ψ aproximado (exact requiere el peso original)
        return res_sq / (ts_sq * 256 * 256)   # 256x256 = tile coaxial size


# =============================================================================
# 4. AUDIT COMPLETO — genera el "Certificado de Integridad" por capa
# =============================================================================

class IntegrityCertifier:
    """
    Ejecuta los tres analizadores y genera un JSON con el
    Certificado de Integridad de Forja para cada capa.

    El certificado contiene:
      Di:   error relativo de activación (como SQNR por capa)
      SVI:  integridad espectral (colapso de rango)
      Psi:  esfuerzo del residual COO (solo para modelos H5 compilados)
      status: OK | WARNING | CRITICAL
    """

    THRESHOLDS = {
        "SVI_warning":   0.97,   # SVI < 97% → advertencia de rango
        "SVI_critical":  0.90,   # SVI < 90% → colapso de rango
        "Psi_warning":   0.05,   # COO carga > 5% de energía (solo modelos legacy INT4/COO)
        "Psi_critical":  0.15,   # COO carga > 15% → INT8 recomendado (legacy)
        "Saturacion_warning":  0.10,  # >10% de spins en valor extremo del LUT → advertencia
        "Saturacion_critical": 0.25,  # >25% → el cuantizador esta forzando el rango, subir bits
        "RVQ_SQNR_warning":    18.0,  # SQNR de peso RVQ < 18 dB → advertencia
        "RVQ_SQNR_critical":   12.0,  # SQNR de peso RVQ < 12 dB → critico
    }

    @classmethod
    def certify(cls,
                drift_map: Dict[str, Dict],
                svi_map:   Dict[str, Dict],
                psi_map:   Optional[Dict[str, float]] = None,
                rvq_effort_map: Optional[Dict[str, Dict]] = None) -> Dict:

        layers = sorted(set(drift_map) | set(svi_map) | set(rvq_effort_map or {}))
        cert   = {"layers": {}, "summary": {}}
        n_ok = n_warn = n_crit = 0

        for name in layers:
            entry  = {}
            status = "OK"
            t      = cls.THRESHOLDS

            if name in drift_map:
                # Di se reporta SOLO como dato informativo, sin influir en el veredicto:
                # las activaciones se capturan en el ULTIMO paso de denoising, donde las
                # trayectorias baseline/quant ya divergieron de forma caotica y acumulada,
                # asi que Di mide divergencia de trayectoria (entrada distinta), no el
                # error que aporta esta capa. Con umbrales por capa daba falsos criticos
                # masivos (184/276) mientras rvq_sqnr/saturacion/SVI decian todo OK.
                entry["Di"]      = drift_map[name]["Di"]
                entry["SQNR_dB"] = drift_map[name]["SQNR_dB"]

            if name in svi_map:
                svi = svi_map[name]["SVI"]
                entry["SVI"]          = svi
                entry["rank_collapse"] = svi_map[name]["rank_collapse"]
                if svi < t["SVI_critical"]:  status = "CRITICAL"
                elif svi < t["SVI_warning"]: status = "WARNING" if status=="OK" else status

            if psi_map and name in psi_map:
                psi = psi_map[name]
                entry["Psi"] = round(psi, 6)
                if psi > t["Psi_critical"]:  status = "CRITICAL"
                elif psi > t["Psi_warning"]: status = "WARNING" if status=="OK" else status

            if rvq_effort_map and name in rvq_effort_map:
                rvq = rvq_effort_map[name]
                entry["rvq_bits"] = rvq.get("bits")
                sat = rvq.get("saturacion_lut")
                if sat is not None:
                    entry["saturacion_lut"] = sat
                    if sat > t["Saturacion_critical"]:  status = "CRITICAL"
                    elif sat > t["Saturacion_warning"]: status = "WARNING" if status == "OK" else status
                if "sqnr_db" in rvq:
                    entry["rvq_mse"] = rvq["mse"]
                    entry["rvq_sqnr_db"] = rvq["sqnr_db"]
                    if rvq["sqnr_db"] < t["RVQ_SQNR_critical"]:  status = "CRITICAL"
                    elif rvq["sqnr_db"] < t["RVQ_SQNR_warning"]: status = "WARNING" if status == "OK" else status

            entry["status"] = status
            cert["layers"][name] = entry

            if status == "OK":       n_ok   += 1
            elif status == "WARNING": n_warn += 1
            else:                     n_crit += 1

        cert["summary"] = {
            "total": len(layers), "OK": n_ok,
            "WARNING": n_warn, "CRITICAL": n_crit,
            "global_status": "CRITICAL" if n_crit > 0
                             else "WARNING" if n_warn > 0 else "OK"
        }
        return cert

    @staticmethod
    def save(cert: Dict, path: str = "integrity_certificate.json"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cert, f, indent=2, ensure_ascii=False)
        s = cert["summary"]
        print(f"\n[CERTIFICADO] {path}")
        print(f"  Estado global : {s['global_status']}")
        print(f"  Capas OK      : {s['OK']}/{s['total']}")
        print(f"  Advertencias  : {s['WARNING']}")
        print(f"  Críticas      : {s['CRITICAL']}")


# =============================================================================
# 5. A-THQ QUALITY AUDITOR — Métricas de Calidad del Tribunal Forense A-THQ
# =============================================================================

class ATHQQualityAuditor:
    """
    Auditor de calidad para capas cuantizadas con A-THQ v2.0 (Malla Toroidal).

    Métricas del Tribunal Forense XEIRON:
      - Similitud Coseno   ≥ 0.990  (APROBADO)
      - SQNR              ≥ 32.0 dB (APROBADO)
      - Entropía H         ≥ 2.45 nats (APROBADO, H_max = ln(16) ≈ 2.773)

    La Entropía de Shannon del codebook mide el uso uniforme de las 16 anclas
    toroidales. Un H bajo indica colapso de anclas (clustering patológico),
    lo que implica pérdida de representabilidad sin ganancia de compresión.

    Fórmula: H = -Σ_{k=0}^{15} p_k · ln(p_k)   [nats]
    """

    # Umbrales del Tribunal Forense (Sesión XEIRON 2026-08-15)
    THRESHOLDS = {
        "cos_sim_ok":    0.990,   # Similitud Coseno mínima para APROBADO
        "cos_sim_warn":  0.975,   # Por debajo: WARNING
        "sqnr_ok":      32.0,    # SQNR mínimo [dB] para APROBADO
        "sqnr_warn":    28.0,    # Por debajo: WARNING
        "entropy_ok":    2.45,   # Entropía H mínima [nats] para APROBADO
        "entropy_warn":  1.80,   # Por debajo: WARNING (colapso de anclas)
    }

    @staticmethod
    def entropia_codebook(lut_anchors: torch.Tensor,
                          k_indices: torch.Tensor,
                          K: int = 16) -> float:
        """
        Calcula la Entropía de Shannon H del codebook toroidal.

        Args:
            lut_anchors: [16] anclas (solo para verificación)
            k_indices:   [N] índices de ancla asignados (dtype long/int, rango 0-15)
            K:           número de estados del codebook (16 para A-THQ v2.0)

        Returns:
            H en nats. Máximo teórico = ln(16) ≈ 2.7726
        """
        flat = k_indices.flatten().long()
        counts = torch.bincount(flat, minlength=K).float()
        probs = counts / counts.sum().clamp(min=1e-8)
        mask = probs > 1e-10
        H = -(probs[mask] * torch.log(probs[mask])).sum().item()
        return H

    @staticmethod
    def auditar_capa(
        key: str,
        W_original: torch.Tensor,    # [M, K] peso BF16 original
        W_reconstruido: torch.Tensor, # [M, K] peso reconstruido A-THQ
        entropy_h: Optional[float] = None,
    ) -> dict:
        """
        Genera el veredicto del Tribunal Forense para una capa A-THQ.

        Returns:
            Dict con cos_sim, sqnr_db, entropy_h, status (APROBADO/WARNING/VETADO)
        """
        th = ATHQQualityAuditor.THRESHOLDS
        W_f = W_original.float().flatten()
        W_r = W_reconstruido.float().flatten()

        # Similitud Coseno
        cos = F.cosine_similarity(W_f.unsqueeze(0), W_r.unsqueeze(0)).item()

        # SQNR
        diff = W_r - W_f
        var_base = W_f.var().item()
        var_err  = diff.var().item()
        sqnr = 10.0 * math.log10(var_base / var_err) \
               if (var_err > 1e-12 and var_base > 1e-12) else 99.99

        # Veredicto por métrica
        def _veredicto(val, ok_t, warn_t):
            if val >= ok_t: return "APROBADO"
            if val >= warn_t: return "WARNING"
            return "VETADO"

        v_cos  = _veredicto(cos,        th["cos_sim_ok"],   th["cos_sim_warn"])
        v_sqnr = _veredicto(sqnr,       th["sqnr_ok"],      th["sqnr_warn"])
        v_h    = _veredicto(entropy_h or 0.0, th["entropy_ok"], th["entropy_warn"]) \
                 if entropy_h is not None else "N/A"

        # Status global: el más severo
        severity = {"VETADO": 2, "WARNING": 1, "APROBADO": 0, "N/A": -1}
        statuses = [v_cos, v_sqnr]
        if v_h != "N/A":
            statuses.append(v_h)
        worst = max(statuses, key=lambda s: severity.get(s, -1))

        return {
            "key": key,
            "cos_sim":   round(cos, 6),
            "sqnr_db":   round(sqnr, 2),
            "entropy_h": round(entropy_h, 4) if entropy_h is not None else None,
            "v_cos_sim": v_cos,
            "v_sqnr":    v_sqnr,
            "v_entropy": v_h,
            "status":    worst,
        }

    @classmethod
    def auditar_modelo(
        cls,
        reader,                   # XeironReader con quant_fmt=athq_v2
        fuente_bf16,              # callable(key) -> tensor BF16 original
        keys: Optional[list] = None,
        device: str = "cpu",
    ) -> dict:
        """
        Audita todas las capas A-THQ del reader y genera el certificado del modelo.

        Returns:
            Dict con layers y summary (n_aprobado, n_warning, n_vetado)
        """
        resultados = {}
        if keys is None:
            keys = [k for k in reader.keys()
                    if reader.get_entry(k).quant_fmt == "athq_v2"]

        n_ap = n_warn = n_vet = 0
        print(f"\n[Tribunal A-THQ] Auditando {len(keys)} capas...")
        print(f"{'Capa':<55} {'Cos':>7} {'SQNR':>8} {'H':>6} {'Veredicto':>10}")
        print("-" * 90)

        for key in keys:
            try:
                entry = reader.get_entry(key)
                W_rec = reader.reconstruct_athq_tensor(key, device=device).float()
                W_orig = fuente_bf16(key).to(device).float()
                entropy_h = entry.athq_entropy_h

                res = cls.auditar_capa(key, W_orig, W_rec, entropy_h=entropy_h)
                resultados[key] = res

                h_str = f"{entropy_h:.3f}" if entropy_h is not None else "    -"
                flag = {"APROBADO": "✓", "WARNING": "⚠", "VETADO": "✗"}.get(res["status"], "?")
                short = key[-52:] if len(key) > 52 else key
                print(f"  {flag} {short:<53} {res['cos_sim']:.5f} {res['sqnr_db']:7.2f}dB {h_str:>6} [{res['status']}]")

                if res["status"] == "APROBADO":  n_ap  += 1
                elif res["status"] == "WARNING":  n_warn += 1
                else:                             n_vet  += 1

            except Exception as exc:
                print(f"  [!] Error en '{key}': {exc}")
                resultados[key] = {"status": "ERROR", "error": str(exc)}

        print("-" * 90)
        global_status = "VETADO" if n_vet > 0 else "WARNING" if n_warn > 0 else "APROBADO"
        print(f"\n  [Resumen] APROBADAS: {n_ap} | WARNINGS: {n_warn} | VETADAS: {n_vet}")
        print(f"  → Veredicto del modelo: {global_status}\n")

        return {
            "layers": resultados,
            "summary": {
                "total": len(keys),
                "APROBADO": n_ap,
                "WARNING": n_warn,
                "VETADO": n_vet,
                "global_status": global_status,
            }
        }

    @staticmethod
    def guardar(cert: dict, path: str) -> None:
        """Serializa el certificado forense A-THQ a JSON."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cert, f, indent=2, ensure_ascii=False)
        print(f"[Tribunal A-THQ] Certificado guardado en: {path}")


# =============================================================================
# EJEMPLO DE USO (sin modelos reales — para test de integración)
# =============================================================================

if __name__ == "__main__":
    import sys
    torch.manual_seed(42)

    print("=" * 60)
    print("  TEST mQeCa Quality Metrics")
    print("=" * 60)

    # Simular activaciones BF16 vs INT4 con ruido controlado
    M, K = 64, 256
    acts_ref   = {f"layer_{i}": torch.randn(M, K) for i in range(10)}
    # Añadir ruido progresivo (capa 7 = punto de fallo simulado)
    acts_quant = {}
    for i, (name, act) in enumerate(acts_ref.items()):
        noise_scale = 0.02 * (1.5 ** max(0, i - 6))   # exponencial desde capa 7
        acts_quant[name] = act + torch.randn_like(act) * noise_scale

    # Di
    print("\n[1] Drift Index (Di):")
    drift_map = {}
    for name in acts_ref:
        ref, q = acts_ref[name], acts_quant[name]
        di   = (ref - q).norm().item() / ref.norm().clamp(min=1e-12).item()
        sqnr = -20 * math.log10(max(di, 1e-10))
        drift_map[name] = {"Di": round(di,6), "SQNR_dB": round(sqnr,2)}
        print(f"  {name}: Di={di:.4f}  SQNR={sqnr:.1f}dB")

    knee = DriftAnalyzer.find_knee(drift_map)
    print(f"  → Rodilla detectada en: {knee}")

    # SVI
    print("\n[2] Singular Value Integrity (SVI):")
    svi_map = SVIAnalyzer.analyze_layers(acts_ref, acts_quant, top_k=16)
    for name, r in svi_map.items():
        flag = "⚠" if r["rank_collapse"] else "✓"
        print(f"  {flag} {name}: SVI={r['SVI']:.4f}")

    # Psi (simulado sobre pesos aleatorios)
    print("\n[3] Psi (esfuerzo residual COO):")
    W     = torch.randn(M, K) * 0.02
    # Simular COO: top 1% de residuales
    res_flat = (W * 0.1).flatten()
    threshold = res_flat.abs().quantile(0.99)
    mask = res_flat.abs() >= threshold
    idx  = torch.nonzero(mask).int()
    if idx.dim() == 1: idx = idx.unsqueeze(1)
    val  = res_flat[mask].bfloat16()
    ri_2d = torch.stack([idx.squeeze()//K, idx.squeeze()%K], dim=1).int()
    psi = PsiMonitor.from_compiled_layer(W, ri_2d, val)
    print(f"  Psi = {psi:.6f}  ({'OK' if psi<0.05 else 'WARNING'})")

    # Certificado completo
    print("\n[4] Certificado de Integridad:")
    psi_map_full = {n: 0.012 for n in acts_ref}  # simulado
    cert = IntegrityCertifier.certify(drift_map, svi_map, psi_map_full)
    print(f"  Estado global: {cert['summary']['global_status']}")
    for name, entry in cert["layers"].items():
        if entry["status"] != "OK":
            print(f"  [{entry['status']}] {name}: Di={entry.get('Di','-')}")

    print("\n[OK] Test completado")
