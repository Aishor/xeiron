# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# nucleo/transformer/server/telemetry.py
# -*- coding: utf-8 -*-
"""
Monitor de telemetría en vivo para el servidor XEIRON.

Expone métricas de VRAM, tok/s y latencia — solo datos MEDIDOS en vivo,
nunca cifras inventadas (requisito explícito del proyecto).

Usa nvidia-ml-py (pynvml) para acceder a las métricas de la GPU sin
dependencia de nvidia-smi como subproceso.
"""
from __future__ import annotations

import time
import threading
from dataclasses import dataclass, field
from typing import Optional, Dict, List

import warnings

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        import pynvml
    _NVML_DISPONIBLE = True
except ImportError:
    _NVML_DISPONIBLE = False


@dataclass
class SessionStats:
    """Estadísticas de una sesión de inferencia individual."""
    request_id: str
    model_id: str
    prompt_tokens: int = 0
    generated_tokens: int = 0
    t_start: float = 0.0
    t_first_token: float = 0.0
    t_end: float = 0.0
    vram_peak_mb: float = 0.0
    reused_tokens: int = 0           # tokens del prompt que no hubo que procesar (cache de prefijo)
    finish_reason: str = ""
    wall_start: float = 0.0          # hora real (time.time) para las graficas del panel
    vision_ms: float = 0.0           # leer las imagenes nuevas, incluido el relevo con el borrador
    cola_s: float = 0.0              # segundos esperando turno antes de empezar

    @property
    def prefill_tok_s(self) -> float:
        """Tokens del prompt procesados por segundo hasta el primer token (sin contar los reutilizados)."""
        nuevos = self.prompt_tokens - self.reused_tokens
        ms = self.ttft_ms
        return nuevos / (ms / 1000.0) if nuevos > 0 and ms > 0 else 0.0

    @property
    def ttft_ms(self) -> float:
        """Time to First Token en milisegundos."""
        if self.t_first_token > 0 and self.t_start > 0:
            return (self.t_first_token - self.t_start) * 1000.0
        return 0.0

    @property
    def tok_per_sec(self) -> float:
        """Tokens por segundo (decode, excluyendo TTFT)."""
        fin = self.t_end or time.perf_counter()      # sesion en curso: velocidad hasta ahora
        if self.generated_tokens > 1 and self.t_first_token > 0 and fin > self.t_first_token:
            # El primer token incluye prefill; contamos desde el segundo
            decode_tokens = self.generated_tokens - 1
            decode_time = fin - self.t_first_token
            return decode_tokens / decode_time if decode_time > 0 else 0.0
        return 0.0

    @property
    def total_time_s(self) -> float:
        if self.t_end > 0 and self.t_start > 0:
            return self.t_end - self.t_start
        return 0.0


@dataclass
class GPUInfo:
    """Snapshot de estado de la GPU."""
    name: str = "N/A"
    vram_total_mb: float = 0.0
    vram_used_mb: float = 0.0
    vram_free_mb: float = 0.0
    gpu_utilization: int = 0
    temperature_c: int = 0
    power_w: Optional[float] = None
    power_limit_w: Optional[float] = None
    clock_sm_mhz: Optional[int] = None
    clock_mem_mhz: Optional[int] = None
    fan_pct: Optional[int] = None

    @property
    def vram_used_pct(self) -> float:
        if self.vram_total_mb > 0:
            return (self.vram_used_mb / self.vram_total_mb) * 100.0
        return 0.0


class TelemetryMonitor:
    """
    Monitor de telemetría del servidor.

    Recopila:
    - Métricas de GPU en vivo (VRAM, utilización, temperatura)
    - Estadísticas por sesión de inferencia (tok/s, TTFT, VRAM pico)
    - Histórico de las últimas N sesiones
    """

    def __init__(self, historial_max: int = 100, registro=None):
        self._registro = registro
        self._historial_max = historial_max
        self._sesiones: List[SessionStats] = []
        self._sesion_activa: Optional[SessionStats] = None
        self._lock = threading.Lock()
        self._arranque = time.time()
        self._totales = {"sessions": 0, "prompt_tokens": 0, "generated_tokens": 0, "reused_tokens": 0}

        # Inicializar NVML si está disponible
        self._nvml_ok = False
        if _NVML_DISPONIBLE:
            try:
                pynvml.nvmlInit()
                self._nvml_ok = True
            except Exception:
                pass

    def gpu_info(self, gpu_index: int = 0) -> GPUInfo:
        """Snapshot instantáneo del estado de la GPU."""
        if not self._nvml_ok:
            return GPUInfo()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            try:
                temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            except Exception:
                temp = 0
            def opcional(f):                 # no todas las GPU/drivers dan estas lecturas
                try:
                    return f()
                except Exception:
                    return None

            return GPUInfo(
                power_w=opcional(lambda: round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 1)),
                power_limit_w=opcional(lambda: round(pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0, 1)),
                clock_sm_mhz=opcional(lambda: pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)),
                clock_mem_mhz=opcional(lambda: pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)),
                fan_pct=opcional(lambda: pynvml.nvmlDeviceGetFanSpeed(handle)),
                name=name,
                vram_total_mb=mem.total / (1024 * 1024),
                vram_used_mb=mem.used / (1024 * 1024),
                vram_free_mb=mem.free / (1024 * 1024),
                gpu_utilization=util.gpu,
                temperature_c=temp,
            )
        except Exception:
            return GPUInfo()

    def lleva_pantalla(self, gpu_index: int = 0) -> bool:
        """¿Hay un monitor activo en esta GPU? Entonces Windows y los programas le irán pidiendo memoria."""
        try:
            return bool(pynvml.nvmlDeviceGetDisplayActive(pynvml.nvmlDeviceGetHandleByIndex(gpu_index)))
        except Exception:
            return False

    def vram_libre_gb(self, gpu_index: int = 0) -> float:
        """VRAM libre en GB — usado por ModelManager para decidir si cabe un modelo."""
        info = self.gpu_info(gpu_index)
        return info.vram_free_mb / 1024.0

    # ── Gestión de sesiones de inferencia ──

    def iniciar_sesion(self, request_id: str, model_id: str, prompt_tokens: int) -> SessionStats:
        """Registra el inicio de una sesión de inferencia."""
        sesion = SessionStats(
            request_id=request_id,
            model_id=model_id,
            prompt_tokens=prompt_tokens,
            t_start=time.perf_counter(),
            wall_start=time.time(),
        )
        with self._lock:
            self._sesion_activa = sesion
        return sesion

    def registrar_primer_token(self, sesion: SessionStats) -> None:
        """Marca el momento del primer token generado (fin del prefill)."""
        sesion.t_first_token = time.perf_counter()

    def registrar_token(self, sesion: SessionStats) -> None:
        """Incrementa el contador de tokens generados."""
        sesion.generated_tokens += 1
        # Capturar VRAM pico
        if self._nvml_ok:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                vram_mb = mem.used / (1024 * 1024)
                if vram_mb > sesion.vram_peak_mb:
                    sesion.vram_peak_mb = vram_mb
            except Exception:
                pass

    def finalizar_sesion(self, sesion: SessionStats) -> None:
        """Cierra una sesión y la archiva en el histórico."""
        sesion.t_end = time.perf_counter()
        with self._lock:
            self._totales["sessions"] += 1
            self._totales["prompt_tokens"] += sesion.prompt_tokens
            self._totales["generated_tokens"] += sesion.generated_tokens
            self._totales["reused_tokens"] += sesion.reused_tokens
            self._sesiones.append(sesion)
            if len(self._sesiones) > self._historial_max:
                self._sesiones = self._sesiones[-self._historial_max:]
            self._sesion_activa = None
        if self._registro is not None:
            self._registro.anotar(sesion)

    def sesion_activa(self) -> Optional[SessionStats]:
        """Devuelve la sesión de inferencia en curso, si la hay."""
        with self._lock:
            return self._sesion_activa

    def historial(self) -> List[SessionStats]:
        """Devuelve el histórico de sesiones completadas."""
        with self._lock:
            return list(self._sesiones)

    def stats_resumen(self) -> Dict:
        """Resumen agregado para el panel de telemetría."""
        gpu = self.gpu_info()
        activa = self.sesion_activa()
        with self._lock:
            ultimas = self._sesiones[-10:]
            totales = dict(self._totales)

        def media(valores):
            v = [x for x in valores if x > 0]
            return round(sum(v) / len(v), 1) if v else 0.0

        fase = None
        if activa is not None:
            fase = "generando" if activa.t_first_token > 0 else "prefill"

        return {
            "gpu": {
                "name": gpu.name,
                "vram_total_mb": round(gpu.vram_total_mb, 1),
                "vram_used_mb": round(gpu.vram_used_mb, 1),
                "vram_free_mb": round(gpu.vram_free_mb, 1),
                "vram_used_pct": round(gpu.vram_used_pct, 1),
                "gpu_utilization": gpu.gpu_utilization,
                "temperature_c": gpu.temperature_c,
                "power_w": gpu.power_w,
                "power_limit_w": gpu.power_limit_w,
                "clock_sm_mhz": gpu.clock_sm_mhz,
                "clock_mem_mhz": gpu.clock_mem_mhz,
                "fan_pct": gpu.fan_pct,
            },
            "inference": {
                "active": activa is not None,
                "active_model": activa.model_id if activa else None,
                "active_tokens": activa.generated_tokens if activa else 0,
                "active_tok_s": round(activa.tok_per_sec, 1) if activa else 0,
                "active_phase": fase,
                "active_ttft_ms": round(activa.ttft_ms, 1) if activa else 0,
                "active_prefill_tok_s": round(activa.prefill_tok_s, 1) if activa else 0,
                "active_prompt_tokens": activa.prompt_tokens if activa else 0,
                "active_reused_tokens": activa.reused_tokens if activa else 0,
                "active_elapsed_s": round(time.perf_counter() - activa.t_start, 1) if activa else 0,
                "avg_tok_s_last_10": media(s.tok_per_sec for s in ultimas),
                "avg_prefill_tok_s_last_10": media(s.prefill_tok_s for s in ultimas),
                "avg_ttft_ms_last_10": media(s.ttft_ms for s in ultimas),
                "total_sessions": totales["sessions"],
                "total_prompt_tokens": totales["prompt_tokens"],
                "total_generated_tokens": totales["generated_tokens"],
                "total_reused_tokens": totales["reused_tokens"],
                "uptime_s": round(time.time() - self._arranque),
            },
        }

    def shutdown(self):
        """Libera recursos NVML."""
        if self._nvml_ok:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
