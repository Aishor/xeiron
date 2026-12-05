#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Monitor de Recursos Completo para A-THQ-IMAGE.
Captura: CPU%, RAM, GPU%, VRAM (dedicada + compartida).

Dependencias opcionales (se detectan automáticamente):
    pip install psutil pynvml
"""
import json
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import torch

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False


# ==================================================================
# Monitor principal
# ==================================================================

class ResourceMonitor:
    """Monitor de recursos con muestreo en background thread.

    Uso típico::

        monitor = ResourceMonitor(interval=0.3)
        monitor.start()
        # ... código pesado ...
        monitor.stop()
        monitor.print_summary()
        monitor.save_to_json(Path("logs/monitor.json"))
    """

    def __init__(self, interval: float = 0.5, device_index: int = 0, verbose: bool = False, auto_save_path: Path | str | None = None):
        """
        Args:
            interval:       Segundos entre muestras (default 0.5 s).
            device_index:   Indice de GPU a monitorizar (default 0).
            verbose:        Activa la salida detallada en consola para evitar bloqueos.
            auto_save_path: Ruta del archivo JSON donde se guardará incrementalmente el log de recursos.
        """
        self.interval = interval
        self.device_index = device_index
        self.verbose = verbose
        self.auto_save_path = Path(auto_save_path) if auto_save_path else None
        self.running = False
        self.thread: threading.Thread | None = None
        self.samples: List[Dict] = []

        # El contador nativo de Windows (_get_process_vram_windows_counter) tarda
        # ~2s POR LLAMADA (Get-Counter enumerando la categoria, no el arranque de
        # powershell.exe en si) -- inviable en el hilo de muestreo principal, donde
        # bloquearia y distorsionaria las medidas de velocidad que dependen de ese
        # mismo hilo. Se ejecuta en su propio hilo daemon, en bucle continuo e
        # independiente; el hilo de muestreo principal solo LEE el ultimo valor ya
        # calculado (nunca espera), bajo _win_counter_lock.
        self._WIN_COUNTER_MIN_GAP_S = 2.0
        self._last_win_counter_val: float | None = None
        self._win_counter_lock = threading.Lock()
        self._win_counter_thread: threading.Thread | None = None
        self.lock = threading.Lock()

        # Inicializar NVML si está disponible
        self.nvml_handle = None
        if PYNVML_AVAILABLE and torch.cuda.is_available():
            try:
                pynvml.nvmlInit()
                self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            except Exception as exc:
                print(f"  [WARN]  Error inicializando NVML: {exc}")

        if not PSUTIL_AVAILABLE:
            print("  [WARN]  psutil no disponible — CPU/RAM limitado (pip install psutil)")
        else:
            self.proc = psutil.Process(os.getpid())
            self.proc.cpu_percent(interval=None)  # Primera llamada para inicializar el delta
            psutil.cpu_percent(interval=None)     # Inicializar delta global

        if not PYNVML_AVAILABLE:
            print("  [WARN]  pynvml no disponible — GPU% vía NVML desactivado (pip install pynvml)")

    # -------------------------------------------------------------
    # Getters internos
    # -------------------------------------------------------------

    def _get_cpu_ram(self) -> Dict:
        if not PSUTIL_AVAILABLE or getattr(self, "proc", None) is None:
            return {
                "cpu_percent": 0.0,
                "sys_cpu_percent": 0.0,
                "ram_used_gb": 0.0,
                "ram_total_gb": 0.0,
                "ram_percent": 0.0,
                "sys_ram_used_gb": 0.0,
                "sys_ram_percent": 0.0,
            }
        cpu = self.proc.cpu_percent(interval=None)
        sys_cpu = psutil.cpu_percent(interval=None)
        rss_gb = self.proc.memory_info().rss / (1024 ** 3)
        total_gb = psutil.virtual_memory().total / (1024 ** 3)
        sys_ram_used_gb = psutil.virtual_memory().used / (1024 ** 3)
        sys_ram_percent = psutil.virtual_memory().percent
        return {
            "cpu_percent": cpu,
            "sys_cpu_percent": sys_cpu,
            "ram_used_gb": rss_gb,
            "ram_total_gb": total_gb,
            "ram_percent": (rss_gb / total_gb) * 100 if total_gb else 0.0,
            "sys_ram_used_gb": sys_ram_used_gb,
            "sys_ram_percent": sys_ram_percent,
        }

    def _get_process_vram_windows_counter(self, pid: int) -> float | None:
        """
        VRAM real usada por el proceso 'pid' segun los contadores de rendimiento
        nativos de Windows "GPU Process Memory \\ Dedicated Usage" -- la misma fuente
        que usa el Administrador de Tareas para la columna de VRAM por proceso. A
        diferencia de 'nvidia-smi --query-compute-apps' (que en modo de driver WDDM,
        el habitual en GPUs GeForce/RTX de consumo, siempre devuelve "[N/A]" para la
        memoria por proceso -- TCC, el unico modo que expone ese dato via NVML/smi,
        esta bloqueado por NVIDIA a tarjetas profesionales/datacenter), estos
        contadores SI funcionan en WDDM porque los gestiona el propio Windows, no el
        driver de NVIDIA. Suma "Dedicated Usage" de todos los adaptadores/LUID que
        tenga el proceso (normalmente 1 en un sistema de una sola GPU dedicada).
        Devuelve None si PowerShell/el contador no esta disponible.
        """
        try:
            ps_cmd = (
                f"$s = Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' "
                f"-ErrorAction SilentlyContinue; "
                f"if ($s) {{ ($s.CounterSamples | Where-Object {{ $_.Path -match 'pid_{pid}_' }} "
                f"| Measure-Object -Property CookedValue -Sum).Sum }}"
            )
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True, text=True, timeout=3,
            )
            val = out.stdout.strip()
            if out.returncode != 0 or not val:
                return None
            return float(val) / (1024 ** 3)  # bytes -> GiB
        except Exception:
            return None

    def _get_process_vram_nvidia_smi(self) -> float | None:
        """
        VRAM real usada por ESTE proceso segun el driver de NVIDIA (nvidia-smi
        --query-compute-apps, filtrado por PID) -- la metrica mas precisa posible,
        porque viene directamente del driver y cuenta TODO lo que el proceso tiene
        reservado en la GPU (tensores de PyTorch, contexto CUDA, workspace de
        cuDNN/cuBLAS, etc.), no solo lo que el allocator de PyTorch sabe de si mismo.
        Devuelve None si el proceso no aparece en la lista (ej. sin permisos, GPU en
        modo MIG, o el proceso todavia no ha tocado CUDA) para que el llamador pueda
        caer a un metodo de respaldo en vez de reportar 0.0 como si fuera un dato real.
        """
        try:
            smi = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1,
            )
            if smi.returncode != 0:
                return None
            pid = os.getpid()
            for line in smi.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) != 2:
                    continue
                proc_pid, used_mib = parts
                if int(proc_pid) == pid:
                    return float(used_mib) / 1024  # MiB -> GiB
            return None  # proceso no listado (aun no ha usado CUDA, o sin permisos)
        except Exception:
            return None

    def _win_counter_loop(self):
        """Hilo dedicado: refresca _last_win_counter_val cada _WIN_COUNTER_MIN_GAP_S
        segundos. Vive separado del hilo de muestreo principal porque cada llamada a
        Get-Counter tarda ~2s (ver _get_process_vram_windows_counter) -- si corriera
        en el hilo principal, bloquearia el muestreo de CPU/GPU%/torch_memory que debe
        ser rapido y regular."""
        pid = os.getpid()
        while self.running:
            val = self._get_process_vram_windows_counter(pid)
            if val is not None:
                with self._win_counter_lock:
                    self._last_win_counter_val = val
            time.sleep(self._WIN_COUNTER_MIN_GAP_S)

    def _get_gpu_vram(self) -> Dict:
        base: Dict = {
            "gpu_percent": 0.0,
            # VRAM aislada a ESTE proceso (la metrica correcta para "cuanto necesita
            # el modelo") -- se rellena mas abajo con la fuente mas precisa disponible.
            "vram_process_gb": 0.0,
            "vram_process_source": "none",
            # Legacy / diagnostico: uso de VRAM de TODA la GPU (todos los procesos:
            # navegador, escritorio, etc.). NO usar esto para decidir "cuanto necesita
            # el modelo" -- se mantiene solo para detectar contaminacion del sistema.
            "vram_dedicated_gb": 0.0,
            "vram_shared_gb": 0.0,
            "vram_total_gb": 0.0,
            "vram_dedicated_percent": 0.0,
            "torch_allocated_gb": 0.0,
            "torch_reserved_gb": 0.0,
            "torch_reserved_peak_gb": 0.0,
        }
        if not torch.cuda.is_available():
            return base

        # PyTorch (cuanto gestiona PyTorch) -- torch_reserved_peak_gb usa el contador
        # de pico exacto de PyTorch (max_memory_reserved), mas fiable que tomar el
        # maximo de muestras periodicas si el pico ocurrio entre dos muestras.
        base["torch_allocated_gb"] = torch.cuda.memory_allocated() / (1024 ** 3)
        base["torch_reserved_gb"] = torch.cuda.memory_reserved() / (1024 ** 3)
        base["torch_reserved_peak_gb"] = torch.cuda.max_memory_reserved() / (1024 ** 3)

        # Metrica aislada al proceso, por orden de prioridad:
        # 1) contador nativo de Windows (funciona en WDDM, la configuracion habitual
        #    en GPUs de consumo) -- lectura no bloqueante del valor que refresca el
        #    hilo dedicado _win_counter_loop en segundo plano (ver start()/stop()).
        # 2) nvidia-smi por PID (solo da datos reales en modo TCC, tarjetas profesionales).
        # 3) respaldo de PyTorch (siempre disponible, aislado al proceso, pero no ve
        #    memoria fuera del allocator de PyTorch).
        with self._win_counter_lock:
            win_proc_gb = self._last_win_counter_val

        if win_proc_gb is not None:
            base["vram_process_gb"] = win_proc_gb
            base["vram_process_source"] = "windows-gpu-counter"
        else:
            smi_proc_gb = self._get_process_vram_nvidia_smi()
            if smi_proc_gb is not None:
                base["vram_process_gb"] = smi_proc_gb
                base["vram_process_source"] = "nvidia-smi-pid"
            else:
                base["vram_process_gb"] = base["torch_reserved_peak_gb"]
                base["vram_process_source"] = "torch_reserved_peak"

        # NVML (metricas reales del hardware, uso de TODA la GPU -- ver aviso arriba)
        if self.nvml_handle and PYNVML_AVAILABLE:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self.nvml_handle)
                base["gpu_percent"] = float(util.gpu)

                mem = pynvml.nvmlDeviceGetMemoryInfo(self.nvml_handle)
                base["vram_dedicated_gb"] = mem.used / (1024 ** 3)
                base["vram_total_gb"] = mem.total / (1024 ** 3)
                base["vram_dedicated_percent"] = (mem.used / mem.total) * 100
            except Exception:
                pass

        # VRAM compartida vía nvidia-smi (overflow a RAM del sistema, uso de TODA la GPU)
        try:
            smi = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                    f"--id={self.device_index}",
                ],
                capture_output=True,
                text=True,
                timeout=1,
            )
            if smi.returncode == 0:
                smi_used_gb = float(smi.stdout.strip()) / 1024  # MiB -> GiB
                # El exceso sobre lo que NVML reporta como VRAM física es memoria compartida
                excess = smi_used_gb - base["vram_dedicated_gb"]
                if excess > 0.05:  # Umbral de ruido: 50 MB
                    base["vram_shared_gb"] = excess
        except Exception:
            pass

        return base

    # -------------------------------------------------------------
    # Loop de monitorización
    # -------------------------------------------------------------

    def _monitor_loop(self):
        sample_count = 0
        while self.running:
            sample = {
                "timestamp": datetime.now().isoformat(),
                **self._get_cpu_ram(),
                **self._get_gpu_vram(),
            }
            with self.lock:
                self.samples.append(sample)
            sample_count += 1
            
            # Guardado progresivo en caliente (append en formato JSON-Lines)
            if self.auto_save_path:
                try:
                    with open(self.auto_save_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                except Exception:
                    pass

            if self.verbose and (sample_count == 1 or sample_count % 10 == 0):
                print(f"     [ResourceMonitor] Muestra #{sample_count} registrada en segundo plano (VRAM: {sample.get('vram_dedicated_gb', 0.0):.2f} GB | CPU: {sample.get('cpu_percent', 0.0):.1f}%)")
            time.sleep(self.interval)

    def capture_sample(self):
        """Registra una muestra manualmente de forma síncrona (sin hilos en background)."""
        sample = {
            "timestamp": datetime.now().isoformat(),
            **self._get_cpu_ram(),
            **self._get_gpu_vram(),
        }
        with self.lock:
            self.samples.append(sample)
        if self.auto_save_path:
            try:
                with open(self.auto_save_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(sample, ensure_ascii=False) + "\n")
            except Exception:
                pass
        return sample

    # -------------------------------------------------------------
    # API pública
    # -------------------------------------------------------------

    def start(self):
        """Inicia el monitor en un background daemon thread."""
        if self.running:
            return
        self.running = True
        self.samples = []

        # Inicializar el archivo en disco si se configuró auto_save_path
        if self.auto_save_path:
            try:
                self.auto_save_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.auto_save_path, "w", encoding="utf-8") as f:
                    meta = {
                        "type": "session_start",
                        "timestamp": datetime.now().isoformat(),
                        "interval_seconds": self.interval
                    }
                    f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"  [WARN]  No se pudo inicializar el archivo de auto-guardado en {self.auto_save_path}: {e}")

        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()

        if torch.cuda.is_available():
            self._win_counter_thread = threading.Thread(target=self._win_counter_loop, daemon=True)
            self._win_counter_thread.start()

        print(f"  [*] Monitor de recursos iniciado (intervalo: {self.interval * 1000:.0f} ms)")

    def stop(self):
        """Detiene el monitor, espera a que el thread termine y consolida el archivo final."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        if self._win_counter_thread:
            self._win_counter_thread.join(timeout=3.0)  # puede estar a mitad de una llamada de ~2s
        print(f"  [*] Monitor detenido — {len(self.samples)} muestras capturadas.")

        # Consolidar el archivo JSON final structured que incluye el resumen final de estadísticas
        if self.auto_save_path and self.samples:
            try:
                self.save_to_json(self.auto_save_path)
            except Exception as e:
                print(f"  [WARN]  No se pudo consolidar el JSON final en {self.auto_save_path}: {e}")

    def get_samples(self) -> List[Dict]:
        with self.lock:
            return self.samples.copy()

    def get_summary(self) -> Dict:
        """Calcula estadísticas (max / min / avg) de todas las muestras."""
        if not self.samples:
            return {}

        metrics = [
            "cpu_percent",
            "sys_cpu_percent",
            "ram_used_gb",
            "sys_ram_used_gb",
            "sys_ram_percent",
            "gpu_percent",
            "vram_process_gb",
            "vram_dedicated_gb",
            "vram_shared_gb",
            "torch_allocated_gb",
            "torch_reserved_gb",
            "torch_reserved_peak_gb",
        ]
        summary: Dict = {}
        for m in metrics:
            vals = [s[m] for s in self.samples if m in s]
            if vals:
                summary[f"{m}_max"] = max(vals)
                summary[f"{m}_min"] = min(vals)
                summary[f"{m}_avg"] = sum(vals) / len(vals)

        summary["total_samples"] = len(self.samples)
        summary["duration_seconds"] = len(self.samples) * self.interval
        return summary

    def save_to_json(self, output_path: Path):
        """Guarda muestras + resumen en JSON."""
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "timestamp": datetime.now().isoformat(),
            "interval_seconds": self.interval,
            "samples": self.samples,
            "summary": self.get_summary(),
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  [DISK] Monitorización guardada: {p}")

    def print_summary(self):
        """Imprime resumen de picos en consola."""
        s = self.get_summary()
        if not s:
            print("  [WARN]  Sin muestras para resumir.")
            return

        sep = "=" * 70
        print(f"\n{sep}")
        print("  [*] RESUMEN DE RECURSOS")
        print(sep)
        print(f"  Duración total     : {s.get('duration_seconds', 0):.1f} s")
        print(f"  Muestras           : {s.get('total_samples', 0)}")
        print()
        print(f"  CPU (proceso)      : {s.get('cpu_percent_max', 0):.1f}% max"
              f"  | {s.get('cpu_percent_avg', 0):.1f}% avg")
        print(f"  CPU (sistema)      : {s.get('sys_cpu_percent_max', 0):.1f}% max"
              f"  | {s.get('sys_cpu_percent_avg', 0):.1f}% avg")
        print(f"  RAM (proceso)      : {s.get('ram_used_gb_max', 0):.2f} GB max"
              f"  | {s.get('ram_used_gb_avg', 0):.2f} GB avg")
        print(f"  RAM (sistema)      : {s.get('sys_ram_used_gb_max', 0):.2f} GB max"
              f"  | {s.get('sys_ram_percent_max', 0):.1f}% ocupado max")
        print(f"  GPU utilización    : {s.get('gpu_percent_max', 0):.1f}% max"
              f"  | {s.get('gpu_percent_avg', 0):.1f}% avg")
        print(f"  VRAM del PROCESO   : {s.get('vram_process_gb_max', 0):.2f} GB max"
              f"  (metrica correcta -- solo este proceso, no toda la GPU)")
        print(f"  VRAM sistema (GPU) : {s.get('vram_dedicated_gb_max', 0):.2f} GB max"
              f"  [DIAGNOSTICO] incluye otros procesos (navegador, etc.), no usar para dimensionar")
        shared_max = s.get('vram_shared_gb_max', 0)
        shared_flag = "  [WARN]  Overflow a RAM!" if shared_max > 0.1 else "  [OK] Sin overflow"
        print(f"  VRAM compartida    : {shared_max:.2f} GB max{shared_flag}")
        print(f"  PyTorch allocated  : {s.get('torch_allocated_gb_max', 0):.2f} GB max")
        print(f"  PyTorch reserved   : {s.get('torch_reserved_gb_max', 0):.2f} GB max"
              f"  | pico exacto: {s.get('torch_reserved_peak_gb_max', 0):.2f} GB")
        print(sep)

    def __del__(self):
        self.running = False
        if PYNVML_AVAILABLE and self.nvml_handle:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


# ==================================================================
# Utilidad de instalación de dependencias
# ==================================================================

def ensure_dependencies() -> bool:
    """Instala psutil y pynvml si no están disponibles. Retorna True si OK."""
    import sys

    missing = []
    if not PSUTIL_AVAILABLE:
        missing.append("psutil")
    if not PYNVML_AVAILABLE:
        missing.append("pynvml")

    if not missing:
        return True

    print(f"  [PKG] Instalando dependencias faltantes: {', '.join(missing)}")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet"] + missing)
        print("  [OK] Dependencias instaladas. Reinicia el script para activar monitorización.")
    except subprocess.CalledProcessError:
        print("  ❌ No se pudieron instalar las dependencias automáticamente.")
        print(f"     Ejecuta manualmente:  pip install {' '.join(missing)}")

    return False


if __name__ == "__main__":
    print("🧪 Test de ResourceMonitor")

    if not ensure_dependencies():
        raise SystemExit(1)

    monitor = ResourceMonitor(interval=0.5, verbose=True)
    monitor.start()

    print("  ⏳ Capturando durante 5 segundos...")
    for i in range(5):
        time.sleep(1)
        print(f"     [Heartbeat] Transcurridos {i+1}/5 segundos...")

    monitor.stop()
    monitor.print_summary()
    monitor.save_to_json(Path("test_resource_monitor.json"))
    print("\n  [OK] Test completado.")
