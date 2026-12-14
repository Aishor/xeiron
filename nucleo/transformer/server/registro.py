# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# nucleo/transformer/server/registro.py
# -*- coding: utf-8 -*-
"""Registro en disco de las peticiones: una linea JSON por peticion, un fichero por mes. No guarda textos."""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path


class RegistroPeticiones:
    def __init__(self, carpeta):
        self.carpeta = Path(carpeta)
        self._lock = threading.Lock()
        self._avisado = False

    def anotar(self, s) -> None:
        """Anade la sesion terminada. Nunca lanza: un disco lleno no debe romper la inferencia."""
        try:
            ahora = datetime.now().astimezone()
            fila = {
                "fecha": ahora.isoformat(timespec="seconds"),
                "request_id": s.request_id,
                "model_id": s.model_id,
                "prompt_tokens": s.prompt_tokens,
                "reused_tokens": s.reused_tokens,
                "generated_tokens": s.generated_tokens,
                "cola_s": round(s.cola_s, 3),
                "ttft_ms": round(s.ttft_ms, 1),
                "prefill_tok_s": round(s.prefill_tok_s, 1),
                "tok_s": round(s.tok_per_sec, 1),
                "total_s": round(s.total_time_s, 3),
                "vram_peak_mb": round(s.vram_peak_mb, 1),
                "finish_reason": s.finish_reason,
            }
            linea = json.dumps(fila, ensure_ascii=False) + "\n"
            with self._lock:
                self.carpeta.mkdir(parents=True, exist_ok=True)
                with open(self.carpeta / f"peticiones-{ahora:%Y-%m}.jsonl", "a", encoding="utf-8") as f:
                    f.write(linea)
        except Exception as e:
            if not self._avisado:
                self._avisado = True
                print(f"[registro] no se pudo escribir el registro de peticiones: {e}")
