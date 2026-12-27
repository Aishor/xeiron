# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# nucleo/transformer/server/inference_queue.py
# -*- coding: utf-8 -*-
"""
Cola de inferencia serial para el servidor XEIRON.

LIMITACIÓN CONOCIDA: El DecodificadorGrafo captura un CUDA Graph estático
de exactamente 1 token por paso — no hay batching real. Las peticiones se
sirven en serie (una secuencia a la vez). El diseño deja un punto de
extensión (_batch_size) para cuando se implemente batching con grafos de
tamaño dinámico, pero HOY es 1.

El streaming token a token se implementa con asyncio.Queue: el callback
on_token del decodificador inyecta cada token en una cola asíncrona,
y los endpoints (SSE/WebSocket/NDJSON) consumen de esa cola.

El decodificador lo elige ModelManager según la variante de producción (normal / mtp / kv4 / mtp-kv4); ambos
(DecodificadorGrafo y DecodificadorMTP) comparten la firma de generar(), así que esta cola no distingue entre ellos.
"""
from __future__ import annotations

import os
import sys
import time
import uuid
import asyncio
import contextlib
import threading
from pathlib import Path
from typing import AsyncGenerator, Optional, List, Dict, Any

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from nucleo.transformer.server.model_manager import ModelManager, LoadedModel
from nucleo.transformer.server.telemetry import TelemetryMonitor
from nucleo.transformer.server.tool_calls import parar_en_cadenas
from nucleo.transformer.tools.prefijo_cache import PrefillInterrumpido
from nucleo.transformer.vision_runtime import ErrorImagen


# Sentinel para indicar fin de generación
_FIN = object()


class _Cancelado(Exception):
    """Se lanza desde on_token para abortar el decode (cliente desconectado o stop-string alcanzado)."""


class ColaLlena(RuntimeError):
    """Hay demasiadas peticiones esperando turno para el modelo."""


def _ids_fin(tokenizer) -> List[int]:
    """Tokens de fin de turno: el mismo criterio que el chat de producción (generate_qwen_xeiron._ids_fin)."""
    from nucleo.transformer.tools.generate_qwen_xeiron import _ids_fin as ids_fin
    return ids_fin(tokenizer)


class _Detokenizador:
    """Decodificación incremental: un token suelto puede ser medio carácter UTF-8 (emojis, caracteres CJK);
    se espera a que el texto deje de terminar en U+FFFD antes de emitirlo."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.ids: List[int] = []
        self.pre = 0
        self.leido = 0

    def _dec(self, a: int, b: Optional[int] = None) -> str:
        return self.tok.decode(self.ids[a:b], skip_special_tokens=True)

    def add(self, token_id: int) -> str:
        self.ids.append(token_id)
        previo = self._dec(self.pre, self.leido)
        nuevo = self._dec(self.pre)
        if len(nuevo) > len(previo) and not nuevo.endswith("�"):
            self.pre, self.leido = self.leido, len(self.ids)
            return nuevo[len(previo):]
        return ""

    def flush(self) -> str:
        previo = self._dec(self.pre, self.leido)
        return self._dec(self.pre)[len(previo):]


class _FiltroCanales:
    """Modelos con mensajes por destinatario (Muse-Glimmer: `<|start|>assistant to=self<|message|>...<|eom|>`): solo deja
    pasar el cuerpo de los mensajes para el usuario (cabecera sin `to=` o con `to=user`) y las llamadas a herramientas. El razonamiento (`to=self`) y los
    comentarios no llegan al cliente. La generacion arranca tras `<|start|>assistant`, es decir, dentro de una cabecera."""

    def __init__(self, tokenizer, ids_especiales: Dict[str, int]):
        self.tok = tokenizer
        self.start, self.msg = ids_especiales["<|start|>"], ids_especiales["<|message|>"]
        self.fin = {ids_especiales["<|eom|>"], ids_especiales["<|eot|>"]}
        self.estado = "cabecera"
        self.cab: List[int] = []
        self.mostrar = False

    @classmethod
    def para(cls, tokenizer) -> Optional["_FiltroCanales"]:
        ids = {}
        for n in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"):
            i = tokenizer.convert_tokens_to_ids(n)
            if not isinstance(i, int) or i < 0 or i == tokenizer.unk_token_id:
                return None
            ids[n] = i
        return cls(tokenizer, ids)

    def dejar(self, t: int) -> bool:
        if self.estado == "cabecera":
            if t == self.msg:
                cab = self.tok.decode(self.cab, skip_special_tokens=True)
                # se ocultan el razonamiento (self) y los comentarios; pasan el usuario y las llamadas a herramientas (to=<nombre>),
                # cuyo cuerpo <atem:function_calls> convierte tool_calls.py
                dest = cab.split("to=", 1)[1].split()[0] if cab.partition("to=")[2].strip() else "user"
                self.mostrar = dest not in ("self", "commentary") or os.environ.get("XEIRON_VER_RAZONAMIENTO") == "1"    # diagnostico
                self.estado, self.cab = "cuerpo", []
            else:
                self.cab.append(t)
            return False
        if self.estado == "cuerpo":
            if t in self.fin:
                self.estado = "entre"
                return False
            return self.mostrar
        if t == self.start:                       # estado "entre": empieza otro mensaje
            self.estado = "cabecera"
        return False


class InferenceQueue:
    """
    Cola de inferencia serial por modelo.

    Punto de extensión futuro: _batch_size para batching real.
    Hoy: _batch_size = 1, una secuencia a la vez.
    """

    # PUNTO DE EXTENSIÓN PARA BATCHING FUTURO
    _batch_size: int = 1  # Hoy: 1 secuencia a la vez (CUDA Graph estático)

    def __init__(self, model_manager: ModelManager, telemetry: TelemetryMonitor, max_espera: int = 8):
        self.manager = model_manager
        model_manager.ocupado = self.ocupado      # para no descargar un modelo a mitad de una respuesta
        self.telemetry = telemetry
        # Semáforo por modelo: limita a 1 inferencia concurrente
        self._locks: Dict[str, asyncio.Lock] = {}
        self.max_espera = max_espera
        self._cola: Dict[str, list] = {}   # turnos en espera por modelo, en orden de llegada

    def _get_lock(self, model_id: str) -> asyncio.Lock:
        """Obtiene (o crea) el lock de inferencia para un modelo."""
        if model_id not in self._locks:
            self._locks[model_id] = asyncio.Lock()
        return self._locks[model_id]

    def _canonico(self, model_id: str) -> str:
        """Un modelo responde a varios nombres (xeiron-light, nombre parcial...): los turnos van siempre con el de verdad."""
        info = self.manager.get_model_info(model_id)
        return getattr(info, "model_id", None) or model_id

    def en_espera(self, model_id: str) -> int:
        """Peticiones que esperan turno (sin contar la que se esta generando)."""
        return len(self._cola.get(self._canonico(model_id), []))

    def ocupado(self, model_id: str) -> bool:
        """¿Hay una petición en marcha o esperando?"""
        model_id = self._canonico(model_id)
        lock = self._locks.get(model_id)
        return (lock is not None and lock.locked()) or bool(self._cola.get(model_id))

    async def _esperar_turno(self, model_id: str, lock: asyncio.Lock, heartbeat_s: Optional[float]):
        """Toma el lock. Mientras espera emite un latido con la posicion en la cola cada heartbeat_s segundos."""
        cola = self._cola.setdefault(model_id, [])
        if not lock.locked() and not cola:
            await lock.acquire()
            return
        if len(cola) >= self.max_espera:
            raise ColaLlena(f"Cola llena: {len(cola)} peticiones esperando al modelo {model_id}.")
        turno = object()
        cola.append(turno)
        tarea = asyncio.ensure_future(lock.acquire())
        try:
            while not tarea.done():
                await asyncio.wait({tarea}, timeout=heartbeat_s)
                if not tarea.done():
                    yield {"heartbeat": True, "queued": True, "queue_position": cola.index(turno) + 1,
                           "token_id": -1, "text": "", "is_first": False, "is_last": False}
        except BaseException:
            if tarea.done() and not tarea.cancelled():
                lock.release()
            else:
                tarea.cancel()
            raise
        finally:
            cola.remove(turno)

    async def submit(
        self,
        model_id: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        stop: Optional[List[str]] = None,
        enable_thinking: Optional[bool] = None,
        tools: Optional[List[dict]] = None,
        heartbeat_s: Optional[float] = None,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Envía una petición de inferencia y devuelve un generador asíncrono
        que yield'ea el texto generado.

        Cada yield produce un dict con:
        {
            "token_id": int,
            "text": str,          # texto nuevo (ya detokenizado; los stop-strings no se emiten)
            "is_first": bool,     # primer fragmento (marca fin de prefill)
            "is_last": bool,      # último (fin de generación; trae estadísticas y finish_reason)
        }
        Con heartbeat_s, durante un prefill largo se emiten chunks {"heartbeat": True, "text": ""} cada heartbeat_s
        segundos (para mantener viva la conexión SSE). Los fallos de la inferencia (prompt más largo que el contexto,
        error del kernel...) se propagan al consumidor: ya no se devuelve una respuesta vacía en silencio.
        """
        loaded = self.manager.get_loaded(model_id)
        if loaded is None and self.manager.get_model_info(model_id) is None:
            raise ValueError(f"Modelo {model_id} no está cargado. Usa /xeiron/load primero.")

        request_id = request_id or f"req-{uuid.uuid4().hex[:12]}"
        model_id = self._canonico(model_id)       # dos nombres del mismo modelo no deben generar a la vez
        lock = self._get_lock(model_id)
        t_llegada = time.perf_counter()
        async with contextlib.aclosing(self._esperar_turno(model_id, lock, heartbeat_s)) as turno:
            async for latido in turno:
                yield latido
        ctx: Dict[str, Any] = {"cola_s": time.perf_counter() - t_llegada}
        try:
            # Mientras esperaba, otra petición pudo cambiar de modelo o recargarlo: se usa el que haya ahora
            loaded = self.manager.get_loaded(model_id) or await self.manager.load_model(model_id)
            if enable_thinking is None:
                pensar = getattr(loaded, "pensar", None)       # la ficha del modelo manda sobre el servidor
                enable_thinking = bool(self.manager.config.thinking if pensar is None else pensar)
            async for chunk in self._generate(loaded, messages, request_id,
                                              max_tokens, temperature, top_p, top_k,
                                              stop, enable_thinking, tools, heartbeat_s, ctx):
                yield chunk
        finally:
            # El lock NO se suelta hasta que el hilo de inferencia haya terminado de verdad: si no, la siguiente
            # petición usaría el decodificador (un CUDA Graph con buffers estáticos) mientras éste sigue en marcha.
            # Si el cliente se desconecta, el servidor ya está cancelando esta tarea y cualquier `await` aquí se
            # interrumpiría al instante: por eso la espera la hace un hilo vigilante, sin await.
            hilo = ctx.get("hilo")
            if hilo is not None and hilo.is_alive():
                loop = asyncio.get_running_loop()
                threading.Thread(target=lambda: (hilo.join(), loop.call_soon_threadsafe(lock.release)),
                                 daemon=True).start()
            else:
                lock.release()

    @staticmethod
    def _plantilla(tokenizer, messages, tools, enable_thinking) -> str:
        if hasattr(tokenizer, "apply_chat_template"):
            kw = dict(tokenize=False, add_generation_prompt=True)
            if tools:
                kw["tools"] = tools
            if "Reasoning strength" in (getattr(tokenizer, "chat_template", None) or ""):
                # SOLO la plantilla de Muse ("Reasoning strength: N"); la de Qwen3.8 tambien tiene reasoning_effort
                # pero con otros valores (xhigh/medium/low) y fallaria con "high"
                # Muse-Glimmer: el razonamiento se gradua con reasoning_effort (low/medium/high/xhigh), no con enable_thinking
                kw["reasoning_effort"] = (os.environ.get("XEIRON_REASONING_EFFORT", "high") if enable_thinking else "low")
            try:
                return tokenizer.apply_chat_template(messages, enable_thinking=enable_thinking, **kw)
            except TypeError:
                # Algunos tokenizers no soportan enable_thinking
                return tokenizer.apply_chat_template(messages, **kw)
        # Fallback manual para modelos sin chat template
        texto = ""
        for msg in messages:
            texto += f"<|im_start|>{msg.get('role', 'user')}\n{msg.get('content', '')}<|im_end|>\n"
        return texto + "<|im_start|>assistant\n"

    async def _generate(
        self,
        loaded: LoadedModel,
        messages: List[Dict[str, Any]],
        request_id: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop: Optional[List[str]],
        enable_thinking: bool,
        tools: Optional[List[dict]] = None,
        heartbeat_s: Optional[float] = None,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Ejecuta la generación en un hilo separado y yield'ea texto. ctx["hilo"] expone el hilo a submit()."""
        ctx = ctx if ctx is not None else {}
        tokenizer = loaded.tokenizer
        model = loaded.model

        # ── Tokenización con chat template (con `tools` la plantilla de Qwen pide el formato <tool_call>) ──
        input_text = self._plantilla(tokenizer, messages, tools, enable_thinking)
        device = next(model.parameters()).device
        inputs = tokenizer(input_text, return_tensors="pt").to(device)
        input_ids = inputs.input_ids

        # ── Imágenes: cada hueco de la plantilla se sustituye por los identificadores de su imagen (vision_runtime.py) ──
        vision = getattr(loaded, "vision", None)
        imagenes, posiciones, desfase = [], None, 0
        datos = [p["image"] for m in messages if isinstance(m.get("content"), list)
                 for p in m["content"] if isinstance(p, dict) and isinstance(p.get("image"), bytes)]
        if datos:
            if vision is None or loaded.decoder is None:
                raise ErrorImagen("el modelo está cargado sin visión: actívala con --vision demanda (o XEIRON_VISION=demanda)")
            imagenes = await asyncio.get_running_loop().run_in_executor(None, lambda: [vision.preparar(d) for d in datos])
            lista, posiciones, desfase = vision.expandir(input_ids[0].tolist(), imagenes)
            input_ids = torch.tensor([lista], device=device)
        prompt_tokens = input_ids.shape[1]

        # ── Presupuesto de contexto (el MTP necesita T+1 posiciones libres para verificar) ──
        decoder = loaded.decoder
        if decoder is not None:
            max_len = getattr(decoder, "max_len", 4096)
            tokens_disponibles = max_len - prompt_tokens - (getattr(decoder, "T", 0) + 1)
            if tokens_disponibles <= 0:
                # la primera frase, en ingles y con el codigo estandar, es la que reconocen los clientes (Cline, SDK de OpenAI)
                # para recortar el historial y reintentar
                raise ValueError(
                    f"context_length_exceeded: this model's maximum context length is {max_len} tokens, "
                    f"however the prompt has {prompt_tokens} tokens. "
                    f"El prompt ({prompt_tokens} tokens) excede el contexto máximo del servidor ({max_len} tokens): "
                    f"pon la ventana de contexto del cliente en {max(max_len - 6144, 1024)} o arranca con un --ctx mayor."
                )
            tokens_a_generar = min(max_tokens, tokens_disponibles)
        else:
            tokens_a_generar = max_tokens

        # Reutilizar el prefijo del prompt anterior (solo kv4): el decodificador restaura su estado y procesa lo nuevo
        reutilizar = bool(decoder is not None and getattr(decoder, "soporta_prefijo", False)
                          and self.manager.config.prefix_cache)

        # ── Telemetría ──
        sesion = self.telemetry.iniciar_sesion(request_id, loaded.info.model_id, prompt_tokens)
        sesion.cola_s = ctx.get("cola_s", 0.0)

        vigilante = getattr(loaded, "vigilante", None)
        if vigilante is not None:
            vigilante.empezar(input_ids[0].tolist())

        eos_ids = set(_ids_fin(tokenizer))
        stops = [s for s in (stop or []) if s]
        retener = max((len(s) for s in stops), default=1) - 1       # cola que podría ser el inicio de un stop-string

        # ── Cola de tokens (bridge entre hilo sync y async) ──
        token_queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        cancelar = threading.Event()
        fallo: List[BaseException] = []
        is_first_token = True

        def on_token(token_id: int):
            """Callback invocado por el decodificador tras cada token (hilo de inferencia)."""
            nonlocal is_first_token
            if cancelar.is_set():
                raise _Cancelado()
            if is_first_token:
                if reutilizar:       # el prefill ya termino: se sabe cuantos tokens se ahorro la cache de prefijo
                    sesion.reused_tokens = getattr(getattr(decoder, "_prefijo", None), "ultimo", (0, 0))[0]
                self.telemetry.registrar_primer_token(sesion)
                is_first_token = False
            self.telemetry.registrar_token(sesion)
            if vigilante is not None:
                vigilante.al_token(token_id)
            asyncio.run_coroutine_threadsafe(token_queue.put(token_id), loop)

        if decoder is not None and hasattr(decoder, "abortar"):
            decoder.abortar = cancelar              # permite cancelar tambien durante un prefill de minutos

        def run_inference():
            """Ejecuta la inferencia en un hilo separado (bloqueante)."""
            try:
                if vision is not None:             # también sin imágenes: devuelve las posiciones a la numeración normal
                    s_img = vision.activar(imagenes, posiciones, desfase)
                    if imagenes:
                        sesion.vision_ms = s_img * 1000.0
                        print(f"[vision] {len(imagenes)} imagen(es), {sum(i.n_tokens for i in imagenes)} tokens, {s_img * 1000:.0f} ms")
                if decoder is not None:
                    decoder.generar(
                        input_ids,
                        max_new_tokens=tokens_a_generar,
                        eos_token_id=sorted(eos_ids) if eos_ids else None,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        on_token=on_token,
                        **({"reutilizar": True} if reutilizar else {}),
                    )
                else:
                    # Camino de respaldo: model.generate() de HuggingFace
                    # (más lento, sin CUDA Graph, pero siempre funciona)
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=tokens_a_generar,
                            temperature=temperature if temperature > 0 else None,
                            top_p=top_p if temperature > 0 else None,
                            top_k=top_k if temperature > 0 else None,
                            do_sample=(temperature > 0),
                        )
                    for tid in outputs[0][prompt_tokens:]:
                        on_token(int(tid))
            except (_Cancelado, PrefillInterrumpido):
                pass
            except BaseException as e:                 # noqa: BLE001 - se re-lanza en el consumidor
                print(f"[ERROR] Inferencia fallida (request={request_id}): {e}")
                fallo.append(e)
            finally:
                if vigilante is not None:
                    vigilante.terminar()
                asyncio.run_coroutine_threadsafe(token_queue.put(_FIN), loop)

        # Lanzar inferencia en hilo separado (el CUDA Graph es síncrono)
        thread = threading.Thread(target=run_inference, daemon=True)
        ctx["hilo"] = thread
        thread.start()

        # ── Yield texto al caller ──
        detok = _Detokenizador(tokenizer)
        filtro = _FiltroCanales.para(tokenizer)
        generated_tokens = 0
        generated_text = ""
        emitido = 0                      # caracteres de generated_text ya entregados
        primero = True
        motivo = "length"
        cortado_por_texto = False
        completada = False

        try:
            while True:
                try:
                    if heartbeat_s:
                        token_id = await asyncio.wait_for(token_queue.get(), timeout=heartbeat_s)
                    else:
                        token_id = await token_queue.get()
                except asyncio.TimeoutError:
                    yield {"heartbeat": True, "token_id": -1, "text": "", "is_first": False, "is_last": False}
                    continue
                if token_id is _FIN:
                    break
                if token_id in eos_ids:
                    motivo = "stop"
                    cancelar.set()
                    continue             # esperar el _FIN; el decodificador ya paraba solo en el eos

                generated_tokens += 1
                if filtro is not None and not filtro.dejar(token_id):
                    continue
                generated_text += detok.add(token_id)

                corte = parar_en_cadenas(generated_text, stops) if stops else None
                if corte is not None:
                    generated_text = generated_text[:corte]
                    motivo, cortado_por_texto = "stop", True
                    cancelar.set()
                    break
                seguro = len(generated_text) - retener
                if seguro > emitido:
                    yield {"token_id": token_id, "text": generated_text[emitido:seguro], "is_first": primero, "is_last": False}
                    primero = False
                    emitido = seguro

            if not cortado_por_texto:
                generated_text += detok.flush()          # bytes pendientes del detokenizador
                corte = parar_en_cadenas(generated_text, stops) if stops else None
                if corte is not None:
                    generated_text, motivo = generated_text[:corte], "stop"
            if len(generated_text) > emitido:            # cola retenida (stop-string que no llegó a completarse)
                yield {"token_id": -1, "text": generated_text[emitido:], "is_first": primero, "is_last": False}
                primero = False
                emitido = len(generated_text)
            completada = True
        finally:
            # Cliente desconectado / stop-string / error: abortar el decode (sin await: puede que nos estén cancelando).
            # submit() sigue reteniendo el lock hasta que el hilo acabe.
            cancelar.set()
            sesion.finish_reason = "error" if fallo else (motivo if completada or cortado_por_texto else "cancelado")
            self.telemetry.finalizar_sesion(sesion)

        await loop.run_in_executor(None, thread.join, 30.0)       # ruta normal: el hilo ya está acabando
        if reutilizar:
            reus, total = decoder._prefijo.ultimo
            print(f"[prefijo] esta petición: {reus}/{total} tokens de prompt reutilizados | acumulado: {decoder._prefijo.resumen()}")

        if fallo and isinstance(fallo[0], ErrorImagen):
            raise fallo[0]
        if fallo:
            raise RuntimeError(f"Inferencia fallida: {fallo[0]}") from fallo[0]

        # Yield final con estadísticas
        yield {
            "token_id": -1,
            "text": "",
            "is_first": False,
            "is_last": True,
            "finish_reason": motivo,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "tok_per_sec": sesion.tok_per_sec,
            "ttft_ms": sesion.ttft_ms,
            "total_time_s": sesion.total_time_s,
            "vram_peak_mb": sesion.vram_peak_mb,
        }

    async def submit_simple(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        stop: Optional[List[str]] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Versión simplificada para /v1/completions (prompt directo, sin chat template).
        Envuelve el prompt como un mensaje de usuario.
        """
        messages = [{"role": "user", "content": prompt}]
        async for chunk in self.submit(model_id, messages, max_tokens, temperature,
                                       top_p, top_k, stop):
            yield chunk
