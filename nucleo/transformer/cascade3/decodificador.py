# SPDX-License-Identifier: GPL-3.0-only
"""Cascade-3 con la interfaz que usa el servidor: cargar() y DecodificadorCascade3 (misma firma de generar() que DecodificadorGrafo).

Prefijo: un agente reenvia todo el historial en cada turno. La cache de atencion solo depende de los tokens anteriores, asi que sigue valiendo hasta
donde coincidan; el estado de las 23 capas Mamba no se puede recortar, y por eso se guardan copias en la RAM (~50 MB cada una): donde empieza el
ultimo mensaje y al final del prompt, para que repetirlo o cambiar solo ese mensaje tambien salga barato. El turno siguiente parte de la copia mas larga que coincida, o de donde quedo la respuesta anterior, y solo lee lo nuevo."""
import os
from pathlib import Path

import torch

from nucleo.common.reader import XeironReader
from nucleo.transformer.cascade3 import kernels
from nucleo.transformer.cascade3.motor import Interrumpido, Motor, trozo_para
from nucleo.transformer.tools.prefijo_cache import MIN_REUSO, PrefillInterrumpido

COPIAS = 6
PASO_A_PASO = 40                                              # hasta aqui, leer token a token (7 ms) gana a descomprimir los expertos (~0,3 s)
INICIO_MENSAJE = 10                                           # <|im_start|>


class ModeloCascade3(torch.nn.Module):
    """Envoltorio para el servidor, que espera un modulo de PyTorch: los pesos comprimidos son del motor."""

    def __init__(self, motor):
        super().__init__()
        self.ancla = torch.nn.Parameter(torch.zeros(1, device="cuda"), requires_grad=False)
        self.motor = motor


def cargar(ruta, trabajo):
    """(tokenizer, modelo). trabajo: carpeta donde se dejan los ficheros de configuracion que lleva dentro el .xeiron."""
    from transformers import PreTrainedTokenizerFast
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ and os.environ.get("XEIRON_EXPANDABLE", "1") == "1":
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")      # sin esto, ~400 MiB de huecos al cargar
    r = XeironReader(str(ruta), verify_sha256=True)
    try:
        print(r.aviso_autenticidad())
        trabajo = Path(trabajo)
        trabajo.mkdir(parents=True, exist_ok=True)
        for n, t in r.config_embebida().items():
            (trabajo / n).write_text(t, encoding="utf-8", newline="")
    finally:
        r.close()
    with torch.no_grad():
        return PreTrainedTokenizerFast.from_pretrained(str(trabajo)), ModeloCascade3(Motor(ruta))


class _Prefijo:
    """Que tokens hay en la cache de atencion y las copias del estado Mamba que valen para ella."""

    def __init__(self):
        self.toks, self.copias = [], []                       # copias: [(posicion, estado)], de la mas antigua a la mas nueva
        self.ultimo, self.peticiones, self.total, self.reusados = (0, 0), 0, 0, 0

    def buscar(self, ids, n_vivo):
        """(posicion, estado o None si sirve el que ya tiene el motor) desde donde seguir. Olvida lo que deja de valer."""
        tope = min(len(self.toks), len(ids) - 1)              # siempre queda algo por leer: hacen falta los logits del ultimo token
        c = next((i for i in range(tope) if self.toks[i] != ids[i]), tope)
        self.copias = [x for x in self.copias if x[0] <= c]
        pos, est = max(self.copias, key=lambda x: x[0], default=(0, None))
        if n_vivo == len(self.toks) and pos < n_vivo <= c:
            pos, est = n_vivo, None
        return (pos, est) if pos >= MIN_REUSO else (0, None)

    def guardar(self, pos, estado):
        if pos >= MIN_REUSO:
            self.copias = [x for x in self.copias if x[0] != pos][-(COPIAS - 1):] + [(pos, estado)]

    def olvidar(self):
        self.toks, self.copias = [], []

    def resumen(self):
        return (f"prefijo: {self.reusados}/{self.total} tokens de prompt sin recalcular en {self.peticiones} peticiones, "
                f"{len(self.copias)} copias de estado en RAM")


def _cortes(ids, desde):
    """Donde guardar copias al leer ids[desde:]: al empezar el ultimo mensaje (sin contar la cabecera de la respuesta) y un token antes del final."""
    ini = [i for i in range(len(ids) - 1, -1, -1) if ids[i] == INICIO_MENSAJE][:2]
    return sorted({c for c in (*ini[1:], len(ids) - 1) if c > desde and c >= MIN_REUSO})


class DecodificadorCascade3:
    soporta_prefijo = True
    T = 0                                                     # sin tokens especulativos

    def __init__(self, modelo, max_len, libre_mb=None):
        self.m, self.max_len, self.dev = modelo.motor, int(max_len), torch.device("cuda")
        self._prefijo, self.abortar = _Prefijo(), None
        with torch.no_grad():
            self.m.fijar_contexto(self.max_len)
            self.m.trozo = trozo_para(self.max_len, libre_mb)
            self.m.capturar()                                 # la memoria del grafo se reserva ya, no en la primera respuesta
            self.m.leer([1] * (PASO_A_PASO + 1))              # compila los kernels de lectura
            self.m.reset()

    @staticmethod
    def _elegir(l, temperature, top_p, top_k):
        if not temperature or temperature <= 0:
            return int(l.argmax())
        k = min(top_k, l.numel()) if top_k and top_k > 0 else l.numel()
        v, o = l.float().topk(k)                              # de mayor a menor
        p = torch.softmax(v / temperature, -1)
        if top_p and top_p < 1:
            p[(p.cumsum(-1) - p) > top_p] = 0
        return int(o[torch.multinomial(p, 1)])

    def _leer(self, ids, parar):
        if len(ids) > PASO_A_PASO:
            return self.m.leer(ids, parar)
        for t in ids:
            log = self.m.paso(t)
        return log

    @torch.no_grad()
    def generar(self, input_ids, max_new_tokens, eos_token_id=None, temperature=0.0, top_p=1.0, top_k=0, on_token=None, reutilizar=False):
        """Escribe hasta max_new_tokens y devuelve la lista (incluido el fin de turno, si lo hay). on_token(id) puede lanzar para parar."""
        ids = input_ids.reshape(-1).tolist()
        if len(ids) + 1 > self.max_len:
            raise ValueError(f"el prompt ({len(ids)} tokens) no cabe en el contexto ({self.max_len})")
        fin = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or ())
        m, pre = self.m, self._prefijo
        pos, est = pre.buscar(ids, m.n) if reutilizar else (0, None)
        try:
            if pos == 0:
                pre.olvidar()
                m.reset()
            elif est is not None:
                m.restaurar(est, pos)
            pre.toks = ids[:pos]
            pre.ultimo = (pos, len(ids))
            pre.peticiones, pre.total, pre.reusados = pre.peticiones + 1, pre.total + len(ids), pre.reusados + pos
            parar = self.abortar.is_set if self.abortar is not None else None
            try:
                for c in _cortes(ids, pos) if reutilizar else ():
                    self._leer(ids[m.n:c], parar)
                    pre.toks = ids[:c]
                    pre.guardar(c, m.estado())
                log = self._leer(ids[m.n:], parar)
            except Interrumpido:
                pre.toks = ids[:m.n]
                raise PrefillInterrumpido() from None
            pre.toks = list(ids)
        except PrefillInterrumpido:
            raise
        except BaseException:                                 # no se sabe hasta donde llego: el siguiente empieza de cero
            pre.olvidar()
            raise
        if fin:                                               # callarse sin decir nada no es una respuesta (pasa si el historial llega sin razonamiento)
            log = log.index_fill(0, torch.tensor(sorted(fin), device=log.device), float("-inf"))
        out = []
        while len(out) < max_new_tokens:
            tok = self._elegir(log, temperature, top_p, top_k)
            out.append(tok)
            if on_token is not None:
                on_token(tok)
            if tok in fin or len(out) == max_new_tokens or m.n + 1 >= self.max_len:
                break
            log = m.paso(tok)
            pre.toks.append(tok)
        return out


def vaciar():
    kernels.vaciar()
