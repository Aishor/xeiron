# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""
Textos, imágenes y preguntas fijos del benchmark, y cómo se corrige cada respuesta. Todo en inglés e igual para todo el mundo.

Las respuestas las corrige este programa, nunca el modelo, y el código que escriba el modelo solo se analiza: no se ejecuta.
Si cambia cualquier texto de aquí hay que subir benchmark.ESQUEMA: los resultados dejarían de ser comparables.
"""
from __future__ import annotations

import ast
import json
import re
import struct
import zlib

# ── Documento ──────────────────────────────────────────────────────────────

_QUIEN = ("The miller", "The postman", "A neighbour", "The blacksmith", "The teacher", "A shepherd", "The lighthouse keeper", "The pharmacist",
          "An apprentice", "The mayor")
_HACE = ("wrote down", "collected", "measured", "sold", "repaired", "found", "weighed", "traded", "stored", "counted")
_QUE = ("sacks of flour", "unopened letters", "oak planks", "copper lanterns", "baskets of apples", "coils of rope", "jars of honey",
        "borrowed books", "cart wheels", "wool blankets", "small bells")
_DONDE = ("next to the bridge", "in the square", "behind the mill", "at the edge of the forest", "in the harbour warehouse", "under the arcade",
          "on the way to the chapel", "in the school yard")
_CUANDO = ("before the sun came up", "when it started to rain", "after lunch", "while the bells were ringing", "at dusk", "with the first frost",
           "in the middle of the market")
_FIN = ("Nobody asked about the rest.", "It was noted in red.", "The next day some of it was missing.", "The price was fair.",
        "The sum had to be done again.", "The whole village heard about it.")

ESTACIONES = {"Alder": 412, "Birch": 1086, "Cedar": 757, "Maple": 298, "Rowan": 1533}
# (carácter a partir del que aparece, texto): los datos por los que se pregunta después. Caben todos en la parte común a las
# pruebas de 32K, así que las preguntas aprovechan el texto ya leído.
_DATOS = ((200, "Memo: the access code of the north warehouse is QUARTZ-4718."),
          (12000, "Memo: the ferry to Osmund Island leaves from pier 7."),
          *((25000 + 9000 * i, f"Memo: weather station {n} stands at {m} metres.") for i, (n, m) in enumerate(ESTACIONES.items())),
          (66000, "Memo: pier 4 is looked after by Tobias Renn."), (75000, "Memo: pier 7 is looked after by Ilse Moreau."))


def _azar(semilla: int):
    """Números repetibles en cualquier versión de Python: los textos tienen que ser iguales para todo el mundo."""
    x = semilla * 7919 + 17
    while True:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        yield x >> 8


def documento(caracteres: int, semilla: int) -> str:
    """Cuaderno de notas variadas de esa longitud. Cada semilla empieza distinto; con la misma, el corto es el principio del largo."""
    r, datos = _azar(semilla), list(_DATOS)
    partes, n = [f"Notebook number {semilla} of the valley archive.\n"], 0
    largo = len(partes[0])
    while largo < caracteres:
        if datos and largo >= datos[0][0]:
            t = datos.pop(0)[1] + "\n"
        else:
            n += 1
            t = (f"Note {n}. {_QUIEN[next(r) % len(_QUIEN)]} {_HACE[next(r) % len(_HACE)]} {next(r) % 890 + 10} {_QUE[next(r) % len(_QUE)]} "
                 f"{_DONDE[next(r) % len(_DONDE)]} {_CUANDO[next(r) % len(_CUANDO)]}. {_FIN[next(r) % len(_FIN)]}\n")
        partes.append(t)
        largo += len(t)
    return "".join(partes)


# ── Imagen ─────────────────────────────────────────────────────────────────

def _paisaje(semilla: int) -> tuple:
    r = _azar(semilla)
    sx, sy, base = 150 + next(r) % 700, 110 + next(r) % 120, 430 + next(r) % 80
    return sx, sy, base, 120 + next(r) % 640, bytes((150 + next(r) % 100, 40 + next(r) % 60, 40))


def lado_del_sol(semilla: int) -> str:
    """"left" o "right" de la casa, o "" si están casi en la misma vertical y no sirve para preguntar."""
    sx, _, _, casa, _ = _paisaje(semilla)
    d = sx - (casa + 100)
    return "" if abs(d) < 220 else "left" if d < 0 else "right"


def imagen(semilla: int, ancho: int = 1024, alto: int = 768) -> bytes:
    """PNG con un paisaje sencillo. Una por repetición: el servidor recuerda las ya vistas y la segunda saldría gratis."""
    sx, sy, base, casa, techo = _paisaje(semilla)
    filas = []
    for y in range(alto):
        fila = bytearray(bytes((110 + y // 8, 160 + y // 10, 235)) * ancho if y < base else bytes((60, 150 - (y - base) // 5, 70)) * ancho)
        if abs(y - sy) < 60:                                             # sol
            m = int((3600 - (y - sy) ** 2) ** 0.5)
            fila[3 * (sx - m):3 * (sx + m)] = bytes((250, 215, 70)) * (2 * m)
        if base - 90 <= y < base + 60:                                   # casa y puerta
            fila[3 * casa:3 * (casa + 200)] = bytes((235, 225, 200)) * 200
            if y > base - 20:
                fila[3 * (casa + 80):3 * (casa + 120)] = bytes((110, 70, 40)) * 40
        elif base - 170 <= y < base - 90:                                # tejado
            m = (y - base + 170) * 120 // 80
            fila[3 * (casa + 100 - m):3 * (casa + 100 + m)] = techo * (2 * m)
        filas.append(b"\0" + bytes(fila))

    def trozo(tipo: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + tipo + d + struct.pack(">I", zlib.crc32(tipo + d))
    return (b"\x89PNG\r\n\x1a\n" + trozo(b"IHDR", struct.pack(">IIBBBBB", ancho, alto, 8, 2, 0, 0, 0))
            + trozo(b"IDAT", zlib.compress(b"".join(filas), 6)) + trozo(b"IEND", b""))


# ── Velocidad ──────────────────────────────────────────────────────────────

_APARTE = "\n\nSet the notebook aside. "
_CUADERNO = "\n\nUsing only the notebook above: "
_FINAL = " Finish with one last line in the form ANSWER: <{}>"

PIDE_TEXTO = _APARTE + ("Write an essay of at least 3,000 words, in paragraphs and without lists, on how a river forms and changes from the "
                        "mountain to the sea. Do not summarise and do not stop early.")
PIDE_JSON = _APARTE + ("Write a JSON array with 400 invented products of a hardware shop. Each object has: id (integer, from 1), name, category, "
                       "price (number), stock (integer) and description (one sentence, different for each product). Write all 400, without "
                       "skipping or shortening any. Output only the JSON.")
PIDE_IMAGEN = _APARTE + ("Describe the picture in at least 3,000 words, in paragraphs and without lists: shapes, colours, positions, and then a story "
                         "that takes place in it. Do not stop early.")

# ── Preguntas con respuesta conocida ───────────────────────────────────────

_REVISAR = ("17 x 6 = 102", "The capital of Australia is Sydney", "144 / 12 = 12", "The word 'banana' contains the letter 'a' three times",
            "2 to the power of 10 is 1000", "The chemical formula of water is H2O", "15% of 200 is 35", "Monday comes right after Sunday",
            "91 is a prime number", "A hexagon has six sides")
MAL_REVISAR = [2, 5, 7, 9]

HERRAMIENTAS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city", "unit"]}}},
    {"type": "function", "function": {"name": "send_message", "description": "Send a text message to a person", "parameters": {
        "type": "object", "properties": {"to": {"type": "string"}, "text": {"type": "string"}}, "required": ["to", "text"]}}}]

# La de la herramienta va la última: la lista de herramientas se coloca antes del cuaderno y obliga a releerlo.
PREGUNTAS = {
    "dato": _CUADERNO + "what is the access code of the north warehouse?" + _FINAL.format("code"),
    "cruce": _CUADERNO + "who looks after the pier from which the ferry to Osmund Island leaves?" + _FINAL.format("full name"),
    "extraer": _CUADERNO + ("give the height in metres of the five weather stations as a JSON object whose keys are the station names and whose "
                            "values are integers. Output only the JSON."),
    "ordenar": _APARTE + ("Remove the duplicates from this list and sort it alphabetically: plum, fig, pear, fig, apple, plum, kiwi, date, apple, "
                          "cherry." + _FINAL.format("words separated by commas")),
    "cuentas": _APARTE + ("A workshop makes 48 lamps a day for 6 days. One in every 8 lamps breaks. The rest are packed in boxes of 14 and every box "
                          "is sold for 35 euros. How many euros does the workshop receive? Work step by step." + _FINAL.format("number")),
    "logica": _APARTE + ("Five people ran a race with no ties. Ana finished before Bruno. Carla finished after Bruno but before Diego. Elena finished "
                         "before Ana. Who finished third? Work step by step." + _FINAL.format("name")),
    "python": _APARTE + ("Write a Python function merge_intervals(intervals) that merges overlapping intervals and returns them sorted. "
                         "Output only the code."),
    "formato": _APARTE + ("Write about the sea following these four rules exactly: 1) exactly four lines, with no blank lines; 2) every line starts "
                          "with '* '; 3) do not use any comma; 4) the last line ends with the word END. Output only the four lines."),
    "revisar": _APARTE + "These ten statements were written by someone else and some are false:\n"
               + "\n".join(f"{i}. {t}" for i, t in enumerate(_REVISAR, 1)) + "\nCheck them one by one." + _FINAL.format("numbers of the false ones, separated by commas"),
    "herramienta": _APARTE + "What is the weather like in Lisbon right now, in celsius? Use a tool.",
}
PIDE_LADO = _APARTE + ("Look at the picture. What colour is the sun, and is it to the LEFT or to the RIGHT of the house?"
                       + _FINAL.format("colour, LEFT or RIGHT"))
COMPROBACIONES = (*PREGUNTAS, "largo", "imagen")


def respuesta(texto: str) -> str:
    """Lo que va tras el último ANSWER:, sin adornos; si no lo puso, todo el texto."""
    v = re.findall(r"ANSWER\W*?:\s*(.+)", texto, re.I)
    return (v[-1] if v else texto).strip(" \t\r\n*`_<>.\"'$€")


def _codigo(texto: str) -> str:
    m = re.search(r"```[a-zA-Z]*\s*\n(.*?)```", texto, re.S)
    return m.group(1) if m else texto


def _lista(texto: str) -> list:
    return [x.strip(" *`.").lower() for x in respuesta(texto).split(",")]


def _es_python(texto: str) -> bool:
    return any(isinstance(n, ast.FunctionDef) and n.name == "merge_intervals" and len(n.args.args) == 1 for n in ast.parse(_codigo(texto)).body)


def _es_formato(texto: str) -> bool:
    lineas = texto.strip().split("\n")
    return len(lineas) == 4 and all(l.startswith("* ") for l in lineas) and "," not in texto and lineas[-1].rstrip(" .!*").endswith("END")


def _es_llamada(llamadas: list) -> bool:
    if len(llamadas) != 1:
        return False
    f = llamadas[0]["function"]
    a = json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"]
    return f["name"] == "get_weather" and set(a) == {"city", "unit"} and a["city"].lower().startswith("lisbon") and a["unit"] == "celsius"


_CORRIGE = {
    "dato": lambda t: respuesta(t).upper() == "QUARTZ-4718",
    "cruce": lambda t: respuesta(t).lower() == "ilse moreau",
    "extraer": lambda t: json.loads(t[t.index("{"):t.rindex("}") + 1]) == ESTACIONES,
    "ordenar": lambda t: _lista(t) == ["apple", "cherry", "date", "fig", "kiwi", "pear", "plum"],
    "cuentas": lambda t: float(re.sub(r"[^\d.]", "", respuesta(t)).rstrip(".")) == 630,
    "logica": lambda t: respuesta(t).lower() == "bruno",
    "python": _es_python,
    "formato": _es_formato,
    "revisar": lambda t: sorted(int(x) for x in re.findall(r"\d+", respuesta(t))) == MAL_REVISAR,
}


def corregir(clave: str, texto: str, llamadas: list = ()) -> bool:
    try:
        return _es_llamada(llamadas) if clave == "herramienta" else bool(_CORRIGE[clave](texto))
    except Exception:                             # lo que no se puede ni leer está mal
        return False


def corregir_imagen(texto: str, semilla: int) -> bool:
    r = respuesta(texto).lower()
    return bool(re.search(r"yellow|gold", r)) and re.findall(r"left|right", r) == [lado_del_sol(semilla)]


def texto_sano(texto: str) -> bool:
    """Prosa en inglés: ni basura, ni la misma frase una y otra vez."""
    p = texto.split()
    if len(p) < 100:
        return False
    grupos = [tuple(p[i:i + 6]) for i in range(len(p) - 5)]
    raros = sum(not (c.isascii() or c in "–—‘’“”…éèïöü°½²³×") or c == "\0" for c in texto)
    return len(set(grupos)) >= 0.5 * len(grupos) and raros <= 0.02 * len(texto) and 2.5 <= sum(map(len, p)) / len(p) <= 12


def json_sano(texto: str, cortado: bool) -> bool:
    """Todos los objetos son JSON válido y no son siempre el mismo. Si se cortó por longitud, el último puede quedar a medias."""
    dec, i, objetos = json.JSONDecoder(), texto.find("["), []
    if i < 0:
        return False
    i += 1
    while True:
        while i < len(texto) and texto[i] in " \t\r\n,":
            i += 1
        if texto[i:i + 1] != "{":
            break
        try:
            o, i = dec.raw_decode(texto, i)
        except ValueError:
            break
        objetos.append(o)
    resto = texto[i:]
    acaba = resto.startswith("]") or cortado and (not resto or resto.startswith("{") and len(resto) < 1500)
    return bool(acaba) and len(objetos) >= 20 and all({"id", "name", "price"} <= set(o) for o in objetos) \
        and len({(str(o.get("name")), str(o.get("description"))) for o in objetos}) >= 0.2 * len(objetos)
