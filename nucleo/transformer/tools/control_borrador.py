# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

"""Control de la decodificación especulativa con borrador.

Sin borrador, generar 1 token cuesta ``coste_token`` ms. Una ronda
especulativa con un bloque de ``T`` tokens cuesta ``coste_ronda[T]`` ms
y emite entre 1 y ``T`` tokens. El borrador solo compensa si los tokens
emitidos por ronda superan ``coste_ronda[T] / coste_token``.

El controlador mantiene una media móvil exponencial de la ganancia
``emitidos * coste_token / coste_ronda[T]``. Si tras al menos 4 rondas
desde la última reanudación la media cae por debajo de 1.0, entra en
pausa: durante ``pausa_actual`` tokens se genera un token normal por
token. Cada pausa consecutiva dura el doble (hasta ``pausa_max``); si
tras reanudar la media supera 1.2, la duración vuelve a ``pausa``.
"""

_COSTE_RONDA_DEFECTO = {16: 64.3, 8: 40.9, 4: 30.2}


class ControlBorrador:
    """Decide si se usa el borrador o se genera un token normal."""

    def __init__(self, coste_token=17.5, coste_ronda=None, alfa=0.3,
                 pausa=48, pausa_max=384):
        self.coste_token = coste_token
        if coste_ronda is None:
            self.coste_ronda = dict(_COSTE_RONDA_DEFECTO)
        else:
            self.coste_ronda = dict(coste_ronda)
        self.alfa = alfa
        self.pausa = pausa
        self.pausa_max = pausa_max
        self.reiniciar()

    def reiniciar(self):
        """Restablece el estado inicial (se llama al empezar cada petición)."""
        self.media = 1.5
        self.rondas = 0
        self.en_pausa = False
        self.pausa_actual = self.pausa
        self.pausa_restante = 0

    def usar_borrador(self):
        """True si hay que hacer una ronda especulativa; False si toca
        generar un token normal (durante la pausa)."""
        return not self.en_pausa

    def anotar_ronda(self, T, emitidos):
        """Registra una ronda especulativa de bloque ``T`` que emitió
        ``emitidos`` tokens y actualiza la media móvil de la ganancia.

        Si tras al menos 4 rondas desde la última reanudación la media
        es menor que 1.0, entra en pausa durante ``pausa_actual`` tokens.
        """
        if self.en_pausa:
            return
        ganancia = emitidos * self.coste_token / self.coste_ronda[T]
        self.media = (1.0 - self.alfa) * self.media + self.alfa * ganancia
        self.rondas += 1
        if self.media > 1.2:
            # Buena racha: la duración de la próxima pausa vuelve a la base.
            self.pausa_actual = self.pausa
        if self.rondas >= 4 and self.media < 1.0:
            self.en_pausa = True
            self.pausa_restante = self.pausa_actual

    def anotar_token(self):
        """Cuenta un token normal generado durante la pausa.

        Al agotarse la pausa, vuelve a usar el borrador, reinicia la
        media a 1.0 y el contador de rondas, y la siguiente pausa
        (si no hay buena racha) durará el doble, hasta ``pausa_max``.
        """
        if not self.en_pausa:
            return
        self.pausa_restante -= 1
        if self.pausa_restante <= 0:
            self.en_pausa = False
            self.pausa_restante = 0
            self.media = 1.0
            self.rondas = 0
            self.pausa_actual = min(self.pausa_actual * 2, self.pausa_max)
