"""Debounce scene changes before sending links to an external YouTube tab."""


class EnlacesEstables:
    INTERVALO_S = 7.0
    CONFIRMACION_S = 0.5

    def __init__(self):
        self.enviada = None
        self.ultimo_cambio = None
        self.candidata = None
        self.desde = None

    def seleccionar(self, clave: str, ahora: float, visible: bool) -> str:
        """Select a music scene using monotonic time in seconds."""
        if self.enviada is None:
            self.enviada = clave if visible else "exploracion"
            self.ultimo_cambio = ahora
        elif not visible or clave == self.enviada:
            # Losing sight of the game interrupts the confirmation period.
            self.candidata = self.desde = None
        elif clave != self.candidata:
            # Only the most recent candidate can be confirmed.
            self.candidata, self.desde = clave, ahora
        elif (ahora - self.desde >= self.CONFIRMACION_S
              and ahora - self.ultimo_cambio >= self.INTERVALO_S):
            self.enviada, self.ultimo_cambio = clave, ahora
            self.candidata = self.desde = None
        return self.enviada
