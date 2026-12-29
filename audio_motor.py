"""Two-channel player with equal-power crossfades."""
from __future__ import annotations

import math
import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from time import monotonic

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame


def _decodificar(ruta: Path) -> pygame.mixer.Sound:
    # Open the file in Python to support Unicode paths on both platforms.
    with ruta.open("rb") as archivo:
        sonido = pygame.mixer.Sound(file=archivo)
    if sonido.get_length() <= 0:
        raise ValueError("The file contains no audio.")
    return sonido


class MotorAudio:
    """Call pedir() and actualizar() from the same thread.

    actual holds the steady track and destino holds the latest request.
    Let a crossfade finish before starting the next one. Decode one track
    at a time, reserving a channel for each side of the fade.
    """

    def __init__(self, volumen: float = 0.65, fundido: float = 1.5):
        if not 0 <= volumen <= 1 or not math.isfinite(fundido) or fundido <= 0:
            raise ValueError("Set the volume between 0 and 1 and use a positive fade duration.")
        self.volumen = volumen
        self.fundido = fundido
        self.actual: Path | None = None
        self.destino: Path | None = None
        self.fallidos: set[Path] = set()
        self.error = ""
        self._cerrado = False
        self._inicio: float | None = None
        self._entrante: Path | None = None
        self._progreso = 0.0
        self._carga: tuple[Path, Future[pygame.mixer.Sound]] | None = None
        self._iniciado_aqui = not pygame.mixer.get_init()
        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
        self._principal = pygame.mixer.Channel(0)
        self._libre = pygame.mixer.Channel(1)
        self._lector = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audio")

    @property
    def estado(self) -> str:
        if self._cerrado:
            return "Closed"
        if self._inicio is not None:
            return f"Crossfade {self._progreso:.0%}"
        if self.destino != self.actual:
            return "Loading"
        return "Playing" if self.actual else "Idle"

    def pedir(self, ruta: Path | None) -> None:
        """Loop a track, or pass None to fade to silence."""
        if self._cerrado or ruta == self.destino or ruta in self.fallidos:
            return
        self.destino = ruta
        self.error = ""

    def _avanzar(self) -> None:
        assert self._inicio is not None
        self._progreso = min(1.0, (monotonic() - self._inicio) / self.fundido)
        angulo = self._progreso * math.pi / 2
        if self.actual is not None:
            self._principal.set_volume(self.volumen * math.cos(angulo))
        if self._entrante is not None:
            self._libre.set_volume(self.volumen * math.sin(angulo))
        if self._progreso >= 1.0:
            self._principal.stop()
            self._principal, self._libre = self._libre, self._principal
            self.actual = self._entrante
            self._inicio = None

    def actualizar(self) -> None:
        """Advance the mix without blocking on disk access. Call at 60 Hz."""
        if self._cerrado:
            return
        if self._inicio is not None:
            self._avanzar()
            return

        if self._carga is not None:
            ruta, futuro = self._carga
            if not futuro.done():
                return
            self._carga = None
            if ruta != self.destino:
                # The scene changed while the file was loading. Skip this track.
                return
            try:
                sonido = futuro.result()
                self._libre.set_volume(0)
                self._libre.play(sonido, loops=-1)
            except (OSError, ValueError, pygame.error, MemoryError) as exc:
                self.fallidos.add(ruta)
                self.error = f"{ruta.name} · {exc or 'Could not load the audio.'}"
                self.destino = self.actual
                return
        elif self.actual == self.destino:
            return
        elif self.destino is not None:
            self._carga = self.destino, self._lector.submit(_decodificar, self.destino)
            return

        self._entrante = self.destino
        self._inicio = monotonic()
        self._progreso = 0.0

    def cerrar(self) -> None:
        """Release SDL after the decoder has stopped using the mixer."""
        if self._cerrado:
            return
        self._cerrado = True
        self._principal.stop()
        self._libre.stop()
        self._lector.shutdown(wait=True, cancel_futures=True)
        self._carga = None
        self.actual = self.destino = self._entrante = None
        if self._iniciado_aqui:
            pygame.mixer.quit()
