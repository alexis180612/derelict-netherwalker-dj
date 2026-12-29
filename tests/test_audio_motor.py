"""Exercise the SDL mixer without physical audio output."""
import math
import os
import struct
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import audio_motor
from audio_motor import MotorAudio, pygame


class PruebaAudio(unittest.TestCase):
    def setUp(self):
        if pygame.mixer.get_init():
            self.skipTest("Ya hay un mezclador abierto en este proceso.")
        entorno = patch.dict(os.environ, SDL_AUDIODRIVER="dummy")
        entorno.start()
        self.addCleanup(entorno.stop)
        carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(carpeta.cleanup)
        self.a, self.b, self.c = [
            Path(carpeta.name) / nombre for nombre in ("Cañón.wav", "B.wav", "C.wav")
        ]
        for ruta in (self.a, self.b, self.c):
            with wave.open(str(ruta), "wb") as sonido:
                sonido.setparams((1, 2, 44100, 0, "NONE", ""))
                sonido.writeframes(b"".join(
                    struct.pack("<h", int(4000 * math.sin(i * math.tau / 100)))
                    for i in range(1000)
                ))
        self.tiempo = 10.0
        reloj = patch.object(audio_motor, "monotonic", lambda: self.tiempo)
        reloj.start()
        self.addCleanup(reloj.stop)
        self.motor = MotorAudio()
        self.addCleanup(self.motor.cerrar)

    def esperar(self, condicion):
        limite = time.monotonic() + 3
        while not condicion():
            self.assertLess(time.monotonic(), limite, "Audio decoder timed out")
            self.motor.actualizar()
            time.sleep(0.001)

    def iniciar(self, ruta):
        self.motor.pedir(ruta)
        self.esperar(lambda: self.motor.estado.startswith("Crossfade"))

    def avanzar(self, segundos):
        self.tiempo += segundos
        self.motor.actualizar()

    def test_potencia_constante_y_silencio(self):
        self.iniciar(self.a)
        self.avanzar(1.5)
        self.assertEqual(self.motor.actual, self.a)
        self.iniciar(self.b)
        self.assertGreaterEqual(pygame.mixer.get_num_channels(), 2)
        for i in range(1, 6):
            self.motor.pedir(self.b)
            self.avanzar(0.25)
            self.assertEqual(self.motor.actual, self.a)
            self.assertEqual(self.motor.destino, self.b)
            nivel_a = self.motor._principal.get_volume()
            nivel_b = self.motor._libre.get_volume()
            self.assertTrue(self.motor._principal.get_busy())
            self.assertTrue(self.motor._libre.get_busy())
            self.assertAlmostEqual(math.hypot(nivel_a, nivel_b), 0.65, delta=0.012)
            self.assertAlmostEqual(nivel_b, 0.65 * math.sin(i * math.pi / 12), delta=0.01)
        self.avanzar(0.25)
        self.assertEqual(self.motor.actual, self.b)
        self.assertFalse(self.motor._libre.get_busy())
        self.iniciar(None)
        self.avanzar(1.5)
        self.assertIsNone(self.motor.actual)
        self.assertFalse(pygame.mixer.get_busy())

    def test_fallo_conserva_pista_y_no_reintenta(self):
        self.iniciar(self.a)
        self.avanzar(1.5)
        self.b.write_bytes(b"WAV roto")
        original = audio_motor._decodificar
        with patch.object(audio_motor, "_decodificar", wraps=original) as lector:
            self.motor.pedir(self.b)
            self.esperar(lambda: self.motor.error)
            for _ in range(10):
                self.motor.pedir(self.b)
                self.avanzar(1)
            lector.assert_called_once_with(self.b)
        self.assertEqual(self.motor.fallidos, {self.b})
        self.assertEqual(self.motor.actual, self.a)
        self.assertEqual(self.motor.destino, self.a)
        self.assertTrue(self.motor._principal.get_busy())
        self.iniciar(self.c)
        self.assertFalse(self.motor.error)

    def test_cambio_durante_fundido_conserva_ultima_peticion(self):
        self.iniciar(self.a)
        self.avanzar(0.5)
        self.motor.pedir(self.b)
        self.motor.pedir(None)
        self.motor.pedir(self.c)
        self.avanzar(1)
        self.assertEqual(self.motor.actual, self.a)
        self.assertEqual(self.motor.destino, self.c)
        self.esperar(lambda: self.motor.estado.startswith("Crossfade"))
        self.avanzar(1.5)
        self.assertEqual(self.motor.actual, self.c)

    def test_descarta_lectura_obsoleta_y_cierra_dos_veces(self):
        iniciar_lectura = threading.Event()
        continuar = threading.Event()
        original = audio_motor._decodificar

        def lectura_lenta(ruta):
            iniciar_lectura.set()
            continuar.wait(3)
            return original(ruta)

        with patch.object(audio_motor, "_decodificar", lectura_lenta):
            self.motor.pedir(self.a)
            self.motor.actualizar()
            self.assertTrue(iniciar_lectura.wait(2))
            self.motor.pedir(self.b)
            self.motor.actualizar()
            continuar.set()
            self.esperar(lambda: self.motor.estado.startswith("Crossfade"))
        self.avanzar(1.5)
        self.assertEqual(self.motor.actual, self.b)
        self.motor.cerrar()
        self.motor.cerrar()
        self.assertIsNone(pygame.mixer.get_init())
