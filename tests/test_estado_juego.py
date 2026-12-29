"""Test synthetic HUD alerts without personal screenshots or screen access."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import estado_juego as hud


def ejemplo(muestra, x=320):
    imagen = np.full((416, 640, 3), 60, np.uint8)
    mitad = muestra.shape[1] // 2
    imagen[62:83, x-mitad:x+mitad] = np.clip(60 + muestra*35, 0, 255).astype(np.uint8)[:, :, None]
    return imagen


class EstadoJuego(unittest.TestCase):
    def test_avisos_centrados(self):
        for etiqueta, plantilla in zip(("combate", "segura"), hud._plantillas()):
            for ancho in (640, 960, 1280, 1920):
                with self.subTest(etiqueta=etiqueta, ancho=ancho):
                    cuadro = cv2.resize(ejemplo(plantilla), (ancho, round(ancho*.65)))
                    self.assertEqual(hud.estado_juego(cuadro), etiqueta)

    def test_rechaza_avisos_descentrados(self):
        for plantilla in hud._plantillas():
            self.assertIsNone(hud.estado_juego(ejemplo(plantilla, 337)))

    def test_imagenes_invalidas_y_sin_aviso(self):
        azar = np.random.default_rng(416)
        for imagen in (None, np.zeros((416, 640), np.uint8),
                       np.zeros((416, 640, 3), np.uint8),
                       azar.integers(0, 256, (832, 1280, 3), np.uint8)):
            self.assertIsNone(hud.estado_juego(imagen))

    def test_sin_plantillas_no_interrumpe(self):
        with patch.object(hud, "_plantillas", return_value=None):
            self.assertIsNone(hud.estado_juego(np.zeros((416, 640, 3), np.uint8)))
