"""Synthetic tests of the game HUD checks before saving screenshots."""
import unittest

import cv2
import numpy as np

from presencia import en_juego


def inventario(cantidad=4, linea=True, relleno=False):
    fondo = np.full((720, 1280, 3), 24, dtype=np.uint8)
    oro = (93, 212, 254)
    if linea:
        cv2.line(fondo, (524, 643), (754, 643), oro, 2)
    for i in range(cantidad):
        x = 486 + i*60
        cv2.rectangle(fondo, (x, 659), (x+51, 709), oro, -1 if relleno else 2)
    return fondo


class Presencia(unittest.TestCase):
    def setUp(self):
        ancla = dict(ancla="derelict", paso=.00731, zona=[.08, .186, .182, .0048],
                     rgb=[227, 114, 93], azul=[120, 159, 184], verde=[127, 150, 111],
                     tolerancia=42)
        self.cfg = {"escenas": {"vida_baja": {"muestras": [ancla]}}}

    def test_barras_escalonadas_incluso_con_indicador_desactivado(self):
        self.cfg["mostrar_vida"] = False
        img = np.full((832, 1280, 3), 33, dtype=np.uint8)
        img[155:159, 102:335] = (93, 114, 227)
        self.assertFalse(en_juego(img, self.cfg, vida=100))
        img[165:169, 92:280] = (184, 159, 120)
        img[174:179, 82:332] = (111, 150, 127)
        self.assertTrue(en_juego(img, self.cfg))
        self.assertTrue(en_juego(cv2.resize(img, (640, 416)), self.cfg))

    def test_ranuras_con_linea_sin_barra_de_vida(self):
        self.assertTrue(en_juego(inventario(), {}))
        for img in (inventario(2), inventario(linea=False), inventario(relleno=True)):
            self.assertFalse(en_juego(img, self.cfg))

    def test_sin_interfaz_no_basta_la_prediccion_previa(self):
        terminal = np.full((720, 1280, 3), 26, np.uint8)
        for y in range(60, 705, 24):
            cv2.putText(terminal, "Derelict DJ   Vida 100 %   Zona rocosa   YouTube",
                        (40, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (220, 210, 210))
        cv2.line(terminal, (40, 692), (904, 692), (0, 0, 255), 5)
        for img in (None, terminal, np.zeros_like(terminal),
                    np.full_like(terminal, 255), terminal[:, :, 0]):
            self.assertFalse(en_juego(img, self.cfg, vida=76))
