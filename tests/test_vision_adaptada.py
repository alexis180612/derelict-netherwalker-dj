"""In-memory scenes without images from disk or screen capture."""

import unittest

import cv2
import numpy as np

import demo
from biblioteca import cargar
from vision import Detector, aprender, estimar_ambiente, similitud


TODO = [0, 0, 1, 1]


def ajuste():
    cfg = cargar()
    for escena in cfg["escenas"].values():
        escena["muestras"] = []
    cfg.update(estimar_ambiente=True, estimar_jefe=True)
    cfg["estabilidad_s"]["ambiente"] = 2.2
    return cfg


def paisaje(color):
    """Texture with varying light and a central silhouette."""
    luz = np.random.default_rng(11).integers(-16, 17, (180, 320, 1))
    imagen = (np.array(color) + luz).clip(0, 255).astype(np.uint8)
    imagen[90:, 145:175] = 23
    return imagen


class Ambientes(unittest.TestCase):
    def test_siete_ambientes_sin_muestras(self):
        detector = Detector(ajuste())
        bosque = paisaje((65, 140, 45))
        bosque[:, :215] = (68, 92, 120)
        roca = paisaje((92, 96, 95))
        roca[90:] = (35, 29, 15)
        cristales = paisaje((35, 27, 22))
        cristales[50:115, 40:96] = (245, 88, 133)
        fuego = paisaje((32, 25, 31))
        fuego[65:140, 198:263] = (24, 108, 242)
        for clave, img in (("bosque", bosque), ("agua", paisaje((167, 119, 50))),
                           ("nieve", paisaje((222, 220, 205))), ("ruinas", roca),
                           ("cristales", cristales), ("pueblo", fuego),
                           ("oscuridad", paisaje((29, 31, 22)))):
            with self.subTest(clave=clave):
                lectura = detector.observar(img, 0)
                self.assertEqual(lectura.clave, clave, detector.detalle)
                self.assertEqual(estimar_ambiente(img)[0], clave)
                self.assertIn("%", detector.detalle)

    def test_terminal_menu_y_fondo_plano(self):
        terminal = np.full((400, 800, 3), 15, np.uint8)
        for y in range(35, 385, 23):
            cv2.putText(terminal, "Escena     Vida    Cancion    Monitor",
                        (45, y), 0, 0.5, (229, 255, 250), 1)
        detector = Detector(ajuste())
        for img in (terminal, np.zeros_like(terminal), 245 + np.zeros_like(terminal),
                    demo.cuadro(5)):
            self.assertEqual(detector.observar(img, 0).clave, "exploracion")
            self.assertTrue(detector.detalle)

    def test_cambios_de_brillo_y_respaldo_automatico(self):
        verde = np.full((150, 240, 3), (34, 127, 42), np.uint8)
        cfg = ajuste()
        muestra = aprender(verde, TODO, "ambiente")
        cfg["escenas"]["bosque"]["muestras"] = [muestra]
        detector = Detector(cfg)
        verde[:, :, 1] += 1
        self.assertGreaterEqual(similitud(verde, muestra), muestra["umbral"])
        self.assertEqual(detector.observar(verde, 0).origen, "Palette")
        otro = paisaje((29, 220, 77))
        self.assertLess(similitud(otro, muestra), muestra["umbral"])
        lectura = detector.observar(otro, 1)
        self.assertEqual((lectura.clave, lectura.origen), ("bosque", "Estimated color"))
        cfg["estimar_ambiente"] = False
        self.assertEqual(detector.observar(otro, 2).clave, "exploracion")
        self.assertEqual(detector.observar(verde, 3).clave, "bosque")

    def test_mayoria_sin_exigir_cuadros_consecutivos(self):
        detector = Detector(ajuste())
        verde = demo.cuadro(0)
        corte = np.zeros_like(verde)
        for i in range(30):
            lectura = detector.procesar(verde if i % 6 else corte, i / 6)
            if i >= 18:
                self.assertEqual(lectura.clave, "bosque")
        for i in range(30, 48):
            lectura = detector.procesar(corte, i / 6)
        self.assertEqual(lectura.clave, "exploracion")


class Interfaz(unittest.TestCase):
    def test_titulo_desplazado_y_con_cambio_de_brillo(self):
        img = np.zeros((24, 72, 3), np.uint8)
        cv2.putText(img, "MAPA", (5, 18), cv2.FONT_HERSHEY_PLAIN, 1.3, (220, 220, 220), 1)
        muestra = aprender(img, TODO, "interfaz")
        for dx, dy in ((2, 0), (4, -2), (-2, 2)):
            actual = np.roll(img, (dy, dx), axis=(0, 1)) + 20
            self.assertGreaterEqual(similitud(actual, muestra), muestra["umbral"])
        self.assertLess(similitud(np.zeros_like(img), muestra), muestra["umbral"])

    def test_jefe_geometrico_no_infiere_vida(self):
        cfg = ajuste()
        detector = Detector(cfg)
        for y in (38, 328):
            escena = demo.cuadro(0)
            escena[y:y+8, 208:592] = (20, 35, 184)
            lectura = detector.observar(escena, 0)
            self.assertEqual(lectura.clave, "jefe")
            self.assertIsNone(lectura.vida)
        cfg["estimar_jefe"] = False
        self.assertEqual(detector.observar(escena, 1).clave, "bosque")

    def test_barras_laterales_de_progreso_y_personales_no_son_jefes(self):
        cfg = ajuste()
        detector = Detector(cfg)
        for y, x, w in ((45, 32, 250), (390, 0, 630), (224, 200, 400), (35, 100, 90)):
            escena = demo.cuadro(0)
            escena[y:y+8, x:x+w] = (20, 35, 184)
            self.assertNotEqual(detector.observar(escena, 0).clave, "jefe")
        escena = demo.cuadro(0)
        escena[320:328, 200:600] = (20, 35, 184)
        barra = aprender(escena, [0.25, 0.8, 0.5, 0.02], "vida")
        cfg["escenas"]["vida_baja"]["muestras"] = [barra]
        lectura = detector.observar(escena, 0)
        self.assertEqual((lectura.clave, lectura.vida), ("bosque", 100))
