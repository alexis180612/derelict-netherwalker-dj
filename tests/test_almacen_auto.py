"""Use temporary folders without accessing the screen or personal dataset."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import almacen_auto as almacen


class Almacen(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raiz = Path(tmp.name) / "session with accents á"
        self.img = np.random.default_rng(81).integers(12, 220, (480, 960, 3), dtype=np.uint8)

    def simular_fotos(self, cantidad):
        anteriores = self.raiz / "mapa" / "manual"
        anteriores.mkdir(parents=True)
        for i in range(cantidad):
            (anteriores / f"{i:02d}.PNG").write_bytes(b"original")
        return anteriores

    def test_escenas_independientes_y_duplicados_entre_sesiones(self):
        primera = almacen.guardar(self.raiz, "mapa", self.img, "a")
        self.assertEqual(primera.parent, self.raiz / "mapa" / "auto-a")
        jpg = cv2.imdecode(np.fromfile(primera, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(jpg.shape, (320, 640, 3))
        self.assertIsNone(almacen.guardar(self.raiz, "mapa", self.img, "b"))
        self.assertIsNone(almacen.guardar(self.raiz, "mapa", self.img + 1, "b"))
        self.assertFalse((self.raiz / "mapa" / "auto-b").exists())
        distinta = self.img.copy()
        distinta[:200] = (10, 185, 90)
        segunda = almacen.guardar(self.raiz, "mapa", distinta, "a")
        self.assertIsNotNone(segunda)
        self.assertNotEqual(primera, segunda)
        duda = almacen.guardar(self.raiz, "_dudas", self.img, "a")
        self.assertEqual(duda.parent, self.raiz / "_dudas" / "auto-a")
        self.assertEqual(almacen.disponibles(self.raiz, "mapa"), 38)
        self.assertEqual(almacen.disponibles(self.raiz, "_dudas"), 39)

    def test_rechaza_duplicado_manual_sin_crear_archivos(self):
        carpeta = self.raiz / "mapa" / "personal"
        carpeta.mkdir(parents=True)
        (carpeta / "sample.jpg").write_bytes(cv2.imencode(".jpg", self.img)[1].tobytes())
        antes = set(self.raiz.rglob("*"))
        self.assertIsNone(almacen.guardar(self.raiz, "mapa", self.img, "b"))
        self.assertEqual(antes, set(self.raiz.rglob("*")))

    def test_limite_y_concurrencia(self):
        originales = self.simular_fotos(39)

        def publicar(i):
            return almacen.guardar(self.raiz, "mapa", self.img + 3*i, str(i))

        with ThreadPoolExecutor(max_workers=4) as pool:
            nuevos = list(pool.map(publicar, range(6)))
        self.assertEqual(sum(p is not None for p in nuevos), 1)
        self.assertEqual(almacen.disponibles(self.raiz, "mapa"), 0)
        self.assertIsNone(publicar(0))
        self.assertEqual(len(list(originales.glob("*.PNG"))), 39)
        self.assertTrue(all(p.read_bytes() == b"original" for p in originales.iterdir()))

    def test_preexistentes_que_superan_el_limite(self):
        carpeta = self.simular_fotos(46)
        self.assertEqual(almacen.disponibles(self.raiz, "mapa"), 0)
        self.assertIsNone(almacen.guardar(self.raiz, "mapa", self.img, "c"))
        self.assertEqual(len(list(carpeta.iterdir())), 46)

    def test_error_de_disco_y_nombre_invalido(self):
        with self.assertRaises(ValueError):
            almacen.guardar(self.raiz, "../data", self.img, "a")
        with self.assertRaises(ValueError):
            almacen.guardar(self.raiz, "mapa", self.img, "/b")
        with patch.object(Path, "write_bytes", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                almacen.guardar(self.raiz, "mapa", self.img, "a")
        self.assertFalse(list(self.raiz.rglob("*.tmp")))
        self.assertFalse(list(self.raiz.rglob("*.jpg")))
