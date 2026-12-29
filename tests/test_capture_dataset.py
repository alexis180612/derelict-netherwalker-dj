"""Synthetic capture tests without accessing the screen or global keyboard."""
import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import capture_dataset as cd


class CapturaDataset(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raiz = Path(tmp.name) / "dataset"
        self.cfg = cd.cargar()
        self.cfg.update(monitor=1, ventana=[.1, .2, .8, .6], ancho_maximo=1280)
        self.salida = io.StringIO()
        for parche in (patch.object(cd, "DATASET", self.raiz), patch.object(cd, "cargar", return_value=self.cfg),
                       redirect_stdout(self.salida), redirect_stderr(self.salida)):
            parche.__enter__()
            self.addCleanup(parche.__exit__, None, None, None)
        parche = patch("capture_dataset.mss.MSS")
        self.mss = parche.start()
        self.addCleanup(parche.stop)
        self.sct = self.mss.return_value.__enter__.return_value
        self.sct.monitors = [{}, dict(left=20, top=30, width=1000, height=600)]
        self.frame = np.full((360, 800, 4), (50, 100, 150, 255), np.uint8)
        self.sct.grab.return_value = self.frame

    def test_lista_sin_captura(self):
        self.assertEqual(cd.main(["--list"]), 0)
        self.assertEqual(len(cd.mapa(self.cfg)), 18)
        for clave, escena in self.cfg["escenas"].items():
            self.assertIn(cd.scene_id(escena), self.salida.getvalue())
            self.assertIn(escena["canciones"][0], self.salida.getvalue())
        self.mss.assert_not_called()
        self.assertFalse(self.raiz.exists())

    def test_english_scene_aliases_preserve_folder_names(self):
        for scene_id, key in (("forest", "bosque"), ("low-health", "vida_baja"), ("map", "mapa")):
            with self.subTest(scene_id=scene_id), patch.object(cd, "captura_global") as hotkeys:
                self.assertEqual(cd.main(["--scene=" + scene_id, "--global"]), 0)
                self.assertEqual(hotkeys.call_args.args[1], key)
        self.mss.assert_not_called()

    def test_una_tecla_por_rafaga_y_recorte_del_monitor(self):
        with patch.object(cd, "tecla_terminal", side_effect=["?", "B", "b", "Z"]):
            self.assertEqual(cd.main(["--espera", "0", "--intervalo", "0"]), 0)
        self.assertEqual(self.sct.grab.call_count, 30)
        self.sct.grab.assert_called_with(dict(left=120, top=150, width=800, height=360))
        carpetas = list((self.raiz / "jefe").iterdir())
        self.assertEqual(len(carpetas), 2)
        for lote in carpetas:
            self.assertEqual(sorted(f.name for f in lote.iterdir()), [f"{i:02d}.jpg" for i in range(15)])
            jpg = np.frombuffer((lote / "14.jpg").read_bytes(), dtype=np.uint8)
            self.assertEqual(cv2.imdecode(jpg, cv2.IMREAD_COLOR).shape, (288, 640, 3))

    def test_sin_accion_o_clave_invalida_no_se_guarda(self):
        with patch.object(cd, "tecla_terminal", side_effect=["a", "\x1b"]):
            self.assertEqual(cd.main(["--escena", "bosque"]), 0)
        self.assertEqual(cd.main(["--escena", "../otra"]), 1)
        self.mss.assert_not_called()
        self.assertFalse(self.raiz.exists())

    def test_tope_manual_incluye_las_automaticas(self):
        carpeta = self.raiz / "mapa" / "auto-a"
        carpeta.mkdir(parents=True)
        for i in range(25):
            (carpeta / f"{i}.jpg").write_bytes(b"original")
        self.assertIsNotNone(cd.capturar_rafaga(self.cfg, "mapa", intervalo=0))
        self.assertIsNone(cd.capturar_rafaga(self.cfg, "mapa", intervalo=0))
        self.assertEqual(self.sct.grab.call_count, 15)
        self.assertEqual(len(list(self.raiz.rglob("*.jpg"))), 40)
        self.assertIn("Not enough room", self.salida.getvalue())

    def test_rafaga_no_publica_si_se_llena_durante_captura(self):
        with patch.object(cd, "disponibles", side_effect=[15, 14]):
            self.assertIsNone(cd.capturar_rafaga(self.cfg, "mapa", intervalo=0))
        self.assertEqual(self.sct.grab.call_count, 15)
        self.assertFalse(list(self.raiz.rglob("*.jpg")))

    def test_cancelacion_o_error_no_publican_imagenes_sueltas(self):
        fin = Event()

        def cancelar(_):
            fin.set()
            return self.frame

        self.sct.grab.side_effect = cancelar
        self.assertIsNone(cd.capturar_rafaga(self.cfg, "mapa", intervalo=0, fin=fin))
        self.sct.grab.side_effect = [self.frame, np.zeros_like(self.frame)]
        with self.assertRaisesRegex(ValueError, "Black screen"):
            cd.capturar_rafaga(self.cfg, "mapa", intervalo=0)
        self.sct.grab.side_effect = None
        with patch.object(Path, "write_bytes", side_effect=[42, OSError("disk full")]):
            with self.assertRaisesRegex(OSError, "disk full"):
                cd.capturar_rafaga(self.cfg, "mapa", intervalo=0)
        self.assertFalse(list(self.raiz.rglob("*.jpg")))
        self.assertFalse(list(self.raiz.glob(".*")))

    def test_atajos_globales_con_escena_fija_y_lista_completa(self):
        teclas = cd.mapa(self.cfg)
        for escena, captura, salida, esperado in [
            ("nieve", "<f8>", "<f9>", "nieve"),
            (None, "<ctrl>+<shift>+c", "<ctrl>+<shift>+z", "mapa"),
        ]:
            teclado = MagicMock()
            teclado.GlobalHotKeys.IS_TRUSTED = False
            acciones = {}
            contador = []

            def registrar(atajos):
                acciones.update(atajos)
                acciones[captura]()
                return MagicMock()

            def tomar(clave, fin):
                contador.append(clave)
                acciones[salida]()
                self.assertTrue(fin.is_set())

            teclado.GlobalHotKeys.side_effect = registrar
            with patch.dict(sys.modules, {"pynput.keyboard": teclado}):
                cd.captura_global(teclas, escena, tomar)
            self.assertEqual(contador, [esperado])
            self.assertEqual(len(acciones), 2 if escena else 19)
        self.mss.assert_not_called()

    def test_falta_permiso_de_atajos(self):
        teclado = MagicMock()
        teclado.GlobalHotKeys.return_value.__enter__.return_value.IS_TRUSTED = False
        with patch.dict(sys.modules, {"pynput.keyboard": teclado}):
            self.assertEqual(cd.main(["--globales"]), 1)
        self.assertIn("Global shortcuts require permission", self.salida.getvalue())
        self.mss.assert_not_called()
