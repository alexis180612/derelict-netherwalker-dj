"""Tests without desktop, music or game access."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import biblioteca
import captura
from vision import Detector, aprender, medir_vida, recorte, similitud


PANTALLA = [0, 0, 1, 1]
BARRA = [0.05, 0.8, 0.5, 0.05]


def fotograma(vida=0):
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    # A 100-pixel bar supports exact health values.
    img[80:85, 10:10 + vida] = (32, 45, 210)
    return img


def configuracion():
    cfg = biblioteca.cargar()
    for escena in cfg["escenas"].values():
        escena["muestras"] = []
    cfg.update(estimar_ambiente=False, vida_baja_pct=25, recuperacion_pct=35,
               combate_por_dano_s=6)
    return cfg


class Vision(unittest.TestCase):
    def setUp(self):
        self.cfg = configuracion()
        self.escenas = self.cfg["escenas"]
        self.barra = aprender(fotograma(100), BARRA, "vida")
        self.escenas["vida_baja"]["muestras"] = [self.barra]

    def test_barra_entre_resoluciones_y_sin_hud(self):
        self.assertEqual(self.barra["rgb"], [210, 45, 32])
        for hp in (3, 25, 50, 100):
            with self.subTest(hp=hp):
                grande = cv2.resize(fotograma(hp), (600, 300), interpolation=cv2.INTER_NEAREST)
                self.assertEqual(medir_vida(grande, self.barra), hp)
        self.assertIsNone(medir_vida(fotograma(), self.barra))
        parcial = fotograma(60)
        parcial[80:85, 10:45] = 0
        self.assertIsNone(medir_vida(parcial, self.barra))

    def test_dano_vida_baja_recuperacion_y_fin_de_combate(self):
        detector = Detector(self.cfg)
        casos = [
            (0, 100, "exploracion"), (0.5, 90, "combate"),
            (1, 25, "vida_baja"), (1.5, 34, "vida_baja"),
            (2, 35, "combate"), (7.1, 35, "exploracion"),
        ]
        for segundo, hp, clave in casos:
            with self.subTest(t=segundo):
                lectura = detector.observar(fotograma(hp), segundo)
                self.assertEqual((lectura.clave, lectura.vida), (clave, hp))

    def test_sin_barra_no_hay_derrota_ni_dano_ficticio(self):
        detector = Detector(self.cfg)
        detector.observar(fotograma(100), 0)
        oculta = detector.observar(fotograma(), 2)
        self.assertIsNone(oculta.vida)
        self.assertEqual(oculta.clave, "exploracion")
        self.assertEqual(detector.observar(fotograma(55), 2.1).clave, "exploracion")

    def test_prioridades_de_interfaz_y_color(self):
        escena = fotograma(20)
        zona_jefe = [0.25, 0, 0.5, 0.1]
        zona_mapa = [0, 0.2, 0.25, 0.2]
        recorte(escena, zona_jefe)[:] = (16, 60, 202)
        recorte(escena, zona_mapa)[:, :20] = 255
        self.escenas["mapa"]["muestras"] = [aprender(escena, zona_mapa, "interfaz")]
        self.escenas["jefe"]["muestras"] = [aprender(escena, zona_jefe, "color")]
        detector = Detector(self.cfg)
        self.assertEqual(detector.observar(escena, 0).clave, "mapa")
        recorte(escena, zona_mapa)[:] = 0
        self.assertEqual(detector.observar(escena, 1).clave, "vida_baja")
        recorte(escena, BARRA)[:] = recorte(fotograma(100), BARRA)
        self.assertEqual(detector.observar(escena, 2).clave, "jefe")

    def test_estabilidad_descarta_destellos_y_respeta_salida(self):
        self.cfg["estabilidad_s"].update(interfaz=0.3, salida=1.25)
        claro = fotograma() + 210
        oscuro = fotograma()
        self.escenas["jefe"]["muestras"] = [aprender(claro, PANTALLA, "color")]
        detector = Detector(self.cfg)
        self.assertEqual(detector.procesar(oscuro, 0).clave, "exploracion")
        self.assertEqual(detector.procesar(claro, 0.1).pendiente, "jefe")
        self.assertFalse(detector.procesar(oscuro, 0.2).pendiente)
        self.assertEqual(detector.procesar(claro, 1).clave, "exploracion")
        self.assertEqual(detector.procesar(claro, 1.4).clave, "jefe")
        self.assertEqual(detector.procesar(oscuro, 2).pendiente, "exploracion")
        self.assertEqual(detector.procesar(oscuro, 3).clave, "jefe")
        self.assertEqual(detector.procesar(oscuro, 3.3).clave, "exploracion")

    def test_ambiente_aprendido_admite_encuadre_distinto(self):
        cristales = fotograma()
        cristales[:, :100] = (220, 110, 20)
        muestra = aprender(cristales, PANTALLA, "ambiente")
        self.escenas["cristales"]["muestras"] = [muestra]
        otro = np.fliplr(cristales)
        self.assertAlmostEqual(similitud(otro, muestra), 1, places=5)
        self.assertEqual(Detector(self.cfg).observar(otro, 0).clave, "cristales")
        self.assertLess(similitud(fotograma(), muestra), muestra["umbral"])

    def test_estimacion_de_biomas_y_fondo_plano(self):
        self.cfg["estimar_ambiente"] = True
        detector = Detector(self.cfg)
        self.assertEqual(detector.observar(fotograma(), 0).clave, "exploracion")
        for clave, bgr in [("bosque", (24, 140, 42)), ("agua", (200, 130, 20)),
                           ("nieve", (240, 240, 240)), ("oscuridad", (10, 10, 10))]:
            with self.subTest(clave=clave):
                img = fotograma()
                img[:] = bgr
                img[:, 90:110] = 90
                self.assertEqual(detector.observar(img, 1).clave, clave)

    def test_descarta_muestras_inutiles(self):
        for modo, zona in [("vida", PANTALLA), ("interfaz", PANTALLA),
                           ("color", [0, 0, 0.01, 0.01]), ("otro", PANTALLA)]:
            with self.subTest(modo=modo), self.assertRaises(ValueError):
                aprender(fotograma(), zona, modo)


class Captura(unittest.TestCase):
    @patch("captura.mss.MSS")
    def test_monitor_secundario_recorte_bgra_y_reduccion(self, mss):
        sct = mss.return_value.__enter__.return_value
        izq = dict(left=-1200, top=100, width=1200, height=800)
        sct.monitors = [{}, dict(left=0, top=0, width=1920, height=1080), izq]
        sct.grab.return_value = np.full((400, 600, 4), (9, 22, 118, 255), dtype=np.uint8)
        cfg = dict(monitor=2, ventana=[0.25, 0.25, 0.5, 0.5], ancho_maximo=480)
        self.assertEqual(captura.pantallas(), sct.monitors[1:])
        img = captura.tomar(cfg, espera=0)
        sct.grab.assert_called_once_with(dict(left=-900, top=300, width=600, height=400))
        self.assertEqual(img.shape, (320, 480, 3))
        self.assertEqual(img[0, 0].tolist(), [9, 22, 118])
        with self.assertRaises(ValueError):
            captura.area_monitor([izq], 2, PANTALLA)

    def test_leer_archivo_con_acentos_y_descartar_datos_invalidos(self):
        cfg = dict(ventana=BARRA, ancho_maximo=480)
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "mi región.png"
            img = fotograma(100)
            ruta.write_bytes(cv2.imencode(".png", img)[1].tobytes())
            np.testing.assert_array_equal(captura.leer_imagen(ruta, cfg), recorte(img, BARRA))
            np.testing.assert_array_equal(captura.leer_imagen(ruta, cfg, completa=True), img)
            for datos in (b"", b"no es una imagen"):
                ruta.write_bytes(datos)
                with self.assertRaises(ValueError):
                    captura.leer_imagen(ruta, cfg)


class Biblioteca(unittest.TestCase):
    def test_rechaza_muestras_incompatibles_con_vida(self):
        for clave, modo in [("vida_baja", "ambiente"), ("jefe", "vida")]:
            cfg = configuracion()
            cfg["escenas"][clave]["muestras"] = [aprender(fotograma(100), BARRA, modo)]
            with self.subTest(clave=clave), self.assertRaises(ValueError):
                biblioteca.validar(cfg)

    def test_guardar_leer_y_conservar_ultimo_json_valido(self):
        cfg = configuracion()
        cfg["escenas"]["vida_baja"]["muestras"] = [aprender(fotograma(100), BARRA, "vida")]
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "config.json"
            biblioteca.guardar(cfg, ruta)
            self.assertEqual(biblioteca.cargar(ruta), cfg)
            original = ruta.read_bytes()
            for campo, valor in [("monitor", True), ("volumen", float("nan")),
                                 ("ventana", [0.8, 0, 0.5, 1]), ("recuperacion_pct", 25),
                                 ("crossfade_s", 0), ("fps", -1)]:
                with self.subTest(campo=campo), self.assertRaises(ValueError):
                    biblioteca.guardar({**cfg, campo: valor}, ruta)
                self.assertEqual(ruta.read_bytes(), original)
            ruta.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "config.json"):
                biblioteca.cargar(ruta)

    def test_inventario_titulos_parecidos_asociacion_y_alternativas(self):
        cfg = configuracion()
        cfg["archivos"] = {"Prologue": "disco/intro.ogg"}
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "disco").mkdir()
            corta = base / "01 The Elden Stav.MP3"
            larga = base / "02 Netherwalker - Crusades_of_the_Elden_Stav.flac"
            intro, otro = base / "disco/intro.ogg", base / "sin identificar.wav"
            for ruta in (corta, larga, intro, otro, base / "texto.txt"):
                ruta.touch()
            pistas, sin_asignar = biblioteca.inventario(cfg, base)
            self.assertEqual(pistas, {"The Elden Stav": corta, "Crusades of the Elden Stav": larga,
                                      "Prologue": intro})
            self.assertEqual(sin_asignar, [otro])
            self.assertEqual(biblioteca.elegir(cfg, "mapa", pistas, set()), ("Prologue", intro))
            self.assertEqual(biblioteca.elegir(cfg, "mapa", pistas, {intro})[1], corta)
            self.assertIsNone(biblioteca.elegir(cfg, "mapa", pistas, set(pistas.values()))[1])
