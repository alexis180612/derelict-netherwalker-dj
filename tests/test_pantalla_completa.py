"""Regression tests for the Derelict HUD and scene links using synthetic images."""
import json
import unittest
from http.client import HTTPConnection
from urllib.parse import urlsplit

import cv2
import numpy as np

from biblioteca import cargar, Seleccion, videos
from servidor_yt import ServidorYT
from vision import Detector


def barras(vida, salto=0, ancho=1280, azul=True, verde=True):
    imagen = np.zeros((832, 1280, 3), dtype=np.uint8)
    fila = 155 + salto
    imagen[fila:fila+4, 102:102 + round(233 * vida / 100)] = (93, 114, 227)
    if azul:
        imagen[fila+10:fila+14, 92:280] = (184, 159, 120)
    if verde:
        imagen[fila+19:fila+24, 82:332] = (111, 150, 127)
    return cv2.resize(imagen, (ancho, round(ancho * 832/1280)))


class InterfazDerelict(unittest.TestCase):
    def setUp(self):
        cfg = cargar()
        cfg["escenas"]["vida_baja"]["muestras"] = [dict(
            modo="vida", ancla="derelict", paso=.00731, zona=[.08, .186, .182, .0048],
            rgb=[227, 114, 93], azul=[120, 159, 184], verde=[127, 150, 111],
            tolerancia=42, cobertura=1, umbral=.76)]
        self.detector = Detector(cfg)

    def test_health_when_framing_changes_or_player_takes_damage(self):
        for ancho in (640, 960, 1280, 1920):
            with self.subTest(ancho=ancho):
                t = ancho / 10
                lleno = self.detector.observar(barras(100, -45, ancho), t)
                self.assertAlmostEqual(lleno.vida, 100, delta=2)
                herido = self.detector.observar(barras(64, 12, ancho), t+.5)
                self.assertEqual(herido.clave, "combate")
                self.assertAlmostEqual(herido.vida, 64, delta=2)
                baja = self.detector.observar(barras(18, -10, ancho), t+1)
                self.assertEqual(baja.clave, "vida_baja")
                self.assertAlmostEqual(baja.vida, 18, delta=2)

    def test_empty_bar_and_missing_references(self):
        for azul, verde in ((False, True), (True, False)):
            self.assertAlmostEqual(self.detector.observar(barras(72, azul=azul, verde=verde), 0).vida,
                                   72, delta=2)
        for cuadro in [barras(0), barras(20, azul=False, verde=False)]:
            lectura = self.detector.observar(cuadro, 1)
            self.assertIsNone(lectura.vida)
            self.assertNotIn(lectura.clave, ("vida_baja", "derrota", "combate", "jefe"))


class Reserva(unittest.TestCase):
    def test_exploration_timer_and_menu_hold(self):
        cfg = cargar()
        cfg["rotacion_exploracion_s"] = 180
        seleccion = Seleccion(cfg, videos(cfg))
        inicio = seleccion.actualizar("exploracion", 1, set())
        self.assertEqual(inicio, seleccion.actualizar("exploracion", 180, set()))
        segunda = seleccion.actualizar("exploracion", 181, set())
        self.assertNotEqual(inicio, segunda)
        mapa = seleccion.actualizar("mapa", 182, set())
        self.assertEqual(mapa, seleccion.actualizar("mapa", 800, set()))
        vuelta = seleccion.actualizar("exploracion", 801, set())
        self.assertEqual(len({inicio, segunda, mapa, vuelta}), 4)
        cfg["rotacion_exploracion_s"] = 0
        self.assertEqual(vuelta, seleccion.actualizar("exploracion", 2000, set()))


class PaginaExterna(unittest.TestCase):
    def setUp(self):
        self.puente = ServidorYT(.65, 1.5, externo=True).__enter__()
        self.addCleanup(self.puente.__exit__, None, None, None)
        self.url = urlsplit(self.puente.url)

    def abrir(self, sufijo="", sitio="same-origin"):
        conexion = HTTPConnection(self.url.netloc, timeout=2)
        self.addCleanup(conexion.close)
        conexion.request("GET", self.url.path + sufijo, headers={"Sec-Fetch-Site": sitio})
        respuesta = conexion.getresponse()
        self.addCleanup(respuesta.close)
        return respuesta

    def test_external_mode_has_no_embedded_player(self):
        pagina = self.abrir().read().decode()
        self.assertIn('<html lang="en">', pagina)
        self.assertIn("Open album on YouTube", pagina)
        self.assertIn("Link sent", pagina)
        self.assertIn("Changes stopped", pagina)
        self.assertIn("press Ctrl+C in the terminal", pagina)
        self.assertIn("enlaces_escena", pagina)
        self.assertNotIn("<iframe", pagina.lower())
        self.assertEqual(self.abrir("reproductor.js").status, 404)
        self.assertEqual(self.abrir("config.json").status, 404)

    def test_shutdown_instructions_follow_launch_mode(self):
        self.puente.cerrar_con_panel = True
        page = self.abrir().read().decode()
        self.assertIn("close this tab and wait 15 seconds", page)
        self.assertNotIn("press Ctrl+C in the terminal", page)

    def test_scene_changes_over_one_connection(self):
        self.assertEqual(self.abrir("eventos/other", "cross-site").status, 403)
        self.puente.publicar("Rocky terrain / ruins", 100, "The Elden Stav", "iLy4j7VR-Zg")
        respuesta = self.abrir("eventos/control1")
        self.assertEqual(respuesta.status, 200)
        self.assertEqual(respuesta.getheader("Content-Type"), "text/event-stream")

        def siguiente():
            for _ in range(10):
                linea = respuesta.readline()
                if linea.startswith(b"data: "):
                    return json.loads(linea[6:])
            self.fail("No update received")

        self.assertEqual(siguiente()["escena"], "Rocky terrain / ruins")
        self.assertEqual(self.abrir("eventos/control2").status, 409)
        self.puente.publicar("Map", 85, "Prologue", "q9AgPiBLF8w")
        mapa = siguiente()
        self.assertEqual((mapa["escena"], mapa["vida"], mapa["video"]), ("Map", 85, "q9AgPiBLF8w"))
        self.assertEqual(set(mapa), {"escena", "vida", "video", "titulo", "volumen", "fundido", "demo"})
