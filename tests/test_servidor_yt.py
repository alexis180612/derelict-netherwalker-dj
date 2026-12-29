"""Loopback tests without a browser or YouTube connection."""
import json
import tempfile
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import servidor_yt
from servidor_yt import ServidorYT


class PruebaServidor(unittest.TestCase):
    def setUp(self):
        servidor = ServidorYT(0.65, 1.5, demo=True)
        self.puente = servidor.__enter__()
        self.addCleanup(servidor.__exit__, None, None, None)
        url = urlsplit(servidor.url)
        self.host = url.netloc
        self.assertEqual(url.hostname, "localhost")
        self.ruta = url.path
        self.dato = dict(actual="A_23-567890", estado="Playing", aviso="", cliente="one")

    def consultar(self, ruta=None, metodo="POST", cuerpo=None, **cabeceras):
        conexion = HTTPConnection(self.host, timeout=2)
        try:
            if metodo == "POST":
                cabeceras.setdefault("Origin", "http://" + self.host)
                cabeceras.setdefault("Content-Type", "application/json")
                if cuerpo is None:
                    cuerpo = json.dumps(self.dato)
            conexion.request(metodo, ruta or self.ruta + "estado", cuerpo, cabeceras)
            respuesta = conexion.getresponse()
            return respuesta.status, respuesta.read(), respuesta.headers
        finally:
            conexion.close()

    def test_publish_and_receive(self):
        self.assertEqual(self.puente.informe[0], "")
        self.puente.publicar("Wasteland", 87, "Track", "Nw0_1234567")
        codigo, cuerpo, cabeceras = self.consultar()
        self.assertEqual(codigo, 200)
        self.assertEqual(json.loads(cuerpo), dict(escena="Wasteland", vida=87, titulo="Track",
                         video="Nw0_1234567", volumen=0.65, fundido=1.5, demo=True))
        self.assertEqual(self.puente.informe, ("A_23-567890", "Playing", ""))
        self.assertNotIn("Access-Control-Allow-Origin", cabeceras)
        self.assertEqual(cabeceras["Cache-Control"], "no-store")

    def test_single_tab_and_expiration(self):
        with patch.object(servidor_yt, "monotonic", return_value=0) as reloj:
            self.assertEqual(self.consultar()[0], 200)
            self.dato.update(cliente="other", actual="", estado="Loading")
            reloj.return_value = 2.99
            self.assertEqual(self.consultar()[0], 409)
            self.assertEqual(self.puente.informe[0], "A_23-567890")
            reloj.return_value = 3
            self.assertEqual(self.puente.informe[0], "")
            self.assertTrue(self.puente.informe[2])
            self.assertEqual(self.consultar()[0], 200)
            self.assertEqual(self.puente.informe[1], "Loading")

    def test_shutdown_allows_time_to_reload(self):
        with patch.object(servidor_yt, "monotonic", return_value=179) as reloj:
            self.assertFalse(self.puente.panel_cerrado(0))
            reloj.return_value = 180
            self.assertTrue(self.puente.panel_cerrado(0))
            self.puente._pulso("panel")
            reloj.return_value = 194
            self.assertFalse(self.puente.panel_cerrado(0))
            self.puente._pulso("panel")
            reloj.return_value = 209
            self.assertTrue(self.puente.panel_cerrado(0))

    def test_rejects_external_or_invalid_requests(self):
        self.assertEqual(self.consultar(Host="external.invalid")[0], 403)
        self.assertEqual(self.consultar(Origin="null")[0], 403)
        self.assertEqual(self.consultar("/estado")[0], 404)
        self.assertEqual(self.consultar(cuerpo="x" * 2049)[0], 413)
        self.assertEqual(self.consultar(cuerpo=b"\xff")[0], 400)
        self.dato.update(aviso="\x1b[31m")
        self.assertEqual(self.consultar()[0], 400)
        self.assertEqual(self.puente.informe[0], "")

    def test_english_player_and_initial_status(self):
        self.assertEqual(self.puente.informe[1], "Disconnected")
        status, body, _ = self.consultar(self.ruta, "GET")
        self.assertEqual(status, 200)
        self.assertIn(b'<html lang="en">', body)
        self.assertIn(b"Enable YouTube", body)
        self.assertEqual(json.loads(self.consultar()[1])["escena"], "Waiting")

    def test_only_serves_player_assets(self):
        with tempfile.TemporaryDirectory() as dir_tmp, patch.object(servidor_yt, "BASE", Path(dir_tmp)):
            for nombre, ruta in [("reproductor.html", ""), ("reproductor.js", "reproductor.js")]:
                (Path(dir_tmp) / nombre).write_bytes(b"test")
                codigo, cuerpo, cabeceras = self.consultar(self.ruta + ruta, "GET")
                self.assertEqual((codigo, cuerpo), (200, b"test"))
                self.assertEqual(cabeceras["Referrer-Policy"], "strict-origin-when-cross-origin")
            self.assertEqual(self.consultar(self.ruta, "GET", Host="localhost")[0], 403)
            self.assertEqual(self.consultar(self.ruta + "config.json", "GET")[0], 404)
            self.assertEqual(self.consultar("/", "GET")[0], 404)
