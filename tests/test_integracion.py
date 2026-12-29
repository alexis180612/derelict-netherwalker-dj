"""End-to-end tests without windows or screen capture."""
from __future__ import annotations

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import cv2

import app
import calibrador
import demo
from biblioteca import cargar, elegir, guardar, inventario, validar
from panel import Panel
from vision import Detector, Lectura

pg = calibrador.pg


class Integracion(unittest.TestCase):
    def test_demo_clasifica_y_no_persiste(self):
        cfg = cargar()
        original = cfg["escenas"]["vida_baja"]["muestras"].copy()
        local = demo.ajustes(cfg)
        validar(local)
        detector = Detector(local)
        escenas = []
        for i in range(100):
            t = i / 5
            r = detector.procesar(demo.cuadro(t), t)
            if not escenas or r.clave != escenas[-1]:
                escenas.append(r.clave)
        self.assertEqual(escenas, list(demo.PASOS))
        self.assertEqual(cfg["escenas"]["vida_baja"]["muestras"], original)
        with patch("app.mss.MSS", side_effect=AssertionError("Unexpected capture in demo")):
            with redirect_stdout(io.StringIO()) as salida:
                app.main(["--demo", "--sin-audio", "--duracion", "0.25"])
        self.assertIn("Forest", salida.getvalue())

    def test_catalogo_completo_y_seleccion(self):
        cfg = cargar()
        with tempfile.TemporaryDirectory() as tmp:
            for i, titulo in enumerate(cfg["catalogo"]):
                (Path(tmp) / f"{i+1:02d} - Netherwalker - {titulo}.mp3").touch()
            pistas, otros = inventario(cfg, Path(tmp))
            self.assertFalse(otros)
            self.assertEqual(set(pistas), set(cfg["catalogo"]))
            elegidos = {elegir(cfg, k, pistas, set())[0] for k in cfg["escenas"]}
            self.assertEqual(elegidos, set(cfg["album"]["durations_s"]))

    def test_arrastrar_guardar_y_medir_vida(self):
        with patch.dict(os.environ, SDL_VIDEODRIVER="dummy"), tempfile.TemporaryDirectory() as tmp:
            pg.display.init()
            pg.font.init()
            self.addCleanup(pg.display.quit)
            self.addCleanup(pg.font.quit)
            cfg = cargar()
            ruta = Path(tmp) / "config.json"
            ui = calibrador.Calibrador(cfg, "vida_baja", demo.cuadro(0))
            ui.pintar((0, 0))
            r = ui.marco
            x, y = r.x + round(0.05*r.w), r.y + round(0.90*r.h)
            fin = (r.x + round(0.30*r.w), r.y + round(0.925*r.h))
            ui.evento(pg.event.Event(pg.MOUSEBUTTONDOWN, pos=(x, y), button=1), 1)
            ui.evento(pg.event.Event(pg.MOUSEMOTION, pos=fin), 1)
            ui.pintar(fin)
            ui.evento(pg.event.Event(pg.MOUSEBUTTONUP, pos=fin, button=1), 1)
            self.assertEqual(ui.muestra["modo"], "vida")
            with patch("calibrador.guardar", side_effect=lambda c: guardar(c, ruta)):
                ui.evento(pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN), 1)
            self.assertTrue(ui.exito)
            cfg = cargar(ruta)
            self.assertEqual(Detector(cfg).observar(demo.cuadro(13), 1).vida, 20)
            ui.ejecutar("lista")
            ui.pintar((0, 0))
            self.assertIn("escena.vida_baja", ui.botones)
            self.assertNotIn("escena.mapa", ui.botones)

    def test_english_options_preserve_legacy_commands(self):
        for command in (
            ["--play", "--no-browser", "--close-with-panel", "--duration=3", "--no-learning"],
            ["--pantalla-completa", "--sin-navegador", "--cerrar-con-panel", "--duracion=3", "--sin-aprendizaje"],
        ):
            with self.subTest(command=command), patch("app.reproducir") as start:
                app.main(command)
                config, demo_mode, silent, duration = start.call_args.args
                self.assertFalse(config["autoaprendizaje"])
                self.assertEqual((demo_mode, silent, duration), (False, False, 3))
                self.assertEqual(start.call_args.kwargs, dict(externo=True, abrir=False, cerrar_con_panel=True))
        for command in (["--calibrate", "window"], ["--calibrar=ventana"]):
            with self.subTest(command=command), patch("calibrador.calibrar") as calibrate:
                app.main(command)
                self.assertEqual(calibrate.call_args.args[1], "ventana")

    def test_imagen_cli(self):
        cfg = demo.ajustes(cargar())
        with tempfile.TemporaryDirectory() as tmp, patch("app.cargar", return_value=cfg):
            cfg["ventana"] = [0, 0, 1, 1]
            imagen = Path(tmp) / "captura.png"
            imagen.write_bytes(cv2.imencode(".png", demo.cuadro(6))[1].tobytes())
            red = Mock(clases=["mapa", "jefe"], detalle="Test", aviso="")
            red.observar.return_value = Lectura("mapa", .98, "MobileNet · CPU")
            with patch("app.detector_en_vivo", return_value=red), redirect_stdout(io.StringIO()) as salida:
                app.main(["--image", str(imagen)])
            red.observar.assert_called_once()
            self.assertIn("Map", salida.getvalue())
            self.assertIn("MobileNet · CPU", salida.getvalue())
            self.assertIn("Prologue", salida.getvalue())

    def test_panel_y_cierre_de_captura(self):
        cfg = demo.ajustes(cargar())
        cfg["autoaprendizaje"] = False
        cfg["ventana"] = [0, 0, 1, 1]
        cfg["monitor"] = 1
        with patch("app.mss.MSS") as mss, patch("app.inventario", return_value=({}, [])):
            sct = mss.return_value.__enter__.return_value
            sct.monitors = [{}, {"left": 0, "top": 0, "width": 800, "height": 400}]
            sct.grab.return_value = cv2.cvtColor(demo.cuadro(9), cv2.COLOR_BGR2BGRA)
            red = Mock(clases=["mapa", "jefe"], aceptada=True, aviso="")
            red.device.type = "cpu"
            red.procesar.return_value = Lectura("jefe", .98, "MobileNet · CPU")
            with patch("app.detector_en_vivo", return_value=red), redirect_stdout(io.StringIO()) as salida:
                app.reproducir(cfg, False, True, 0.28)
            self.assertTrue(red.procesar.called)
            mss.return_value.__exit__.assert_called_once()
            self.assertIn("Boss", salida.getvalue())
            self.assertIn("Thine King Weeps for Mercy", salida.getvalue())
            with redirect_stdout(io.StringIO()) as terminal:
                panel = Panel(cfg, False, 15, False)
                panel.tty = True
                with panel:
                    lectura = Detector(cfg).observar(demo.cuadro(9), 1)
                    panel.dibujar(lectura, "Frost Troll", "Crystal Knight", "Frost Troll",
                                  "Crossfade 33%", "", 1, 6)
            for dato in ("Health", "Boss", "Crystal Knight", "Frost Troll", "Crossfade 33%", "\033[?25h"):
                self.assertIn(dato, terminal.getvalue())
