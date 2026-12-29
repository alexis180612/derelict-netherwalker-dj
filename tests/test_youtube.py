"""Test track selection, CLI options and demo playback without contacting YouTube."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import app
import demo
from biblioteca import cargar, elegir, videos


class YouTube(unittest.TestCase):
    def test_every_title_has_a_video(self):
        cfg = cargar()
        ids = videos(cfg)
        self.assertEqual(set(ids), set(cfg["catalogo"]))
        self.assertEqual(len(set(ids.values())), 15)
        for clave, escena in cfg["escenas"].items():
            titulo, video = elegir(cfg, clave, ids, set())
            self.assertEqual(titulo, escena["canciones"][0])
            self.assertEqual(video, ids[titulo])

    def test_rejects_urls_and_invalid_video_ids(self):
        cfg = cargar()
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "youtube.json"
            for valor in ("", "../another-path", "https://example.com/video", "1234567890ñ"):
                ruta.write_text(json.dumps({"Prologue": valor}))
                with self.assertRaisesRegex(ValueError, "youtube.json"):
                    videos(cfg, ruta)

    def test_cli_modes(self):
        for opc, simulacion, streaming in [
            ("--youtube", False, True),
            ("--local", False, False), ("--demo-youtube", True, True),
            ("--demo", True, False)
        ]:
            with self.subTest(opc=opc), patch("app.reproducir") as inicio:
                app.main([opc, "--sin-navegador"])
                self.assertEqual(inicio.call_args.args[1], simulacion)
                self.assertEqual(inicio.call_args.kwargs, {"youtube": streaming, "abrir": False})
        for opc in ("--play", "--fullscreen", "--demo-links", "--jugar", "--pantalla-completa", "--demo-enlaces"):
            with self.subTest(opc=opc), patch("app.reproducir") as inicio:
                app.main([opc, "--sin-navegador"])
                self.assertEqual(inicio.call_args.args[1], opc in ("--demo-links", "--demo-enlaces"))
                self.assertTrue(inicio.call_args.kwargs["externo"])
                self.assertFalse(inicio.call_args.kwargs["abrir"])

    def test_demo_needs_no_music_files_capture_or_mixer(self):
        with patch("app.webbrowser.open") as abrir, patch("app.inventario") as local, \
                patch("app.MotorAudio") as motor, patch("app.mss.MSS") as mss, \
                redirect_stdout(io.StringIO()) as salida:
            app.main(["--demo-youtube", "--no-browser", "--duration", "0.35"])
        for funcion in (abrir, local, motor, mss):
            funcion.assert_not_called()
        self.assertIn("http://localhost:", salida.getvalue())
        cfg = cargar()
        expected = cfg["escenas"][demo.PASOS[0]]["canciones"][0]
        self.assertIn(expected, cfg["album"]["durations_s"])
        self.assertIn(expected, salida.getvalue())
