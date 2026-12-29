"""Test the launcher without calling pip or requiring a GPU."""
import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import iniciar


class Lanzador(unittest.TestCase):
    def setUp(self):
        self.versiones = {
            "mss": "10.2.0", "numpy": "2.3.5", "opencv-python": "4.11.0.86",
            "pygame": "2.6.1", "pynput": "1.8.1", "torch": "2.10.0", "torchvision": "0.25.0",
        }

    def test_mac_listo_sin_reinstalar(self):
        with patch.object(sys, "platform", "darwin"), \
                patch("importlib.metadata.version", side_effect=self.versiones.__getitem__), \
                patch.object(subprocess, "run") as ejecutar:
            self.assertEqual(iniciar.elegir_python(), sys.executable)
            ejecutar.assert_not_called()

    def test_compilaciones_y_versiones_previas(self):
        with patch("importlib.metadata.version", side_effect=self.versiones.__getitem__):
            for variante in ("cpu", "cu128"):
                self.versiones.update(torch="2.10.0+"+variante, torchvision="0.25.0+"+variante)
                self.assertTrue(iniciar.preparado(variante))
            self.assertFalse(iniciar.preparado("cpu"))
            self.versiones["torch"] = "2.10.0rc1+cu128"
            self.assertFalse(iniciar.preparado("cu128"))
            self.versiones["torch"] = "2.10.0+cu128"
            self.versiones["numpy"] = "2.4.0"
            self.assertFalse(iniciar.preparado("cu128"))

    def test_windows_autodeteccion(self):
        with patch.object(sys, "platform", "win32"), patch.dict(os.environ, DERELICT_TORCH="auto"), \
                patch.object(Path, "is_file", return_value=True), patch.object(subprocess, "run") as smi:
            for respuesta, esperada in (("572.61, 7.5", "cu128"), ("N/A\n591.23, 12.0\n", "cu128"),
                                        ("565.30, 8.6", "cpu"), ("580.88, 6.1", "cpu"), ("", "cpu")):
                smi.return_value.stdout = respuesta
                self.assertEqual(iniciar.variante_torch(), esperada)
            smi.side_effect = subprocess.TimeoutExpired("nvidia-smi", 3)
            self.assertEqual(iniciar.variante_torch(), "cpu")
            smi.side_effect = FileNotFoundError()
            self.assertEqual(iniciar.variante_torch(), "cpu")

    def test_windows_indices_separados(self):
        with patch.object(sys, "platform", "win32"), patch("iniciar.admite_cu128") as smi, \
                patch("iniciar.preparado", return_value=False), patch.object(Path, "is_file", return_value=False), \
                patch.object(subprocess, "run") as ejecutar, redirect_stdout(io.StringIO()):
            for variante in ("cpu", "cu128"):
                with patch.dict(os.environ, DERELICT_TORCH=variante):
                    ejecutar.reset_mock()
                    self.assertEqual(iniciar.elegir_python(), iniciar.LOCAL)
                    _, torch, resto = [llamada.args[0] for llamada in ejecutar.call_args_list]
                    self.assertIn("torch==2.10.0+"+variante, torch)
                    self.assertIn("torchvision==0.25.0+"+variante, torch)
                    self.assertIn("https://download.pytorch.org/whl/"+variante, torch)
                    self.assertNotIn("--index-url", resto)
                    self.assertIn(iniciar.REQUISITOS, resto)
            with patch.dict(os.environ, DERELICT_TORCH="otro"):
                with self.assertRaises(ValueError):
                    iniciar.variante_torch()
            smi.assert_not_called()
