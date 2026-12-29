"""Test label safeguards using synthetic scores and images."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from aprendizaje import Aprendizaje, Candidato, DUDAS, segura
from etiquetas import Etiquetador
from vision import Lectura


def prediccion(clave, revisadas, estado_hud=None):
    return SimpleNamespace(aceptada=True, confianza=.99, similitud=.92,
                           propuesta=clave, estado_hud=estado_hud,
                           meta={"revisadas": {clave: revisadas}})


class FiltrosEtiquetas(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.foto = np.full((120, 240, 3), 85, np.uint8)
        claves = ("muerte", "victoria", "jefe", "combate", "ruinas", "bosque", "exploracion")
        cfg = {"escenas": {k: {"nombre": k} for k in claves}}
        self.ap = Aprendizaje(cfg, prediccion("ruinas", 8), 0.,
                              Path(tmp.name) / "data", Path(tmp.name) / "model.pt")
        self.ap.etiquetador = Mock()

    def test_eventos_excluidos_aun_con_consenso_total(self):
        red = Etiquetador.__new__(Etiquetador)
        red.clases = ["bosque", "muerte", "victoria", "jefe", "combate"]
        red.escala = 100
        for i, clave in enumerate(red.clases[1:], 1):
            with self.subTest(clave=clave):
                sim = torch.zeros((2, len(red.clases)))
                sim[:, 0] = .62
                sim[:, i] = .95
                self.assertIsNone(red._consenso(sim)[0])
                self.ap.etiquetador.sugerir.return_value = (clave, .99)
                candidato = Candidato(4., None, self.foto, self.foto)
                self.assertEqual(self.ap._etiquetar(candidato), DUDAS)
                self.assertIsNone(self.ap.apoyo)

    def test_resultados_sin_corroborar_se_apartan(self):
        for clave in ("muerte", "victoria"):
            red = prediccion(clave, 0)
            lectura = Lectura(clave, .99, "MobileNet")
            self.assertNotEqual(self.ap.observar(self.foto, lectura, red, 0.).clave, clave)
            self.assertEqual(self.ap._etiquetar(Candidato(4., clave, self.foto, self.foto)), DUDAS)

    def test_vida_visible_invalida_derrota_incluso_con_referencias(self):
        red = prediccion("muerte", 10)
        for i, vida in enumerate((100, 5, 1, None)):
            lectura = Lectura("muerte", .99, "MobileNet", vida=vida)
            actual = self.ap.observar(self.foto, lectura, red, float(i))
            self.assertEqual(actual.clave, "exploracion" if vida else "muerte")

    def test_una_prediccion_sola_no_se_autoconfirma(self):
        for n in (0, 1):
            self.assertFalse(segura(prediccion("ruinas", n)))
        self.assertTrue(segura(prediccion("ruinas", 3)))
        self.assertTrue(segura(prediccion("combate", 0, "combate")))
        self.assertTrue(segura(prediccion("descanso", 0, "segura")))
        self.assertFalse(segura(prediccion("ruinas", 0, "combate")))

    def test_conflicto_con_mobilenet_o_poca_confianza(self):
        for propuesta, puntuacion in (("ruinas", .98), (None, .49)):
            muestra = Candidato(4., None, self.foto, self.foto, propuesta)
            self.ap.etiquetador.sugerir.return_value = ("bosque", puntuacion)
            self.assertEqual(self.ap._etiquetar(muestra), DUDAS)
            self.assertIsNone(self.ap.apoyo)

    def test_apoyo_provisional_respeta_lectura_aceptada(self):
        red = prediccion("ruinas", 5)
        red.confianza = .70
        self.ap.apoyo = (4., "bosque", .93)
        with patch("aprendizaje.en_juego", return_value=True):
            lectura = Lectura("ruinas", .70, "MobileNet", vida=100)
            self.assertEqual(self.ap.observar(self.foto, lectura, red, 5.).clave, "ruinas")
