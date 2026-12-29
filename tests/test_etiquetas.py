"""Offline TinyCLIP tests with synthetic images."""

import json
import unittest

import numpy as np
import torch

from etiquetas import Etiquetador, MODELO


class PruebasEtiquetador(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.red = Etiquetador()

    def test_clases_y_pesos(self):
        cfg = json.loads((MODELO.parent.parent / "config.json").read_text(encoding="utf-8"))
        normales = {c for c in self.red.clases if not c.startswith("_")}
        self.assertEqual(normales, set(cfg["escenas"]))
        self.assertLess(len(normales), len(self.red.clases))
        self.assertEqual(self.red.textos.shape, (len(self.red.clases), 512))
        self.assertTrue(torch.allclose(self.red.textos.norm(dim=1),
                                       torch.ones(len(self.red.clases)), atol=1e-5))
        self.assertTrue(all(p.device.type == "cpu" for p in self.red.pesos.values()))

    def test_entrada_invalida_o_uniforme(self):
        for img in (None, np.zeros((120, 120), dtype=np.uint8),
                    np.full((256, 512, 3), (50, 80, 25), dtype=np.uint8)):
            self.assertEqual(self.red.sugerir(img), (None, 0.0))

    def test_ejecucion_del_modelo_con_imagen_sintetica(self):
        img = np.random.default_rng(21).integers(0, 256, (240, 400, 3), dtype=np.uint8)
        with torch.inference_mode():
            sim = self.red._similitudes(img)
        self.assertEqual(sim.shape, (2, len(self.red.clases)))
        self.assertTrue(torch.isfinite(sim).all())
        self.assertFalse(torch.equal(sim[0], sim[1]))
        self.assertIsNone(self.red.sugerir(img)[0])

    def test_acuerdo_desacuerdo_margen_y_descarte(self):
        sim = torch.zeros(2, len(self.red.clases))
        bosque = self.red.clases.index("bosque")
        agua = self.red.clases.index("agua")
        escritorio = self.red.clases.index("_escritorio")
        sim[:, bosque] = 0.51
        clave, valor = self.red._consenso(sim)
        self.assertEqual(clave, "bosque")
        self.assertTrue(0 < valor <= 1)
        sim[1, agua] = 0.6
        self.assertIsNone(self.red._consenso(sim)[0])
        sim[1, agua] = 0.509
        self.assertIsNone(self.red._consenso(sim)[0])
        sim[:, escritorio] = 0.7
        self.assertIsNone(self.red._consenso(sim)[0])
        sim.zero_()
        sim[:, agua] = 0.15
        self.assertIsNone(self.red._consenso(sim)[0])


if __name__ == "__main__":
    unittest.main()
