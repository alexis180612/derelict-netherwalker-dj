"""Test the model locally without downloading weights or using personal screenshots."""
import io
import tempfile
import unittest
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch import nn

import app
import red_vision as rv
import train_vision as train
from biblioteca import cargar


class RedPruebas(unittest.TestCase):
    def setUp(self):
        self.cfg = cargar()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raiz = Path(tmp.name)
        self.destino = self.raiz / "modelo.pt"
        self.red = rv.extractor()
        self.args = ["--device", "cpu", "--dataset", str(self.raiz), "--output", str(self.destino)]
        self.img = np.random.default_rng(3).integers(10, 250, size=(60, 100, 3), dtype=np.uint8)

    def crear(self, clave, nombre, i):
        ruta = self.raiz / clave / nombre / f"{i:02d}.jpg"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_bytes(cv2.imencode(".jpg", np.roll(self.img, i, axis=1))[1].tobytes())
        return ruta

    def checkpoint(self, clases=("mapa", "bosque")):
        pesos = torch.eye(len(clases), rv.DIM)
        data = dict(formato=rv.FORMATO, lado=rv.LADO, extractor=self.red.state_dict(),
                    clases=list(clases), pesos=pesos, centros=pesos, min_similitud=.4,
                    min_confianza=.55, escala=18.)
        train.guardar_atomico(data, self.destino, self.cfg["escenas"])
        return rv.DetectorRed(self.cfg, self.destino, "cpu")

    def test_transformacion_rgb_y_forma(self):
        rojo = np.zeros((64,128,3), np.uint8)
        rojo[:,:,2] = 255
        x = rv.preparar_bgr(rojo)
        self.assertEqual(x.shape, (3,224,224))
        self.assertGreater(x[0,10,10].item(), 2.)
        self.assertLess(x[2,10,10].item(), 0.)

    def test_rafagas_separadas_y_sin_duplicados(self):
        self.crear("mapa", "uno", 0)
        self.crear("mapa", "uno", 1)
        self.crear("mapa", "dos", 2)
        self.crear("mapa", "dos", 0)
        self.crear("bosque", "uno", 3)
        self.crear("mapa", ".pendiente-1", 8)
        datos = train.inventario(self.raiz, self.cfg, 60)
        self.assertEqual(len(datos["mapa"]),3)
        filas = train.separar(datos)
        validacion = {r.parent for r, _, val in filas if val}
        ajuste = {r.parent for r, _, val in filas if not val}
        self.assertTrue(validacion)
        self.assertFalse(validacion.intersection(ajuste))
        self.crear("bosque", "dos", 1)
        with self.assertRaisesRegex(ValueError, "same screenshot"):
            train.inventario(self.raiz, self.cfg, 60)

    def test_entrenamiento_y_carga_real_de_la_arquitectura_sin_internet(self):
        for i, clave in enumerate(("mapa", "bosque")):
            for j, grupo in enumerate(("primera","segunda")):
                self.crear(clave, grupo, i*2+j)
        # Use random weights only to test the local training and inference pipeline.
        with patch("train_vision.extractor", return_value=self.red), redirect_stdout(io.StringIO()):
            self.assertEqual(train.main(self.args+["--epochs","2"]),0)
        with patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError("Unexpected download")):
            r = rv.DetectorRed(self.cfg,self.destino,"cpu")
            self.assertEqual(set(r.clases), {"mapa","bosque"})
            self.assertEqual(r.meta["validacion"]["total"],2)
            self.assertEqual(r.meta["epocas"],2)
            self.assertIsInstance(r.red.classifier,nn.Identity)
            self.assertFalse(r.red.training)
            self.assertFalse(any(p.requires_grad for p in r.red.parameters()))
            p, s = r.predecir(rv.preparar_bgr(self.img).unsqueeze(0))
            self.assertAlmostEqual(float(p.sum()),1,places=5)
            self.assertEqual(s.shape,(1,2))

    def test_conflictos_automaticos_no_bloquean_otra_clase(self):
        self.crear("mapa", "auto-a", 0)
        self.crear("jefe", "auto-b", 0)
        self.crear("ruinas", "auto-c", 1)
        self.crear("bosque", "personal", 1)
        self.crear("jefe", "personal", 2)
        self.crear("ruinas", "auto-c", 2)
        datos = train.inventario(self.raiz, self.cfg, 40)
        self.assertEqual(set(datos), {"bosque", "jefe"})
        self.assertTrue(all(p.parent.name == "personal" for lote in datos.values() for p in lote))

    def test_solo_dudas_conserva_clases_y_registra_lote(self):
        self.checkpoint()
        for i in range(4):
            self.crear("_dudas", "auto-partida", i)
        self.assertEqual(train.main(self.args + ["--automatic"]), 0)
        nuevo = rv.DetectorRed(self.cfg, self.destino, "cpu")
        self.assertEqual(nuevo.clases, ["mapa", "bosque"])
        self.assertEqual(len(nuevo.meta["fotos_auto"]), 4)
        self.assertFalse(nuevo.meta["imagenes"])
        antes = self.destino.read_bytes()
        self.assertEqual(train.main(self.args + ["--automatic"]), 0)
        self.assertEqual(antes, self.destino.read_bytes())

    def test_lote_invalido_no_reemplaza_la_red(self):
        self.checkpoint()
        antes = self.destino.read_bytes()
        self.crear("mapa", "auto-partida", 0).write_bytes(b"incomplete jpg")
        with redirect_stderr(io.StringIO()):
            self.assertEqual(train.main(self.args + ["--automatic"]), 1)
        self.assertEqual(antes, self.destino.read_bytes())
        self.assertIn("The model was not replaced", (self.raiz / "last_training.txt").read_text("utf8"))

    def test_ajuste_aprende_representaciones(self):
        x = torch.eye(2,rv.DIM).repeat_interleave(3,dim=0)
        y = torch.tensor([0,0,0,1,1,1])
        w, centros, iteraciones = train.ajustar(x,y,2,torch.device("cpu"),5,time.perf_counter()+30)
        self.assertEqual(iteraciones,5)
        self.assertTrue(torch.equal((x @ w.T).argmax(1),y))

    def test_sin_datos_o_con_una_clase_conserva_el_modelo(self):
        self.checkpoint()
        antes = self.destino.read_bytes()
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            self.assertEqual(train.main(self.args),1)
            self.crear("mapa","una",0)
            self.assertEqual(train.main(self.args),1)
            self.assertEqual(train.main(self.args+["--reference"]),1)
            self.crear("bosque","una",1)
            self.assertEqual(train.main(self.args+["--seconds","0.000001"]),1)
        self.assertEqual(self.destino.read_bytes(),antes)

    def test_rechazo_de_desconocidas_y_estabilidad(self):
        red = self.checkpoint()
        def valores(a,b):
            return torch.tensor([[a,b]]),torch.tensor([[a,b]])
        with patch.object(red,"predecir",side_effect=[valores(.98,.02),valores(.50,.50),
                valores(.01,.99),valores(.01,.99),valores(.51,.49),valores(.51,.49)]):
            self.assertEqual(red.procesar(self.img,0).clave,"mapa")
            self.assertEqual(red.procesar(self.img,1).clave,"mapa")
            self.assertEqual(red.procesar(self.img,2).pendiente,"bosque")
            self.assertEqual(red.procesar(self.img,6).clave,"bosque")
            self.assertEqual(red.procesar(self.img,15).pendiente,"exploracion")
            self.assertEqual(red.procesar(self.img,19).clave,"exploracion")

    def test_referencia_no_acepta_todo_y_la_vida_no_decide(self):
        red = self.checkpoint(("ruinas",))
        with patch.object(red,"predecir",side_effect=[
                (torch.ones((1,1)),torch.tensor([[.15]])),
                (torch.ones((1,1)),torch.tensor([[.93]]))]):
            self.assertEqual(red.observar(self.img,0).clave,"exploracion")
            lectura = red.observar(self.img,1)
            self.assertEqual(lectura.clave,"ruinas")
            with patch("hud.localizar_vida",return_value=2):
                con_vida=app.con_indicador(lectura,self.img,self.cfg)
                self.assertEqual((con_vida.clave,con_vida.vida),("ruinas",2))

    def test_rechaza_checkpoint_corrupto(self):
        self.destino.write_bytes(b"incompleto")
        with self.assertRaisesRegex(ValueError,"Invalid model"):
            rv.DetectorRed(self.cfg,self.destino,"cpu")
