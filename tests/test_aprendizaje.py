"""Test sampling and retraining without screen capture, network access or subprocesses."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import aprendizaje as auto
from vision import Lectura


def fotograma(i):
    """Vary the frame enough to preserve visible differences after compression."""
    img = np.full((128, 224, 3), 12 + i * 8, np.uint8)
    img[25:90, (7*i) % 160:(7*i) % 160 + 45] = (20, 70, 221)
    return img


def red(clave="mapa", confianza=.96, aceptada=True):
    return SimpleNamespace(aceptada=aceptada, confianza=confianza, similitud=.88,
                           propuesta=clave, meta={}, estable=None, ultima_segura=0.)


def lectura(clave="mapa", pendiente=""):
    return Lectura(clave, .98, "MobileNet", vida=100, pendiente=pendiente)


class PoliticaMuestreo(unittest.TestCase):
    def setUp(self):
        self.muestreo = auto.Muestreo({}, 0.)
        self.visible = patch.object(auto, "en_juego", return_value=True)
        self.hud = self.visible.start()
        self.addCleanup(self.visible.stop)

    def observar(self, instante, clave="mapa", confianza=.96, aceptada=True, pendiente=""):
        return self.muestreo.observar(fotograma(int(instante * 2)), lectura(clave, pendiente),
                                      red(clave, confianza, aceptada), instante)

    def test_intervalo_global_y_transiciones_confirmadas(self):
        for instante in [0., 2.5, 3., 3.5]:
            self.assertIsNone(self.observar(instante))
        inicial = self.observar(4.)
        self.assertEqual((inicial.clave, inicial.instante), ("mapa", 4.))
        self.assertFalse(np.array_equal(inicial.antes, inicial.imagen))
        for instante in [4.5, 5., 6., 7., 7.5]:
            self.assertIsNone(self.observar(instante, "bosque"))
        cambio = self.observar(8., "bosque")
        self.assertEqual((cambio.clave, cambio.instante), ("bosque", 8.))

    def test_misma_escena_segura_no_genera_mas_capturas(self):
        muestras = [self.observar(t / 2) for t in range(26)]
        self.assertEqual([m.instante for m in muestras if m], [4.])

    def test_no_acepta_una_transicion_pendiente(self):
        self.assertIsNone(self.observar(3.5))
        self.assertIsNone(self.observar(4., pendiente="bosque"))
        self.assertIsNone(self.observar(4.5))
        self.assertEqual(self.observar(5.).clave, "mapa")

    def test_confianza_baja_repite_cada_cuatro_segundos(self):
        muestras = [self.observar(t / 2, confianza=.57) for t in range(26)]
        self.assertEqual([(m.instante, m.clave) for m in muestras if m],
                         [(4., None), (8., None), (12., None)])

    def test_volver_de_una_escena_dudosa(self):
        self.observar(3.5)
        self.assertEqual(self.observar(4.).clave, "mapa")
        self.observar(7.5, confianza=.62)
        self.assertIsNone(self.observar(8., confianza=.62).clave)
        self.observar(11.5)
        self.assertEqual(self.observar(12.).clave, "mapa")

    def test_rechazo_de_red_aunque_haya_alto_porcentaje(self):
        self.assertIsNone(self.observar(3.5, aceptada=False))
        self.assertIsNone(self.observar(4., aceptada=False).clave)

    def test_sin_hud_ni_una_captura_y_se_descarta_la_vista_previa(self):
        self.assertIsNone(self.observar(3.5))
        self.hud.return_value = False
        for instante in [4., 4.5, 5., 8., 8.5, 9.]:
            self.assertIsNone(self.observar(instante, confianza=.2))
        self.assertFalse(self.muestreo.visible)
        self.hud.return_value = True
        self.assertIsNone(self.observar(9.5))
        self.assertEqual(self.observar(10.).clave, "mapa")


class AprendizajeAutomatico(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raiz = Path(tmp.name) / "dataset"
        self.modelo = Path(tmp.name) / "models" / "derelict_net.pt"
        self.modelo.parent.mkdir()
        self.modelo.write_bytes(b"active model")
        self.cfg = {"escenas": {k: {"nombre": k} for k in ("mapa", "bosque", "exploracion")}}
        self.red = red()
        self.ap = auto.Aprendizaje(self.cfg, self.red, 0., self.raiz, self.modelo)
        self.ap.etiquetador = Mock()
        # Prevent tests from starting a real training process.
        proceso = patch.object(auto.subprocess, "Popen")
        self.proceso = proceso.start()
        self.addCleanup(proceso.stop)
        self.proceso.return_value.poll.return_value = None

    def candidato(self, i, clave="mapa"):
        return auto.Candidato(4.*i, clave, fotograma(i), fotograma(i+1))

    def agregar(self, cantidad):
        for i in range(cantidad):
            self.ap._procesar(self.candidato(i))
            self.ap._revisar()

    def test_tinyclip_sin_acuerdo_separa_las_dudas(self):
        self.ap.etiquetador.sugerir.side_effect = [("mapa", .9), ("bosque", .92)]
        self.ap._procesar(self.candidato(1, None))
        self.assertEqual(len(list((self.raiz / "_dudas").rglob("*.jpg"))), 1)
        self.assertFalse((self.raiz / "mapa").exists())
        self.assertFalse((self.raiz / "bosque").exists())
        self.assertIsNone(self.ap.apoyo)
        self.assertEqual(self.ap.dudas, 1)
        self.proceso.assert_not_called()

    def test_tinyclip_acuerda_la_clase_y_su_recomendacion_caduca(self):
        self.ap.etiquetador.sugerir.side_effect = [("bosque", .86), ("bosque", .93)]
        self.ap._procesar(self.candidato(1, None))
        self.assertEqual(len(list((self.raiz / "bosque").rglob("*.jpg"))), 1)
        self.assertEqual(self.ap.dudas, 0)
        duda = red(aceptada=False)
        with patch.object(auto, "en_juego", return_value=True):
            provisional = self.ap.observar(fotograma(1), lectura(), duda, 5.)
            self.assertEqual(provisional.clave, "bosque")
            self.assertIn("TinyCLIP", provisional.origen)
            self.assertEqual(self.ap.observar(fotograma(2), lectura(), duda, 11.).clave, "mapa")

    def test_veinte_fotos_distintas_solo_un_proceso_y_no_toca_el_modelo(self):
        self.agregar(19)
        self.ap._procesar(self.candidato(18))
        self.ap._revisar()
        self.assertEqual(len(self.ap.pendientes), 19)
        self.proceso.assert_not_called()
        self.ap._procesar(self.candidato(19))
        self.ap._revisar()
        self.ap._revisar()
        self.ap._entrenar(cierre=True)
        self.proceso.assert_called_once()
        comando = self.proceso.call_args.args[0]
        self.assertIn("--automatic", comando)
        self.assertIn(str(self.raiz), comando)
        self.assertIn(str(self.modelo), comando)
        self.assertEqual(self.modelo.read_bytes(), b"active model")
        self.ap.etiquetador.sugerir.assert_not_called()

    def test_cierre_drena_la_cola_y_entrena_el_resto(self):
        with redirect_stdout(io.StringIO()), self.ap as aprendizaje:
            aprendizaje.cola.put_nowait(self.candidato(1))
        self.assertEqual(aprendizaje.guardadas, 1)
        self.assertFalse(aprendizaje.hilo.is_alive())
        self.proceso.assert_called_once()
        self.assertEqual(self.modelo.read_bytes(), b"active model")

    def test_salir_de_roblox_con_dj_abierto_entrena_una_vez(self):
        self.agregar(1)
        with patch.object(auto, "en_juego", side_effect=[True, False, False, False]):
            for t in [0., 59.]:
                self.ap.observar(fotograma(1), lectura(), self.red, t)
                self.ap._revisar()
            self.proceso.assert_not_called()
            for t in [60., 135.]:
                self.ap.observar(fotograma(1), lectura(), self.red, t)
                self.ap._revisar()
            self.proceso.assert_called_once()
            self.assertFalse(self.ap.fin_partida.is_set())

    def test_cierre_sin_novedades_no_entrena_ni_duplica_fotos_previas(self):
        self.agregar(1)
        self.red.meta["fotos_auto"] = list(self.ap.pendientes)
        with auto.Aprendizaje(self.cfg, self.red, 0., self.raiz, self.modelo) as sesion:
            self.assertEqual(sesion.pendientes, set())
        self.proceso.assert_not_called()

    def test_fallo_no_olvida_las_fotos_ni_reintenta_en_bucle(self):
        self.agregar(20)
        self.proceso.return_value.poll.return_value = 1
        self.ap._revisar()
        self.ap._revisar()
        self.assertTrue(self.ap.ultimo_error)
        self.assertEqual(len(self.ap.pendientes), 20)
        self.proceso.assert_called_once()
        self.assertEqual(self.modelo.read_bytes(), b"active model")
        self.ap._entrenar(cierre=True)
        self.assertEqual(self.proceso.call_count, 2)

    def test_hijo_terminado_sin_modelo_nuevo_no_dispara_un_bucle(self):
        self.agregar(20)
        self.proceso.return_value.poll.return_value = 0
        self.ap._revisar()
        self.ap._revisar()
        self.proceso.assert_called_once()
        self.assertIs(self.ap.actualizar(self.red), self.red)
        self.assertEqual(len(self.ap.pendientes), 20)
        self.assertEqual(self.modelo.read_bytes(), b"active model")

    def test_intercambio_tras_guardado_conserva_pendientes_y_estado(self):
        self.agregar(20)
        entrenadas = list(self.ap.pendientes)
        self.ap._procesar(self.candidato(20))
        nueva = red()
        nueva.clases = ["mapa", "bosque"]
        nueva.meta["fotos_auto"] = entrenadas
        self.proceso.return_value.poll.return_value = 0
        self.red.estable = lectura()
        self.red.ultima_segura = 42.
        with patch.object(self.ap, "_firma", return_value=(1, 2, 3)), \
                patch.dict(sys.modules, red_vision=SimpleNamespace(DetectorRed=Mock(return_value=nueva))):
            self.ap._revisar()
        self.assertEqual(len(self.ap.pendientes), 1)
        self.assertIs(self.ap.actualizar(self.red), nueva)
        self.assertEqual(nueva.estable, self.red.estable)
        self.assertEqual(nueva.ultima_segura, 42.)
        self.ap._entrenar(cierre=True)
        self.assertEqual(self.proceso.call_count, 2)
        self.assertEqual(self.modelo.read_bytes(), b"active model")
