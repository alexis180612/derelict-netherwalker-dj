"""YouTube tab transitions using a simulated clock."""
import unittest

from estabilidad_yt import EnlacesEstables


class EstabilidadYouTube(unittest.TestCase):
    def setUp(self):
        self.enlaces = EnlacesEstables()
        self.elegir = self.enlaces.seleccionar

    def test_inicio_fuera_del_juego(self):
        self.assertEqual(self.elegir("muerte", 5., False), "exploracion")
        self.assertEqual(self.elegir("ruinas", 6., False), "exploracion")
        self.assertEqual(self.elegir("ruinas", 7., True), "exploracion")
        self.assertEqual(self.elegir("ruinas", 11.99, True), "exploracion")
        self.assertEqual(self.elegir("ruinas", 12., True), "ruinas")

    def test_confirmacion_aun_despues_del_intervalo(self):
        self.assertEqual(self.elegir("cristales", 0., True), "cristales")
        self.assertEqual(self.elegir("combate", 10., True), "cristales")
        self.assertEqual(self.elegir("combate", 10.49, True), "cristales")
        self.assertEqual(self.elegir("combate", 10.5, True), "combate")
        self.assertEqual(self.enlaces.ultimo_cambio, 10.5)
        self.assertEqual(self.elegir("descanso", 11., True), "combate")
        self.assertEqual(self.elegir("descanso", 17.49, True), "combate")
        self.assertEqual(self.elegir("descanso", 17.5, True), "descanso")

    def test_desaparecer_la_interfaz_cancela_el_cambio(self):
        self.elegir("bosque", 0., True)
        self.elegir("jefe", 6., True)
        self.assertEqual(self.elegir("jefe", 7., False), "bosque")
        self.assertEqual(self.elegir("exploracion", 50., False), "bosque")
        self.assertEqual(self.elegir("jefe", 51., True), "bosque")
        self.assertEqual(self.elegir("jefe", 51.5, True), "jefe")

    def test_rafaga_de_cambios_no_se_reproduce_mas_tarde(self):
        self.elegir("ruinas", 0., True)
        for tiempo, clave in [(2., "agua"), (4., "mapa"), (6., "agua"),
                              (6.75, "bosque"), (7., "bosque")]:
            self.assertEqual(self.elegir(clave, tiempo, True), "ruinas")
        self.assertEqual(self.elegir("bosque", 7.25, True), "bosque")
        self.assertEqual(self.elegir("bosque", 20., True), "bosque")
        self.assertEqual(self.enlaces.ultimo_cambio, 7.25)

    def test_volver_a_la_escena_original_reinicia_confirmacion(self):
        self.elegir("mapa", 0., True)
        self.elegir("nieve", 6., True)
        self.elegir("mapa", 6.75, True)
        self.assertEqual(self.elegir("nieve", 7., True), "mapa")
        self.assertEqual(self.elegir("nieve", 7.5, True), "nieve")
