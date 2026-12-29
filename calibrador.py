"""Calibrate using a frozen screenshot held in memory."""
from __future__ import annotations

import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import pygame as pg

from biblioteca import guardar
from captura import leer_imagen, tomar
from vision import aprender, medir_vida

W, H = 1240, 722
FONDO = "#0c1118"
PANEL = "#151e29"
BORDE = "#2e3b4b"
TEXTO = "#edf4f8"
GRIS = "#a0b1c2"
MENTA = "#69e1bc"
ORO = "#ffce85"
MARCO = pg.Rect(24, 96, 854, 550)
MODOS = {"interfaz": "Icon", "ambiente": "Palette", "vida": "Bar", "color": "Color"}
CONSEJOS = {
    "vida_baja": "At full health, select the entire filled bar from end to end. Exclude the border and numbers.",
    "jefe": "Select a fixed boss emblem or a detail on its health bar. Avoid the fill and numbers.",
    "ventana": "Select the entire game area on this monitor. Keep the window in place while playing.",
    "mapa": "Choose a title or button unique to the map. Avoid the scrolling area.",
    "ambiente": "Select a wide area of scenery away from the HUD and avatar. Add a sample if the light changes.",
    "interfaz": "Choose a fixed icon or label unique to this scene. Include some contrast.",
    "color": "Choose a small area of solid color unique to this scene.",
}


def guardar_seleccion(cfg, clave, muestra, sumar=False, ruta=None):
    if clave == "ventana":
        cfg["ventana"] = muestra["zona"]
    else:
        escena = cfg["escenas"][clave]
        if sumar and escena["tipo"] != "vida":
            escena["muestras"].append(muestra)
        else:
            escena["muestras"] = [muestra]
    if ruta is not None:
        guardar(cfg, ruta)
    else:
        guardar(cfg)


class Calibrador:
    def __init__(self, cfg, clave, imagen):
        self.cfg = cfg
        self.opciones = [clave]
        self.img = imagen
        self.canvas = pg.Surface((W, H))
        self.fuentes = {}
        self.botones = {}
        self.accion = None
        self.revisar()
        self.elegir(clave)
        alto, ancho = imagen.shape[:2]
        self.marco = pg.Rect(0, 0, ancho, alto).fit(MARCO)
        self.marco.center = MARCO.center
        rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
        self.original = pg.image.frombuffer(rgb.tobytes(), (ancho, alto), "RGB")
        self.foto = pg.transform.smoothscale(self.original, self.marco.size)

    def revisar(self):
        from hud import localizar_vida
        muestras = self.cfg["escenas"]["vida_baja"]["muestras"]
        self.vida = None
        if muestras:
            m = muestras[-1]
            medida = localizar_vida if m.get("ancla") == "derelict" else medir_vida
            self.vida = medida(self.img, m)

    def elegir(self, clave):
        self.clave = clave
        self.escena = self.cfg["escenas"].get(clave, {"nombre": "Game area", "tipo": "ventana", "muestras": []})
        self.modo = self.escena["tipo"]
        self.lista = False
        self.limpiar()

    def limpiar(self):
        self.inicio = self.fin = None
        self.arrastrando = False
        self.muestra = None
        self.mensaje = ""
        self.exito = False

    def punto(self, pos):
        r = self.marco
        return min(r.right, max(r.left, pos[0])), min(r.bottom, max(r.top, pos[1]))

    def seleccion(self):
        x1, y1 = self.inicio
        x2, y2 = self.fin
        return pg.Rect(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))

    def evaluar(self):
        self.exito = False
        self.muestra = None
        self.mensaje = ""
        if not self.inicio:
            return
        rect = self.seleccion()
        r = self.marco
        zona = [round(n, 6) for n in ((rect.x-r.x)/r.w, (rect.y-r.y)/r.h, rect.w/r.w, rect.h/r.h)]
        try:
            if rect.w < 3 or rect.h < 2:
                raise ValueError("Drag to select a larger area.")
            if self.clave == "ventana":
                self.muestra = {"zona": zona}
            else:
                self.muestra = aprender(self.img, zona, self.modo)
        except ValueError as exc:
            self.mensaje = str(exc)

    def ejecutar(self, boton):
        if boton in ("salir", "repetir"):
            self.accion = boton
        elif boton == "lista":
            self.lista = not self.lista
        elif boton.startswith("escena."):
            self.elegir(boton.split(".")[1])
        elif boton in ("sig", "ant"):
            i = self.opciones.index(self.clave) + (1 if boton == "sig" else -1)
            self.elegir(self.opciones[i % len(self.opciones)])
        elif boton == "modo":
            self.modo = self.escena["tipo"] if self.modo == "color" else "color"
            self.evaluar()
        elif boton in ("guardar", "sumar") and self.muestra:
            guardar_seleccion(self.cfg, self.clave, self.muestra, boton == "sumar")
            self.revisar()
            self.muestra = None
            self.mensaje = "Saved to config.json"
            self.exito = True

    def evento(self, evento, escala):
        if evento.type == pg.QUIT:
            self.accion = "salir"
        elif evento.type == pg.KEYDOWN:
            if evento.key == pg.K_ESCAPE and self.lista:
                self.lista = False
                return
            acciones = {pg.K_ESCAPE: "salir", pg.K_r: "repetir", pg.K_TAB: "sig",
                        pg.K_UP: "ant", pg.K_DOWN: "sig", pg.K_RETURN: "guardar", pg.K_a: "sumar"}
            self.ejecutar(acciones.get(evento.key, ""))
        elif hasattr(evento, "pos"):
            pos = tuple(round(v / escala) for v in evento.pos)
            if evento.type == pg.MOUSEBUTTONDOWN and evento.button == 1:
                for accion, rect in self.botones.items():
                    if rect.collidepoint(pos):
                        self.ejecutar(accion)
                        return
                if self.lista:
                    self.lista = False
                elif self.marco.collidepoint(pos):
                    self.limpiar()
                    self.inicio = self.fin = self.punto(pos)
                    self.arrastrando = True
            elif self.arrastrando:
                if evento.type == pg.MOUSEMOTION:
                    self.fin = self.punto(pos)
                if evento.type == pg.MOUSEBUTTONUP and evento.button == 1:
                    self.fin = self.punto(pos)
                    self.arrastrando = False
                    self.evaluar()

    def fuente(self, n, negrita=False):
        if (n, negrita) not in self.fuentes:
            self.fuentes[n, negrita] = pg.font.SysFont("segoeui,arial,dejavusans", n, bold=negrita)
        return self.fuentes[n, negrita]

    def texto(self, texto, x, y, n=17, color=TEXTO, bold=False, centro=False):
        img = self.fuente(n, bold).render(texto, True, color)
        self.canvas.blit(img, img.get_rect(center=(x, y)) if centro else (x, y))

    def bloque(self, texto, y, color=GRIS, n=17):
        linea = ""
        for palabra in texto.split():
            if self.fuente(n).size(linea + " " + palabra)[0] > 273:
                self.texto(linea, 922, y, n, color)
                y += n + 5
                linea = ""
            linea = (linea + " " + palabra).strip()
        self.texto(linea, 922, y, n, color)

    def boton(self, accion, rotulo, rect, primario=False, activo=True):
        rect = pg.Rect(rect)
        if activo:
            self.botones[accion] = rect
        hover = rect.collidepoint(self.mouse) and activo
        bg = ("#8ef8d6" if hover else MENTA) if primario and activo else ("#36485b" if hover else "#223040")
        fg = FONDO if primario and activo else (TEXTO if activo else "#75879a")
        pg.draw.rect(self.canvas, bg, rect, border_radius=8)
        self.texto(rotulo, *rect.center, 16, fg, True, True)

    def pintar_foto(self):
        r = self.marco
        self.canvas.blit(self.foto, r)
        if self.inicio:
            sel = self.seleccion()
            pg.draw.rect(self.canvas, FONDO, sel.inflate(4, 4), 2)
            pg.draw.rect(self.canvas, MENTA, sel, 2)
            for p in (sel.topleft, sel.topright, sel.bottomright, sel.bottomleft):
                pg.draw.circle(self.canvas, MENTA, p, 4)
        if self.arrastrando:
            x, y = self.fin
            ancho, alto = self.original.get_size()
            lupa = pg.Rect(0, 0, min(60, ancho), min(34, alto))
            lupa.center = round((x - r.x) * ancho / r.w), round((y - r.y) * alto / r.h)
            lupa.clamp_ip(self.original.get_rect())
            detalle = pg.transform.scale(self.original.subsurface(lupa), (lupa.w * 3, lupa.h * 3))
            dx, dy = (x + 18 if x < r.centerx else x - detalle.get_width() - 18), (y + 18 if y < r.centery else y - detalle.get_height() - 18)
            cruz = dx + (round((x-r.x)*ancho/r.w)-lupa.x)*3, dy + (round((y-r.y)*alto/r.h)-lupa.y)*3
            self.canvas.blit(detalle, (dx, dy))
            pg.draw.rect(self.canvas, MENTA, detalle.get_rect(topleft=(dx, dy)), 2)
            pg.draw.circle(self.canvas, MENTA, cruz, 7, 1)

    def pintar(self, mouse):
        self.mouse, self.botones = mouse, {}
        c = self.canvas
        c.fill(FONDO)
        for i, alto in enumerate([12, 27, 19, 34, 12]):
            pg.draw.rect(c, MENTA, (25 + 7*i, 40-alto//2, 4, alto), border_radius=2)
        self.texto("Derelict DJ", 75, 22, 28, TEXTO, True)
        self.texto("CALIBRATION", 254, 32, 14, MENTA, True)
        self.boton("repetir", "Retake   R", (901, 19, 177, 42))
        self.boton("salir", "Quit   Esc", (1091, 19, 125, 42))
        pg.draw.line(c, BORDE, (24, 78), (1216, 78))
        pg.draw.rect(c, "#070b10", MARCO)
        self.pintar_foto()
        if self.clave != "ventana":
            vida = f"{self.vida}%" if self.vida is not None else "no signal"
            self.texto(f"Health indicator   {vida}", 24, 657, 18, MENTA, True)
            self.texto("This indicator does not affect scene detection or music.", 24, 682, 15, GRIS)
        else:
            self.texto("Drag on the image to select the game area.", 24, 670, 18, TEXTO, True)
        self.texto(f"Monitor {self.cfg['monitor']}   /   {self.img.shape[1]} × {self.img.shape[0]} px", 650, 671, 16, GRIS)
        pg.draw.rect(c, PANEL, (901, 96, 315, 604), border_radius=14)
        self.texto("SCENE", 922, 118, 14, MENTA, True)
        self.boton("lista", self.escena["nombre"], (922, 148, 273, 46), activo=len(self.opciones)>1)
        if len(self.opciones) > 1:
            pg.draw.lines(c, MENTA, False, [(1166, 169), (1172, 175), (1178, 169)], 2)
        cantidad = len(self.escena["muestras"])
        if self.clave != "ventana":
            self.texto(f"Saved samples   {cantidad}", 922, 206, 16, GRIS)
            self.texto("DETECTION", 922, 251, 14, MENTA, True)
            self.texto(MODOS[self.modo], 922, 282, 21, TEXTO, True)
            if self.modo != "vida":
                otro = "Color" if self.modo != "color" else MODOS[self.escena["tipo"]]
                self.boton("modo", "Use " + otro, (1063, 275, 132, 38))
        consejo = "color" if self.modo == "color" else self.clave
        self.bloque(CONSEJOS.get(consejo, CONSEJOS.get(self.modo, "")), 331)
        pg.draw.line(c, BORDE, (922, 451), (1195, 451))
        if self.muestra:
            if "rgb" in self.muestra:
                rgb = tuple(self.muestra["rgb"])
                pg.draw.rect(c, rgb, (922, 475, 30, 30), border_radius=5)
                pg.draw.rect(c, GRIS, (922, 475, 30, 30), 1, border_radius=5)
                self.texto("#%02X%02X%02X" % rgb, 968, 478, 18, TEXTO, True)
            else:
                self.texto("Area selected", 922, 478)
        else:
            self.bloque(self.mensaje or "Waiting for a selection…", 475,
                        MENTA if self.exito else (ORO if self.mensaje else GRIS))
        permite_mas = self.modo not in ("vida", "ventana")
        self.boton("guardar", ("Replace" if cantidad else "Save") + "   Enter",
                   (922, 555, 273, 49), True, bool(self.muestra))
        if permite_mas:
            self.boton("sumar", "Add sample   A", (922, 617, 273, 44), False, bool(self.muestra))
        if self.lista:
            self.botones.clear()
            pg.draw.rect(c, PANEL, (901, 96, 315, 604), border_radius=14)
            self.texto("CHOOSE A SCENE", 922, 111, 14, MENTA, True)
            for i, clave in enumerate(self.opciones):
                nombre = self.cfg["escenas"][clave]["nombre"]
                self.boton("escena." + clave, nombre, (918, 140+i*32, 281, 30), clave == self.clave)
        return c


def calibrar(cfg, clave, espera=5, archivo=None):
    completa = clave == "ventana"
    while True:
        img = leer_imagen(archivo, cfg, completa) if archivo else tomar(cfg, espera, completa)
        pg.display.init()
        pg.font.init()
        try:
            ancho, alto = pg.display.get_desktop_sizes()[0]
            escala = min(1.0, ancho * 0.96 / W, alto * 0.91 / H)
            pantalla = pg.display.set_mode((round(W*escala), round(H*escala)))
            pg.display.set_caption("Derelict DJ  /  Calibration")
            ui = Calibrador(cfg, clave, img)
            reloj = pg.time.Clock()
            while not ui.accion:
                mouse = tuple(round(v/escala) for v in pg.mouse.get_pos())
                vista = ui.pintar(mouse)
                if escala < 1:
                    pg.transform.smoothscale(vista, pantalla.get_size(), pantalla)
                else:
                    pantalla.blit(vista, (0, 0))
                pg.display.flip()
                for evento in pg.event.get():
                    ui.evento(evento, escala)
                reloj.tick(30)
            if ui.accion == "salir":
                return
            clave, archivo = ui.clave, None
        finally:
            pg.display.quit()
            pg.font.quit()
