"""Locate the Derelict health bar using the adjacent colored bars."""
from __future__ import annotations

import cv2
import numpy as np


def _color(img, rgb, tolerancia):
    objetivo = np.asarray(rgb[::-1], dtype=np.int16)
    a = np.clip(objetivo-tolerancia, 0, 255).astype("uint8")
    b = np.clip(objetivo+tolerancia, 0, 255).astype("uint8")
    return cv2.inRange(img, a, b)


def _segmentos(mascara, minimo, ancho):
    """Find dense horizontal segments, excluding nameplates and icons."""
    kernel = np.ones((1, max(2, int(minimo))), np.uint8)
    lineas = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel, anchor=(-1, -1))
    stats = cv2.connectedComponentsWithStats(lineas, connectivity=8)[2][1:]
    for x, y, w, h, area in stats:
        if (w >= minimo and h <= ancho * .014 and w >= h * 4 and
                area >= w * h * .6 and .018*ancho < x < .23*ancho):
            yield float(x), float(y + (h-1)/2), float(w)


def localizar_vida(imagen, muestra):
    """Track the staggered red, blue and green bars as their position and scale change.

    Calibrate the reference length at full health. The two other bars
    serve only to locate the left edges and estimate scale.
    """
    alto, ancho = imagen.shape[:2]
    roi = imagen[:round(alto * .40), :round(ancho * .55)]
    if min(roi.shape[:2]) < 16:
        return None
    b, g, r = cv2.split(roi)
    azul = _color(roi, muestra["azul"], 33)
    verde = _color(roi, muestra["verde"], 27)
    rojo = _color(roi, muestra["rgb"], muestra["tolerancia"])
    azul[cv2.subtract(b, r) < 33] = 0
    verde[(cv2.subtract(g, r) < 10) | (cv2.subtract(g, b) < 18)] = 0
    rojo[(cv2.subtract(r, g) < 64) | (cv2.subtract(r, b) < 70)] = 0

    paso_base = muestra["paso"] * ancho
    ancho_base = muestra["zona"][2] * ancho
    azules = list(_segmentos(azul, .022 * ancho, ancho))
    verdes = list(_segmentos(verde, .022 * ancho, ancho))
    opciones = []
    for xa, ya, wa in azules:
        for xv, yv, wv in verdes:
            paso = yv-ya
            if .54*paso_base < paso < 1.75*paso_base and abs(xa-xv-paso) < max(3, paso*.6):
                opciones.append((2, xa+(xa-xv), ya-paso, paso, xa-xv))
    # One secondary bar can still provide a rough reference if the other is empty.
    for n, barras in [(1, azules), (2, verdes)]:
        for x, y, w in barras:
            if w >= .05*ancho:
                opciones.append((1, x+n*paso_base, y-n*paso_base, paso_base, paso_base))
    if not opciones:
        return None
    mejor, vida = -1, None
    for evidencia, x, y, paso, paso_x in opciones:
        if y <= 0 or y > alto * .34:
            continue
        referencia = ancho_base
        if (evidencia == 2 and abs(paso_x-paso_base) > max(1, .14*paso_base)
                and (paso_x-paso_base)*(paso-paso_base) > 0):
            referencia *= (paso_x+paso)/(2*paso_base)
        # Allow for an antialiased edge on a full bar.
        radio = max(2, round(paso * .56))
        x0, x1 = max(0, round(x - radio)), round(x + referencia * 1.14)
        ventana = rojo[max(0, round(y-radio)):round(y+radio+1), x0:x1]
        if not ventana.size:
            continue
        filas = cv2.countNonZero(ventana)
        if filas < max(3, int(paso*.6)):
            continue
        columnas = (ventana > 0).sum(axis=0)
        llenas = np.flatnonzero(columnas >= max(1, paso * .17))
        if len(llenas) < 2 or abs(x0+llenas[0]-x) > radio:
            continue
        hueco = np.flatnonzero(np.diff(llenas) > max(2, paso*.35))
        if len(hueco):
            llenas = llenas[:hueco[0]+1]
        if len(llenas) < 2 or len(llenas) > referencia * 1.12:
            continue
        calidad = evidencia - abs(x0+llenas[0]-x)/(radio+1)
        if calidad > mejor:
            mejor = calidad
            vida = min(100, max(1, round((llenas[-1]-llenas[0]+1)*100 / referencia)))
    return vida
