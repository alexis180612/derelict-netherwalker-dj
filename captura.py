"""MSS captures pixels without accessing the game process."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import mss
import numpy as np

from vision import limites, recorte


def pantallas():
    with mss.MSS() as capturador:
        return [dict(m) for m in capturador.monitors[1:]]


def area_monitor(monitores, indice, zona):
    if not 1 <= indice <= len(monitores):
        raise ValueError(f"Monitor {indice} is unavailable. Use --monitors to list displays.")
    m = monitores[indice - 1]
    x, y, der, abajo = limites(m["width"], m["height"], zona)
    return dict(left=m["left"] + x, top=m["top"] + y, width=der - x, height=abajo - y)


def preparar(img, ancho_maximo):
    h, w = img.shape[:2]
    if w > ancho_maximo:
        img = cv2.resize(img, (ancho_maximo, max(1, round(h * ancho_maximo / w))),
                         interpolation=cv2.INTER_LINEAR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def leer_imagen(archivo, cfg, completa=False):
    datos = np.frombuffer(Path(archivo).read_bytes(), dtype=np.uint8)
    if not datos.size:
        raise ValueError("The image file is empty.")
    img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not open the image.")
    if not completa:
        img = recorte(img, cfg["ventana"])
    return preparar(img, cfg["ancho_maximo"])


def capturar(capturador, area, cfg):
    return preparar(np.asarray(capturador.grab(area)), cfg["ancho_maximo"])


def tomar(cfg, espera, completa=False):
    if espera:
        print(f"Return to the game. Capture starts in {espera:g} s…", flush=True)
        time.sleep(espera)
    with mss.MSS() as sct:
        zona = [0, 0, 1, 1] if completa else cfg["ventana"]
        area = area_monitor(sct.monitors[1:], cfg["monitor"], zona)
        return capturar(sct, area, cfg)
