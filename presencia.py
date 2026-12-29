"""Check for the Derelict HUD before saving a captured frame."""
from __future__ import annotations

import cv2
import numpy as np

from hud import localizar_vida


def _inventario(img):
    """Find a central gold line with at least three aligned inventory slots."""
    alto, ancho = img.shape[:2]
    inferior = img[round(.64 * alto):, round(.26 * ancho):round(.74 * ancho)]
    hsv = cv2.cvtColor(inferior, cv2.COLOR_BGR2HSV)
    dorado = cv2.inRange(hsv, (15, 91, 175), (29, 230, 255))
    unido = cv2.morphologyEx(dorado, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contornos, _ = cv2.findContours(unido, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lineas, casillas = [], []
    for contorno in contornos:
        x, y, w, h = cv2.boundingRect(contorno)
        centro = x + w / 2
        if (.11 * ancho <= w <= .28 * ancho and w >= 12 * h
                and abs(centro - inferior.shape[1] / 2) < ancho * .055):
            lineas.append((centro, y + h, w))
        elif (.024 * ancho <= w <= .065 * ancho and .80 <= w / h <= 1.22
              and .06 <= cv2.countNonZero(dorado[y:y+h, x:x+w]) / (w*h) < .62):
            casillas.append((centro, y, w))
    for centro, base, largo in lineas:
        fila = [(x, y, w) for x, y, w in casillas if
                abs(x - centro) < .85 * largo and .08*w <= y-base <= .58*w
                and 3 <= largo/w <= 6]
        for _, y, w in fila:
            if sum(abs(y-yi) < .13*w and abs(w-wi) < .17*w for _, yi, wi in fila) >= 3:
                return True
    return False


def en_juego(imagen_bgr, cfg, vida=None):
    """Check the current frame even when the panel retains a previous reading."""
    if (not isinstance(imagen_bgr, np.ndarray) or imagen_bgr.ndim != 3
            or imagen_bgr.shape[2] != 3 or imagen_bgr.dtype != np.uint8
            or min(imagen_bgr.shape[:2]) < 100):
        return False
    muestras = cfg.get("escenas", {}).get("vida_baja", {}).get("muestras", [])
    # A manually selected strip could match another app. Verify the stepped
    # layout of the three bars in this frame.
    if muestras and muestras[-1].get("ancla") == "derelict":
        if localizar_vida(imagen_bgr, muestras[-1]) is not None:
            return True
    return _inventario(imagen_bgr)
