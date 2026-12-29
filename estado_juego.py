"""Detect combat and safe zone alerts below the compass on the Spanish HUD.

hud_partida.npz stores only the contrast patterns of icons and lettering
(30 × 21 and 40 × 21) from two reviewed screenshots at a width of 640 px.
These alerts identify player activity independently of biome or enemy type.
"""
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np


RUTA = Path(__file__).resolve().parent / "models" / "hud_partida.npz"


@lru_cache(maxsize=1)
def _plantillas():
    try:
        with np.load(RUTA, allow_pickle=False) as f:
            muestras = (f["combate"], f["segura"])
        if any(t.shape != (21, w) or t.dtype != np.float32 or not np.isfinite(t).all()
               for t, w in zip(muestras, (30, 40))):
            return None
        return muestras
    except (ValueError, KeyError, OSError, EOFError, BadZipFile):
        return None


def _contraste(recorte):
    gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detalle = gris - cv2.GaussianBlur(gris, (5, 5), 1.2)
    return detalle / (cv2.GaussianBlur(abs(detalle), (5, 5), 1.2) + 6)


def estado_juego(img_bgr):
    """Return 'combate' or 'segura', or None if the alert is unclear."""
    if (not isinstance(img_bgr, np.ndarray) or img_bgr.ndim != 3
            or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8):
        return None
    alto, ancho = img_bgr.shape[:2]
    if ancho < 480 or not .35 <= alto / ancho <= 1.2:
        return None
    muestras = _plantillas()
    if muestras is None:
        return None
    # Preserve the horizontal scale of the HUD as window height changes.
    y0, y1 = round(.09 * alto), round(.255 * alto)
    x0, x1 = round(7 * ancho / 16), round(9 * ancho / 16)
    mini = cv2.resize(img_bgr[y0:y1, x0:x1], (80, round((y1-y0)*640/ancho)),
                      interpolation=cv2.INTER_AREA)
    contraste = _contraste(mini)
    scores = []
    for muestra in muestras:
        coincidencia = cv2.matchTemplate(contraste, muestra, cv2.TM_CCORR_NORMED)
        # Allow up to four pixels of horizontal drift from the center column.
        centro = coincidencia.shape[1] // 2
        scores.append(float(coincidencia[:, centro-4:centro+5].max()))
    if max(scores) < .56 or abs(scores[0] - scores[1]) < .10:
        return None
    return "combate" if scores[0] > scores[1] else "segura"
