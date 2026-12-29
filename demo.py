"""Synthetic scenes and test chords. No screen capture."""
from __future__ import annotations

import copy
import wave

import cv2
import numpy as np

from vision import aprender

DURACION = 20.0
PASOS = ("bosque", "mapa", "jefe", "vida_baja", "victoria")
ZONAS = {
    "bosque": [0.09, 0.25, 0.7, 0.45],
    "mapa": [0.37, 0.19, 0.26, 0.12],
    "jefe": [0.41, 0.08, 0.18, 0.09],
    "vida_baja": [0.05, 0.9, 0.25, 0.025],
    "victoria": [0.35, 0.42, 0.3, 0.14],
}


def cuadro(segundos):
    """Render a health bar, landscape and test labels at 800 × 400."""
    paso = PASOS[min(len(PASOS) - 1, int(segundos // 4))]
    img = np.full((400, 800, 3), (88, 58, 49), np.uint8)
    for y, color, semilla in [(170, (74, 117, 66), 14), (245, (57, 88, 40), 62),
                              (315, (38, 61, 28), 3)]:
        rng = np.random.default_rng(semilla)
        cv2.rectangle(img, (0, y), (800, 400), color, -1)
        for x in range(-10, 840, 35):
            picos = np.array([[x-37, y+8], [x, y-rng.integers(58, 136)], [x+37, y+8]], np.int32)
            cv2.fillConvexPoly(img, picos, color)
    cv2.rectangle(img, (38, 358), (241, 371), (12, 14, 19), -1)
    vida = 20 if paso == "vida_baja" else 100
    img[360:370, 40:40+2*vida] = (64, 61, 221)
    if paso == "mapa":
        cv2.rectangle(img, (165, 70), (635, 330), (48, 91, 123), -1)
        cv2.putText(img, "MAP", (320, 112), 0, 1.3, (228, 243, 254), 3)
    if paso in ("jefe", "vida_baja"):
        cv2.rectangle(img, (200, 70), (600, 79), (30, 41, 180), -1)
        cv2.putText(img, "BOSS", (356, 60), 0, 1, (215, 218, 248), 2)
    if paso == "victoria":
        cv2.putText(img, "VICTORY", (307, 211), 0, 1.3, (80, 219, 255), 3)
    return img


def ajustes(cfg):
    local = copy.deepcopy(cfg)
    for escena in local["escenas"].values():
        escena["muestras"] = []
    for i, clave in enumerate(PASOS):
        escena = local["escenas"][clave]
        img = cuadro(0 if clave == "vida_baja" else i*4)
        escena["muestras"] = [aprender(img, ZONAS[clave], escena["tipo"])]
    local.update(vida_baja_pct=25, recuperacion_pct=35, fps=6,
                 estabilidad_s={"interfaz": 0.33, "ambiente": 1.0, "salida": 1.0})
    return local


def acordes(carpeta):
    """Generate original test tones to check the mix without local tracks."""
    pistas = {}
    fs = 44100
    t = np.arange(4 * fs) / fs
    for i, (base, notas) in enumerate([
        (146.83, [0, 7, 12, 15, 14, 12, 7, 3]),
        (174.61, [0, 7, 12, 16, 19, 16, 12, 7]),
        (110.00, [0, 0, 7, 0, 8, 7, 3, 0]),
        (123.47, [0, 12, 1, 12, 0, 12, 1, 12]),
        (196.00, [0, 4, 7, 12, 16, 19, 12, 7]),
    ]):
        onda = 0.12 * np.sin(np.pi * base * t)
        for j, nota in enumerate(notas):
            local = np.maximum(0, t-j/2)
            fase = np.pi * 2 * base * 2**(nota/12) * local
            env = np.minimum(1, local*65) * np.exp(-local*3.2)
            onda += env * (0.26*np.sin(fase) + 0.07*np.sin(2*fase))
        onda *= np.clip(np.minimum(t, 4-t)*12, 0, 1)
        nombre = f"Demo {i+1} · {('Forest', 'Map', 'Boss', 'Low health', 'Victory')[i]}"
        ruta = carpeta / f"demo-{i}.wav"
        with wave.open(str(ruta), "wb") as wav:
            wav.setparams((1, 2, fs, 0, "NONE", ""))
            wav.writeframes((onda*32767).astype("<i2").tobytes())
        pistas[PASOS[i]] = (nombre, ruta)
    return pistas
