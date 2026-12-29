"""Local calibration and demo classification for BGR uint8 images."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np


def limites(ancho, alto, zona):
    x, y, w, h = zona
    izq = min(ancho - 1, max(0, round(x * ancho)))
    arriba = min(alto - 1, max(0, round(y * alto)))
    der = min(ancho, max(izq + 1, round((x + w) * ancho)))
    abajo = min(alto, max(arriba + 1, round((y + h) * alto)))
    return izq, arriba, der, abajo


def recorte(imagen, zona):
    alto, ancho = imagen.shape[:2]
    x, y, der, abajo = limites(ancho, alto, zona)
    return imagen[y:abajo, x:der]


def _reducir(img, maximo=200):
    h, w = img.shape[:2]
    factor = min(1, maximo / max(h, w))
    if factor == 1:
        return img
    return cv2.resize(img, (max(1, round(w * factor)), max(1, round(h * factor))))


def _dominante(img):
    pix = _reducir(img).reshape(-1, 3)
    b, g, r = (pix.astype(np.int32) // 24).T
    indices = 121 * r + 11 * g + b
    bloque = np.bincount(indices).argmax()
    return np.median(pix[indices == bloque], axis=0).astype(int)[::-1].tolist()


def _histograma(h, s, v):
    # Use 12 hues at four brightness levels plus four grays to keep black separate from red.
    grupo = np.where((s < 42) | (v < 32), 12, ((h + 7) // 15) % 12)
    indice = grupo * 4 + v // 64
    hist = np.bincount(indice.ravel(), minlength=52)
    return (hist / hist.sum()).astype(np.float32)


def _paleta(img):
    return _histograma(*cv2.split(cv2.cvtColor(_reducir(img), cv2.COLOR_BGR2HSV)))


def _forma(img):
    mini = cv2.resize(img, (36, 12), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(mini, cv2.COLOR_BGR2GRAY).ravel()


def _mascara(img, rgb, tol):
    bgr = np.array(rgb[::-1], dtype=np.int16)
    lo = (bgr - tol).clip(0, 255).astype(np.uint8)
    hi = (bgr + tol).clip(0, 255).astype(np.uint8)
    return cv2.inRange(img, lo, hi) > 0


def aprender(imagen, zona, modo):
    """Build a JSON sample from normalized [x, y, width, height] coordinates."""
    zona = [round(float(n), 6) for n in zona]
    img = recorte(imagen, zona)
    h, w = img.shape[:2]
    if min(h, w) < 2 or w * h < 20:
        raise ValueError("Select a larger area.")
    m = dict(modo=modo, zona=zona, rgb=_dominante(img))
    if modo == "ambiente":
        m.update(firma=_paleta(img).astype(float).round(5).tolist(), umbral=0.81)
    elif modo == "interfaz":
        forma = _forma(img)
        if forma.std() < 9:
            raise ValueError("Include an icon or switch to Color.")
        m.update(firma=forma.tolist(), umbral=0.79)
    elif modo in ("color", "vida"):
        if modo == "vida" and w < 3 * h:
            raise ValueError("Select a full horizontal bar.")
        tol = 42 if modo == "vida" else 28
        mask = _mascara(img, m["rgb"], tol)
        cobertura = (mask.mean(axis=0) >= 0.35).mean() if modo == "vida" else mask.mean()
        if modo == "vida" and cobertura < 0.68:
            raise ValueError("Select only the fill at 100% health.")
        m.update(tolerancia=tol, cobertura=max(0.001, round(float(cobertura), 4)), umbral=0.76)
    else:
        raise ValueError("Unknown sample type.")
    return m


def _comparar_paletas(img, referencia):
    # Preserve the existing 52-bin signatures. Small lighting changes can
    # shift the brightness bin of an entire landscape.
    h, s, v = cv2.split(cv2.cvtColor(_reducir(img), cv2.COLOR_BGR2HSV))

    def comparar(brillo):
        return float(np.sqrt(_histograma(h, s, brillo) * referencia).sum())

    mejor = comparar(v)
    if mejor < 0.94:
        for ajuste in (-18, 18):
            # cv2.add clamps to [0, 255] to prevent uint8 overflow.
            mejor = max(mejor, 0.94 * comparar(cv2.add(v, ajuste)))
    return min(1.0, mejor)


def _comparar_icono(img, firma):
    # Allow shifts of up to two template cells.
    actual = _forma(img).astype(np.float32).reshape(12, 36)
    patron = firma.reshape(12, 36)
    margen = cv2.copyMakeBorder(actual, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
    corr = cv2.matchTemplate(margen, patron, cv2.TM_CCOEFF_NORMED)
    _, pico, _, (x, y) = cv2.minMaxLoc(corr)
    error = float(np.abs(margen[y:y+12, x:x+36] - patron).mean())
    return max(0.0, min(1.0, 0.77 * pico + 0.23 * max(0.0, 1 - error / 110)))


def similitud(img, m):
    """Return a visual similarity score from 0 to 1, independent of statistical probability."""
    if m["modo"] == "color":
        cobertura = _mascara(_reducir(img), m["rgb"], m["tolerancia"]).mean()
        return min(1.0, float(cobertura) / m["cobertura"])
    firma = np.asarray(m["firma"], dtype=np.float32)
    if m["modo"] == "ambiente":
        return _comparar_paletas(img, firma)
    return _comparar_icono(img, firma)


def medir_vida(imagen, m):
    """Measure filled columns in a bar calibrated at full health."""
    img = recorte(imagen, m["zona"])
    columnas = _mascara(img, m["rgb"], m["tolerancia"]).mean(axis=0) >= 0.35
    # A hidden HUD should never count as a defeat.
    if columnas.sum() < max(2, len(columnas) * 0.012):
        return None
    # Require an edge contact to ignore similar colors near the center.
    margen = max(1, round(len(columnas) * 0.06))
    if not (columnas[:margen].any() or columnas[-margen:].any()):
        return None
    return min(100, max(1, round(float(columnas.mean()) * 100 / m["cobertura"])))


def _entorno(imagen):
    """Return the best game area match and its coverage threshold."""
    # Exclude the HUD at the edges and the avatar in the center.
    # Favor vegetation and terrain on either side.
    vista = _reducir(recorte(imagen, (0.06, 0.22, 0.88, 0.56)), 224)
    h, s, v = cv2.split(cv2.cvtColor(vista, cv2.COLOR_BGR2HSV))
    if v.std() < 5 or min(v.shape) < 3:
        return None, "Uniform image. Check the monitor and game area."
    # A terminal or menu often has large flat regions split by text.
    # Avoid classifying these areas as caverns.
    frecuencias = np.bincount(v.ravel(), minlength=256)
    planos = np.partition(frecuencias, -3)[-3:].sum() / v.size
    if planos > 0.60:
        contraste = np.abs(v.astype(np.int16) - int(frecuencias.argmax())) >= 52
        areas = cv2.connectedComponentsWithStats(contraste.astype(np.uint8))[2][1:, 4]
        centro = recorte(v, (0.24, 0.1, 0.52, 0.8))
        panel = (centro == frecuencias.argmax()).mean() > 0.96 and planos < 0.98
        if (areas < 80).sum() >= 8 or panel:
            return None, "Possible menu or desktop. Check the game area."
    visibles = (s >= 43) & (v >= 37)
    zona = np.ones(v.shape, dtype=bool)
    recorte(zona, (0.39, 0.47, 0.22, 0.53))[:] = False
    cantidad = zona.sum()

    def apoyo(mascara):
        return float(np.count_nonzero(mascara & zona) / cantidad)

    oscuro = apoyo(v < 64)
    arboles = apoyo(visibles & (h >= 29) & (h < 84))
    agua = apoyo(visibles & (h >= 84) & (h <= 114) & (v > 75))
    nieve = apoyo((s < 58) & (v > 178))
    piedra = apoyo((s < 53) & (v >= 62) & (v <= 178))
    cristales = apoyo((h >= 105) & (h <= 158) & (s > 85) & (v > 122))
    fuego = apoyo((h >= 5) & (h <= 25) & (s >= 100) & (v >= 128))
    # Distinguish reflections on rock or shadows from a body of water.
    reglas = [
        ("bosque", arboles, 0.20), ("agua", agua, 0.28), ("nieve", nieve, 0.36),
        ("ruinas", piedra, 0.39), ("oscuridad", oscuro, 0.62),
    ]
    if oscuro >= 0.25 or piedra >= 0.32:
        reglas.append(("cristales", cristales, 0.065))
        reglas.append(("pueblo", fuego, 0.08))
    candidato = max(reglas, key=lambda r: r[1] / r[2])
    return candidato, ""


def estimar_ambiente(imagen):
    """Estimate an environment from the palette alone, without identifying exact locations."""
    candidato, _ = _entorno(imagen)
    if candidato and candidato[1] >= candidato[2]:
        return candidato[:2]
    return None


def _barra_jefe(imagen, zona_vida=None):
    """Find a centered red horizontal bar independently of player health."""
    vista = _reducir(imagen, 960)
    alto, ancho = vista.shape[:2]
    if ancho < 120 or alto < 80:
        return None
    for inicio, fin in ((0.035, 0.24), (0.73, 0.945)):
        y0, y1 = round(inicio * alto), round(fin * alto)
        franja = vista[y0:y1]
        h, s, v = cv2.split(cv2.cvtColor(franja, cv2.COLOR_BGR2HSV))
        rojo = ((h <= 8) | (h >= 172)) & (s >= 102) & (v >= 90)
        if zona_vida:
            x, y, der, abajo = limites(ancho, alto, zona_vida)
            rojo[max(0, y-y0):max(0, abajo-y0), x:der] = False
        if rojo.sum() < ancho * 0.42:
            continue
        # Require a continuous band with both edges visible. Exclude
        # media progress bars and corner indicators.
        kernel = np.ones((1, max(6, ancho // 20)), np.uint8)
        bandas = cv2.morphologyEx(rojo.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        contornos, _ = cv2.findContours(bandas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contorno in contornos:
            x, y, w, alt = cv2.boundingRect(contorno)
            if not (0.27 * ancho <= w <= 0.82 * ancho and abs(2*x + w - ancho) <= 0.16 * ancho):
                continue
            if not (2 <= alt <= 0.04 * alto and w >= 11 * alt and 0 < y < len(rojo)-alt):
                continue
            relleno = float(rojo[y:y+alt, x:x+w].mean())
            bordes = rojo[[y-1, y+alt], x:x+w].mean()
            if relleno >= 0.77 and bordes < 0.12:
                return relleno
    return None


@dataclass(frozen=True)
class Lectura:
    clave: str
    valor: float | None
    origen: str
    vida: int | None = None
    pendiente: str = ""


class Detector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.escenas = cfg["escenas"]
        self.baja = False
        self.anterior = None
        self.ultimo_hp = -100.0
        self.en_combate_hasta = -1.0
        self.estable = None
        self.candidata = None
        self.desde = 0.0
        self.historial = deque(maxlen=1024)
        self.detalle = ""

    def _vida(self, img, ahora):
        muestras = self.escenas["vida_baja"]["muestras"]
        if muestras and muestras[-1].get("ancla") == "derelict":
            from hud import localizar_vida
            hp = localizar_vida(img, muestras[-1])
        else:
            hp = medir_vida(img, muestras[-1]) if muestras else None
        if hp is not None:
            if self.anterior is not None and ahora - self.ultimo_hp < 1.2 and self.anterior - hp >= 5:
                self.en_combate_hasta = ahora + self.cfg["combate_por_dano_s"]
            self.anterior, self.ultimo_hp = hp, ahora
            if hp <= self.cfg["vida_baja_pct"]:
                self.baja = True
            elif hp >= self.cfg["recuperacion_pct"]:
                self.baja = False
        elif ahora - self.ultimo_hp > 1.0:
            self.baja, self.anterior = False, None
        return hp

    def observar(self, img, ahora):
        hp = self._vida(img, ahora)
        self.detalle = ""
        cercanos = []
        activos = []
        if hp is not None and self.baja:
            activos.append(Lectura("vida_baja", None, "Health bar"))
        if ahora < self.en_combate_hasta and hp is not None:
            activos.append(Lectura("combate", None, "Recent damage"))
        for clave, escena in self.escenas.items():
            if escena["tipo"] in ("base", "vida"):
                continue
            for m in escena["muestras"]:
                valor = similitud(recorte(img, m["zona"]), m)
                if valor >= m["umbral"]:
                    origen = {"interfaz": "Icon", "ambiente": "Palette", "color": "Color"}[m["modo"]]
                    activos.append(Lectura(clave, valor, origen))
                elif valor > 0:
                    cercanos.append((clave, valor, m["umbral"]))
        if self.cfg.get("estimar_jefe", True) and "jefe" in self.escenas:
            muestras = self.escenas["vida_baja"]["muestras"]
            barra = _barra_jefe(img, muestras[-1]["zona"] if muestras else None)
            if barra and not any(r.clave == "jefe" for r in activos):
                activos.append(Lectura("jefe", barra, "Estimated bar"))
        if activos:
            mejor = max(activos, key=lambda r: (self.escenas[r.clave]["prioridad"], r.valor or 0))
            self.detalle = mejor.origen
            return replace(mejor, vida=hp)
        if self.cfg["estimar_ambiente"]:
            auto, self.detalle = _entorno(img)
            if auto and auto[0] in self.escenas:
                clave, valor, umbral = auto
                if valor >= umbral:
                    self.detalle = f"{self.escenas[clave]['nombre']} {valor:.0%} · minimum {umbral:.0%}"
                    return Lectura(clave, valor, "Estimated color", hp)
                cercanos.append(auto)
        if not self.detalle and cercanos:
            clave, valor, umbral = max(cercanos, key=lambda r: r[1] / r[2])
            self.detalle = f"{self.escenas[clave]['nombre']} {valor:.0%} · minimum {umbral:.0%}"
        if not self.detalle:
            self.detalle = "No recognizable signal. Check calibration."
        return Lectura("exploracion", None, "No match", hp)

    def procesar(self, img, ahora):
        lectura = self.observar(img, ahora)
        self.historial.append((ahora, lectura.clave))
        if not self.estable or self.estable.clave == lectura.clave:
            self.estable, self.candidata = lectura, None
            return lectura
        if self.candidata != lectura.clave:
            self.candidata, self.desde = lectura.clave, ahora
        actual = self.escenas[self.estable.clave]["tipo"]
        nuevo = self.escenas[lectura.clave]["tipo"]
        modo = "interfaz" if nuevo in ("vida", "interfaz") else "ambiente"
        if modo == "ambiente" and actual in ("vida", "interfaz"):
            modo = "salida"
        espera = self.cfg["estabilidad_s"][modo]
        # Allow brief obstructions while filtering out isolated flashes.
        # Elapsed time also covers capture at very low frame rates.
        votos = [k for t, k in self.historial if ahora - t <= espera]
        apoyo = votos.count(lectura.clave) / len(votos)
        suficiente = (len(votos) >= 3 and apoyo >= 0.70
                      and ahora - self.historial[0][0] >= espera)
        if ahora - self.desde >= espera or suficiente:
            self.estable, self.candidata = lectura, None
            self.historial.clear()
            return lectura
        self.detalle = f"{self.escenas[lectura.clave]['nombre']} · {apoyo:.0%} of votes · {espera:g} s"
        return replace(self.estable, vida=lectura.vida, pendiente=lectura.clave)
