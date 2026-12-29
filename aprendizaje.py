"""Local sampling, labeling and retraining without keyboard listeners."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, Full, Queue
from uuid import uuid4

import cv2

from almacen_auto import MAXIMO, guardar
from biblioteca import RAIZ
from etiquetas import ENTORNOS
from presencia import en_juego

INTERVALO = 4.
LOTE = 20
UMBRAL = .90
DUDAS = "_dudas"
AUSENCIA_S = 60.
FINALES = frozenset({"muerte", "victoria"})


def segura(red):
    """Training needs stronger evidence than music selection."""
    if not (red.aceptada and red.confianza >= UMBRAL and red.similitud >= .74):
        return False
    if ((getattr(red, "estado_hud", None), red.propuesta) in
            (("combate", "combate"), ("segura", "descanso"))):
        return True
    # Prevent a prediction from becoming its own training reference.
    # New scenes need independent confirmation.
    revisadas = red.meta.get("revisadas")
    if revisadas is not None:
        return revisadas.get(red.propuesta, 0) >= 2
    # Older models did not record how each image was collected.
    return red.propuesta not in FINALES and not red.meta.get("fotos_auto")


def fotos_auto(raiz, escenas):
    """Store relative image IDs in the model without embedding the images."""
    return {p.relative_to(raiz).as_posix() for clave in (*escenas, DUDAS)
            for p in (raiz / clave).glob("auto-*/*.jpg")
            if p.is_file() and not p.is_symlink()}


def lanzar(raiz, modelo, device):
    """Keep the training process alive when the app closes or receives Ctrl+C."""
    cmd = [sys.executable, "-B", "-u", "-X", "utf8", str(RAIZ / "train_vision.py"),
           "--automatic", "--dataset", str(raiz), "--output", str(modelo),
           "--device", device, "--max-per-class", str(MAXIMO), "--batch-size", "8"]
    opciones = (dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW)
                if os.name == "nt" else dict(start_new_session=True))
    return subprocess.Popen(cmd, cwd=RAIZ, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.STDOUT, close_fds=True, **opciones)


@dataclass
class Candidato:
    instante: float
    clave: str | None
    antes: object
    imagen: object
    propuesta: str | None = None


def compactar(imagen):
    alto, ancho = imagen.shape[:2]
    escala = min(1., 640 / max(alto, ancho))
    return cv2.resize(imagen, (max(1, round(ancho*escala)), max(1, round(alto*escala))),
                      interpolation=cv2.INTER_AREA)


class Muestreo:
    """Keep two recent frames and apply one sampling interval across all scenes."""
    def __init__(self, cfg, inicio):
        self.cfg = cfg
        self.proximo = inicio + INTERVALO
        self.ultimo = None
        self.previo = None
        self.comprobar = inicio
        self.visible = False

    def observar(self, img, lectura, red, ahora):
        if ahora < self.comprobar:
            return None
        self.comprobar = ahora + .35
        self.visible = (getattr(red, "estado_hud", None) in ("segura", "combate")
                        or en_juego(img, self.cfg, lectura.vida))
        if not self.visible:
            self.previo = None
            return None
        # The previous percentage can stay visible while a change is pending.
        clave = red.propuesta if segura(red) else None
        if clave and (lectura.pendiente or lectura.clave != clave):
            self.previo = None
            return None
        if clave and clave == self.ultimo:
            self.previo = None
            return None
        if ahora < self.proximo - 1.:
            return None
        actual = compactar(img)
        anterior, self.previo = self.previo, (ahora, clave, actual)
        if not anterior or anterior[1] != clave or ahora - anterior[0] > 1.6:
            return None
        if ahora < self.proximo:
            return None
        self.proximo, self.previo = ahora + INTERVALO, None
        self.ultimo = clave
        return Candidato(ahora, clave, anterior[2], actual,
                         red.propuesta if red.aceptada else None)


class Aprendizaje:
    """Run disk writes, TinyCLIP and training outside the capture loop."""
    def __init__(self, cfg, red, inicio, raiz=None, modelo=None):
        self.cfg = cfg
        self.raiz = Path(raiz or RAIZ / "dataset")
        self.modelo = Path(modelo or RAIZ / "models" / "derelict_net.pt")
        self.muestreo = Muestreo(cfg, inicio)
        self.sesion = uuid4().hex[:12]
        self.cola = Queue(maxsize=1)
        self.fin = threading.Event()
        self.fin_partida = threading.Event()
        self.visto = None
        self.etiquetador = None
        self.apoyo = None
        self.nueva_red = None
        self.en_curso = None
        self.enviadas = set()
        self.entrenadas = set(red.meta.get("fotos_auto", [])) if isinstance(red.meta, dict) else set()
        self.pendientes = fotos_auto(self.raiz, cfg["escenas"]) - self.entrenadas
        self.firma = self._firma()
        self.ultima_revision = 0.
        self.ultimo_error = None
        self.guardadas = self.dudas = 0
        self.mensaje = "Waiting for the Derelict HUD"
        self.hilo = threading.Thread(target=self._trabajo, name="aprendizaje", daemon=False)

    def _firma(self):
        try:
            st = self.modelo.stat()
            return st.st_mtime_ns, st.st_size, st.st_ino
        except OSError:
            return None

    @property
    def estado(self):
        nota = self.mensaje
        if self.en_curso:
            nota = "Training…"
        elif not self.ultimo_error:
            if not self.muestreo.visible:
                nota = "Waiting for the Derelict HUD"
            elif self.mensaje == "Waiting for the Derelict HUD":
                nota = "Watching the scene"
        return f"{len(self.pendientes)}/{LOTE} new · {self.dudas} uncertain · {nota}"

    def __enter__(self):
        self.hilo.start()
        return self

    def __exit__(self, *_):
        self.fin.set()
        # Drain the single-frame queue. Training runs in a separate process.
        self.hilo.join()
        if self.en_curso:
            print("  Training in the background. See models/last_training.txt for the report.", flush=True)
        elif self.ultimo_error:
            print(f"  Learning · {self.mensaje}", flush=True)

    def actualizar(self, red):
        # Swap models between frames to avoid interrupting inference.
        if self.nueva_red is not None:
            nueva = self.nueva_red
            self.nueva_red = None
            nueva.estable = red.estable
            nueva.ultima_segura = red.ultima_segura
            return nueva
        return red

    def observar(self, img, lectura, red, ahora):
        muestra = self.muestreo.observar(img, lectura, red, ahora)
        if self.muestreo.visible:
            self.visto = ahora
        else:
            self.apoyo = None
            # Process the remaining batch once when Roblox closes and the DJ stays open.
            if self.visto is not None and ahora - self.visto >= AUSENCIA_S:
                self.visto = self.muestreo.ultimo = None
                self.fin_partida.set()
        if muestra:
            try:
                self.cola.put_nowait(muestra)
            except Full:
                self.mensaje = "Processing the previous sample"
        if lectura.clave in FINALES:
            # Remaining health rules out defeat. An outcome also requires
            # reviewed examples and evidence in the current frame.
            con_vida = lectura.clave == "muerte" and (lectura.vida or 0) > 0
            if con_vida or lectura.clave != red.propuesta or not segura(red):
                return replace(lectura, clave="exploracion", valor=None,
                               origen="Unconfirmed outcome", pendiente="")
        # Play music for a new scene while gathering the first batch.
        apoyo = self.apoyo
        if (apoyo and self.muestreo.visible and not red.aceptada and
                0 <= ahora - apoyo[0] < 6):
            return replace(lectura, clave=apoyo[1], valor=apoyo[2],
                           origen="TinyCLIP · provisional", pendiente="")
        return lectura

    def _etiquetar(self, muestra):
        self.apoyo = None
        if muestra.clave:
            # Only reviewed examples can teach the model about victory or defeat.
            return DUDAS if muestra.clave in FINALES else muestra.clave
        if self.etiquetador is None:
            from etiquetas import Etiquetador
            self.etiquetador = Etiquetador()
        a, s = self.etiquetador.sugerir(muestra.antes)
        b, t = self.etiquetador.sugerir(muestra.imagen)
        if (a == b and a in ENTORNOS and a in self.cfg["escenas"] and
                min(s, t) >= .65 and muestra.propuesta in (None, a)):
            self.apoyo = (muestra.instante, a, min(s, t))
            return a
        return DUDAS

    def _procesar(self, muestra):
        clave = self._etiquetar(muestra)
        ruta = guardar(self.raiz, clave, muestra.imagen, self.sesion)
        if ruta is None:
            self.mensaje = "Duplicate or scene limit reached"
            return
        self.pendientes.add(ruta.relative_to(self.raiz).as_posix())
        self.guardadas += 1
        self.dudas += int(clave == DUDAS)
        self.mensaje = ("Uncertain label" if clave == DUDAS else
                        self.cfg["escenas"][clave]["nombre"])
        self.ultimo_error = None

    def _entrenar(self, cierre=False):
        if not self.pendientes:
            return
        if self.en_curso and not (cierre and self.pendientes - self.enviadas):
            return
        if not cierre and (len(self.pendientes) < LOTE or self.ultimo_error is not None):
            return
        self.en_curso = lanzar(self.raiz, self.modelo, self.cfg.get("_device", "auto"))
        self.enviadas = set(self.pendientes)

    def _revisar(self):
        if self.en_curso:
            codigo = self.en_curso.poll()
            if codigo is not None:
                self.en_curso = None
                if codigo:
                    self.ultimo_error = codigo
                    self.mensaje = "Training failed · check the report"
                elif self.enviadas.intersection(self.pendientes) and self._firma() == self.firma:
                    self.ultimo_error = "unchanged"
                    self.mensaje = "No new weights · check the report"
        firma = self._firma()
        if firma is not None and firma != self.firma:
            from red_vision import DetectorRed
            self.firma = firma
            candidata = DetectorRed(self.cfg, self.modelo, self.cfg.get("_device", "auto"))
            self.entrenadas = set(candidata.meta.get("fotos_auto", []))
            self.pendientes = fotos_auto(self.raiz, self.cfg["escenas"]) - self.entrenadas
            self.nueva_red = candidata
            self.apoyo = None
            self.mensaje = f"Model updated · {len(candidata.clases)} scenes"
            self.ultimo_error = None
        if self.fin_partida.is_set() and not self.en_curso and self.cola.empty():
            self.fin_partida.clear()
            self._entrenar(cierre=True)
        else:
            self._entrenar()

    def _trabajo(self):
        while not self.fin.is_set() or not self.cola.empty():
            try:
                try:
                    muestra = self.cola.get(timeout=.2)
                except Empty:
                    muestra = None
                if muestra:
                    self._procesar(muestra)
                ahora = time.monotonic()
                if muestra or ahora - self.ultima_revision >= 1:
                    self.ultima_revision = ahora
                    self._revisar()
            except Exception as exc:
                # Keep music playing through file system or helper errors.
                self.ultimo_error = type(exc).__name__
                self.mensaje = f"{self.ultimo_error} · {str(exc)[:55]}"
        try:
            self._revisar()
            self._entrenar(cierre=True)
        except Exception as exc:
            self.ultimo_error = type(exc).__name__
            self.mensaje = f"Could not start training · {str(exc)[:60]}"
