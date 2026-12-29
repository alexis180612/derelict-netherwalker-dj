"""Shared MobileNetV3-Small preprocessing, weights and temporal smoothing."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import math
import os
import pickle
import shutil
import tempfile

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from biblioteca import RAIZ
from almacen_auto import bloqueo
from scene_features import encode, predict, validate_context
from estado_juego import estado_juego
from menus import menu_scene
from vision import Lectura

MODELO = RAIZ / "models" / "derelict_net.pt"
DATOS = RAIZ / "dataset"
FORMATO = "derelict-mobilenet-v3-small-1"
LADO = 224
DIM = 576
MEDIA = np.array([.485, .456, .406], np.float32)
DESV = np.array([.229, .224, .225], np.float32)


def ensure_starter():
    """Initialize a clean checkout without overwriting a local checkpoint."""
    starter = MODELO.with_name("starter.pt")
    if MODELO.exists() or not starter.is_file():
        return
    with bloqueo(MODELO.parent):
        if MODELO.exists():
            return
        with tempfile.NamedTemporaryFile(dir=MODELO.parent, suffix=".tmp", delete=False) as f:
            pending = Path(f.name)
        try:
            shutil.copyfile(starter, pending)
            os.replace(pending, MODELO)
        finally:
            pending.unlink(missing_ok=True)


def game_events(classes, reviewed):
    return {cue: scene for cue, scene in (("combate", "combate"), ("segura", "descanso"))
            if scene in classes and reviewed.get(scene, 0) >= 2}


def game_cue(image, classes, events):
    # The safe-zone notice can still be visible behind a shop or travel menu.
    menu = menu_scene(image) if "inventario" in classes or "mapa" in classes else None
    if menu in classes:
        return menu, menu
    cue = estado_juego(image) if events else None
    return cue, events.get(cue)


def scene_probabilities(prob, classes, events):
    if events and len(events) < len(classes):
        prob = prob.clone()
        for scene in events.values():
            prob[:, classes.index(scene)] = 0.
        prob /= prob.sum(1, keepdim=True).clamp_min(1e-9)
    return prob


def dispositivo(pedido="auto"):
    if pedido not in ("auto", "cuda", "mps", "cpu"):
        raise ValueError("Choose auto, cuda, mps or cpu.")
    cuda = torch.cuda.is_available()
    mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if pedido == "auto":
        pedido = "cuda" if cuda else "mps" if mps else "cpu"
    if (pedido == "cuda" and not cuda) or (pedido == "mps" and not mps):
        raise RuntimeError(f"{pedido.upper()} is unavailable. Try --device auto or --device cpu.")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return torch.device(pedido)


def preparar_bgr(imagen):
    """Keep all edges of the frame, including HUD alerts."""
    if imagen is None or imagen.ndim != 3 or not imagen.size or imagen.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image.")
    mini = cv2.resize(imagen, (LADO, LADO), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(mini, cv2.COLOR_BGR2RGB)
    normal = (rgb.astype(np.float32) / 255.0 - MEDIA) / DESV
    return torch.from_numpy(normal).permute(2, 0, 1).contiguous()


def extractor(preentrenado=False):
    # Build the network for inference without downloading weights.
    pesos = None
    if preentrenado:
        torch.hub.set_dir(str(MODELO.parent / ".torch" / "hub"))
        pesos = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    red = mobilenet_v3_small(weights=pesos, progress=False)
    red.classifier = nn.Identity()
    red.requires_grad_(False)
    return red.eval()


def rasgos(red, lote):
    return F.normalize(red(lote), dim=1)


def resumen_modelo(ruta, escenas):
    """Inspect the structure and labels without loading data onto the GPU."""
    try:
        info = torch.load(ruta, weights_only=True, map_location="meta")
        clases = info["clases"]
        if (info["formato"] != FORMATO or not isinstance(clases, list) or not clases
                or not all(c in escenas for c in clases)):
            raise ValueError("Incompatible labels.")
        return clases
    except (KeyError, TypeError, AttributeError, EOFError, IndexError, pickle.UnpicklingError,
            RuntimeError, OSError, ValueError) as exc:
        raise ValueError("Could not read the model summary.") from exc


def cargar_pesos(ruta, escenas):
    ruta = Path(ruta)
    if not ruta.is_file():
        raise ValueError(f"Missing {ruta.name}. Capture examples with 2 or G, then press T to train.")
    try:
        datos = torch.load(ruta, map_location="cpu", weights_only=True)
        if not isinstance(datos, dict) or datos["formato"] != FORMATO or datos["lado"] != LADO:
            raise ValueError("Incompatible model architecture or input size.")
        clases = datos["clases"]
        if (not isinstance(clases, list) or not clases or len(set(clases)) != len(clases)
                or not all(isinstance(c, str) and c in escenas for c in clases)):
            raise ValueError("The model labels do not match config.json.")
        for k in ("pesos", "centros"):
            matriz = datos[k]
            if (not isinstance(matriz, torch.Tensor) or matriz.shape != (len(clases), DIM)
                    or not torch.isfinite(matriz).all() or (matriz.norm(dim=1) < .01).any()):
                raise ValueError("Incomplete classifier.")
        for k in ("min_similitud", "min_confianza"):
            if not 0 <= datos[k] <= 1:
                raise ValueError("Invalid threshold.")
        if not 0 < datos["escala"] < 1000:
            raise ValueError("Invalid scale.")
        validate_context(datos.get("context"), len(clases), DIM)
        red = extractor()
        red.load_state_dict(datos.pop("extractor"), strict=True)
        return red, datos
    except (KeyError, TypeError, AttributeError, EOFError, IndexError, pickle.UnpicklingError,
            RuntimeError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid model in {ruta.name}. Press T to retrain. {exc}") from exc


class DetectorRed:
    """Primary scene classifier with temporal smoothing for track selection."""

    def __init__(self, cfg, ruta=MODELO, device="auto"):
        self.cfg = cfg
        self.pedido = device
        if Path(ruta) == MODELO:
            ensure_starter()
        destino = dispositivo(device)
        self.red, self.meta = cargar_pesos(ruta, cfg["escenas"])
        self.clases = self.meta["clases"]
        self.estado_hud = None
        self.eventos = game_events(self.clases, self.meta.get("revisadas", {}))
        self.estable = self.candidata = None
        self.desde = self.ultima_segura = -math.inf
        self.detalle = ""
        self.aviso = ""
        self.aceptada = False
        self.propuesta, self.confianza, self.similitud = None, 0., 0.
        try:
            self._mover(destino)
        except RuntimeError:
            if device != "auto" or destino.type == "cpu":
                raise
            self._cpu()

    def _mover(self, destino):
        self.red.to(destino)
        self.pesos = F.normalize(self.meta["pesos"].float(), dim=1).to(destino)
        self.centros = F.normalize(self.meta["centros"].float(), dim=1).to(destino)
        context = self.meta.get("context")
        self.context = {k: v.to(destino) for k, v in context.items()} if context else None
        self.device = destino

    def _cpu(self):
        self.aviso = "GPU unavailable. Running the model on the CPU."
        self._mover(torch.device("cpu"))

    @torch.inference_mode()
    def predecir(self, lote):
        x, shallow = encode(self.red, lote.to(self.device))
        prob = predict(x, shallow, self.pesos, self.meta["escala"], self.context)
        sim = x @ self.centros.T
        return prob.cpu(), sim.cpu()

    def observar(self, imagen, ahora):
        # Combat and rest can happen in the same location. Use the alerts
        # below the compass to tell them apart without relying on landscape colors.
        self.estado_hud, clave = game_cue(imagen, self.clases, self.eventos)
        if clave:
            self.propuesta, self.confianza, self.similitud = clave, 1., 1.
            self.aceptada, self.ultima_segura = True, ahora
            self.detalle = self.cfg["escenas"][clave]["nombre"]
            return Lectura(clave, None, "Game alert · " + self.detalle)
        lote = preparar_bgr(imagen).unsqueeze(0)
        try:
            p, s = self.predecir(lote)
        except RuntimeError:
            if self.pedido != "auto" or self.device.type == "cpu":
                raise
            self._cpu()
            p, s = self.predecir(lote)
        # Without an alert, compare only the environments. A cave or a
        # weapon alone should never trigger the combat scene.
        p = scene_probabilities(p, self.clases, self.eventos)
        i = int(p[0].argmax())
        clave = self.clases[i]
        similitud = float(s[0, i])
        # A single softmax output is always 100%. In Reference mode,
        # compare each image with the prototype to reject unfamiliar scenes.
        referencia = len(self.clases) == 1
        valor = max(0., min(1., similitud if referencia else float(p[0, i])))
        # Smooth scene changes for playback. Train on the current frame
        # without carrying over the previous label during a fade.
        self.propuesta, self.confianza, self.similitud = clave, valor, similitud
        self.aceptada = (similitud >= self.meta["min_similitud"] and
                         (referencia or valor >= self.meta["min_confianza"]))
        nombre = self.cfg["escenas"][clave]["nombre"]
        self.detalle = f"{nombre} · similarity {similitud:.0%}"
        fuente = "Reference" if referencia else "MobileNet"
        if not self.aceptada:
            self.detalle = "Uncertain · " + self.detalle
            clave = "exploracion"
            fuente += " · uncertain"
        else:
            self.ultima_segura = ahora
        return Lectura(clave, valor, f"{fuente} · {self.device.type.upper()}")

    def procesar(self, img, ahora):
        r = self.observar(img, ahora)
        if (not self.aceptada and self.estable and ahora - self.ultima_segura < 8 and
                self.estable.clave not in self.eventos.values()):
            self.candidata = None
            return replace(self.estable, origen=r.origen, valor=r.valor)
        if not self.estable or r.clave == self.estable.clave:
            self.estable, self.candidata = r, None
            return r
        if r.clave != self.candidata:
            self.candidata, self.desde = r.clave, ahora
        tipos = self.cfg["escenas"]
        if self.estado_hud in self.eventos:
            espera = .65
        elif tipos[r.clave]["tipo"] in ("vida", "interfaz"):
            espera = self.cfg["estabilidad_s"]["interfaz"]
        elif tipos[self.estable.clave]["tipo"] in ("vida", "interfaz"):
            espera = self.cfg["estabilidad_s"]["salida"]
        else:
            espera = max(2., self.cfg["estabilidad_s"]["ambiente"])
        if ahora - self.desde >= espera:
            self.estable, self.candidata = r, None
            return r
        return replace(self.estable, pendiente=r.clave)
