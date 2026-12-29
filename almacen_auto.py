"""Coordinate concurrent writes and enforce a capture limit per scene."""
from __future__ import annotations

import os
import re
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import cv2
import numpy as np

MAXIMO = 40
FORMATOS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@contextmanager
def bloqueo(raiz: Path):
    """The OS releases the lock when the file closes, even after a crash."""
    raiz = Path(raiz)
    raiz.mkdir(exist_ok=True, parents=True)
    # Keep a single empty file so concurrent writers always lock
    # the same file.
    with (raiz / ".capturas.lock").open("a+b") as archivo:
        if os.name == "nt":
            import errno
            import msvcrt
            import time
            archivo.seek(0)
            # Training from a previous session may outlast the built-in
            # LK_LOCK retries. The OS releases the lock on exit.
            while True:
                try:
                    msvcrt.locking(archivo.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(.2)
        else:
            import fcntl
            fcntl.flock(archivo.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                archivo.seek(0)
                msvcrt.locking(archivo.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(archivo.fileno(), fcntl.LOCK_UN)


def _fotos(raiz, clave):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", clave):
        raise ValueError("Invalid scene name.")
    carpeta = Path(raiz) / clave
    if carpeta.is_symlink():
        raise ValueError("The scene folder must be local.")
    if not carpeta.is_dir():
        return []
    fotos = (p for p in carpeta.rglob("*")
             if p.suffix.lower() in FORMATOS and p.is_file() and not p.is_symlink())
    return list(islice(fotos, MAXIMO))


def disponibles(raiz: Path, clave: str) -> int:
    """Count imported, manual and automatic images from all sessions."""
    return MAXIMO - len(_fotos(raiz, clave))


def _mini(img):
    return cv2.resize(img, (80, 45), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=128)
def _firma(ruta, mtime_ns, tamano):
    # A change in file size or modification time invalidates the thumbnail.
    if not tamano:
        return None
    try:
        img = cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), cv2.IMREAD_COLOR)
        return _mini(img) if img is not None else None
    except cv2.error:
        return None


def _repetida(mini, fotos):
    for ruta in fotos:
        try:
            st = ruta.stat()
            otra = _firma(ruta, st.st_mtime_ns, st.st_size)
        except FileNotFoundError:
            continue
        if otra is not None:
            delta = cv2.absdiff(mini, otra)
            if delta.mean() <= 3.5 and (delta > 20).mean() < .02:
                return True
    return False


def guardar(raiz: Path, clave: str, img_bgr: np.ndarray, sesion: str) -> Path | None:
    """Save a JPEG or return None for a duplicate or a full scene folder."""
    raiz = Path(raiz)
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", sesion):
        raise ValueError("Invalid session ID.")
    if (img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8
            or not img_bgr.size):
        raise ValueError("Expected an 8-bit BGR image.")
    alto, ancho = img_bgr.shape[:2]
    if ancho > 640:
        img_bgr = cv2.resize(img_bgr, (640, max(1, round(640 * alto / ancho))),
                             interpolation=cv2.INTER_AREA)
    fotos = _fotos(raiz, clave)
    mini = _mini(img_bgr)
    if len(fotos) >= MAXIMO or _repetida(mini, fotos):
        return None
    ok, jpg = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        raise ValueError("Could not encode the screenshot.")
    with bloqueo(raiz):
        # Encoding happens outside the lock. Check for a manual burst or
        # a new image from another process before writing.
        actuales = _fotos(raiz, clave)
        if len(actuales) >= MAXIMO or _repetida(mini, set(actuales) - set(fotos)):
            return None
        carpeta = raiz / clave / ("auto-" + sesion)
        if carpeta.is_symlink():
            raise ValueError("The session folder must be local.")
        nombre = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid4().hex + ".jpg"
        destino = carpeta / nombre
        carpeta.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=raiz, suffix=".tmp", delete=False) as archivo:
            temporal = Path(archivo.name)
        try:
            temporal.write_bytes(jpg.tobytes())
            if destino.exists():
                raise FileExistsError(destino)
            temporal.rename(destino)
        finally:
            temporal.unlink(missing_ok=True)
    return destino
