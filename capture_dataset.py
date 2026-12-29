"""Capture labeled Derelict screenshots in bursts at the player’s request."""
from __future__ import annotations

import argparse
import math
import re
import string
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from threading import Event
from uuid import uuid4

import cv2
import mss
from mss.exception import ScreenShotError

from almacen_auto import MAXIMO, bloqueo, disponibles
from biblioteca import RAIZ, cargar
from captura import area_monitor, capturar

DATASET = RAIZ / "dataset"
CANTIDAD = 15


def mapa(cfg):
    claves = cfg["escenas"]
    if len(claves) > 25 or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", k) for k in claves):
        raise ValueError("Check scene keys in config.json.")
    return dict(zip(string.ascii_uppercase, claves))


def cabe_rafaga(raiz, clave):
    libres = disponibles(raiz, clave)
    if libres >= CANTIDAD:
        return True
    print(f"  Not enough room for a burst of {CANTIDAD} screenshots. {libres} of "
          f"{MAXIMO} slots available. Existing images were kept.", flush=True)
    return False


def capturar_rafaga(cfg, clave, *, raiz=None, espera=0, intervalo=.25, fin=None):
    """Publish full batches only. Discard only the new burst if canceled or interrupted."""
    if clave not in mapa(cfg).values():
        raise ValueError("Unknown scene.")
    raiz = Path(raiz) if raiz is not None else DATASET
    fin = fin or Event()
    escena = cfg["escenas"][clave]
    print(f"\n  {escena['nombre']}  ·  {escena['canciones'][0]}", flush=True)
    if not cabe_rafaga(raiz, clave):
        return None
    if espera:
        limite = time.monotonic() + espera
        while (resto := limite - time.monotonic()) > 0:
            print(f"\r  Return to Roblox. Capture starts in {math.ceil(resto):2d} s.", end="", flush=True)
            if fin.wait(min(1, resto)):
                return None
        print()
    if fin.is_set():
        return None
    ajustes = dict(cfg, ancho_maximo=min(640, cfg["ancho_maximo"]))
    imagenes = []
    with mss.MSS() as sct:
        area = area_monitor(sct.monitors[1:], cfg["monitor"], cfg["ventana"])
        for i in range(CANTIDAD):
            if fin.is_set():
                return None
            inicio = time.monotonic()
            imagen = capturar(sct, area, ajustes)
            if imagen.max() <= 4:
                raise ValueError("Black screen. Check the monitor and capture permissions.")
            ok, jpg = cv2.imencode(".jpg", imagen, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ValueError("Could not encode the screenshot.")
            imagenes.append(jpg.tobytes())
            print(f"\r  Capturing   {i+1:2d}/{CANTIDAD}", end="", flush=True)
            if i + 1 < CANTIDAD and fin.wait(max(0, inicio + intervalo - time.monotonic())):
                return None
    # Keep each burst together when splitting training and validation sets.
    nombre = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid4().hex[:8]
    destino = raiz / clave / nombre
    destino.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pendiente-", dir=raiz) as temporal:
        lote = Path(temporal) / nombre
        lote.mkdir()
        for i, datos in enumerate(imagenes):
            (lote / f"{i:02d}.jpg").write_bytes(datos)
        if fin.is_set():
            return None
        with bloqueo(raiz):
            if not cabe_rafaga(raiz, clave):
                return None
            if destino.exists():
                raise FileExistsError(destino)
            lote.rename(destino)
    print(f"   Saved {CANTIDAD} screenshots for {escena['nombre']}", flush=True)
    return destino


def tecla_terminal():
    """Read one character from the focused terminal."""
    if not sys.stdin.isatty():
        return input("  Key + Enter   ")
    if sys.platform == "win32":
        import msvcrt
        tecla = msvcrt.getwch()
        if tecla in ("\x00", "\xe0"):
            msvcrt.getwch()
            return ""
        return tecla
    import termios
    import tty
    fd = sys.stdin.fileno()
    anterior = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSAFLUSH, anterior)


def atajos(teclas, escena):
    if escena:
        return {"<f8>": escena}, "<f9>"
    return {"<ctrl>+<shift>+" + k.lower(): v for k, v in teclas.items()}, "<ctrl>+<shift>+z"


def captura_global(teclas, escena, tomar):
    """Register only the specified shortcuts. Capture and save on the main thread."""
    try:
        from pynput.keyboard import GlobalHotKeys
    except ImportError as exc:
        raise RuntimeError("Global shortcuts require pynput. Try again without --global.") from exc
    pendientes = Queue(maxsize=1)
    ocupado, fin = Event(), Event()

    def solicitar(clave):
        if not ocupado.is_set() and not fin.is_set():
            try:
                pendientes.put_nowait(clave)
            except Full:
                pass

    combinaciones, salir = atajos(teclas, escena)
    acciones = {k: partial(solicitar, v) for k, v in combinaciones.items()}
    acciones[salir] = fin.set
    with GlobalHotKeys(acciones) as escucha:
        # pynput checks permissions when the listener thread starts.
        if not getattr(escucha, "IS_TRUSTED", True):
            raise RuntimeError("Global shortcuts require permission. Use terminal mode or check "
                               "Accessibility and Input Monitoring permissions.")
        print("  Global shortcuts enabled. Return to the game.", flush=True)
        while not fin.is_set():
            if not escucha.is_alive():
                raise RuntimeError("Global shortcuts stopped. Try again without --global.")
            try:
                clave = pendientes.get(timeout=.2)
            except Empty:
                continue
            ocupado.set()
            try:
                tomar(clave, fin=fin)
            finally:
                ocupado.clear()


def scene_id(scene):
    """Expose an English command-line name while keeping dataset folders stable."""
    return re.sub(r"[^a-z0-9]+", "-", scene["nombre"].lower()).strip("-")


def ejecutar(args, cfg):
    teclas = mapa(cfg)
    print(f"\n  DERELICT DJ   /   {CANTIDAD} screenshots per keypress    ·    Monitor {cfg['monitor']}")
    print(f"  {DATASET}\n")
    for tecla, clave in teclas.items():
        if args.scene and args.scene != clave:
            continue
        escena = cfg["escenas"][clave]
        if args.scene:
            tecla = "F8" if args.hotkeys else "Space"
        print(f"  {tecla:>2}   {scene_id(escena):<24}  {escena['nombre']:<24}  {escena['canciones'][0]}")
    if args.list:
        return
    print("\n  Keep the scene visible and move the camera slightly. Capture saves everything")
    print("  in the game area set in config.json, including notifications. Hide chat for privacy.")
    espera = args.delay if args.delay is not None else (0 if args.hotkeys else 4)
    tomar = partial(capturar_rafaga, cfg, espera=espera, intervalo=args.interval)
    if args.hotkeys:
        print("  F8 to capture    ·    F9 to stop" if args.scene else
              "  Ctrl+Shift+letter to capture    ·    Ctrl+Shift+Z to stop")
        captura_global(teclas, args.scene, tomar)
        return
    if args.scene:
        teclas = {" ": args.scene}
    print(f"  In this terminal, press {'Space' if args.scene else 'a scene letter'} and return to the game"
          f" within {espera:g} s. Esc or Z to stop.", flush=True)
    while True:
        tecla = tecla_terminal().upper()
        if tecla in ("\x1b", "Z", "\x03"):
            break
        if tecla in teclas:
            tomar(teclas[tecla])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Save 15 labeled Derelict screenshots per keypress.")
    parser.add_argument("--list", action="store_true", help="show shortcuts, scenes and tracks, then exit")
    parser.add_argument("--global", dest="hotkeys", action="store_true", help="enable shortcuts while playing")
    parser.add_argument("--scene", help="select a scene from --list for Space or global F8 capture")
    parser.add_argument("--delay", type=float, help="seconds to return to the game (4 in terminal, 0 for global keys)")
    parser.add_argument("--interval", type=float, default=.25, help="seconds between shots (default 0.25)")
    legacy = {"--lista": "--list", "--globales": "--global", "--escena": "--scene",
              "--espera": "--delay", "--intervalo": "--interval"}
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args([legacy.get(key, key) + sep + value
                              for key, sep, value in (arg.partition("=") for arg in argv)])
    if args.delay is not None and not 0 <= args.delay <= 120:
        parser.error("--delay must be between 0 and 120 seconds.")
    if not 0 <= args.interval <= 10:
        parser.error("--interval must be between 0 and 10 seconds.")
    try:
        cfg = cargar()
        aliases = {scene_id(scene): key for key, scene in cfg["escenas"].items()}
        args.scene = aliases.get(args.scene, args.scene)
        if args.scene is not None and args.scene not in cfg["escenas"]:
            raise ValueError("Unknown scene. Use --list to see the available scenes.")
        ejecutar(args, cfg)
    except (EOFError, KeyboardInterrupt):
        print("\n  Capture stopped.")
    except (ValueError, OSError, RuntimeError, cv2.error, ScreenShotError) as exc:
        print(f"\n  Capture interrupted. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
