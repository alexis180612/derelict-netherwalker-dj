"""Derelict DJ · Adaptive music using visible screen pixels."""
from __future__ import annotations

import argparse
import json
from collections import deque
import signal
import sys
import tempfile
import threading
import time
import webbrowser
from dataclasses import replace
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, SimpleQueue

import cv2
import mss
from mss.exception import ScreenShotError

from audio_motor import MotorAudio, pygame
from biblioteca import RAIZ, TRACKS, Seleccion, cargar, guardar, inventario, videos
from captura import area_monitor, capturar, leer_imagen, pantallas, tomar
from estabilidad_yt import EnlacesEstables
from panel import Panel, limpio
from vision import Detector as DetectorDemo


def detector_en_vivo(cfg):
    from red_vision import DetectorRed, MODELO
    return DetectorRed(cfg, cfg.get("_modelo", MODELO), cfg.get("_device", "auto"))


def con_indicador(lectura, img, cfg):
    """Display health separately from scene detection and track selection."""
    from vision import medir_vida
    from hud import localizar_vida
    muestras = cfg["escenas"]["vida_baja"]["muestras"]
    if not muestras or not cfg.get("mostrar_vida", True):
        return lectura
    m = muestras[-1]
    medir = localizar_vida if m.get("ancla") == "derelict" else medir_vida
    return replace(lectura, vida=medir(img, m))


def capturas(cfg, detener, cola, simular, inicio, detector, demo_youtube=False, aprendiz=None):
    """Keep MSS on one thread. Pass only readings to the mixer."""
    try:
        with ExitStack() as recursos:
            if simular:
                from demo import DURACION, cuadro
            else:
                sct = recursos.enter_context(mss.MSS())
                area = area_monitor(sct.monitors[1:], cfg["monitor"], cfg["ventana"])
            negras = 0
            referencia, movimiento = None, inicio
            while not detener.is_set():
                t = time.monotonic()
                if simular:
                    # Loop the streaming demo slowly enough to start playback in the browser.
                    tiempo = ((t-inicio)/3) % DURACION if demo_youtube else t-inicio
                    img = cuadro(tiempo)
                else:
                    img = capturar(sct, area, cfg)
                negras = negras + 1 if img[::14, ::14].max() <= 4 else 0
                aviso = "Black screen. Check capture permissions, display and window mode." if negras >= 2*cfg["fps"] else ""
                if aprendiz:
                    detector = aprendiz.actualizar(detector)
                lectura = detector.procesar(img, t)
                if not simular:
                    lectura = con_indicador(lectura, img, cfg)
                    if aprendiz:
                        lectura = aprendiz.observar(img, lectura, detector, t)
                    mini = cv2.resize(img, (72, 44), interpolation=cv2.INTER_AREA)
                    if referencia is None or sum(cv2.mean(cv2.absdiff(mini, referencia))[:3]) > 1.5:
                        referencia, movimiento = mini, t
                    if not aviso and t-movimiento >= 10 and lectura.vida is None:
                        aviso = "Capture is static. Choose D in the menu to check the monitor."
                    if not aviso and (not detector.aceptada or lectura.pendiente) and not lectura.origen.startswith("TinyCLIP"):
                        aviso = detector.detalle
                    if detector.aviso:
                        aviso = detector.aviso
                cola.put((lectura, aviso))
                detener.wait(max(0, 1/cfg["fps"] - (time.monotonic() - t)))
    except Exception as exc:
        cola.put(exc)


def reproducir(cfg, simular, sin_audio, duracion=None, youtube=False, abrir=True, externo=False,
               cerrar_con_panel=False):
    with ExitStack() as recursos:
        puente = None
        if simular:
            import demo
            cfg = demo.ajustes(cfg)
        detector = DetectorDemo(cfg) if simular else detector_en_vivo(cfg)
        automatico = not simular and cfg.get("autoaprendizaje", True) and "_modelo" not in cfg
        if automatico and externo:
            cerrar_con_panel = True
        if not simular:
            print(f"  MobileNetV3-Small · {detector.device.type.upper()} · "
                  f"{len(detector.clases)} of {len(cfg['escenas'])} scenes", flush=True)
            if automatico:
                print("  Auto-learning · Up to one image every 4 seconds · 40 per scene.", flush=True)
            elif len(detector.clases) == 1:
                print("  Reference mode. Capture another scene and press T to train the classifier.", flush=True)
        if (youtube or externo) and not sin_audio:
            from servidor_yt import ServidorYT
            pistas = videos(cfg)
            puente = recursos.enter_context(ServidorYT(cfg["volumen"], cfg["crossfade_s"], simular, externo,
                                                      cerrar_con_panel))
            if abrir:
                try:
                    webbrowser.open(puente.url, new=1)
                except (webbrowser.Error, OSError):
                    pass  # The terminal also displays the session URL.
        elif simular:
            duracion = min(duracion or demo.DURACION, demo.DURACION)
            carpeta = Path(recursos.enter_context(tempfile.TemporaryDirectory(prefix="DerelictDJ-")))
            sonidos = demo.acordes(carpeta) if not sin_audio else {}
            pistas = {nombre: ruta for nombre, ruta in sonidos.values()}
        else:
            pistas, _ = inventario(cfg)
        nombres = {ruta: nombre for nombre, ruta in pistas.items()}
        seleccion = Seleccion(cfg, pistas)
        filtro = EnlacesEstables() if externo and puente and not simular else None
        pista_externa = None
        motor = None
        error = ""
        if pistas and not sin_audio and not puente:
            try:
                motor = MotorAudio(cfg["volumen"], cfg["crossfade_s"])
                recursos.callback(motor.cerrar)
            except pygame.error as exc:
                error = f"Audio output unavailable. {exc}"
        album = cfg.get("album", {}).get("durations_s", {})
        available = len(pistas.keys() & album.keys()) if album and not simular else len(pistas)
        panel = recursos.enter_context(Panel(cfg, simular, available, sin_audio,
                                             puente.url if puente else "", externo and bool(puente)))
        registro = deque(maxlen=64) if cfg.get("_registro") and puente and not simular else None
        ultimo_evento = None
        cola, detener = SimpleQueue(), threading.Event()
        inicio = time.monotonic()
        aprendiz = None
        if automatico:
            from aprendizaje import Aprendizaje
            aprendiz = recursos.enter_context(Aprendizaje(cfg, detector, inicio))
        hilo = threading.Thread(target=capturas, args=(cfg, detener, cola, simular, inicio, detector, bool(puente), aprendiz),
                                daemon=True, name="capture")
        hilo.start()
        recursos.callback(hilo.join)
        recursos.callback(detener.set)
        lectura, aviso, siguiente, desde = None, "", inicio, inicio
        cantidad, fps = 0, 0
        while True:
            t = time.monotonic()
            if duracion and t - inicio >= duracion:
                break
            if cerrar_con_panel and puente and puente.panel_cerrado(inicio):
                print("Panel closed. Scene detection stopped.", flush=True)
                break
            try:
                while True:
                    resultado = cola.get_nowait()
                    if isinstance(resultado, Exception):
                        raise resultado
                    lectura, aviso = resultado
                    cantidad += 1
            except Empty:
                pass
            if t - desde >= 1:
                fps, cantidad, desde = cantidad/(t-desde), 0, t
            if lectura:
                titulo = cfg["escenas"][lectura.clave]["canciones"][0]
                if puente:
                    visible = aprendiz is None or aprendiz.muestreo.visible
                    musical = filtro.seleccionar(lectura.clave, t, visible) if filtro else lectura.clave
                    if not filtro or visible or pista_externa is None:
                        pista_externa = seleccion.actualizar(musical, t, set())
                    titulo, ruta = pista_externa
                    puente.publicar(cfg["escenas"][musical]["nombre"], lectura.vida, titulo, ruta)
                elif simular:
                    _, ruta = sonidos.get(lectura.clave, ("", None))
                else:
                    elegido, ruta = seleccion.actualizar(lectura.clave, t, motor.fallidos if motor else set())
                    if ruta:
                        titulo = elegido
                if motor:
                    motor.pedir(ruta)
                    motor.actualizar()
                    if motor.error:
                        error = "Skipped file · " + motor.error
                if t >= siguiente:
                    panel.aprendizaje = aprendiz.estado if aprendiz else ""
                    if puente:
                        video, estado, error = puente.informe
                        actual, destino = nombres.get(video, ""), titulo
                        if registro is not None:
                            presente = aprendiz.muestreo.visible if aprendiz else None
                            evento = (lectura.clave, musical, titulo, actual, estado, presente)
                            if evento != ultimo_evento:
                                ultimo_evento = evento
                                registro.append(dict(time=time.strftime("%H:%M:%S"),
                                                     scene=cfg["escenas"][lectura.clave]["nombre"],
                                                     music_scene=cfg["escenas"][musical]["nombre"],
                                                     selection=titulo, linked=actual, status=estado,
                                                     game_visible=presente, source=lectura.origen))
                                try:
                                    (RAIZ / "models" / "last_session.json").write_text(
                                        json.dumps(list(registro), ensure_ascii=False, indent=2), encoding="utf8")
                                except OSError:
                                    registro = None
                    else:
                        actual = nombres.get(motor.actual, "") if motor else ""
                        destino = nombres.get(motor.destino, "") if motor else ""
                        estado = motor.estado if motor else "Audio off"
                    panel.dibujar(lectura, titulo, actual, destino, estado, error or aviso, t-inicio, fps)
                    siguiente = t + 0.125
            time.sleep(max(0, 1/60 - (time.monotonic() - t)))


def mostrar_catalogo(cfg):
    pistas, otros = inventario(cfg)
    album = cfg.get("album", {}).get("durations_s", {})
    print(f"\n  NETHERWALKER    {len(pistas)} of {len(cfg['catalogo'])} local tracks available")
    if album:
        print(f"  {cfg['album']['title']}    {len(pistas.keys() & album.keys())} of {len(album)} in rotation")
    print()
    for i, titulo in enumerate(cfg["catalogo"], 1):
        marca = "+" if titulo in pistas else " "
        suffix = "  ·  outside the album" if album and titulo not in album else ""
        print(f"  [{marca}]  {i:02d}   {limpio(titulo)}{suffix}")
    if otros:
        print("\n  Duplicate or unrecognized files")
        for p in otros:
            print(f"       {limpio(p.relative_to(TRACKS))}")
    print(f"\n  Music folder   {TRACKS}\n")


def monitores():
    lista = pantallas()
    if not lista:
        raise ValueError("No displays available.")
    for i, m in enumerate(lista, 1):
        print(f"  {i}   {m['width']} × {m['height']}    position ({m['left']}, {m['top']})")
    return lista


def diagnosticar(cfg, archivo=None, espera=5):
    detector = detector_en_vivo(cfg)
    img = leer_imagen(archivo, cfg) if archivo else tomar(cfg, espera)
    lectura = con_indicador(detector.observar(img, 0.), img, cfg)
    escena = cfg["escenas"][lectura.clave]
    vida = f"{lectura.vida}%" if lectura.vida is not None else "—"
    valor = "" if lectura.valor is None else f" {lectura.valor:.0%}"
    print(f"{escena['nombre']}  ·  {lectura.origen}{valor}  ·  Health {vida}"
          f"  ·  {escena['canciones'][0]}")
    print(f"{detector.detalle}  ·  {len(detector.clases)} of {len(cfg['escenas'])} scenes")
    if detector.aviso:
        print(detector.aviso)


def estado_modelo(modelo, archivos, cfg):
    if not modelo.is_file():
        return "awaiting training"
    try:
        from red_vision import resumen_modelo
        clases = resumen_modelo(modelo, cfg["escenas"])
    except (ValueError, OSError):
        return "invalid model · press T to retrain"
    fecha = modelo.stat().st_mtime
    estado = ("one reference scene" if len(clases) == 1 else
              f"{len(clases)} of {len(cfg['escenas'])} scenes learned")
    if any(p.stat().st_mtime > fecha for p in archivos):
        estado += " · new screenshots"
    return estado


def menu(cfg):
    from calibrador import calibrar
    import capture_dataset
    while True:
        pistas, _ = inventario(cfg)
        dataset = RAIZ / "dataset"
        archivos = [p for p in dataset.rglob("*") if p.suffix.lower() in
                    (".jpg", ".jpeg", ".png", ".webp", ".bmp") and p.is_file()
                    and p.relative_to(dataset).parts[0] in cfg["escenas"]]
        clases = {p.relative_to(dataset).parts[0] for p in archivos}
        modelo = RAIZ / "models" / "derelict_net.pt"
        if not modelo.is_file():
            from red_vision import ensure_starter
            ensure_starter()
        estado = estado_modelo(modelo, archivos, cfg)
        print("\n  DERELICT  /  DJ                              NETHERWALKER")
        print("  ─────────────────────────────────────────────────────────")
        print(f"  MobileNetV3-Small   ·   {estado}")
        if cfg.get("autoaprendizaje", True):
            dudosas = len(list((dataset / "_dudas").glob("auto-*/*.jpg")))
            print(f"  Auto-learning on · 4 s minimum · 40 per scene · Uncertain {dudosas}/40")
        else:
            print("  Auto-learning off")
        print(f"  Monitor {cfg['monitor']}   ·   Screenshots {len(archivos)}   ·   Scenes in dataset/ {len(clases)}\n")
        print("  1   YouTube · fullscreen          2   Capture from terminal")
        print("  9   YouTube · embedded player     G   Fullscreen shortcuts")
        album = cfg.get("album", {}).get("durations_s", {})
        available = len(pistas.keys() & album.keys()) if album else len(pistas)
        print(f"  7   Local tracks ({available:2d})             F   Capture one scene with F8")
        print("  4   Browse local files            T   Train the model")
        print("  5   Choose monitor                D   Test a prediction")
        print("  6   Set game area                 A   Toggle auto-learning")
        print("  P   Test scene links              8   Test embedded player")
        print("  3   Run 20-second demo            0   Quit\n")
        print("  1   Open the album or connect the extension for automatic track changes.")
        print("  9   Keep the video visible for automatic fades.")
        op = input("\n  Choose an option   ").strip().lower()
        if op in ("0", "q", "Q"):
            break
        if op in ("1", "7", "9", "d") and not modelo.is_file():
            print("  Capture at least two scenes first, then press T to train.")
            continue
        if op == "a":
            cfg["autoaprendizaje"] = not cfg.get("autoaprendizaje", True)
            guardar(cfg)
        elif op in ("1", "3", "7", "8", "9", "p"):
            if op == "7":
                print("  Return to the game. Capture starts in 4 seconds.", flush=True)
                time.sleep(4)
            reproducir(cfg, op in ("3", "8", "p"), False, youtube=op in ("9", "8"),
                       externo=op in ("1", "p"))
        elif op == "d":
            diagnosticar(cfg)
            input("  Press Enter to return   ")
        elif op in ("2", "g", "f"):
            opciones = [] if op == "2" else ["--global"]
            if op == "f":
                capture_dataset.main(["--list"])
                letra = input("  Choose a scene letter (press Enter to return)   ").strip().upper()
                clave = capture_dataset.mapa(cfg).get(letra)
                if not clave:
                    continue
                opciones.extend(["--scene", clave])
            capture_dataset.main(opciones)
        elif op == "t":
            import train_vision
            train_vision.main([])
            input("  Press Enter to return   ")
        elif op == "4":
            mostrar_catalogo(cfg)
            input("  Press Enter to return   ")
        elif op == "5":
            lista = monitores()
            indice = input("  Select a monitor (press Enter to return)   ").strip()
            if indice.isdigit() and 1 <= int(indice) <= len(lista):
                cfg["monitor"] = int(indice)
                guardar(cfg)
        elif op == "6":
            calibrar(cfg, "ventana")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("--capture", "--capturas", "--train", "--entrenar"):
        if argv[0] in ("--capture", "--capturas"):
            from capture_dataset import main as action
        else:
            from train_vision import main as action
        return action(argv[1:])
    cfg = cargar()
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description="Derelict DJ · MobileNetV3-Small",
        epilog="See --capture --help and --train --help for dataset and training options.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--play", "--fullscreen", action="store_true", help="play in a regular YouTube tab")
    mode.add_argument("--youtube", action="store_true", help="use the visible embedded player")
    mode.add_argument("--demo-links", action="store_true", help="test fullscreen mode with simulated scenes")
    mode.add_argument("--diagnose", action="store_true", help="test one prediction")
    parser.add_argument("--model", type=Path, help="use a different model for this session")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    mode.add_argument("--local", action="store_true", help="play music from tracks/")
    mode.add_argument("--demo-youtube", action="store_true", help="test YouTube with simulated scenes")
    parser.add_argument("--no-browser", action="store_true", help="print the URL without opening a browser")
    parser.add_argument("--close-with-panel", action="store_true",
                        help="stop capture when the control tab closes in --play mode")
    mode.add_argument("--demo", action="store_true", help="run a 20-second demo without screen capture")
    zones = {"health": "vida_baja", "window": "ventana"}

    def zone(value):
        return {"vida_baja": "health", "ventana": "window"}.get(value, value)

    mode.add_argument("--calibrate", type=zone, nargs="?", const="health", choices=zones, help="save a screen region")
    mode.add_argument("--reset", type=zone, choices=zones, help="reset one calibrated region")
    mode.add_argument("--catalog", action="store_true", help="check the tracks/ folder")
    mode.add_argument("--monitors", action="store_true", help="list displays")
    parser.add_argument("--monitor", type=int, help="display number, starting at 1")
    parser.add_argument("--image", type=Path, help="analyze or calibrate using a local screenshot")
    parser.add_argument("--delay", type=float, default=5, help="seconds before capturing for calibration or diagnosis")
    parser.add_argument("--duration", type=float, help="limit playback to this many seconds")
    parser.add_argument("--no-audio", action="store_true", help="show the panel without playing music")
    parser.add_argument("--no-learning", action="store_true", help="skip saving samples and training for this session")
    parser.add_argument("--log", action="store_true", help="log the last 64 scene and link changes")
    # Preserve earlier command lines, including --option=value, without cluttering help.
    aliases = {
        "--jugar": "--play", "--pantalla-completa": "--fullscreen", "--demo-enlaces": "--demo-links",
        "--diagnostico": "--diagnose", "--modelo": "--model", "--sin-navegador": "--no-browser",
        "--cerrar-con-panel": "--close-with-panel", "--calibrar": "--calibrate", "--borrar": "--reset",
        "--catalogo": "--catalog", "--monitores": "--monitors", "--imagen": "--image",
        "--espera": "--delay", "--duracion": "--duration", "--sin-audio": "--no-audio",
        "--sin-aprendizaje": "--no-learning", "--registro": "--log",
    }
    args = parser.parse_args([aliases.get(key, key) + sep + value
                              for key, sep, value in (arg.partition("=") for arg in argv)])
    if args.log:
        if not (args.play or args.youtube) or args.no_audio:
            parser.error("--log requires --play or --youtube with audio enabled")
        cfg["_registro"] = True
    if args.no_learning:
        if (args.calibrate or args.reset or not
                (args.play or args.local or args.youtube or args.no_audio or args.duration is not None)):
            parser.error("--no-learning requires a live session")
        cfg["autoaprendizaje"] = False
    if args.close_with_panel and (not args.play or args.no_audio):
        parser.error("--close-with-panel requires --play with the panel active")
    if not 0 <= args.delay <= 120 or (args.duration is not None and not args.duration > 0):
        parser.error("Use a delay of 0 to 120 seconds and a positive duration.")
    if args.image and (args.play or args.youtube or args.demo_links or args.local or args.demo or args.demo_youtube or args.reset or args.catalog or args.monitors):
        parser.error("Use --image alone, with --calibrate or with --diagnose.")
    if args.monitor is not None:
        if not 1 <= args.monitor <= 128:
            parser.error("Monitor numbers must be between 1 and 128.")
        cfg["monitor"] = args.monitor
    if args.model or args.device != "auto":
        if not (args.play or args.youtube or args.local or args.image or args.diagnose or args.no_audio):
            parser.error("--model and --device require a live session or an image")
        if args.calibrate or args.reset:
            parser.error("Calibration does not change the model.")
        cfg["_device"] = args.device
        if args.model:
            cfg["_modelo"] = args.model
    if args.monitors:
        monitores()
    elif args.catalog:
        mostrar_catalogo(cfg)
    elif args.calibrate:
        from calibrador import calibrar
        calibrar(cfg, zones[args.calibrate], args.delay, args.image)
    elif args.reset:
        if args.reset == "window":
            cfg["ventana"] = [0, 0, 1, 1]
        else:
            cfg["escenas"][zones[args.reset]]["muestras"] = []
        guardar(cfg)
        print("Reset · " + args.reset)
    elif args.image or args.diagnose:
        diagnosticar(cfg, args.image, args.delay)
    elif args.demo_links or args.play:
        reproducir(cfg, args.demo_links, args.no_audio, args.duration, externo=True,
                   abrir=not args.no_browser, cerrar_con_panel=args.close_with_panel)
    elif args.demo or args.demo_youtube or args.youtube or args.local or args.no_audio or args.duration is not None:
        reproducir(cfg, args.demo or args.demo_youtube, args.no_audio, args.duration,
                   youtube=args.youtube or args.demo_youtube, abrir=not args.no_browser)
    else:
        menu(cfg)


if __name__ == "__main__":
    def finalizar(*_):
        raise KeyboardInterrupt

    # Flush pending training samples on a normal terminal shutdown.
    for nombre in ("SIGHUP", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, nombre):
            signal.signal(getattr(signal, nombre), finalizar)
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        print("\n  Derelict DJ closed.")
    except ScreenShotError as exc:
        print(f"Capture failed. Check the monitor and screen recording permissions.\n{exc}", file=sys.stderr)
        sys.exit(1)
    except (ValueError, OSError, pygame.error, cv2.error, RuntimeError) as exc:
        print(f"Derelict DJ · {exc}", file=sys.stderr)
        sys.exit(1)
