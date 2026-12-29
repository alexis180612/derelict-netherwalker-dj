"""ANSI panel. In plain text mode, print only state changes."""
import os
import shutil
import sys


def limpio(cadena):
    return "".join(c if c.isprintable() else " " for c in str(cadena))


def recortar(texto, ancho):
    texto = limpio(texto)
    return texto if len(texto) <= ancho else texto[:max(0, ancho-1)] + "…"


class Panel:
    def __init__(self, cfg, demo, disponibles, sin_audio, url="", externo=False):
        self.cfg, self.demo = cfg, demo
        self.url = url
        self.externo = externo
        self.disponibles, self.sin_audio = disponibles, sin_audio
        self.tty = sys.stdout.isatty() and os.getenv("TERM") != "dumb"
        self.color = self.tty and "NO_COLOR" not in os.environ
        self.prev = None
        self.aprendizaje = ""

    def __enter__(self):
        if self.tty:
            print("\033[?1049h\033[?25l\033[2J", end="", flush=True)
        elif self.url:
            print(self.url, flush=True)
        return self

    def __exit__(self, *exc):
        if self.tty:
            print("\033[0m\033[?25h\033[?1049l", end="", flush=True)

    def pintar(self, texto, estilo):
        return f"\033[{estilo}m{texto}\033[0m" if self.color else texto

    def dibujar(self, lectura, sugerida, actual, destino, estado, aviso, segundos, fps):
        cfg = self.cfg
        nombre = cfg["escenas"][lectura.clave]["nombre"]
        reloj = f"{int(segundos)//60:02d}:{int(segundos)%60:02d}"
        vida = f"{lectura.vida}%" if lectura.vida is not None else "No signal"
        if lectura.vida is None and not cfg["escenas"]["vida_baja"]["muestras"]:
            vida = "Uncalibrated"
        if not self.demo and not cfg.get("mostrar_vida", True):
            vida = "Off"
        if not self.tty:
            cambio = (nombre, vida, sugerida, actual, aviso, self.aprendizaje)
            if self.prev != cambio:
                self.prev = cambio
                etiqueta = "Link" if self.externo else "Playing"
                texto = f"{reloj}  {nombre}  |  Health {vida}  |  Suggested {sugerida}  |  {etiqueta} {actual or '—'}"
                if self.aprendizaje:
                    texto += "  |  Learning " + self.aprendizaje
                print(limpio(texto + ("  |  " + aviso if aviso else "")), flush=True)
            return
        cols, filas = shutil.get_terminal_size()
        ancho = min(max(cols - 1, 22), 86)
        modo = "DEMO" if self.demo else "LIVE"
        espacio = max(1, ancho - len(modo) - len(reloj) - 21)
        cabecera = recortar("  DERELICT  /  DJ" + " "*espacio + modo + "   " + reloj, ancho)
        marca, tenue, principal, alerta = "1;96", "90", "1;97", "93"
        linea = self.pintar("─"*ancho, tenue)
        salida = [self.pintar(cabecera, marca), linea]

        def campo(etiqueta, valor, estilo="0"):
            izq = f"  {etiqueta:<12}"
            salida.append(self.pintar(izq, tenue) + self.pintar(recortar(valor, ancho-len(izq)), estilo))

        senal = lectura.origen
        if lectura.valor is not None:
            senal += f"  {lectura.valor:.0%}"
        if lectura.pendiente:
            senal += "   ·   Checking " + cfg["escenas"][lectura.pendiente]["nombre"]
        campo("Scene", nombre, principal)
        campo("Detection", senal)
        if lectura.vida is not None:
            n = round(lectura.vida * 0.20)
            vida += "   " + "━"*n + "┄"*(20-n)
        campo("Health", vida, alerta if lectura.clave == "vida_baja" else marca)
        salida.append(linea)
        campo("Suggested", sugerida)
        campo("Link" if self.externo else "Playing", actual or "—", marca)
        if self.externo:
            campo("YouTube", estado)
            campo("Control", "YouTube tab · external playback")
        elif self.url:
            campo("Next", destino if destino != actual else "—")
            campo("YouTube", f"{estado}   ·   Fades {cfg['crossfade_s']/2:g} s")
        else:
            campo("Next", destino if destino != actual else "—")
            campo("Mixer", f"{estado}    ·    {cfg['crossfade_s']:g} s    ·    Vol. {cfg['volumen']:.0%}")
        salida.append(linea)
        total = len(cfg.get("album", {}).get("durations_s") or cfg["catalogo"])
        origen = "Simulated scenes and audio" if self.demo else f"Monitor {cfg['monitor']}  ·  {self.disponibles}/{total} tracks"
        if self.url:
            origen = ("Simulation" if self.demo else f"Monitor {cfg['monitor']}") + f"  ·  {min(total, self.disponibles)}/{total} videos"
        campo("Source", f"{origen}  ·  {fps:.1f} FPS")
        if not aviso and not self.demo and not self.disponibles:
            aviso = "Add Netherwalker tracks to tracks/ and restart."
        if self.aprendizaje:
            campo("Learning", self.aprendizaje, marca)
        if not aviso and not self.demo and not self.aprendizaje and lectura.origen.startswith("Reference"):
            aviso = "Only one scene is trained. Capture more with 2 or G and press T."
        if self.sin_audio and not aviso:
            aviso = "Audio off."
        campo("Notice" if aviso else "", aviso, alerta)
        if self.url:
            salida.append(self.pintar(recortar("  " + self.url, ancho), marca))
        salida.append(self.pintar(recortar("  Ctrl+C  Quit    ·    On-device detection", ancho), tenue))
        if filas < len(salida):
            compact = [salida[i] for i in (0, 2, 3, 6, 7, 8 if self.externo else 9)]
            salida = (compact + salida[12:])[:filas]
        print("\033[H" + "\033[K\n".join(salida) + "\033[K\033[J", end="", flush=True)
