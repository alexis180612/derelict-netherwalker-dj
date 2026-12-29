"""Connect the detector and browser player for one local session."""
from __future__ import annotations

import json
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic

BASE = Path(__file__).resolve().parent
VIDEO = re.compile(r"[a-zA-Z0-9_-]{11}|")
CLIENTE = re.compile(r"[a-zA-Z0-9_.-]{1,80}")
DESCONECTADO = ("", "Disconnected", "Open the player in your browser.")


class _HTTP(ThreadingHTTPServer):
    allow_reuse_address = False

    def __init__(self, puente: ServidorYT):
        super().__init__(("127.0.0.1", 0), _Peticion)
        self.puente = puente
        # The browser identifies this app by its HTTP origin.
        # The socket only accepts loopback connections.
        self.host = f"localhost:{self.server_port}"
        self.origen = f"http://{self.host}"
        self.ruta = f"/{secrets.token_urlsafe(24)}/"


class _Peticion(BaseHTTPRequestHandler):
    server: _HTTP

    def setup(self):
        self.request.settimeout(2)
        super().setup()

    def log_message(self, formato, *args):
        pass  # Keep the private path out of the logs, including HTTP errors.

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        super().end_headers()

    def _responder(self, codigo, datos=b"", tipo="text/plain"):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo + "; charset=utf-8")
        self.send_header("Content-Length", str(len(datos)))
        self.end_headers()
        if datos:
            self.wfile.write(datos)

    def do_GET(self):
        if self.headers.get_all("Host") != [self.server.host]:
            return self._responder(403)
        ruta = self.server.ruta
        externo = self.server.puente.externo
        if externo and self.path.startswith(ruta + "eventos/"):
            return self._eventos(self.path[len(ruta + "eventos/"):])
        if self.path == ruta:
            nombre, tipo = ("pantalla.html" if externo else "reproductor.html"), "text/html"
        elif self.path == ruta + "reproductor.js" and not externo:
            nombre, tipo = "reproductor.js", "text/javascript"
        elif self.path == ruta + "portada.js":
            nombre, tipo = "portada.js", "text/javascript"
        else:
            return self._responder(404)
        try:
            datos = (BASE / nombre).read_bytes()
            if nombre == "pantalla.html" and self.server.puente.cerrar_con_panel:
                datos = datos.replace("press Ctrl+C in the terminal".encode(),
                                      "close this tab and wait 15 seconds".encode())
        except OSError:
            return self._responder(404)
        self._responder(200, datos, tipo)

    def _eventos(self, cliente):
        """Stream scene changes directly to the dashboard without browser timers."""
        if not CLIENTE.fullmatch(cliente) or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin":
            return self._responder(403)
        puente = self.server.puente
        if not puente._pulso(cliente):
            return self._responder(409)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        anterior = None
        latido = 0
        try:
            while not puente._salir.is_set():
                datos = puente._pulso(cliente)
                if not datos:
                    break
                if anterior != datos:
                    anterior = datos
                    self.wfile.write(("data: " + json.dumps(datos) + "\n\n").encode())
                elif monotonic() >= latido:
                    self.wfile.write(b": activo\n\n")
                    latido = monotonic() + 1
                puente._salir.wait(.2)
            self.wfile.write(b"event: fin\ndata: {}\n\n")
        except OSError:
            pass  # The user closed the local page.

    def do_POST(self):
        if (self.headers.get_all("Host") != [self.server.host]
                or self.headers.get_all("Origin") != [self.server.origen]):
            return self._responder(403)
        if self.path != self.server.ruta + "estado":
            return self._responder(404)
        if self.headers.get_content_type() != "application/json":
            return self._responder(415)
        largos = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(largos) != 1
                or not re.fullmatch("[0-9]{1,4}", largos[0]) or int(largos[0]) > 2048):
            return self._responder(413)
        try:
            dato = json.loads(self.rfile.read(int(largos[0])).decode("utf-8"))
        except (ValueError, RecursionError):
            return self._responder(400)
        if (not isinstance(dato, dict)
                or dato.keys() != {"actual", "estado", "aviso", "cliente"}
                or not all(isinstance(v, str) and v.isprintable() for v in dato.values())
                or not CLIENTE.fullmatch(dato["cliente"])
                or not VIDEO.fullmatch(dato["actual"])
                or len(dato["estado"]) > 120 or len(dato["aviso"]) > 300):
            return self._responder(400)
        respuesta = self.server.puente._intercambiar(**dato)
        if respuesta is None:
            return self._responder(409)
        self._responder(200, json.dumps(respuesta).encode(), "application/json")


class ServidorYT:
    def __init__(self, volumen: float, fundido: float, demo: bool = False, externo=False,
                 cerrar_con_panel=False):
        self.url = ""
        self.externo = externo
        self.cerrar_con_panel = cerrar_con_panel
        self._salir = threading.Event()
        self._lock = threading.Lock()
        self._cliente = ""
        self._ultimo = 0.0
        self._informe = DESCONECTADO
        self._datos = dict(escena="Waiting", vida=None, titulo="", video="",
                           volumen=volumen, fundido=fundido, demo=demo)

    def __enter__(self):
        self._http = _HTTP(self)
        self.url = self._http.origen + self._http.ruta
        self._hilo = threading.Thread(target=self._http.serve_forever, args=(0.05,),
                                      name="reproductor-local", daemon=True)
        self._hilo.start()
        return self

    def __exit__(self, tipo, valor, traza):
        self._salir.set()
        self._http.shutdown()
        self._http.server_close()
        self._hilo.join()
        with self._lock:
            self.url = self._cliente = ""
            self._informe = DESCONECTADO

    def publicar(self, escena: str, vida: int | None, titulo: str, video: str):
        if not VIDEO.fullmatch(video):
            raise ValueError("Invalid YouTube video ID.")
        with self._lock:
            self._datos.update(escena=escena, vida=vida, titulo=titulo, video=video)

    def _intercambiar(self, cliente, actual, estado, aviso):
        with self._lock:
            ahora = monotonic()
            if not self.url or (self._cliente and self._cliente != cliente
                                and ahora - self._ultimo < 3):
                return None
            self._cliente, self._ultimo = cliente, ahora
            self._informe = (actual, estado, aviso)
            return self._datos.copy()

    def _pulso(self, cliente):
        with self._lock:
            ahora = monotonic()
            if self._cliente != cliente:
                if self._cliente and ahora - self._ultimo < 3:
                    return None
                self._cliente = cliente
                self._informe = ("", "Choose a playback mode", "")
            self._ultimo = ahora
            return self._datos.copy()

    @property
    def informe(self) -> tuple[str, str, str]:
        with self._lock:
            if not self._cliente or monotonic() - self._ultimo >= 3:
                return DESCONECTADO
            return self._informe

    def panel_cerrado(self, inicio):
        """Allow time to open or reload the dashboard before stopping the detector."""
        with self._lock:
            if self._cliente:
                return monotonic() - self._ultimo >= 15
            return monotonic() - inicio >= 180
