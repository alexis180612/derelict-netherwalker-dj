"""Configuration, track matching and scene-aware album rotation."""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
CONFIG = RAIZ / "config.json"
TRACKS = RAIZ / "tracks"
FORMATOS = (".ogg", ".wav", ".mp3", ".flac")


def validar(cfg: dict) -> None:
    def numero(v, minimo, maximo):
        return type(v) in (int, float) and math.isfinite(v) and minimo <= v <= maximo

    def zona(rect):
        if not isinstance(rect, list) or len(rect) != 4 or not all(numero(v, 0, 1) for v in rect):
            return False
        x, y, w, h = rect
        return w > 0 and h > 0 and x + w <= 1.00001 and y + h <= 1.00001

    if not isinstance(cfg, dict) or cfg.get("version") != 1:
        raise ValueError("Unsupported configuration format.")
    for campo, minimo, maximo in [
        ("monitor", 1, 128), ("fps", 1, 30), ("ancho_maximo", 480, 4096),
        ("volumen", 0, 1), ("crossfade_s", 0.1, 15), ("vida_baja_pct", 1, 99),
        ("recuperacion_pct", 1, 100), ("combate_por_dano_s", 0, 60),
    ]:
        if not numero(cfg.get(campo), minimo, maximo):
            raise ValueError(f"Set {campo} to a value between {minimo} and {maximo}.")
    if type(cfg["monitor"]) != int or type(cfg["ancho_maximo"]) != int or not zona(cfg["ventana"]):
        raise ValueError("Check the monitor number, capture width and window bounds.")
    if cfg["recuperacion_pct"] <= cfg["vida_baja_pct"]:
        raise ValueError("The recovery threshold must exceed the low health threshold.")
    for modo in ("interfaz", "ambiente", "salida"):
        if not numero(cfg["estabilidad_s"][modo], 0, 30):
            raise ValueError("Set each stability interval to a value between 0 and 30 seconds.")
    if type(cfg["estimar_ambiente"]) != bool:
        raise ValueError("estimar_ambiente must be true or false.")
    if type(cfg.get("mostrar_vida", True)) != bool:
        raise ValueError("mostrar_vida must be true or false.")
    if type(cfg.get("autoaprendizaje", True)) != bool:
        raise ValueError("autoaprendizaje must be true or false.")
    if type(cfg.get("estimar_jefe", True)) != bool:
        raise ValueError("estimar_jefe must be true or false.")
    if not numero(cfg.get("rotacion_exploracion_s", 180), 0, 3600):
        raise ValueError("Set the exploration interval to a value between 0 and 3600 seconds.")
    titulos = cfg["catalogo"]
    if not isinstance(titulos, list) or not titulos or not all(isinstance(t, str) and t.strip() for t in titulos):
        raise ValueError("The catalog must be a nonempty list of track titles.")
    if "album" in cfg:
        album = cfg["album"]
        durations = album.get("durations_s") if isinstance(album, dict) else None
        if not isinstance(durations, dict) or not durations:
            raise ValueError("Provide the track durations for the selected album.")
        for title, seconds in durations.items():
            if title not in titulos or not numero(seconds, 1, 86400):
                raise ValueError(f"Check the album title and duration for {title}.")
    for titulo, ruta in cfg["archivos"].items():
        if titulo not in titulos or not isinstance(ruta, str) or not ruta:
            raise ValueError("Check each manually assigned track and filename.")
    escenas = cfg["escenas"]
    for clave, tipo in (("exploracion", "base"), ("vida_baja", "vida"), ("combate", "interfaz")):
        if clave not in escenas or escenas[clave]["tipo"] != tipo:
            raise ValueError(f"The {clave} scene must use the {tipo} type.")
    for clave, escena in escenas.items():
        if not escena["nombre"] or not numero(escena["prioridad"], 0, 999):
            raise ValueError(f"Check the name and priority of {clave}.")
        if escena["tipo"] not in ("vida", "base", "ambiente", "interfaz"):
            raise ValueError(f"Invalid scene type for {clave}.")
        if not escena["canciones"] or any(t not in titulos for t in escena["canciones"]):
            raise ValueError(f"Check the catalog entries for {clave}.")
        for m in escena["muestras"]:
            if not zona(m["zona"]) or not numero(m["umbral"], 0, 1):
                raise ValueError(f"Check the sample for {clave}.")
            if len(m["rgb"]) != 3 or not all(numero(v, 0, 255) for v in m["rgb"]):
                raise ValueError(f"Check the color for {clave}.")
            modo = m["modo"]
            if m.get("ancla") == "derelict":
                if modo != "vida" or not numero(m["paso"], .001, .05):
                    raise ValueError("Check the health bar anchor.")
                for color in ("azul", "verde"):
                    if len(m[color]) != 3 or not all(numero(v, 0, 255) for v in m[color]):
                        raise ValueError(f"Check the health bar color setting {color}.")
            if (modo == "vida") != (clave == "vida_baja"):
                raise ValueError(f"Incompatible sample for {clave}.")
            if modo in ("vida", "color"):
                if not numero(m["tolerancia"], 1, 255) or not numero(m["cobertura"], 0.001, 1):
                    raise ValueError(f"Check the tolerance for {clave}.")
            elif modo in ("interfaz", "ambiente"):
                n = 36 * 12 if modo == "interfaz" else 12 * 4 + 4
                if len(m["firma"]) != n or not all(numero(v, 0, 255) for v in m["firma"]):
                    raise ValueError(f"Invalid visual signature for {clave}.")
            else:
                raise ValueError(f"Unknown detection mode for {clave}.")


def cargar(ruta=CONFIG) -> dict:
    try:
        cfg = json.loads(ruta.read_text(encoding="utf-8-sig"))
        validar(cfg)
        return cfg
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError) as exc:
        raise ValueError(f"Could not read {ruta.name}. {exc}") from exc


def guardar(cfg: dict, ruta=CONFIG) -> None:
    """Replace the previous configuration only once the new file is complete."""
    validar(cfg)
    contenido = json.dumps(cfg, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=ruta.parent, delete=False) as temporal:
        nombre = Path(temporal.name)
    try:
        nombre.write_text(contenido, encoding="utf-8")
        os.replace(nombre, ruta)
    finally:
        nombre.unlink(missing_ok=True)


def normalizar(texto: str) -> str:
    limpio = unicodedata.normalize("NFKD", texto.casefold()).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", limpio))


def inventario(cfg: dict, carpeta=TRACKS) -> tuple[dict[str, Path], list[Path]]:
    """The longest match distinguishes the two Elden Stav titles."""
    carpeta.mkdir(parents=True, exist_ok=True)
    disponibles = sorted(
        (p for p in carpeta.rglob("*") if p.suffix.lower() in FORMATOS
         and not p.name.startswith(".") and p.is_file()),
        key=lambda p: (FORMATOS.index(p.suffix.lower()), str(p).casefold()),
    )
    pistas = {}
    for titulo, archivo in cfg["archivos"].items():
        ruta = carpeta / archivo
        if ruta in disponibles:
            pistas[titulo] = ruta
    manuales = set(pistas.values())
    alias = sorted(((normalizar(t), t) for t in cfg["catalogo"]), key=lambda a: -len(a[0]))
    for archivo in disponibles:
        if archivo in manuales:
            continue
        nombre = f" {normalizar(archivo.stem)} "
        for texto, titulo in alias:
            if f" {texto} " in nombre:
                pistas.setdefault(titulo, archivo)
                break
    usados = set(pistas.values())
    return pistas, [p for p in disponibles if p not in usados]


def videos(cfg: dict, ruta=RAIZ / "youtube.json") -> dict[str, str]:
    """Read the local video IDs without a network request or API key."""
    try:
        ids = json.loads(ruta.read_text(encoding="utf-8-sig"))
        if not isinstance(ids, dict):
            raise ValueError("Expected a JSON object.")
        disponibles = {t: ids[t] for t in cfg["catalogo"] if t in ids}
        if not disponibles or any(not isinstance(v, str) or not re.fullmatch(r"[\w-]{11}", v, re.ASCII)
                                  for v in disponibles.values()):
            raise ValueError("Each video needs an 11-character ID.")
        if len(set(disponibles.values())) != len(disponibles):
            raise ValueError("Duplicate video IDs found.")
        return disponibles
    except (ValueError, OSError) as exc:
        raise ValueError(f"Check {ruta.name}. {exc}") from exc


def _candidates(cfg, clave, pistas, fallidos):
    """Rank the available tracks by scene affinity, then exploration preference."""
    prioridad = cfg["escenas"][clave]["canciones"]
    orden = prioridad + cfg["escenas"]["exploracion"]["canciones"] + cfg["catalogo"]
    return [t for t in dict.fromkeys(orden) if t in pistas and pistas[t] not in fallidos]


def elegir(cfg: dict, clave: str, pistas: dict, fallidos: set, turno=0) -> tuple[str, Path | str | None]:
    """Preview a scene choice without advancing the playback session."""
    opciones = _candidates(cfg, clave, pistas, fallidos)
    if opciones:
        titulo = opciones[turno % len(opciones) if clave == "exploracion" else 0]
        return titulo, pistas[titulo]
    return cfg["escenas"][clave]["canciones"][0], None


class Seleccion:
    """Share a single album cycle across scene changes and timed transitions."""
    def __init__(self, cfg, pistas):
        self.cfg, self.pistas = cfg, pistas
        self.durations = cfg.get("album", {}).get("durations_s", {})
        self.played = set()
        self.clave, self.desde = None, 0
        self.ultima = None

    def _interval(self, clave):
        # Menu screens keep their theme until the player leaves.
        if clave in ("mapa", "inventario"):
            return 0
        duration = self.durations.get(self.ultima)
        interval = max(1, duration - self.cfg["crossfade_s"]) if duration else 180
        if clave == "exploracion":
            interval = min(interval, self.cfg.get("rotacion_exploracion_s", 180))
        return interval

    def actualizar(self, clave, ahora, fallidos):
        current = self.pistas.get(self.ultima)
        interval = self._interval(clave)
        due = interval > 0 and ahora - self.desde >= interval
        if clave == self.clave and current is not None and current not in fallidos and not due:
            return self.ultima, current

        choices = _candidates(self.cfg, clave, self.pistas, fallidos)
        if self.durations:
            choices = [title for title in choices if title in self.durations]
        self.clave, self.desde = clave, ahora
        if not choices:
            self.ultima = None
            return self.cfg["escenas"][clave]["canciones"][0], None

        fresh = [title for title in choices if title not in self.played]
        if not fresh:
            self.played.clear()
            # Avoid replaying the last title at the boundary between two cycles.
            fresh = [title for title in choices if title != self.ultima] or choices
        self.ultima = fresh[0]
        self.played.add(self.ultima)
        return self.ultima, self.pistas[self.ultima]
