"""Train the classifier on frozen MobileNetV3-Small features."""
from __future__ import annotations

import time
INICIO = time.perf_counter()
import argparse
import hashlib
import itertools
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from urllib.error import URLError

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from biblioteca import cargar
from almacen_auto import MAXIMO, bloqueo
from aprendizaje import DUDAS, fotos_auto
from scene_features import WIDTH, encode, fit_context, predict
from red_vision import ensure_starter, game_cue, game_events, scene_probabilities
from red_vision import (DATOS, DIM, FORMATO, LADO, MODELO, cargar_pesos, dispositivo,
                        extractor, preparar_bgr, rasgos)

TIPOS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ESCALA = 18.


def inventario(raiz, cfg, por_clase, *, permite_vacio=False):
    """Sample across bursts before adding more frames from the same burst."""
    if not raiz.is_dir():
        raise ValueError(f"Missing {raiz}. Select 2 or G to capture screenshots.")
    datos = {}
    usados = {}
    ambiguas = set()
    for clave in cfg["escenas"]:
        carpeta = raiz / clave
        grupos = {}
        for ruta in sorted(carpeta.rglob("*")) if carpeta.is_dir() else ():
            partes = ruta.relative_to(carpeta).parts
            if (any(p.startswith(".") for p in partes) or ruta.suffix.lower() not in TIPOS
                    or not ruta.is_file() or ruta.is_symlink()):
                continue
            grupo = partes[0] if len(partes) > 1 else "."
            grupos.setdefault(grupo, []).append(ruta)
        elegidas = []
        for fila in itertools.zip_longest(*reversed(list(grupos.values()))):
            for ruta in fila:
                if ruta is None or len(elegidas) >= por_clase:
                    continue
                marca = hashlib.sha256(ruta.read_bytes()).digest()
                auto = ruta.relative_to(carpeta).parts[0].startswith("auto-")
                if auto and marca in ambiguas:
                    continue
                if marca in usados:
                    anterior, otra, era_auto = usados[marca]
                    if not era_auto:
                        if anterior != clave and not auto:
                            raise ValueError(f"The same screenshot has two labels, {anterior} and {clave}.")
                        continue
                    if auto and anterior == clave:
                        continue
                    # Prefer manual labels. Conflicting predictions for the
                    # same JPEG should never block subsequent training runs.
                    (elegidas if anterior == clave else datos[anterior]).remove(otra)
                    del usados[marca]
                    if auto:
                        ambiguas.add(marca)
                        continue
                usados[marca] = (clave, ruta, auto)
                elegidas.append(ruta)
            if len(elegidas) >= por_clase:
                break
        if elegidas:
            datos[clave] = elegidas
    datos = {clave: rutas for clave, rutas in datos.items() if rutas}
    if not datos and not permite_vacio:
        raise ValueError("No labeled images found. Select 2 or G in the menu or run capture_dataset.py.")
    return datos


def separar(datos):
    """Hold out one full burst for each scene with multiple bursts."""
    filas = []
    for indice, rutas in enumerate(datos.values()):
        grupos = sorted({p.parent for p in rutas})
        reserva = grupos[-1] if len(grupos) >= 2 else None
        filas.extend((p, indice, p.parent == reserva) for p in rutas)
    return filas


def filtrar_etiquetas(datos, raiz, anteriores=None):
    """Require manual review or multiple distinct automatic samples for new labels."""
    previas = (anteriores or {}).get("revisadas", {})
    conocidas = (anteriores or {}).get("clases", [])
    revisadas = {k: previas[k] for k in conocidas if previas.get(k) and k not in datos}
    aceptadas = {}
    for clave, rutas in datos.items():
        manuales = [p for p in rutas if not p.relative_to(raiz / clave).parts[0].startswith("auto-")]
        revisadas[clave] = len(manuales) or previas.get(clave, 0)
        if clave in ("muerte", "victoria"):
            rutas = manuales
        if not rutas or (clave not in conocidas and not manuales and len(rutas) < 3):
            print(f"Waiting for more examples of {clave}.")
            continue
        aceptadas[clave] = rutas
    return aceptadas, revisadas


def leer(ruta):
    b = np.frombuffer(ruta.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(b, cv2.IMREAD_COLOR) if len(b) else None
    if img is None or min(img.shape[:2]) < 16:
        raise ValueError(f"The image at {ruta} is unreadable or too small.")
    return img


def comprobar_tiempo(limite):
    if time.perf_counter() > limite:
        raise TimeoutError("Training timed out. The previous model is unchanged. Reduce --max-per-class "
                           "or increase --seconds.")


def extraer(red, filas, device, lote, limite):
    bloques, etiquetas, pruebas = [], [], []
    texture = []
    pendientes = []

    def enviar():
        comprobar_tiempo(limite)
        with torch.no_grad():
            x = torch.stack(pendientes).to(device)
            deep, shallow = encode(red, x)
            bloques.append(deep.cpu())
            texture.append(shallow.cpu())
        pendientes.clear()

    for ruta, y, reserva in filas:
        img = leer(ruta)
        h, w = img.shape[:2]
        # Vary framing and brightness slightly without mirroring the menus.
        variantes = [img]
        if not reserva:
            dx, dy = max(1, w//40), max(1, h//40)
            variantes.append(cv2.convertScaleAbs(img[dy:h-dy, dx:w-dx], alpha=.93, beta=3))
        for vista in variantes:
            pendientes.append(preparar_bgr(vista))
            etiquetas.append(y)
            pruebas.append(reserva)
            if len(pendientes) == lote:
                enviar()
    if pendientes:
        enviar()
    return torch.cat(bloques), torch.tensor(etiquetas), torch.tensor(pruebas), torch.cat(texture)


def evaluate_frames(x, shallow, y, paths, classes, weights, centers, context,
                    reviewed, min_sim=.38, min_conf=.46):
    """Measure raw network decisions, then HUD-aware predictions before music smoothing."""
    raw = predict(x, shallow, weights, ESCALA, context)
    events = game_events(classes, reviewed)
    scores = scene_probabilities(raw, classes, events)
    predicted = scores.argmax(1)
    hits = accepted = correct = 0
    details = {}
    for i, path in enumerate(paths):
        expected = classes[int(y[i])]
        _, cue = game_cue(leer(path), classes, events)
        k = int(predicted[i])
        result = cue or classes[k]
        confident = bool(cue) or (float(scores[i, k]) >= min_conf and
                                  float(x[i] @ centers[k]) >= min_sim)
        row = details.setdefault(expected, [0, 0, 0])
        row[0] += int(result == expected)
        row[1] += 1
        row[2] += int(confident)
        hits += int(result == expected)
        accepted += int(confident)
        correct += int(confident and result == expected)
    return dict(aciertos=int((raw.argmax(1) == y).sum()), total=len(paths), clases=len(details),
                top1=hits, accepted=accepted, correct_accepted=correct, by_scene=details)


def report(metrics, n):
    total, accepted = metrics['total'], metrics['accepted']
    print(f"Held-out bursts · {total} frames covering {metrics['clases']}/{n} scenes")
    for name, key in (("MobileNet alone", "aciertos"), ("With interface cues", "top1")):
        print(f"  {name} · {metrics[key]}/{total} ({metrics[key]/total:.1%})")
    if accepted:
        hits = metrics['correct_accepted']
        print(f"  Accepted decisions · {hits}/{accepted} ({hits/accepted:.1%}) · "
              f"coverage {accepted/total:.1%} · uncertain {total-accepted}")


def ajustar(x, y, n, device, epocas, limite):
    """Initialize the classifier with centroids and train only n × 576 weights."""
    centros = F.normalize(torch.stack([x[y == i].mean(0) for i in range(n)]), dim=1)
    if n == 1:
        return centros, centros, 0
    importancia = (1 / torch.bincount(y, minlength=n).float()).to(device)
    cabeza = nn.Linear(DIM, n, bias=False)
    with torch.no_grad():
        cabeza.weight.copy_(centros)
    cabeza.to(device)
    x, y = x.to(device), y.to(device)
    # Use precomputed features in one batch to avoid backpropagating through the network.
    for paso in range(epocas):
        if paso % 5 == 0:
            comprobar_tiempo(limite)
        cabeza.zero_grad(set_to_none=True)
        logits = F.linear(x, F.normalize(cabeza.weight, dim=1)) * ESCALA
        perdida = F.cross_entropy(logits, y, weight=importancia)
        perdida.backward()
        with torch.no_grad():
            cabeza.weight.add_(cabeza.weight.grad, alpha=-.06)
    pesos = F.normalize(cabeza.weight.detach().cpu(), dim=1)
    return pesos, centros, epocas


def guardar_atomico(datos, ruta, escenas):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=ruta.parent, suffix=".tmp", delete=False) as f:
        temporal = Path(f.name)
    try:
        torch.save(datos, temporal)
        # Check that the new model loads offline before replacing the old one.
        cargar_pesos(temporal, escenas)
        os.replace(temporal, ruta)
    finally:
        temporal.unlink(missing_ok=True)


def ajustar_rechazo(dudas, red, centros, destino, lote, limite):
    """Never assign uncertain frames to the previous scene or to Exploration.

    If the lower quartile of their similarities exceeds the baseline,
    raise the rejection threshold within bounds. These frames remain unlabeled.
    """
    base = .65 if len(centros) == 1 else .38
    if len(dudas) < 4:
        return base
    similares = []
    with torch.inference_mode():
        for i in range(0, len(dudas), lote):
            comprobar_tiempo(limite)
            X = torch.stack([preparar_bgr(leer(p)) for p in dudas[i:i+lote]])
            parecidos = rasgos(red, X.to(destino)).cpu() @ centros.T
            similares.extend(parecidos.max(1).values.tolist())
    return min(base + .04, max(base, float(np.quantile(similares, .25))))


def entrenar(args, inicio):
    cfg = cargar()
    cv2.setNumThreads(1)
    torch.manual_seed(27)
    destino = dispositivo(args.device)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    automatico = getattr(args, "automatico", False)
    anteriores = None
    base = None
    if args.output.is_file():
        try:
            base, anteriores = cargar_pesos(args.output, cfg["escenas"])
        except ValueError:
            if automatico:
                raise
            print("Cannot reuse the previous model. Loading the official weights.")
    # Record only images that existed before this dataset was assembled.
    fotos = fotos_auto(args.dataset, cfg["escenas"])
    if automatico and anteriores and not fotos.difference(anteriores.get("fotos_auto", [])):
        print("Batch already processed. Keeping the current model.")
        return anteriores
    dudas = [args.dataset / r for r in sorted(fotos) if r.startswith(DUDAS + "/")][:MAXIMO]
    datos = inventario(args.dataset, cfg, args.max_per_class,
                       permite_vacio=automatico and anteriores is not None)
    datos, revisadas = filtrar_etiquetas(datos, args.dataset, anteriores if automatico else None)
    if not datos and not (automatico and anteriores):
        raise ValueError("Provide reviewed examples or at least three images of a new scene.")
    clases = list(datos)
    if automatico and anteriores:
        # Preserve existing classes when the model is available without private screenshots.
        clases.extend(c for c in anteriores["clases"] if c not in datos)
    if len(clases) == 1 and not (args.referencia or automatico):
        raise ValueError("Only one scene found. Add another with 2 or G, or use "
                         "--reference for a single scene.")
    if len(clases) == 1 and anteriores and len(anteriores["clases"]) > 1:
        raise ValueError("Choose another file with --output to preserve your multiclass model.")
    filas = separar(datos)
    print(f"MobileNetV3-Small · {destino.type.upper()} · Unique screenshots {len(filas)} · "
          f"Scenes {len(clases)}", flush=True)
    for clave in clases:
        e = cfg["escenas"][clave]
        print(f"  {len(datos.get(clave, [])):3d}  {e['nombre']:<24}  {e['canciones'][0]}")
    if dudas:
        print(f"Unlabeled · {len(dudas)} frames reserved to tune the rejection threshold.")
    print("Preparing ImageNet weights and extracting features…", flush=True)
    limite = inicio + args.seconds
    # Store the frozen network in the .pt file for offline reuse.
    if base is None:
        base = extractor(preentrenado=True)
    for intento in range(2):
        try:
            base.to(destino)
            if filas:
                x, y, validacion, shallow = extraer(base, filas, destino, args.batch_size, limite)
            else:
                x = torch.empty(0, DIM)
                shallow = torch.empty(0, WIDTH)
                y, validacion = torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.bool)
            n = len(clases)
            context = fit_context(x, shallow, y, n)
            if automatico and anteriores:
                # Anchor existing classes with their centroids to limit the influence of automatic labels.
                previos = anteriores["clases"]
                if context is None and anteriores.get("context"):
                    # A fresh checkout has the starter weights but no private training photos.
                    context = dict(anteriores["context"])
                    reorder = F.one_hot(torch.tensor([clases.index(c) for c in previos]), n).float()
                    context["votes"] = context["votes"] @ reorder
                x = torch.cat((x, anteriores["centros"].float()))
                y = torch.cat((y, torch.tensor([clases.index(c) for c in previos])))
                validacion = torch.cat((validacion, torch.zeros(len(previos), dtype=torch.bool)))
            evaluacion = None
            # Automatic fits may reuse earlier centroids, so they cannot provide a clean score.
            if n > 1 and validacion.any() and not automatico:
                fit = ~validacion
                p, c, _ = ajustar(x[fit], y[fit], n, destino, args.epochs, limite)
                ctx = fit_context(x[fit], shallow[fit], y[fit], n)
                paths = [path for path, _, test in filas if test]
                counts = {key: 0 for key in clases}
                for path, k, test in filas:
                    if not test and not path.parent.name.startswith("auto-"):
                        counts[clases[k]] += 1
                evaluacion = evaluate_frames(x[validacion], shallow[validacion], y[validacion],
                                              paths, clases, p, c, ctx, counts)
                report(evaluacion, n)
            elif automatico:
                print("Incremental update. Independent validation requires a fresh split.")
            else:
                print("No independent validation available. Capture another burst per scene to measure accuracy.")
            # Include the held-out screenshots in the final fit after evaluation.
            pesos, centros, pasos = ajustar(x, y, n, destino, args.epochs, limite)
            umbral = ajustar_rechazo(dudas, base, centros, destino, args.batch_size, limite)
            if automatico and anteriores:
                # Reject updates that lose a previously learned scene.
                ref = anteriores["centros"].float()
                antiguas = (ref @ anteriores["pesos"].float().T).argmax(1)
                nuevas = (ref @ pesos.T).argmax(1)
                for i, clave in enumerate(anteriores["clases"]):
                    if int(antiguas[i]) == i and clases[int(nuevas[i])] != clave:
                        raise ValueError(f"This update would lose the reference for {clave}. Keeping the previous model.")
            break
        except RuntimeError as exc:
            if intento or destino.type == "cpu" or args.device != "auto":
                raise
            print(f"Training failed on {destino.type.upper()}. Retrying on CPU. {exc}", flush=True)
            destino = torch.device("cpu")
    comprobar_tiempo(limite)
    estado = dict(formato=FORMATO, lado=LADO, clases=clases, escala=ESCALA,
                  extractor=base.cpu().state_dict(), pesos=pesos, centros=centros,
                  min_similitud=umbral, min_confianza=.46, fotos_auto=sorted(fotos),
                  imagenes={k: len(v) for k, v in datos.items()}, revisadas=revisadas, epocas=pasos,
                  validacion=evaluacion, dispositivo=destino.type, context=context)
    guardar_atomico(estado, args.output, cfg["escenas"])
    if n == 1:
        print("Reference mode · Recognizes one scene and rejects unknown scenes.")
    print(f"Saved to {args.output} · {destino.type.upper()} · {time.perf_counter()-inicio:.2f} s")
    return estado


def main(argv=None):
    inicio = INICIO if __name__ == "__main__" else time.perf_counter()
    ap = argparse.ArgumentParser(description="Train MobileNetV3-Small on local screenshots.")
    ap.add_argument("--dataset", type=Path, default=DATOS)
    ap.add_argument("--output", type=Path, default=MODELO)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-per-class", type=int, default=MAXIMO, help="maximum number of original screenshots per scene")
    ap.add_argument("--seconds", type=float, default=110, help="approximate time limit in seconds")
    ap.add_argument("--reference", dest="referencia", action="store_true",
                    help="enable Reference mode for a single scene")
    ap.add_argument("--referencia", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--automatic", dest="automatico", action="store_true",
                    help="run automatic training at session end or after 20 new screenshots")
    ap.add_argument("--automatico", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if (not 1 <= args.epochs <= 500 or not 1 <= args.batch_size <= 128
            or not 1 <= args.max_per_class <= 2000 or not 0 < args.seconds <= 7200):
        ap.error("Check the epoch count, batch size, screenshot limit and time limit.")
    try:
        if args.automatico and hasattr(os, "nice"):
            try:
                os.nice(12)
            except OSError:
                pass
        if args.output == MODELO:
            ensure_starter()
        with bloqueo(args.output.parent):
            if args.automatico:
                # Keep the report under the same lock even if the game closes during training.
                with (args.output.parent / "last_training.txt").open("w", encoding="utf8") as log:
                    with redirect_stdout(log):
                        try:
                            entrenar(args, time.perf_counter())
                        except Exception as exc:
                            print(f"The model was not replaced. {exc}")
                            raise
            else:
                entrenar(args, inicio)
    except (ValueError, OSError, RuntimeError, URLError, cv2.error, KeyboardInterrupt) as exc:
        print(f"Training stopped. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
