"""Offline leave-one-burst-out evaluation. Never saves or activates a model."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time

import cv2
import torch

from biblioteca import cargar
from red_vision import DATOS, MODELO, cargar_pesos, dispositivo
from scene_features import fit_context
from train_vision import MAXIMO, ajustar, evaluate_frames, extraer, inventario, report


def burst(path):
    # The reviewed folders carry a minute timestamp shared across scene labels.
    return path.parent.name if path.parent.name.startswith(("revisada-", "reviewed-")) else path.parent


def evaluate(dataset=DATOS, model=MODELO, device="auto"):
    cfg = cargar()
    cv2.setNumThreads(1)
    target = dispositivo(device)
    torch.set_num_threads(2)
    if model == MODELO and not model.exists():
        model = model.with_name("starter.pt")
    backbone, _ = cargar_pesos(model, cfg["escenas"])
    by_scene = inventario(dataset, cfg, MAXIMO)
    samples = [(path, scene) for scene, files in by_scene.items() for path in files
               if not path.relative_to(dataset / scene).parts[0].startswith("auto-")]
    scenes = list(dict.fromkeys(scene for _, scene in samples))
    if len(scenes) < 2:
        raise ValueError("Collect reviewed examples for at least two scenes first.")
    deadline = time.perf_counter() + 300
    # Each original has one deterministic training augmentation. Neither view
    # can be used in a fold where its original is reserved for testing.
    rows = [(path, scenes.index(scene), False) for path, scene in samples]
    deep, _, _, texture = extraer(backbone.to(target), rows, target, 8, deadline)
    groups = [burst(p) for p, _ in samples]
    totals = Counter()
    breakdown = {scene: [0, 0, 0] for scene in scenes}
    for group in dict.fromkeys(groups):
        train = [i for i, g in enumerate(groups) if g != group]
        counts = Counter(samples[i][1] for i in train)
        labels = [s for s in scenes if counts[s]]
        test = [i for i, g in enumerate(groups) if g == group and samples[i][1] in counts]
        if not test or len(labels) < 2:
            continue
        fit = [j for i in train for j in (i*2, i*2 + 1)]
        y = torch.tensor([labels.index(samples[i][1]) for i in train]).repeat_interleave(2)
        w, c, _ = ajustar(deep[fit], y, len(labels), torch.device("cpu"), 45, deadline)
        ctx = fit_context(deep[fit], texture[fit], y, len(labels))
        idx = [i*2 for i in test]
        result = evaluate_frames(deep[idx], texture[idx],
                                 torch.tensor([labels.index(samples[i][1]) for i in test]),
                                 [samples[i][0] for i in test], labels, w, c, ctx, counts)
        for label, stats in result.pop("by_scene").items():
            for i, value in enumerate(stats):
                breakdown[label][i] += value
        totals.update(result)
    if not totals["total"]:
        raise ValueError("Collect at least two separate bursts per scene for evaluation.")
    totals["clases"] = sum(bool(row[1]) for row in breakdown.values())
    report(totals, len(scenes))
    for scene, (hits, count, accepted) in breakdown.items():
        name = cfg["escenas"][scene]["nombre"]
        detail = f"{hits}/{count} top-1 · {accepted} accepted" if count else "needs a second burst"
        print(f"  {name:<24}  {detail}")
    print(f"Not scored · {len(samples) - totals['total']} of {len(samples)} reviewed frames")
    return dict(totals, by_scene=breakdown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATOS)
    parser.add_argument("--model", type=Path, default=MODELO)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    try:
        evaluate(args.dataset, args.model, args.device)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
