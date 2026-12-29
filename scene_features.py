"""Learn texture and layout prototypes from the same MobileNet forward pass."""
from __future__ import annotations

import torch
from torch.nn import functional as F

# Earlier layers retain local structure, even when the avatar dominates the scene.
TAPS = (0, 1, 3, 4, 5, 6, 8)
WIDTH = 224
MAX_CENTERS = 8


def encode(model, batch):
    parts = []
    for i, block in enumerate(model.features):
        batch = block(batch)
        if i in TAPS:
            parts.append(batch.mean((2, 3)))
    deep = F.normalize(model.avgpool(batch).flatten(1), dim=1)
    return deep, torch.cat(parts, dim=1)


def joint(deep, shallow, mean, scale):
    shallow = F.normalize((shallow - mean) / scale, dim=1)
    return F.normalize(torch.cat((shallow, .5 * deep), dim=1), dim=1)


def cluster(features, count):
    """Deterministic spherical k-means, capped independently for every class."""
    average = F.normalize(features.mean(0), dim=0)
    centers = [features[(features @ average).argmax()]]
    for _ in range(1, count):
        affinity = (features @ torch.stack(centers).T).amax(1)
        if affinity.min() > .9999:
            break
        centers.append(features[affinity.argmin()])
    centers = torch.stack(centers)
    for _ in range(6):
        membership = (features @ centers.T).argmax(1)
        groups = [features[membership == i] for i in range(len(centers))]
        centers = F.normalize(torch.stack([g.mean(0) for g in groups if len(g)]), dim=1)
    return centers


def fit_context(deep, shallow, labels, n):
    """Fit on training features alone. Keep pooled centers, never screenshots."""
    if n < 2 or len(deep) < 2 * n or len(labels.unique()) != n:
        return None
    mean = shallow.mean(0)
    scale = shallow.std(0).clamp_min(1e-4)
    features = joint(deep, shallow, mean, scale)
    centers, ids = [], []
    for i in range(n):
        group = features[labels == i]
        pool = cluster(group, min(MAX_CENTERS, max(1, len(group) // 3)))
        centers.append(pool)
        ids.extend([i] * len(pool))
    return dict(mean=mean, scale=scale, centers=torch.cat(centers),
                votes=F.one_hot(torch.tensor(ids), n).float())


def validate_context(context, n, width):
    if context is None:
        return
    k = len(context["centers"])
    shapes = dict(mean=(WIDTH,), scale=(WIDTH,), centers=(k, WIDTH + width), votes=(k, n))
    if not 1 <= k <= n * MAX_CENTERS or set(context) != set(shapes):
        raise ValueError("Invalid scene context.")
    for key, shape in shapes.items():
        t = context[key]
        if (not isinstance(t, torch.Tensor) or t.shape != shape or
                t.dtype != torch.float32 or not torch.isfinite(t).all()):
            raise ValueError("Invalid scene context weights.")
    votes = context["votes"]
    if (votes < 0).any() or not torch.allclose(votes.sum(1), torch.ones(k)):
        raise ValueError("Invalid scene assignments.")
    if (context["scale"] <= 0).any():
        raise ValueError("Invalid scene feature scale.")


def predict(deep, shallow, weights, scale, context):
    linear = (deep @ weights.T * scale).softmax(1)
    if context is None:
        return linear
    z = joint(deep, shallow, context["mean"], context["scale"])
    affinities = (z @ context["centers"].T * 10.).softmax(1)
    votes = context["votes"]
    # Newly learned classes may not yet have context centers. Preserve their
    # linear probability mass until the next complete local fit.
    known = votes.sum(0).gt(0).float()
    mass = (linear * known).sum(1, keepdim=True)
    return (affinities @ votes * mass + (.2 * known + 1.2 * (1 - known)) * linear) / 1.2
