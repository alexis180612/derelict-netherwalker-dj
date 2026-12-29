"""Detect Derelict menu layouts from grayscale edges, independent of UI language."""
from __future__ import annotations

import cv2
import numpy as np


def _lines(profile, start, stop, coverage):
    """Find strong line positions within a fractional range of the frame."""
    first = round(start * len(profile))
    last = round(stop * len(profile))
    return first + np.flatnonzero(profile[first:last] >= coverage)


def _modal(vertical, horizontal):
    h, w = vertical.shape
    # Both sides of the modal span most of the middle third of the screen.
    edges = vertical[round(.38*h):round(.67*h)].mean(axis=0)
    left = _lines(edges, .14, .37, .72)
    right = _lines(edges, .63, .86, .72)
    if not left.size or not right.size:
        return None
    # Find a centered pair, allowing for a slightly off-center game window.
    error = np.abs(left[:, None] + right[None, :] - w)
    i, j = np.unravel_index(error.argmin(), error.shape)
    if error[i, j] > .055*w:
        return None
    x, end = left[i], right[j]
    width = end - x
    rows = horizontal[:, x:end].mean(axis=1)
    top = _lines(rows, .16, .37, .48)
    bottom = _lines(rows, .68, .88, .48)
    if not top.size or not bottom.size:
        return None
    y, height = top[0], bottom[-1] - top[0]
    if not 1.05 <= width / height <= 1.95:
        return None
    # Require a full-width title separator in addition to the outer frame.
    if rows[y+round(.05*height):y+round(.16*height)].max() < .5:
        return None

    # Travel has a tall divider just left of center and a column of destinations.
    # Item grids may also have a divider, but lack the repeated text rows.
    body = np.s_[y+round(.17*height):y+round(.80*height)]
    divider = vertical[body, x+round(.39*width):x+round(.48*width)]
    if divider.mean(axis=0).max() >= .78:
        text = horizontal[body, x+round(.12*width):x+round(.39*width)]
        lines = text.mean(axis=1)
        if sum(part.max() >= .22 for part in np.array_split(lines, 10)) >= 8:
            return "mapa"
    return "inventario"


def _inventory_sidebar(vertical, horizontal):
    h = vertical.shape[0]
    edges = vertical[round(.32*h):round(.57*h)].mean(axis=0)
    left = _lines(edges, .04, .09, .78)
    if not left.size:
        return False
    right = _lines(edges, .17, .34, .78)
    # A tooltip can obscure most of the right edge. If so, look for the
    # lower corner and require the full bottom border as additional evidence.
    if not right.size:
        lower = vertical[round(.59*h):round(.66*h)].mean(axis=0)
        right = _lines(lower, .17, .34, .78)
        if not right.size:
            return False
        bottom = horizontal[round(.64*h):round(.75*h), left[-1]:right[0]]
        if bottom.mean(axis=1).max() < .75:
            return False
    x, end = left[-1], right[0]
    if horizontal[round(.20*h):round(.32*h), x:end].mean(axis=1).max() < .65:
        return False
    toolbar = horizontal[round(.30*h):round(.81*h), round(.32*x):round(.75*x)]
    rows = np.flatnonzero(toolbar.mean(axis=1) > .77)
    # Adjacent responses belong to the same edge. Count separated buttons.
    return bool(rows.size and np.count_nonzero(np.diff(rows) > .022*h) >= 5)


def menu_scene(img_bgr: np.ndarray) -> str | None:
    """Return a travel or inventory scene ID only for a matching panel layout."""
    if (not isinstance(img_bgr, np.ndarray) or img_bgr.ndim != 3
            or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8):
        return None
    h, w = img_bgr.shape[:2]
    if h < 160 or w < 280 or not 1.15 <= w/h <= 2.8:
        return None
    if w != 640:
        img_bgr = cv2.resize(img_bgr, (640, round(h*640/w)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    vertical = np.abs(cv2.Sobel(gray, cv2.CV_16S, 1, 0)) > 145
    horizontal = np.abs(cv2.Sobel(gray, cv2.CV_16S, 0, 1)) > 145
    modal = _modal(vertical, horizontal)
    if modal:
        return modal
    return "inventario" if _inventory_sidebar(vertical, horizontal) else None
