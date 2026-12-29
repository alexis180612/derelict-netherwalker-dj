"""Synthetic menu frames and unrelated UI shapes. No game assets required."""
import unittest

import cv2
import numpy as np

from menus import menu_scene


def frame():
    return np.full((416, 640, 3), 34, dtype=np.uint8)


def modal(travel=False):
    img = frame()
    cv2.rectangle(img, (172, 116), (468, 332), (200,)*3, 2)
    cv2.line(img, (195, 136), (448, 136), (160,)*3, 1)
    if travel:
        cv2.line(img, (303, 147), (303, 294), (200,)*3, 1)
        for y in range(157, 291, 11):
            cv2.line(img, (216, y), (279, y), (192,)*3, 1)
        cv2.rectangle(img, (321, 150), (432, 212), (170,)*3, 1)
    else:
        for x in range(198, 424, 23):
            for y in range(157, 260, 23):
                cv2.rectangle(img, (x, y), (x+16, y+16), (189,)*3, 1)
    return img


def sidebar():
    img = frame()
    cv2.rectangle(img, (37, 106), (158, 283), (185,)*3, 1)
    for y in range(123, 326, 26):
        cv2.rectangle(img, (10, y), (30, y+20), (193,)*3, 1)
    return img


class Menus(unittest.TestCase):
    def test_travel_and_items_at_multiple_scales(self):
        for img, expected in ((modal(True), "mapa"), (modal(), "inventario"),
                              (sidebar(), "inventario")):
            for scale in (.8, 1., 2.):
                with self.subTest(expected=expected, scale=scale):
                    scaled = cv2.resize(img, None, fx=scale, fy=scale)
                    self.assertEqual(menu_scene(scaled), expected)
                    self.assertEqual(menu_scene(255 - scaled), expected)

    def test_sidebar_with_tooltip(self):
        img = sidebar()
        img[110:239, 75:200] = 71
        self.assertEqual(menu_scene(img), "inventario")

    def test_borders_or_toolbar_alone_are_insufficient(self):
        img = frame()
        cv2.rectangle(img, (173, 120), (467, 328), (190,)*3, 2)
        self.assertIsNone(menu_scene(img))
        img = sidebar()
        img[:, :34] = 0
        self.assertIsNone(menu_scene(img))
        img = sidebar()
        img[:, 34:] = 0
        self.assertIsNone(menu_scene(img))

    def test_unrelated_views(self):
        rng = np.random.default_rng(3)
        for invalid in (None, frame(), frame()[:, :, 0], frame()[:60, :90],
                        rng.integers(0, 256, frame().shape, dtype=np.uint8)):
            self.assertIsNone(menu_scene(invalid))
