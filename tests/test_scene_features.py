"""No desktop, browser, network, or personal screenshots are used here."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import red_vision as live
from scene_features import WIDTH, encode, fit_context, predict, validate_context
from train_vision import evaluate_frames
from validate_vision import burst


class SceneFeatures(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = F.normalize(torch.rand((16, live.DIM)), dim=1)
        self.h = torch.rand((16, WIDTH))
        self.y = torch.arange(16) % 2

    def test_same_backbone_one_pass(self):
        model = live.extractor()
        frame = torch.randn(1, 3, 224, 224)
        deep, shallow = encode(model, frame)
        self.assertTrue(torch.allclose(deep, live.rasgos(model, frame)))
        self.assertEqual(tuple(shallow.shape), (1, WIDTH))

    def test_context_integrity_and_new_classes(self):
        ctx = fit_context(self.x, self.h, self.y, 2)
        validate_context(ctx, 2, live.DIM)
        ctx["votes"] = F.pad(ctx["votes"], (0, 1))
        weights = F.normalize(torch.randn(3, live.DIM))
        linear = predict(self.x, self.h, weights, 18, None)
        out = predict(self.x, self.h, weights, 18, ctx)
        self.assertTrue(torch.allclose(out[:, 2], linear[:, 2]))
        self.assertTrue(torch.allclose(out.sum(1), torch.ones(16)))
        ctx["scale"][0] = 0
        with self.assertRaises(ValueError):
            validate_context(ctx, 3, live.DIM)

    def test_modal_takes_priority_over_rest(self):
        with patch("red_vision.menu_scene", return_value="mapa"), \
                patch("red_vision.estado_juego", return_value="segura"):
            self.assertEqual(live.game_cue(None, ["mapa", "descanso"], {"segura": "descanso"}),
                             ("mapa", "mapa"))

    def test_abstention_is_not_an_accepted_decision(self):
        with patch("train_vision.leer", return_value=None):
            result = evaluate_frames(self.x[:2], self.h[:2], self.y[:2], ["a", "b"],
                                     ["ruinas", "bosque"], self.x[:2], self.x[:2], None, {},
                                     min_conf=1.1)
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["accepted"], 0)
        self.assertEqual(result["correct_accepted"], 0)

    def test_reviewed_minute_is_shared_across_scenes(self):
        self.assertEqual(burst(Path("forest/revisada-20261228_1748/b.jpg")),
                         burst(Path("combat/revisada-20261228_1748/a.jpg")))

    def test_first_launch_never_replaces_local_training(self):
        with TemporaryDirectory() as td:
            model = Path(td) / "derelict_net.pt"
            model.with_name("starter.pt").write_bytes(b"starter")
            with patch.object(live, "MODELO", model):
                live.ensure_starter()
                self.assertEqual(model.read_bytes(), b"starter")
                model.write_bytes(b"my model")
                live.ensure_starter()
                self.assertEqual(model.read_bytes(), b"my model")
