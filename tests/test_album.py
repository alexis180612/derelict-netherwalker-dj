"""Offline tests for scene-aware rotation of Netherwalker's Odyssey of Respair."""
import unittest

from biblioteca import Seleccion, cargar, validar, videos


class AlbumRotation(unittest.TestCase):
    def setUp(self):
        self.cfg = cargar()
        self.videos = videos(self.cfg)
        self.album = self.cfg["album"]["durations_s"]
        self.player = Seleccion(self.cfg, self.videos)

    def test_official_album_coverage(self):
        self.assertEqual(self.cfg["album"]["title"], "Odyssey of Respair")
        self.assertEqual(len(self.album), 14)
        self.assertNotIn("Crusades of the Elden Stav", self.album)
        self.assertEqual(len({self.videos[title] for title in self.album}), 14)
        for scene in self.cfg["escenas"].values():
            self.assertTrue(set(scene["canciones"]).issubset(self.album))

    def test_entire_album_even_when_only_two_scenes_alternate(self):
        played = []
        for i in range(42):
            scene = ("bosque", "combate")[i % 2]
            selection = self.player.actualizar(scene, 10 * i, set())
            self.assertEqual(selection, self.player.actualizar(scene, 10 * i + 1, set()))
            title, video = selection
            self.assertEqual(video, self.videos[title])
            if played:
                self.assertNotEqual(played[-1], title)
            played.append(title)
        self.assertEqual(played[:2], ["The Elden Stav", "Battle of Tredem"])
        for start in range(0, 42, 14):
            self.assertEqual(set(played[start:start + 14]), set(self.album))

    def test_stable_gameplay_moves_at_track_end_even_for_short_tracks(self):
        now = 0
        played = []
        for _ in self.album:
            title, _ = self.player.actualizar("muerte", now, set())
            played.append(title)
            now += self.album[title] - self.cfg["crossfade_s"]
            self.assertEqual(self.player.actualizar("muerte", now - .1, set())[0], title)
        self.assertEqual(played[0], "Eyes of Obscura")
        self.assertEqual(set(played), set(self.album))

    def test_cycle_boundary_avoids_replaying_the_last_scene_favorite(self):
        available = {title: title for title in ("Frost Troll", "Tavern")}
        player = Seleccion(self.cfg, available)
        self.assertEqual(player.actualizar("nieve", 0, set())[0], "Frost Troll")
        self.assertEqual(player.actualizar("pueblo", 10, set())[0], "Tavern")
        self.assertEqual(player.actualizar("descanso", 20, set())[0], "Frost Troll")

    def test_failed_or_missing_tracks_do_not_block_rotation(self):
        tracks = {"Crystal Knight": "a", "Army of Darkness": "b", "Crusades of the Elden Stav": "c"}
        player = Seleccion(self.cfg, tracks)
        self.assertEqual(player.actualizar("ruinas", 0, set())[1], "a")
        self.assertEqual(player.actualizar("ruinas", 1, {"a"})[1], "b")
        self.assertEqual(player.actualizar("bosque", 2, {"a"})[1], "b")
        self.assertIsNone(player.actualizar("bosque", 3, {"a", "b"})[1])
        self.assertEqual(player.actualizar("bosque", 4, {"b"})[1], "a")

    def test_invalid_durations_rejected_and_legacy_configs_supported(self):
        for invalid in (0, True, "90", float("nan")):
            self.album["Tavern"] = invalid
            with self.assertRaises(ValueError):
                validar(self.cfg)
        self.cfg.pop("album")
        validar(self.cfg)
        player = Seleccion(self.cfg, self.videos)
        self.assertEqual(player.actualizar("pueblo", 0, set())[0], "Tavern")
