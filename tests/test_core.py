"""python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from speedcam import core, store  # noqa: E402
from speedcam.core import Track, finish, order_points, speed_kmh, usable  # noqa: E402
from tools.evaluate import errors  # noqa: E402

TIMES = np.arange(36) / 12
METRES = 25 * TIMES  # 90 km/h


class Speed(unittest.TestCase):
    def test_exact(self):
        self.assertAlmostEqual(speed_kmh(TIMES, METRES), 90, places=3)

    def test_jumping_boxes_barely_matter(self):
        noisy = METRES.copy()
        noisy[[5, 20, 35]] += 8
        self.assertAlmostEqual(speed_kmh(TIMES, noisy), 90, delta=2)

    def test_too_short_is_not_measured(self):
        self.assertIsNone(speed_kmh(TIMES[:6], METRES[:6]))

    def test_each_vehicle_is_reported_once(self):
        tracks = {1: Track(list(TIMES), list(METRES))}
        (row, _), = finish(tracks, [1], limit=80)
        self.assertTrue(row["over"])
        self.assertEqual(tracks, {})

    def test_vehicle_hidden_for_a_moment_is_reported_once(self):
        class Values(list):  # stands in for the detector's tensors
            def int(self):
                return self

            def tolist(self):
                return list(self)

        look = iter(range(90))

        def detect(img, **_):
            t = next(look) / 12
            there = t < 5.5 and not 2 <= t < 3.5  # behind a truck for 1.5 s
            y = 450 + 70 * t
            boxes = mock.Mock(id=Values([7]) if there else None,
                              xyxy=Values([[450, y - 50, 550, y]]))
            return [mock.Mock(boxes=boxes)]

        road = {"size": [1000, 1000], "width": 10, "length": 100,
                "picture": [[400, 100], [600, 100], [900, 900], [100, 900]]}
        picture = np.zeros((1000, 1000, 3), np.uint8)
        video = [(lambda: picture.copy(), 12)] * 90
        with mock.patch.object(core, "load_model", lambda _: mock.Mock(track=detect)), \
             mock.patch.object(core, "frames", lambda _: video), \
             mock.patch.object(core, "shrink", lambda p: p):
            rows = [row for _, done, _ in core.run("x", road, live=False) for row, _ in done]
        self.assertEqual([row["vehicle"] for row in rows], [7])

    def test_new_video_of_the_same_size_replaces_the_old(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(core, "DATA", Path(folder)):
            core.add_video("a.mp4", b"old!")
            core.add_video("a.mp4", b"new!")
            self.assertEqual((Path(folder) / "videos" / "a.mp4").read_bytes(), b"new!")

    def test_clicks_in_any_order_give_the_same_road(self):
        road = [[40, 10], [60, 10], [90, 80], [10, 80]]  # far left first
        for clicks in (road, road[::-1], [road[2], road[0], road[3], road[1]]):
            self.assertEqual(order_points(clicks).tolist(), road)
        self.assertTrue(usable(order_points(road), 100, 100))
        dent = [[0, 0], [100, 0], [50, 10], [50, 90]]  # one point inside the others
        self.assertFalse(usable(order_points(dent), 100, 100))

    def test_length_from_dashes(self):
        square = order_points([[0, 0], [100, 0], [100, 100], [0, 100]])
        # points 60% of the area apart with 2 dash cycles of 15 m between them
        self.assertAlmostEqual(core.length_from_dashes(square, (5, 20), (5, 80), 2, 15), 50, places=3)
        self.assertIsNone(core.length_from_dashes(square, (5, 20), (9, 21), 2, 15))

    def test_ai_reply(self):
        reply = ('Here:\n```json\n{"corners": [[1,2],[3,2],[9,8],[0,8]], '
                 '"dashes": [[2,7],[2,3]], "dash_count": 4}\n```')
        points, count = core.parse_marking(reply, 10, 10)
        self.assertEqual((len(points), points[0], count), (6, (1.0, 2.0), 4))
        for bad in ("no idea", reply.replace("[9,8]", "[90,8]"), reply.replace("[0,8]", "[0]")):
            with self.assertRaises(ValueError):
                core.parse_marking(bad, 10, 10)

    def test_saved_vehicle_comes_back_with_its_picture(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(core, "DATA", Path(folder)):
            store.save("a.mp4", {"vehicle": 3, "kmh": 120.5}, 100, np.zeros((8, 8, 3), np.uint8))
            (row,) = store.recent()
            self.assertEqual((row["vehicle"], row["speed_kmh"], row["limit_kmh"]), (3, 120.5, 100))
            self.assertTrue((Path(folder) / row["picture"]).exists())

    def test_error_report(self):
        self.assertEqual(errors({"1": 44}, {"1": 40, "2": 30}), (1, 1, 4, 10))


if __name__ == "__main__":
    unittest.main()