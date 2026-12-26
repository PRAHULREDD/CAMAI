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

    def test_clicks_in_any_order_give_the_same_road(self):
        road = [[40, 10], [60, 10], [90, 80], [10, 80]]  # far left first
        for clicks in (road, road[::-1], [road[2], road[0], road[3], road[1]]):
            self.assertEqual(order_points(clicks).tolist(), road)
        self.assertTrue(usable(order_points(road), 100, 100))
        dent = [[0, 0], [100, 0], [50, 10], [50, 90]]  # one point inside the others
        self.assertFalse(usable(order_points(dent), 100, 100))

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
