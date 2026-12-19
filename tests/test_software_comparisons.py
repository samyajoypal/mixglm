"""Check paired timings and prediction summaries without R or raw data."""
from pathlib import Path
import unittest

import numpy as np

from reproduction.software.report import PROGRAMS, read, stats
from reproduction.software.tables import comparisons


ARCHIVE = Path(__file__).resolve().parents[1] / "reproduction" / "aggregates" / "software"


class SoftwareComparisonTests(unittest.TestCase):
    def test_paired_speedup_and_common_sample(self):
        rows = []
        for times in [(1, 10, 5), (2, 4, 6), (10, 20, 10), (1, 1, None)]:
            rows.append({key: dict(cpu=t, passed=True, ll=-1., log_score=-1.)
                         for key, t in zip(PROGRAMS, times) if t is not None})
        result = stats(rows)
        self.assertEqual(result["success"], [4, 4, 3])
        self.assertEqual(result["paired"], 3)
        self.assertEqual(result["seconds"], [2., 10., 6.])
        self.assertEqual(result["ratio"], [2., 3.])

    def test_rebuild_uses_all_settings_and_observation_weights(self):
        data = comparisons(ARCHIVE)
        self.assertEqual(data["overall"]["N"], 610)
        for key, count in (("main", 13), ("fixed", 45), ("selection", 16)):
            self.assertEqual(sum(" & " in row for row in data[key].splitlines()), count)
        self.assertEqual(data["external"]["planned"], 150)
        folds = read(ARCHIVE / "rand.json")["folds"]
        for key in PROGRAMS:
            result = data["rand"][key]
            self.assertAlmostEqual(result["cpu"], np.median([r[key]["cpu_seconds"] for r in folds]))
            self.assertAlmostEqual(result["log_score"], sum(r[key]["log_sum"] for r in folds)/5912)
            self.assertAlmostEqual(result["rmse"]**2, sum(r[key]["sse"] for r in folds)/5912)
