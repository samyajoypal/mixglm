import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.revision import application_inspired_design as design


class ApplicationInspiredTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "rand.csv"
        rng = np.random.default_rng(17)
        n = 400
        outcome = np.zeros(n, dtype=int)
        outcome[:80] = np.tile([1, 2, 3, 4], 20)
        frame = pd.DataFrame({"zper": np.arange(n), "year": 1, "notmdvis": outcome,
            "xage": rng.uniform(1, 60, n), "female": rng.integers(2, size=n),
            "coins": rng.choice([0, 25, 50, 100], size=n), "educdec": rng.integers(6, 20, size=n)})
        frame.to_csv(self.path, index=False)
        self.sha = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.spec = {"raw_path": str(self.path), "raw_sha256": self.sha,
                     "data_seed": 123, "dgm": design.DGMS[0], "n_train": 500, "n_test": 1000}

    def test_calibrates_marginals_not_fitted_parameters(self):
        X, y, _, recipe = design.population(self.path, self.sha)
        beta, report = design.calibrate(X, y)
        np.testing.assert_array_equal(beta[:, 1:], design.SLOPES)
        self.assertAlmostEqual(report["implied"]["mean"], np.mean(y), places=12)
        self.assertAlmostEqual(report["implied"]["zero_fraction"], np.mean(y == 0), places=12)
        self.assertEqual(recipe["features"], list(design.FEATURES))
        self.assertEqual(np.sum(beta[:, 1:] != 0, axis=1).tolist(), [3, 3])

    def test_reproducible_fresh_responses_and_paired_control(self):
        arrays, metadata = design.generate_inputs(self.spec)
        repeated, _ = design.generate_inputs(self.spec)
        control, control_meta = design.generate_inputs(dict(self.spec, dgm=design.DGMS[1]))
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], repeated[key])
        for split in ("train", "test"):
            np.testing.assert_array_equal(arrays[f"X_{split}"], control[f"X_{split}"])
            np.testing.assert_array_equal(arrays[f"z_{split}"], control[f"z_{split}"])
            self.assertFalse(np.array_equal(arrays[f"y_{split}"], control[f"y_{split}"]))
            self.assertEqual(arrays[f"X_{split}"].shape[1], 5)
            self.assertTrue(np.all(arrays[f"y_{split}"] >= 0))
        self.assertEqual(metadata["truth"]["families"], ["poisson", "nb2"])
        self.assertEqual(control_meta["truth"]["families"], ["nb2", "nb2"])

    def test_hash_mismatch_and_unknown_dgm_fail(self):
        with self.assertRaises(ValueError):
            design.generate_inputs(dict(self.spec, raw_sha256="wrong"))
        with self.assertRaises(ValueError):
            design.generate_inputs(dict(self.spec, dgm="unknown"))

    def test_no_change_of_bracket_to_rescue_incompatible_data(self):
        X, y, _, _ = design.population(self.path, self.sha)
        with self.assertRaises(ValueError):
            design.calibrate(X, np.ones_like(y))


if __name__ == "__main__":
    unittest.main()
