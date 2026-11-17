import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.revision import prepare_canonical_rand as prep


class CanonicalRandTests(unittest.TestCase):
    def setUp(self):
        x = np.tile([0.0, 1.0, 2.0, 3.0], 4)
        X = np.column_stack((np.ones(len(x)), x, x))
        beta = np.array([[0.1, 0.2, 0.3], [-0.1, 0.1, 0.0]])
        self.original = {
            "X": X, "y": np.zeros(len(X)), "beta": beta,
            "feature_names": np.array(["Intercept", "x", "alias"]),
            "keep_idx": np.array([0, 2, 5]),
            "model": {"pi": [0.7, 0.3], "extras": [{}, {"log_alpha": -0.5}],
                      "active_sets": [[1, 2], [1]], "active_features": [["x", "alias"], ["x"]],
                      "betas_fit_scale": beta.tolist()},
            "standardizer": {"mean": [0., 0., 0.], "scale": [1., 1., 1.]},
            "sources": {"fixture": {"sha256": "fixture"}},
            "verification": {"exact_equality": True},
        }

    def test_mapping_preserves_predictors_and_original_state(self):
        before = copy.deepcopy(self.original)
        canonical, manifest = prep.build_manifest(self.original)
        self.assertEqual(canonical["X"].shape[1], 2)
        np.testing.assert_allclose(canonical["X"] @ canonical["beta"].T,
                                   self.original["X"] @ self.original["beta"].T, atol=1e-14)
        for key in ("X", "beta", "feature_names", "keep_idx"):
            np.testing.assert_array_equal(self.original[key], before[key])
        self.assertEqual(self.original["model"], before["model"])
        self.assertEqual(manifest["original_calibration"]["beta_input_scale"], before["beta"].tolist())
        self.assertNotIn("betas_fit_scale", manifest["calibration"])
        self.assertFalse(manifest["calibration"]["original_truth_mapping"]["original_support_recovery_available"])

    def test_generate_idempotently_preserves_truth_and_limits_runner_inputs(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(
                prep.legacy, "load_calibration", return_value=self.original):
            root = Path(temp) / "generated"
            kwargs = dict(output_root=root, n_train=12, n_test=15, replications=1)
            first = prep.prepare(**kwargs)
            second = prep.prepare(**kwargs)
            self.assertEqual(first, second)
            path = root / "heterogeneous_calibrated/rep_0000.npz"
            with np.load(path) as data:
                self.assertEqual(data["X_train"].shape, (12, 2))
                self.assertEqual(data["original_X_train"].shape, (12, 3))
                np.testing.assert_allclose(data["X_test"] @ data["generating_beta_input_scale"].T,
                                           data["original_X_test"] @ data["original_beta_input_scale"].T)
            inputs = prep.legacy.load_runner_inputs(path)
            self.assertEqual(set(inputs), set(prep.legacy.RUNNER_KEYS))
            sidecar = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(sidecar["truth"]["families"], ["poisson", "nb2"])
            self.assertEqual(sidecar["feature_names"], ["Intercept", "x"])
            with self.assertRaisesRegex(ValueError, "incompatible"):
                prep.prepare(**{**kwargs, "seed": 9})

    def test_dry_run_does_not_create_outputs(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(
                prep.legacy, "load_calibration", return_value=self.original):
            root = Path(temp) / "dry"
            prep.prepare(output_root=root, dry_run=True)
            self.assertFalse(root.exists())

    def test_unresolved_mapped_support_is_not_frozen_as_nonzero(self):
        original = copy.deepcopy(self.original)
        rng = np.random.default_rng(73)
        x = rng.normal(size=500)
        original["X"] = np.column_stack((np.ones(len(x)), x, 0.3 + 0.1 * x))
        original["beta"] = np.array([[-0.3, -0.1, 1.0], [0.1, 0.2, 0.0]])
        original["y"] = np.zeros(len(x))
        with self.assertRaisesRegex(ValueError, "unresolved numerical"):
            prep.canonical_view(original)

    def test_sources_and_incompatible_roots_are_protected(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(
                prep.legacy, "load_calibration", return_value=self.original):
            source = Path(temp) / "source"
            with self.assertRaisesRegex(ValueError, "source directory"):
                prep.prepare(source_dir=source, output_root=source / "output")
            root = Path(temp) / "nonempty"
            root.mkdir()
            (root / "old.txt").write_text("preserve")
            with self.assertRaisesRegex(ValueError, "unfrozen"):
                prep.prepare(output_root=root)


if __name__ == "__main__":
    unittest.main()
