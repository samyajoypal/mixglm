import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.revision import prepare_calibrated_rand as prep
from mixglm.utils.standardize import Standardizer


class CalibratedRandTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.X = np.tile([[1.0, 0.0, 2.0], [1.0, 2.0, 2.0],
                          [1.0, 0.0, 6.0], [1.0, 2.0, 6.0]], (2, 1))
        self.y = np.array([0, 1, 2, 0, 1, 4, 0, 2], dtype=float)
        self.names = np.array(["Intercept", "a", "b"], dtype=object)
        self.beta_fit = np.array([[0.25, 0.5, 0.0], [0.5, 0.0, 0.25]])
        scaler = Standardizer().fit(self.X)
        beta = [scaler.beta_to_original_scale(b).tolist() for b in self.beta_fit]
        self.model = {
            "families": ["poisson", "nb2"], "pi": [0.75, 0.25],
            "betas_fit_scale": self.beta_fit.tolist(), "betas_input_scale": beta,
            "extras": [{}, {"log_alpha": float(np.log(0.5))}],
            "active_sets": [[1], [2]], "active_features": [["a"], ["b"]],
            "coef_masks": [[True, True, False], [True, False, True]],
        }
        self.model["loglik"] = prep.archived_loglik(
            scaler.transform(self.X), self.y, self.beta_fit, np.array(self.model["pi"]),
            self.model["extras"],
        )
        self.write_model()
        self.write_design()

    def write_model(self):
        (self.source / "post_lasso_model.json").write_bytes(prep.canonical_json(self.model))

    def write_design(self, **changes):
        data = {"X": self.X, "y": self.y, "feature_names": self.names,
                "keep_idx": np.array([0, 4, 8])}
        data.update(changes)
        np.savez_compressed(self.source / "full_data_design.npz", **data)

    def calibration_and_manifest(self, **kwargs):
        calibration = prep.load_calibration(self.source)
        manifest = prep.build_manifest(calibration, n_train=64, n_test=80, **kwargs)
        return calibration, manifest

    def prepare(self, output="output", **kwargs):
        options = dict(source_dir=self.source, output_root=self.root / output,
                       n_train=64, n_test=80, replications=2, seed=123)
        options.update(kwargs)
        return prep.prepare(**options)

    def test_reconstructs_input_scale_and_exact_loglik_without_fitting(self):
        with patch("mixglm.model.MixtureGLM.fit", side_effect=AssertionError("No fitting")):
            calibration = prep.load_calibration(self.source)
        np.testing.assert_array_equal(calibration["beta"], self.model["betas_input_scale"])
        self.assertFalse(np.array_equal(calibration["beta"], self.beta_fit))
        verification = calibration["verification"]
        self.assertTrue(verification["exact_equality"])
        self.assertEqual(verification["saved_loglik"], verification["input_scale_loglik"])
        self.assertEqual(verification["saved_loglik"], verification["fit_scale_loglik"])
        self.assertFalse(calibration["X"].flags.writeable)

    def test_rejects_even_one_ulp_changed_saved_likelihood(self):
        self.model["loglik"] = float(np.nextafter(self.model["loglik"], np.inf))
        self.write_model()
        with self.assertRaisesRegex(ValueError, "Exact saved loglik"):
            self.prepare()
        self.assertFalse((self.root / "output").exists())

    def test_rejects_mismatched_archived_beta(self):
        self.model["betas_input_scale"][0][0] += 0.01
        self.write_model()
        with self.assertRaisesRegex(ValueError, "Reconstructed"):
            prep.load_calibration(self.source)

    def test_rejects_feature_permutation_and_mask_mismatch(self):
        self.write_design(feature_names=np.array(["Intercept", "b", "a"], dtype=object))
        with self.assertRaisesRegex(ValueError, "feature-name mapping"):
            prep.load_calibration(self.source)
        self.write_design()
        self.model["coef_masks"][0][2] = True
        self.write_model()
        with self.assertRaisesRegex(ValueError, "feature-name mapping"):
            prep.load_calibration(self.source)

    def test_rejects_bad_design_keys_dimensions_intercept_and_counts(self):
        bad_X = self.X.copy()
        bad_X[:, 0] = 2.0
        nonfinite = self.X.copy()
        nonfinite[0, 1] = np.nan
        cases = [dict(unexpected=np.zeros(1)), dict(X=self.X[:, 1:]), dict(X=bad_X),
                 dict(X=nonfinite), dict(y=self.y[:-1]), dict(y=self.y + 0.5),
                 dict(y=-np.ones(8)), dict(feature_names=np.array(["Intercept", "a", "a"])),
                 dict(keep_idx=np.array([0, 4, 4])), dict(keep_idx=np.array([0.0, 4.0, 8.0]))]
        for changes in cases:
            with self.subTest(changes=changes):
                self.write_design(**changes)
                with self.assertRaises(ValueError):
                    prep.load_calibration(self.source)

    def test_rejects_bad_families_probabilities_and_extras(self):
        original = copy.deepcopy(self.model)
        cases = [("families", ["nb2", "poisson"]), ("pi", [0.8, 0.8]),
                 ("pi", [np.nan, 0.5]), ("pi", [1.0, 0.0]),
                 ("extras", [{"alpha": 0.0}, {"log_alpha": 0.0}]),
                 ("extras", [{}, {"log_alpha": float("inf")}]),
                 ("extras", [{}, {"log_alpha": 1000.0}]),
                 ("extras", [{}, {"log_alpha": -1000.0}])]
        for key, value in cases:
            with self.subTest(key=key, value=value):
                self.model = copy.deepcopy(original)
                self.model[key] = value
                (self.source / "post_lasso_model.json").write_text(json.dumps(self.model))
                with self.assertRaises(ValueError):
                    prep.load_calibration(self.source)

    def test_control_preserves_means_pi_and_support_but_changes_variance(self):
        calibration, manifest = self.calibration_and_manifest()
        heterogeneous, homogeneous = manifest["dgms"].values()
        self.assertEqual(homogeneous["families"], ["nb2", "nb2"])
        self.assertIn("NOT a fitted homogeneous", homogeneous["description"])
        for key in ("generating_beta_input_scale", "true_pi", "active_slope_columns"):
            self.assertEqual(heterogeneous[key], homogeneous[key])
        np.testing.assert_array_equal(
            prep.component_means(self.X, heterogeneous), prep.component_means(self.X, homogeneous)
        )
        self.assertEqual(homogeneous["extras"], [self.model["extras"][1]] * 2)
        self.assertEqual(homogeneous["alpha"], [0.5, 0.5])
        self.assertEqual(heterogeneous["alpha"], [0.0, 0.5])

    def test_seeds_unique_and_independent_of_plan_length_and_sizes(self):
        calibration, manifest = self.calibration_and_manifest(replications=2)
        seeds = [seed for entry in manifest["simulation_plan"]
                 for split in entry["seeds"].values() for seed in split.values()]
        self.assertEqual(len(seeds), len(set(seeds)))
        larger = prep.build_manifest(calibration, n_train=500, n_test=600, replications=100)
        lookup = {(e["dgm"], e["replication"]): e["seeds"] for e in larger["simulation_plan"]}
        for entry in manifest["simulation_plan"]:
            self.assertEqual(entry["seeds"], lookup[entry["dgm"], entry["replication"]])
        self.assertNotEqual(prep.stream_seed(1, "x", 0, "train", "rows"),
                            prep.stream_seed(2, "x", 0, "train", "rows"))

    def test_determinism_independent_draws_and_no_resampling_y(self):
        calibration, manifest = self.calibration_and_manifest()
        entry = manifest["simulation_plan"][0]
        first, stats = prep.generate_replication(calibration, manifest, entry)
        calibration["y"] = np.full(len(self.y), 1000000)
        second, other_stats = prep.generate_replication(calibration, manifest, entry)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        self.assertEqual(stats, other_stats)
        self.assertFalse(np.array_equal(first["row_indices_train"], first["row_indices_test"][:64]))
        self.assertFalse(np.array_equal(first["y_train"], first["y_test"][:64]))
        next_rep, _ = prep.generate_replication(calibration, manifest, manifest["simulation_plan"][1])
        self.assertFalse(np.array_equal(first["y_train"], next_rep["y_train"]))
        np.testing.assert_array_equal(first["X_train"], self.X[first["row_indices_train"]])
        self.assertLess(len(np.unique(first["row_indices_train"])), len(first["row_indices_train"]))
        self.assertGreater(len(set(first["row_indices_train"]) & set(first["row_indices_test"])), 0)

    def test_changing_one_split_size_does_not_change_other_split(self):
        calibration, manifest = self.calibration_and_manifest()
        original, _ = prep.generate_replication(calibration, manifest, manifest["simulation_plan"][0])
        for changed, unchanged in (("train", "test"), ("test", "train")):
            modified = copy.deepcopy(manifest)
            modified["sampling"][f"n_{changed}"] += 20
            result, _ = prep.generate_replication(calibration, modified, modified["simulation_plan"][0])
            for key in (f"X_{unchanged}", f"y_{unchanged}", f"z_{unchanged}", f"row_indices_{unchanged}"):
                np.testing.assert_array_equal(original[key], result[key])

    def test_fresh_responses_for_identical_covariate_rows(self):
        calibration, manifest = self.calibration_and_manifest()
        dgm = manifest["dgms"]["heterogeneous_calibrated"]
        X = np.tile(self.X[0], (1000, 1))
        seeds = manifest["simulation_plan"][0]["seeds"]
        y_train, z_train = prep.draw_responses(X, dgm, seeds["train"])
        y_test, z_test = prep.draw_responses(X, dgm, seeds["test"])
        self.assertFalse(np.array_equal(y_train, y_test))
        self.assertFalse(np.array_equal(z_train, z_test))

    def test_known_poisson_nb2_count_moments(self):
        _, manifest = self.calibration_and_manifest()
        dgm = copy.deepcopy(manifest["dgms"]["heterogeneous_calibrated"])
        dgm["generating_beta_input_scale"] = [[float(np.log(2.0)), 0.0, 0.0],
                                             [float(np.log(4.0)), 0.0, 0.0]]
        dgm["true_pi"] = [0.4, 0.6]
        X = np.tile([1.0, 0.0, 0.0], (120000, 1))
        y, z = prep.draw_responses(X, dgm, manifest["simulation_plan"][0]["seeds"]["train"])
        self.assertEqual(y.dtype, np.dtype("int64"))
        self.assertTrue(np.all(y >= 0))
        self.assertAlmostEqual(float(np.mean(y)), 3.2, delta=0.04)
        self.assertAlmostEqual(float(np.var(y)), 8.96, delta=0.3)
        self.assertAlmostEqual(float(np.mean(z == 0)), 0.4, delta=0.005)
        for k, mean, variance in ((0, 2.0, 2.0), (1, 4.0, 12.0)):
            self.assertAlmostEqual(float(np.mean(y[z == k])), mean, delta=0.06)
            self.assertAlmostEqual(float(np.var(y[z == k])), variance, delta=0.4)
        expected_zero = 0.4 * np.exp(-2.0) + 0.6 / 9.0
        self.assertAlmostEqual(float(np.mean(y == 0)), expected_zero, delta=0.005)

    def test_known_homogeneous_control_moments(self):
        _, manifest = self.calibration_and_manifest()
        dgm = copy.deepcopy(manifest["dgms"]["homogeneous_family_stress"])
        dgm["generating_beta_input_scale"] = [[float(np.log(2.0)), 0.0, 0.0],
                                             [float(np.log(4.0)), 0.0, 0.0]]
        dgm["true_pi"] = [0.4, 0.6]
        X = np.tile([1.0, 0.0, 0.0], (120000, 1))
        entry = next(e for e in manifest["simulation_plan"] if e["dgm"] == "homogeneous_family_stress")
        y, z = prep.draw_responses(X, dgm, entry["seeds"]["train"])
        self.assertAlmostEqual(float(np.mean(y)), 3.2, delta=0.04)
        self.assertAlmostEqual(float(np.var(y)), 9.76, delta=0.3)
        self.assertAlmostEqual(float(np.var(y[z == 0])), 4.0, delta=0.2)
        self.assertAlmostEqual(float(np.mean(y == 0)), 0.4 / 4.0 + 0.6 / 9.0, delta=0.005)

    def test_diagnostics_on_known_counts(self):
        result = prep.count_diagnostics(np.array([0, 0, 1, 3]), np.array([0, 1, 1, 1]), 2)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["zero_fraction"], 0.5)
        self.assertEqual(result["mean"], 1.0)
        self.assertEqual(result["variance"], 1.5)
        self.assertEqual(result["max"], 3)
        self.assertEqual(result["quantiles"]["0.5"], 0.5)
        self.assertEqual(result["quantiles"]["1.0"], 3.0)
        self.assertEqual(result["latent_counts"], [1, 3])

    def test_truth_and_means_survive_train_only_standardization(self):
        calibration, manifest = self.calibration_and_manifest()
        arrays, _ = prep.generate_replication(calibration, manifest, manifest["simulation_plan"][0])
        beta = arrays["generating_beta_input_scale"].copy()
        scaler = Standardizer().fit(arrays["X_train"])
        for b in beta:
            b_std = scaler.beta_to_fit_scale(b)
            np.testing.assert_allclose(scaler.transform(arrays["X_test"]) @ b_std,
                                       arrays["X_test"] @ b, atol=1e-14)
            np.testing.assert_array_equal(b_std[1:] != 0.0, b[1:] != 0.0)
        np.testing.assert_array_equal(arrays["generating_beta_input_scale"], beta)
        np.testing.assert_array_equal(arrays["true_slope_support"], beta[:, 1:] != 0.0)

    def test_manifest_is_frozen_before_any_simulation_and_sources_unchanged(self):
        before = {p.name: p.read_bytes() for p in self.source.iterdir()}
        generate = prep.generate_replication
        def checked(calibration, manifest, entry):
            self.assertEqual((self.root / "output/manifest.json").read_bytes(),
                             prep.canonical_json(manifest))
            self.assertTrue((self.root / "output/manifest.sha256").is_file())
            return generate(calibration, manifest, entry)
        with patch.object(prep, "generate_replication", side_effect=checked):
            with patch("mixglm.model.MixtureGLM.fit", side_effect=AssertionError("No fitting")):
                self.prepare()
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.source.iterdir()})

    def test_files_deterministic_fingerprinted_and_runner_cannot_see_truth(self):
        self.prepare(output="one")
        self.prepare(output="two")
        for path in (self.root / "one").rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (self.root / "two" / path.relative_to(self.root / "one")).read_bytes())
        self.prepare(output="one")
        root = self.root / "one"
        manifest = json.loads((root / "manifest.json").read_text())
        self.assertEqual((root / "manifest.sha256").read_text().strip(),
                         prep.sha256((root / "manifest.json").read_bytes()))
        entry = manifest["simulation_plan"][0]
        record = json.loads((root / entry["sidecar"]).read_text())
        fingerprint = record.pop("record_sha256")
        self.assertEqual(fingerprint, prep.sha256(prep.canonical_json(record)))
        self.assertEqual(record["npz_sha256"], prep.file_fingerprint(root / entry["npz"])["sha256"])
        inputs = prep.load_runner_inputs(root / entry["npz"])
        self.assertEqual(set(inputs), set(prep.RUNNER_KEYS))
        self.assertTrue(set(inputs).isdisjoint(manifest["evaluation_only_npz_keys"]))
        with np.load(root / entry["npz"], allow_pickle=False) as data:
            self.assertEqual(set(data.files), set(prep.RUNNER_KEYS) | set(manifest["evaluation_only_npz_keys"]))
            for key in data.files:
                self.assertNotEqual(data[key].dtype.kind, "O")
                self.assertEqual(record["arrays"][key]["sha256"], prep.sha256(data[key].tobytes()))
            self.assertEqual(record["diagnostics"]["train"],
                             prep.count_diagnostics(data["y_train"], data["z_train"], 2))
        self.assertEqual(record["extras"], self.model["extras"])

    def test_runner_loader_never_reads_labels(self):
        self.prepare()
        path = self.root / "output/heterogeneous_calibrated/rep_0000.npz"
        expected = prep.load_runner_inputs(path)
        with np.load(path, allow_pickle=False) as data:
            changed = {key: data[key] for key in data.files}
        changed["z_train"] = np.array([object()], dtype=object)
        changed["z_test"] = np.array([object()], dtype=object)
        np.savez_compressed(path, **changed)
        actual = prep.load_runner_inputs(path)
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])

    def test_refuses_altered_manifest_including_whitespace(self):
        self.prepare()
        path = self.root / "output/manifest.json"
        path.write_bytes(path.read_bytes() + b" ")
        with patch.object(prep, "generate_replication", side_effect=AssertionError("No simulation")):
            with self.assertRaisesRegex(ValueError, "manifest"):
                self.prepare()

    def test_refuses_changed_config_source_or_generated_records(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.prepare(seed=124)
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.prepare(replications=3)
        model_path = self.source / "post_lasso_model.json"
        original = model_path.read_bytes()
        model_path.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.prepare()
        model_path.write_bytes(original)
        path = self.root / "output/heterogeneous_calibrated/rep_0000.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "altered existing artifact"):
            self.prepare()

    def test_refuses_altered_dataset_and_manifest_digest(self):
        self.prepare()
        path = self.root / "output/heterogeneous_calibrated/rep_0000.npz"
        path.write_bytes(path.read_bytes() + b"alteration")
        with self.assertRaisesRegex(ValueError, "altered existing artifact"):
            self.prepare()
        (self.root / "output/manifest.sha256").write_text("0" * 64 + "\n")
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.prepare(dry_run=True)

    def test_refuses_nonempty_unfrozen_root_and_source_as_output(self):
        output = self.root / "output"
        output.mkdir()
        (output / "unrelated.txt").write_text("keep")
        with self.assertRaisesRegex(ValueError, "unfrozen"):
            self.prepare()
        self.assertEqual((output / "unrelated.txt").read_text(), "keep")
        with self.assertRaisesRegex(ValueError, "source directory"):
            self.prepare(output_root=self.source)

    def test_dry_run_writes_nothing_and_defaults_to_two(self):
        with patch.object(prep, "generate_replication", side_effect=AssertionError("No simulation")):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                self.assertEqual(prep.main(["--source-dir", str(self.source), "--output-root",
                                            str(self.root / "dry"), "--dry-run"]), 0)
        report = json.loads(buffer.getvalue())
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["replications"], 2)
        self.assertEqual(report["datasets"], 4)
        self.assertFalse((self.root / "dry").exists())

    def test_rejects_invalid_simulation_sizes_and_seed(self):
        for kwargs in (dict(n_train=0), dict(n_test=-1), dict(replications=0),
                       dict(seed=-1), dict(n_train=1.5), dict(seed=True)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.prepare(**kwargs)
        self.assertFalse((self.root / "output").exists())


class OriginalRandCalibrationTests(unittest.TestCase):
    def test_original_archived_likelihood_exactly(self):
        if not prep.DEFAULT_SOURCE.is_dir():
            self.skipTest("Local RAND calibration archive is not present.")
        calibration = prep.load_calibration()
        self.assertEqual(calibration["X"].shape, (5912, 51))
        self.assertEqual(calibration["verification"]["saved_loglik"], -3805.176792856041)
        self.assertEqual(calibration["verification"]["input_scale_loglik"], -3805.176792856041)
        np.testing.assert_array_equal(calibration["beta"], calibration["model"]["betas_input_scale"])


if __name__ == "__main__":
    unittest.main()
