import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.revision.design_basis import (
    DEFAULT_RANK_RTOL,
    canonicalize_calibration,
    fit_design_basis,
)


class DesignBasisTests(unittest.TestCase):
    def design(self):
        x = np.arange(-3.0, 4.0)
        z = x ** 2
        X = np.column_stack((np.ones(len(x)), x, x, 3 + 2 * x, z,
                             np.full(len(x), 5.0), np.zeros(len(x))))
        return X, ["Intercept", "x", "copy", "affine", "z", "constant", "absent"]

    def test_intercept_only_and_single_observation(self):
        for X, names in ((np.ones((4, 1)), ["Intercept"]),
                         (np.array([[1.0, 5.0, -2.0]]), ["Intercept", "a", "b"])):
            with self.subTest(X=X):
                basis = fit_design_basis(X, names)
                self.assertEqual(basis.retained_indices, (0,))
                beta = np.arange(1.0, X.shape[1] + 1)
                np.testing.assert_array_equal(basis.transform(X) @ basis.map_coefficients(beta), X @ beta)
                self.assertEqual(basis.to_metadata()["rank"], 1)
                self.assertEqual(basis.transform(X[:0]).shape, (0, 1))

    def test_deterministic_order_retains_earliest_original_column(self):
        X, names = self.design()
        basis = fit_design_basis(X, names, original_indices=[0, 2, 4, 5, 7, 8, 11])
        self.assertEqual(basis.retained_indices, (0, 1, 4))
        self.assertEqual(basis.retained_names, ("Intercept", "x", "z"))
        self.assertEqual(basis.retained_original_indices, (0, 2, 7))
        self.assertEqual(basis.excluded_indices, (2, 3, 5, 6))
        again = fit_design_basis(X, names, original_indices=[0, 2, 4, 5, 7, 8, 11])
        self.assertEqual(basis.to_metadata(), again.to_metadata())
        permutation = [0, 3, 2, 1, 4, 5, 6]
        shuffled = fit_design_basis(X[:, permutation], [names[j] for j in permutation])
        self.assertEqual(shuffled.retained_names, ("Intercept", "affine", "z"))
        row_shuffle = fit_design_basis(X[[6, 1, 4, 0, 3, 5, 2]], names)
        self.assertEqual(row_shuffle.retained_indices, basis.retained_indices)

    def test_exact_duplicate_affine_constant_coefficient_mapping(self):
        X, names = self.design()
        basis = fit_design_basis(X, names)
        expected_map = np.array([[1, 0, 0, 3, 0, 5, 0],
                                 [0, 1, 1, 2, 0, 0, 0],
                                 [0, 0, 0, 0, 1, 0, 0]], dtype=float)
        np.testing.assert_array_equal(basis.coefficient_map, expected_map)
        np.testing.assert_array_equal(basis.transform(X) @ expected_map, X)
        beta = np.array([[1, 2, 4, 8, 3, 2, 11], [-2, 1, -1, -3, 4, 3, 7]], dtype=float)
        before = beta.copy()
        mapped = basis.map_coefficients(beta)
        np.testing.assert_array_equal(mapped, [[35, 22, 3], [4, -6, 4]])
        np.testing.assert_array_equal(basis.transform(X) @ mapped.T, X @ beta.T)
        np.testing.assert_array_equal(beta, before)
        np.testing.assert_array_equal(basis.map_coefficients(beta[0]), mapped[0])
        self.assertEqual(basis.map_coefficients(beta[None]).shape, (1, 2, 3))
        self.assertEqual([r["reason"] for r in basis.to_metadata()["excluded"]],
                         ["duplicate_exact", "affine_alias", "constant_exact", "constant_exact"])

    def test_general_linear_alias_maps_intercept_and_multiple_slopes(self):
        rng = np.random.default_rng(73)
        x, z = rng.normal(size=(2, 25))
        X = np.column_stack((np.ones(25), x, z, 2.0 + 3.0 * x - 4.0 * z))
        basis = fit_design_basis(X, ["Intercept", "x", "z", "combination"])
        self.assertEqual(basis.retained_indices, (0, 1, 2))
        self.assertEqual(basis.to_metadata()["excluded"][0]["reason"], "linear_alias")
        np.testing.assert_allclose(basis.coefficient_map[:, 3], [2, 3, -4], rtol=1e-14, atol=1e-14)
        beta = np.array([1.0, 5.0, 0.0, 2.0])
        np.testing.assert_allclose(basis.transform(X) @ basis.map_coefficients(beta), X @ beta,
                                   rtol=1e-14, atol=1e-13)

    def test_dense_alias_roundoff_cannot_invent_support_or_nonidentifiability(self):
        rng = np.random.default_rng(73)
        x, z, w = rng.normal(size=(3, 25))
        X = np.column_stack((np.ones(25), x, z, w, 2 + 3 * x - 4 * z))
        basis = fit_design_basis(X, ["Intercept", "x", "z", "independent_w", "alias"])
        report = basis.truth_report([-2, -3, 4, 0, 1])
        # Floating data alone cannot certify exact zeros in a numerically solved
        # alias. Neither tiny solver artifacts nor their cancellation are truth.
        self.assertEqual(report["mapped_slope_support"], [None, None, None])
        self.assertFalse(report["mapped_support_recovery_available"])
        self.assertEqual(report["input_coordinate_identifiable"], [False, False, False, None, False])
        self.assertEqual(report["input_coordinate_numerically_ambiguous"], [False, False, False, True, False])
        self.assertEqual(report["available_input_slope_support"], [None, None, None, None])
        uncertainty = np.asarray(basis.to_metadata()["coefficient_map_error_budget"])
        self.assertLess(abs(basis.coefficient_map[3, 4]), uncertainty[3, 4])
        json.dumps(report, allow_nan=False)

    def test_real_tiny_alias_coefficient_resolves_in_normalized_units(self):
        rng = np.random.default_rng(73)
        x, z, w = rng.normal(size=(3, 25))
        w *= 1e14
        X = np.column_stack((np.ones(25), x, z, w, 2 + 3 * x - 4 * z + 1e-14 * w))
        basis = fit_design_basis(X, ["Intercept", "x", "z", "large_w", "alias"])
        report = basis.truth_report([0, 0, 0, 0, 1])
        self.assertEqual(report["mapped_slope_support"], [True, True, True])
        self.assertTrue(report["mapped_support_recovery_available"])
        self.assertIs(report["input_coordinate_identifiable"][3], False)
        self.assertAlmostEqual(basis.coefficient_map[3, 4] / 1e-14, 1.0, places=12)
        self.assertLess(report["mapped_coefficient_error_budget"][3], 1e-24)

    def test_unresolved_tiny_effect_is_not_rounded_to_true_zero(self):
        rng = np.random.default_rng(73)
        x, z, w = rng.normal(size=(3, 25))
        X = np.column_stack((np.ones(25), x, z, w, 2 + 3 * x - 4 * z + 1e-15 * w))
        basis = fit_design_basis(X, ["Intercept", "x", "z", "w", "alias"])
        report = basis.truth_report([0, 0, 0, 0, 1])
        self.assertIsNone(report["mapped_slope_support"][2])
        self.assertIsNone(report["input_coordinate_identifiable"][3])
        # No alias contribution means no uncertain mapping affects this truth.
        direct = basis.truth_report([0, 0, 0, 1e-300, 0])
        self.assertEqual(direct["mapped_slope_support"], [False, False, True])
        self.assertEqual(direct["mapped_beta"][3], 1e-300)

    def test_exact_alias_cancellation_and_tiny_remainder_have_exact_support(self):
        X = np.column_stack((np.ones(5), np.arange(5.0), np.arange(5.0)))
        basis = fit_design_basis(X, ["Intercept", "x", "copy"])
        self.assertEqual(basis.truth_report([0, 1, -1])["mapped_slope_support"], [False])
        report = basis.truth_report([0, 1, np.nextafter(-1.0, 0.0)])
        self.assertEqual(report["mapped_slope_support"], [True])
        self.assertTrue(report["mapped_support_recovery_available"])

    def test_affine_mapping_roundoff_is_uncertain_not_active_truth(self):
        x = np.random.default_rng(73).normal(size=(3, 25))[0]
        for intercept, slope in ((0.3, 0.1), (2.0, 3.0)):
            with self.subTest(intercept=intercept, slope=slope):
                X = np.column_stack((np.ones(25), x, intercept + slope * x))
                basis = fit_design_basis(X, ["Intercept", "x", "affine"])
                report = basis.truth_report([-intercept, -slope, 1])
                self.assertEqual(report["mapped_slope_support"], [None])
                self.assertFalse(report["mapped_support_recovery_available"])
                self.assertGreater(report["mapped_coefficient_error_budget"][1], 0)
                record = basis.to_metadata()["excluded"][0]
                self.assertEqual(record["reason"], "affine_alias")
                self.assertFalse(record["coefficient_map_certified_exact"])
                # Mapping itself is not rounded or zero-masked.
                np.testing.assert_array_equal(report["mapped_beta"],
                                              basis.map_coefficients([-intercept, -slope, 1]))

    def test_tiny_affine_coefficient_and_certified_exact_affine_cancellation(self):
        x = np.random.default_rng(73).normal(size=25) * 1e14
        X = np.column_stack((np.ones(25), x, 0.3 + 1e-14 * x))
        basis = fit_design_basis(X, ["Intercept", "large_x", "affine"])
        report = basis.truth_report([0, 0, 1])
        self.assertEqual(report["mapped_slope_support"], [True])
        self.assertAlmostEqual(report["mapped_beta"][1] / 1e-14, 1, places=12)
        self.assertLess(report["mapped_coefficient_error_budget"][1], 1e-24)
        x = np.arange(25.0)
        exact = fit_design_basis(np.column_stack((np.ones(25), x, 3 + 2 * x)),
                                 ["Intercept", "x", "affine"])
        self.assertTrue(exact.to_metadata()["excluded"][0]["coefficient_map_certified_exact"])
        self.assertEqual(exact.truth_report([-3, -2, 1])["mapped_slope_support"], [False])

    def test_nonzero_constant_uses_range_never_std(self):
        X = np.column_stack((np.ones(500), np.full(500, 0.0137), np.arange(500.0)))
        with patch("numpy.std", side_effect=AssertionError("Do not use std to detect constants")):
            basis = fit_design_basis(X, ["Intercept", "constant", "x"])
        self.assertEqual(basis.retained_indices, (0, 2))
        np.testing.assert_array_equal(basis.coefficient_map[:, 1], [0.0137, 0.0])
        self.assertEqual(basis.to_metadata()["excluded"][0]["reason"], "constant_exact")

    def test_roundoff_constant_recorded_but_real_nearconstants_retained(self):
        x = np.linspace(-1.0, 1.0, 41)
        roundoff = np.ones(41)
        roundoff[::2] = np.nextafter(1.0, 2.0)
        near = 1.0 + 1e-10 * x
        tiny = 1e-12 * x ** 2
        X = np.column_stack((np.ones(41), roundoff, near, tiny))
        basis = fit_design_basis(X, ["Intercept", "roundoff", "near", "tiny"])
        self.assertEqual(basis.retained_indices, (0, 2, 3))
        record = basis.to_metadata()["excluded"][0]
        self.assertEqual(record["reason"], "constant_roundoff")
        self.assertFalse(record["training_relation_exact"])
        report = basis.truth_report([0, 3, 2, 1])
        self.assertGreater(report["training_linear_predictor_error_bound"], 0)
        self.assertIsNone(report["available_input_slope_support"][0])

    def test_rank_tolerance_is_narrow_and_explicit(self):
        x = np.linspace(-1.0, 1.0, 65)
        X = np.column_stack((np.ones(65), x, x + 1e-10 * x ** 2))
        basis = fit_design_basis(X, ["Intercept", "x", "near_alias"])
        self.assertEqual(basis.rank, 3)
        self.assertEqual(basis.to_metadata()["rank_rtol"], DEFAULT_RANK_RTOL)
        broad = fit_design_basis(X, ["Intercept", "x", "near_alias"], rank_rtol=1e-8)
        self.assertEqual(broad.rank, 2)
        self.assertNotEqual(broad.transform_fingerprint, basis.transform_fingerprint)
        X[:, 2] = x + 1e-15 * x ** 2
        numerical = fit_design_basis(X, ["Intercept", "x", "roundoff_alias"])
        self.assertEqual(numerical.rank, 2)

    def test_n500_basis_rank_certificate_uses_its_own_declared_policy(self):
        from experiments.revision.check_design import check_design
        x = np.linspace(-1.0, 1.0, 500)
        X = np.column_stack((np.ones(500), x, x + 1e-12 * x * x))
        names = ["Intercept", "x", "near_alias"]
        basis = fit_design_basis(X, names)
        self.assertTrue(basis.to_metadata()["full_rank"])
        self.assertEqual(basis.rank, 3)
        np.testing.assert_array_equal(basis.transform(X), X)
        self.assertEqual(check_design(X, names)["status"], "design_pass_only")

    def test_test_changes_cannot_change_selection_or_transform_state(self):
        X, names = self.design()
        basis = fit_design_basis(X, names)
        original = basis.to_metadata()
        changed = X.copy()
        changed[:, 2] += np.arange(len(X)) ** 3
        changed[:, 5] = np.arange(len(X))
        changed[:, 6] = 9.0
        basis.transform(changed)
        report = basis.truth_report(np.ones(X.shape[1]), X=changed)
        self.assertEqual(report["evaluation"]["alias_violations_indices"], [2, 5, 6])
        self.assertTrue(report["evaluation"]["extrapolation_unidentifiable"])
        self.assertTrue(report["evaluation"]["active_extrapolation_unidentifiable"])
        self.assertEqual(original, basis.to_metadata())
        np.testing.assert_array_equal(basis.transform(changed), changed[:, [0, 1, 4]])

    def test_dropped_active_truth_is_unavailable_never_a_true_zero(self):
        X, names = self.design()
        basis = fit_design_basis(X, names)
        report = basis.truth_report([1, 0, 4, 0, 0, 2, 9], X=X)
        self.assertFalse(report["original_support_recovery_available"])
        self.assertEqual(report["original_slope_support"], [False, True, False, False, True, True])
        self.assertEqual(report["available_input_slope_support"], [None, None, None, False, None, None])
        self.assertEqual(report["mapped_beta"], [11, 4, 0])
        self.assertEqual(report["excluded_active"], [True, False, True, True])
        self.assertFalse(report["evaluation"]["extrapolation_unidentifiable"])
        inactive = basis.truth_report(np.zeros(7))
        self.assertFalse(inactive["original_support_recovery_available"])

    def test_extrapolation_ambiguity_survives_truth_cancellation(self):
        X = np.column_stack((np.ones(4), np.zeros((4, 2))))
        basis = fit_design_basis(X, ["Intercept", "missing_a", "missing_b"])
        changed = X.copy()
        changed[:, 1:] = 2.0
        report = basis.truth_report([1, 3, -3], X=changed)["evaluation"]
        self.assertEqual(report["linear_predictor_max_abs_error"], 0.0)
        self.assertTrue(report["extrapolation_unidentifiable"])
        self.assertTrue(report["active_extrapolation_unidentifiable"])

    def test_population_mapping_then_train_unavailable_coordinates(self):
        x = np.arange(6.0)
        X = np.column_stack((np.ones(6), x, x, [0, 0, 0, 0, 1, 1]))
        raw_beta = np.array([[1.0, 0, 4, 5]])
        calibration = {"X": X, "beta": raw_beta, "feature_names": ["Intercept", "x", "copy", "rare"],
                       "keep_idx": [0, 4, 8, 12]}
        population = canonicalize_calibration(calibration)
        train = fit_design_basis(population["X_canonical"][:4], population["feature_names_canonical"],
                                 original_indices=population["basis"].retained_original_indices)
        np.testing.assert_array_equal(population["beta_canonical"], [[1, 4, 5]])
        np.testing.assert_array_equal(population["X_canonical"] @ population["beta_canonical"].T,
                                      X @ raw_beta.T)
        self.assertEqual(population["metadata"]["scope"], "calibration")
        self.assertEqual(train.retained_original_indices, (0, 4))
        report = train.truth_report(population["beta_canonical"], X=population["X_canonical"][4:])
        self.assertEqual(report["unavailable_original_indices"], [12])
        self.assertEqual(report["available_input_slope_support"], [[True, None]])
        self.assertEqual(report["evaluation"]["linear_predictor_max_abs_error"], [5])
        np.testing.assert_array_equal(population["X_original"], X)
        np.testing.assert_array_equal(population["beta_original"], raw_beta)

    def test_metadata_records_rank_condition_aliases_tolerances_fingerprint(self):
        X, names = self.design()
        basis = fit_design_basis(X, names)
        metadata = basis.to_metadata()
        json.dumps(metadata, allow_nan=False)
        self.assertTrue(metadata["full_rank"])
        self.assertEqual(metadata["rank"], 3)
        self.assertEqual(metadata["input_rank"], 3)
        self.assertEqual(metadata["columns"], 3)
        self.assertEqual(metadata["input_columns"], 7)
        self.assertIsNone(metadata["input_condition_number_normalized"])
        self.assertGreaterEqual(metadata["condition_number_normalized"], 1)
        self.assertGreaterEqual(metadata["condition_number_raw"], 1)
        self.assertGreater(metadata["rank_tolerance"], 0)
        self.assertEqual(len(metadata["transform_fingerprint"]), 64)
        self.assertEqual(metadata["decision_uses"], "training covariates only")
        metadata["retained_indices"].append(100)
        self.assertEqual(basis.to_metadata()["retained_indices"], [0, 1, 4])
        renamed = fit_design_basis(X, [name + "_new" for name in names])
        self.assertNotEqual(renamed.transform_fingerprint, basis.transform_fingerprint)
        with self.assertRaises(ValueError):
            basis.coefficient_map.flags.writeable = True

    def test_underidentified_wide_design(self):
        X = np.array([[1, 0, 1, 2], [1, 1, 3, 4]], dtype=float)
        basis = fit_design_basis(X, ["Intercept", "first", "second", "third"])
        self.assertEqual(basis.retained_indices, (0, 1))
        np.testing.assert_array_equal(basis.transform(X) @ basis.coefficient_map, X)

    def test_invalid_inputs_fail_closed(self):
        X, names = self.design()
        for invalid, invalid_names in ((np.zeros((5, 2)), ["I", "x"]),
                                       (np.empty((0, 7)), names), (X[:, :2], names),
                                       (X * np.nan, names), (X.astype(complex), names),
                                       (X, ["same"] * 7), (X, list(range(7)))):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                fit_design_basis(invalid, invalid_names)
        for options in ({"scope": "test"}, {"rank_rtol": 0}, {"rank_rtol": np.nan},
                        {"constant_rtol": np.inf}, {"rank_rtol": True},
                        {"original_indices": [0] * 7}, {"original_indices": [0.0] * 7}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                fit_design_basis(X, names, **options)
        basis = fit_design_basis(X, names)
        for beta in (3, [1, 2], np.full(7, np.nan)):
            with self.subTest(beta=beta), self.assertRaises(ValueError):
                basis.map_coefficients(beta)
        with self.assertRaises(ValueError):
            basis.transform(X[:, :-1])

    def test_canonicalization_never_mutates_arrays_or_frozen_source_files(self):
        X, names = self.design()
        calibration = {"X": X, "beta": np.arange(7.0)[None], "feature_names": names,
                       "model": {"arbitrary_archived_truth": [1, 2, 3]}}
        before = copy.deepcopy(calibration)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "original.npz"
            np.savez_compressed(source, X=X, beta=calibration["beta"])
            source_bytes = source.read_bytes()
            view = canonicalize_calibration(calibration)
            view["X_canonical"][:] = -5
            view["X_original"][:] = -6
            view["beta_original"][:] = 0
            view["feature_names_original"][:] = "changed"
            self.assertEqual(source.read_bytes(), source_bytes)
        np.testing.assert_array_equal(calibration["X"], before["X"])
        np.testing.assert_array_equal(calibration["beta"], before["beta"])
        self.assertEqual(calibration["feature_names"], before["feature_names"])
        self.assertEqual(calibration["model"], before["model"])


class ArchivedRandBasisTests(unittest.TestCase):
    def test_full_calibration_mapping_and_n500_pilot_without_fitting(self):
        from experiments.revision import prepare_calibrated_rand as prep
        if not (prep.DEFAULT_SOURCE / "full_data_design.npz").is_file():
            self.skipTest("Optional trusted local RAND calibration is not present")
        files = [prep.DEFAULT_SOURCE / name for name in ("full_data_design.npz", "post_lasso_model.json")]
        originals = [path.read_bytes() for path in files]
        with patch("mixglm.model.MixtureGLM.fit", side_effect=AssertionError("No fits")):
            calibration = prep.load_calibration()
            population = canonicalize_calibration(calibration)
            basis = population["basis"]
            self.assertEqual(calibration["X"].shape[1], 51)
            self.assertEqual(basis.rank, 50)
            self.assertEqual(basis.to_metadata()["excluded_names"], ["lfam"])
            alias = basis.to_metadata()["excluded"][0]
            self.assertEqual(alias["reason"], "duplicate_exact")
            lnum = basis.retained_names.index("lnum")
            expected = np.zeros(50)
            expected[lnum] = 1
            np.testing.assert_array_equal(alias["retained_coefficients"], expected)
            self.assertTrue(alias["training_relation_exact"])
            np.testing.assert_array_equal(population["X_canonical"] @ basis.coefficient_map,
                                          calibration["X"])
            np.testing.assert_allclose(population["X_canonical"] @ population["beta_canonical"].T,
                                       calibration["X"] @ calibration["beta"].T, rtol=1e-14, atol=1e-13)
            seed = prep.stream_seed(20261026, "heterogeneous_calibrated", 0, "train", "rows")
            rng = np.random.Generator(np.random.PCG64(seed))
            rows = rng.integers(len(calibration["X"]), size=500)
            train = fit_design_basis(population["X_canonical"][rows], basis.retained_names,
                                     original_indices=basis.retained_original_indices)
            self.assertEqual(train.rank, 48)
            self.assertEqual(train.to_metadata()["excluded_names"], ["year_4", "time"])
            np.testing.assert_allclose(
                train.transform(population["X_canonical"][rows]) @
                train.map_coefficients(population["beta_canonical"]).T,
                calibration["X"][rows] @ calibration["beta"].T, rtol=1e-14, atol=1e-13)
        self.assertEqual(originals, [path.read_bytes() for path in files])


if __name__ == "__main__":
    unittest.main()
