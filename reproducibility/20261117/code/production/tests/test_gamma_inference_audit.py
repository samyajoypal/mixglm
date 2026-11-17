"""Read-only Gamma/lognormal audit tests; no fitting or pytest dependency."""

import json
import unittest

import numpy as np
import pandas as pd

from experiments.revision import audit_gamma_inference as audit


def row(seed=2, param="beta[0][0]", estimate=0., truth=0., se=.1):
    return {"seed": seed, "param": param, "estimate": estimate, "truth": truth,
            "se": se, "ci_len": 2 * audit.Z95 * se, "coverage": 1., "se_success": True}


class GammaInferenceAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = audit.HistoricalReconstruction()

    def test_historical_dgm_training_scale_and_predictor_invariance(self):
        sim, X, comps, scaler, truth = self.history.reconstruct(500, 2)
        np.testing.assert_allclose(comps[0].beta, [-.6, .2, -.15, .15, -.1])
        np.testing.assert_allclose(comps[1].beta, [1., -.35, .3, -.25, .2])
        self.assertEqual([comp.name for comp in comps], ["gamma", "lognormal"])
        self.assertEqual([comp.link.name for comp in comps], ["log", "identity"])
        np.testing.assert_allclose(sim.pi, [.55, .45])
        for k, comp in enumerate(comps):
            fit_beta = np.array([truth[f"beta[{k}][{j}]"] for j in range(5)])
            np.testing.assert_allclose(scaler.transform(X) @ fit_beta, X @ comp.beta, atol=1e-14)
            np.testing.assert_allclose(scaler.beta_to_original_scale(fit_beta), comp.beta, atol=1e-14)
            expected = comp.beta * scaler.scale_
            expected[0] = comp.beta[0] + np.dot(comp.beta[1:], X[:, 1:].mean(axis=0))
            np.testing.assert_allclose(fit_beta, expected, atol=1e-14)
        np.testing.assert_allclose(scaler.scale_[1:], X[:, 1:].std(axis=0, ddof=0))
        self.assertAlmostEqual(truth["beta[0][0]"], -.6101989755523693, places=14)
        self.assertAlmostEqual(truth["eta_pi[0]"], np.log(.55 / .45), places=14)
        self.assertEqual(truth["extra[0].log_shape_t"], np.log(30.))
        self.assertEqual(truth["extra[1].log_sigma_t"], 0.)

    def test_packing_maps_point_estimates_by_family_and_transformed_nuisance(self):
        mapping = self.history.evidence["packing"]["marker_values"]
        self.assertEqual(mapping["beta[0][3]"], 103.)
        self.assertEqual(mapping["beta[1][3]"], 203.)
        self.assertEqual(mapping["extra[0].log_shape_t"], np.log(30.))
        self.assertEqual(mapping["extra[1].log_sigma_t"], 0.)
        self.assertEqual(self.history.index.names[0], "eta_pi[0]")
        self.assertEqual(len(self.history.index.names), 13)

    def test_cross_family_saved_truth_cannot_determine_coverage(self):
        result = audit.audit_row(row(estimate=1., truth=1.), truth=-.6)
        self.assertTrue(result["saved_coverage_reproduced"])
        self.assertEqual(result["reconstructed_coverage"], 0)
        self.assertEqual(result["truth_abs_error"], 1.6)

    def test_invalid_se_never_counts_as_valid_interval(self):
        for se in [0., -1., np.nan, np.inf]:
            with self.subTest(se=se):
                result = audit.audit_row(row(se=se), truth=0.)
                self.assertFalse(result["valid_interval"])
                self.assertEqual(result["reconstructed_coverage"], 0)

    def test_missing_replicate_stays_in_unconditional_denominator(self):
        frame = pd.DataFrame([audit.audit_row(row(), 0.)])
        result = audit.aggregate(frame, [2, 102], ["beta[0][0]"])
        self.assertEqual(result["Planned_Replicates"], 2)
        self.assertEqual(result["Replicates"], 1)
        self.assertEqual(result["Coverage"], .5)
        self.assertEqual(result["Conditional_Coverage"], 1.)
        self.assertEqual(result["Coverage_MCSE"], .5)

    def test_mcse_clusters_coordinates_within_replicate(self):
        rows = [audit.audit_row(row(seed, param, estimate), 0.)
                for seed, estimate in [(2, 0.), (102, 1.)]
                for param in ["beta[0][0]", "beta[1][0]"]]
        result = audit.aggregate(pd.DataFrame(rows), [2, 102], ["beta[0][0]", "beta[1][0]"])
        self.assertEqual(result["Coverage"], .5)
        self.assertEqual(result["Coverage_MCSE"], .5)
        self.assertEqual(result["Naive_Row_MCSE"], .25)

    def test_mae_is_not_absolute_coordinate_bias(self):
        rows = [audit.audit_row(row(seed=s, estimate=e), 0.) for s, e in [(2, -1.), (102, 1.)]]
        result = audit.aggregate(pd.DataFrame(rows), [2, 102], ["beta[0][0]"])
        self.assertEqual(result["Mean_Abs_Bias"], 1.)
        self.assertEqual(result["Mean_Absolute_Coordinate_Bias"], 0.)

    def test_duplicate_coordinate_is_rejected(self):
        item = audit.audit_row(row(), 0.)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit.aggregate(pd.DataFrame([item, item]), [2], ["beta[0][0]"])

    def test_outputs_cannot_target_retained_source(self):
        with self.assertRaisesRegex(ValueError, "private scratch"):
            audit.run_audit(output=audit.SOURCE)

    def test_saved_point_estimates_replay_likelihood_without_fitting(self):
        path = audit.SOURCE / "checkpoints/v4_positive_repaired_louis_C_2_500_2.json"
        records = json.loads(path.read_text())
        sim, X, comps, scaler, _ = self.history.reconstruct(500, 2)
        result = audit.point_estimate_checks(records, sim, X, comps, scaler)
        self.assertLess(result["loglik_abs_error"], 1e-8)
        self.assertLess(result["direct_distance_abs_error"], 1e-12)
        self.assertLess(result["crossed_distance_abs_error"], 1e-12)
        self.assertLess(result["min_pi_abs_error"], 1e-12)

    def test_cross_family_point_estimate_swap_is_detected(self):
        path = audit.SOURCE / "checkpoints/v4_positive_repaired_louis_C_2_500_2.json"
        records = json.loads(path.read_text())
        estimates = {r["param"]: r["estimate"] for r in records}
        for record in records:
            for k in range(2):
                for j in range(5):
                    if record["param"] == f"beta[{k}][{j}]":
                        record["estimate"] = estimates[f"beta[{1-k}][{j}]"]
        sim, X, comps, scaler, _ = self.history.reconstruct(500, 2)
        result = audit.point_estimate_checks(records, sim, X, comps, scaler)
        self.assertGreater(result["loglik_abs_error"], 1.)
        self.assertGreater(result["direct_distance_abs_error"], 1.)


if __name__ == "__main__":
    unittest.main()
