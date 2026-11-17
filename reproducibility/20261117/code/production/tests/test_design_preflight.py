import unittest

import numpy as np

from experiments.revision.check_design import check_design
from experiments.revision.design_basis import fit_design_basis


class SharedDesignPolicyTests(unittest.TestCase):
    def test_n500_narrow_near_alias_has_one_rank_policy(self):
        x = np.linspace(-1.0, 1.0, 500)
        X = np.column_stack((np.ones(500), x, x + 1e-12 * x * x))
        names = ["Intercept", "x", "near_alias"]
        basis = fit_design_basis(X, names)
        report = check_design(basis.transform(X), basis.retained_names)
        self.assertEqual(report["status"], "design_pass_only")
        self.assertEqual(report["rank"], basis.rank)
        self.assertEqual(report["rank_rtol"], basis.to_metadata()["rank_rtol"])
        self.assertEqual(report["rank_policy"], basis.to_metadata()["algorithm"])

    def test_shared_policy_with_explicit_tolerance_and_rank_deficiency(self):
        x = np.linspace(-1.0, 1.0, 80)
        X = np.column_stack((np.ones(80), x, x + 1e-10 * x * x))
        names = ["Intercept", "x", "near_alias"]
        for tolerance in (64 * np.finfo(float).eps, 1e-8):
            with self.subTest(tolerance=tolerance):
                basis = fit_design_basis(X, names, rank_rtol=tolerance)
                report = check_design(X, names, rank_rtol=tolerance)
                self.assertEqual(report["rank"], basis.rank)
                self.assertEqual(report["status"], "design_pass_only" if basis.rank == 3 else "blocked_design")
                reduced = check_design(basis.transform(X), basis.retained_names, rank_rtol=tolerance)
                self.assertEqual(reduced["status"], "design_pass_only")

    def test_constants_duplicate_affine_diagnostics_do_not_mutate_input(self):
        x = np.arange(500.0)
        X = np.column_stack((np.ones(500), x, x, 2 * x + 3, np.full(500, 0.0137)))
        names = ["Intercept", "x", "copy", "affine", "constant"]
        before = X.copy()
        result = check_design(X, names)
        self.assertEqual(result["rank"], 2)
        self.assertEqual(result["status"], "blocked_design")
        self.assertEqual(result["exact_duplicate_slope_pairs"], [["x", "copy"]])
        self.assertEqual(result["constant_or_numerically_constant_slopes"], ["constant"])
        np.testing.assert_array_equal(X, before)
        basis = fit_design_basis(X, names)
        self.assertEqual(check_design(basis.transform(X), basis.retained_names)["status"], "design_pass_only")


if __name__ == "__main__":
    unittest.main()
