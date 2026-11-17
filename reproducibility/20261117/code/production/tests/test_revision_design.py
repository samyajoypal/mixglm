import unittest

import numpy as np

from experiments.revision.check_design import check_design


class DesignPreflightTests(unittest.TestCase):
    def test_full_rank_pass_is_qualified(self):
        result = check_design(np.array([[1, 0], [1, 1], [1, 2]]), ["intercept", "x"])
        self.assertEqual(result["status"], "design_pass_only")
        self.assertIn("neither", result["qualification"])

    def test_constant_roundoff_cannot_create_a_predictor(self):
        X = np.column_stack((np.ones(500), np.full(500, .0137), np.arange(500)))
        before = X.copy()
        result = check_design(X, ["intercept", "constant", "x"])
        self.assertEqual(result["status"], "blocked_design")
        self.assertEqual(result["constant_or_numerically_constant_slopes"], ["constant"])
        np.testing.assert_array_equal(X, before)

    def test_duplicate_and_affine_aliases_block(self):
        x = np.arange(10.)
        X = np.column_stack((np.ones(10), x, x, 2 * x + 3))
        result = check_design(X, ["intercept", "x", "copy", "affine"])
        self.assertEqual(result["rank"], 2)
        self.assertEqual(result["exact_duplicate_slope_pairs"], [["x", "copy"]])

    def test_invalid_designs_fail(self):
        for X in (np.zeros((3, 2)), np.array([[1, np.nan]]), np.ones((0, 2))):
            with self.subTest(X=X), self.assertRaises(ValueError):
                check_design(X, ["intercept", "x"])
