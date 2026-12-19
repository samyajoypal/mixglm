import unittest
from dataclasses import FrozenInstanceError, replace

import numpy as np

from mixglm.em.mstep import optimize_beta
from mixglm.families.gaussian import GaussianFamily
from mixglm.links.identity import IdentityLink
from mixglm.model import ComponentSpec, MixtureGLM
from mixglm.penalties.base import BasePenalty
from mixglm.penalties.lasso import LassoPenalty
from mixglm.penalties.weighted_lasso import (
    WeightedLassoPenalty,
    fixed_pilot_score_weights,
)


class WeightedLassoTests(unittest.TestCase):
    def test_all_ones_match_lasso(self):
        beta = np.array([-3.0, -0.25, 0.0, 0.5, 4.0])
        for lam in (0.0, 0.3, 2.0):
            with self.subTest(lam=lam):
                penalty = WeightedLassoPenalty(lam, np.ones(beta.size))
                lasso = LassoPenalty(lam)
                self.assertIsInstance(penalty, BasePenalty)
                self.assertEqual(penalty.name, "weighted_lasso")
                self.assertFalse(penalty.is_smooth())
                self.assertEqual(penalty.value(beta), lasso.value(beta))
                np.testing.assert_array_equal(penalty.grad(beta), lasso.grad(beta))
                for step in (0.0, 0.1, 3.0):
                    np.testing.assert_array_equal(
                        penalty.prox(beta, step), lasso.prox(beta, step)
                    )

    def test_value_and_subgradient(self):
        penalty = WeightedLassoPenalty(2.0, [0.5, 2.0, 3.0])
        beta = np.array([-4.0, 0.0, 2.0])
        self.assertEqual(penalty.value(beta), 16.0)
        np.testing.assert_array_equal(penalty.grad(beta), [-1.0, 0.0, 6.0])
        beta[1] = 1.0
        finite_diff = np.array([
            (penalty.value(beta + delta) - penalty.value(beta - delta)) / 2e-6
            for delta in np.eye(3) * 1e-6
        ])
        np.testing.assert_allclose(penalty.grad(beta), finite_diff, atol=1e-8)

    def test_coordinate_prox_exact_thresholds(self):
        penalty = WeightedLassoPenalty(2.0, [0.5, 1.0, 2.0, 4.0, 1.0, 2.0])
        beta = np.array([-2.0, -1.0, 1.5, 6.0, 1.0, 0.0])
        np.testing.assert_array_equal(
            penalty.prox(beta, 0.5), [-1.5, 0.0, 0.0, 2.0, 0.0, 0.0]
        )

    def test_prox_satisfies_coordinate_optimality(self):
        rng = np.random.default_rng(42)
        beta = rng.normal(size=20)
        weights = rng.uniform(0.1, 3.0, size=20)
        penalty = WeightedLassoPenalty(0.7, weights)
        step = 0.4
        result = penalty.prox(beta, step)
        active = result != 0.0
        threshold = step * penalty.lam * weights
        np.testing.assert_allclose(
            beta[active] - result[active], threshold[active] * np.sign(result[active])
        )
        self.assertTrue(np.all(np.abs(beta[~active]) <= threshold[~active]))

    def test_zero_penalty_handles_large_finite_inputs(self):
        penalty = WeightedLassoPenalty(0.0, [1e308, 1e308])
        beta = np.array([-1e308, 1e308])
        with np.errstate(over="raise", invalid="raise"):
            self.assertEqual(penalty.value(beta), 0.0)
            np.testing.assert_array_equal(penalty.grad(beta), [0.0, 0.0])
            result = penalty.prox(beta, 1e308)
        np.testing.assert_array_equal(result, beta)
        self.assertFalse(np.shares_memory(result, beta))

    def test_zero_step_returns_a_copy(self):
        penalty = WeightedLassoPenalty(1e308, [1e308, 2.0])
        beta = np.array([-3.0, 4.0])
        result = penalty.prox(beta, 0.0)
        np.testing.assert_array_equal(result, beta)
        self.assertFalse(np.shares_memory(result, beta))

    def test_empty_slope_vector(self):
        penalty = WeightedLassoPenalty(2.0, [])
        self.assertEqual(penalty.weights, ())
        self.assertEqual(penalty.value([]), 0.0)
        self.assertEqual(penalty.grad([]).shape, (0,))
        self.assertEqual(penalty.prox([], 1.0).shape, (0,))

    def test_rejects_invalid_lam(self):
        for lam in (-1.0, np.nan, np.inf, -np.inf, [1.0], [[1.0]], None, 1j):
            with self.subTest(lam=lam), self.assertRaises(ValueError):
                WeightedLassoPenalty(lam, [1.0])

    def test_rejects_invalid_weights_even_at_zero_lambda(self):
        bad_weights = (
            1.0, [[1.0, 2.0]], [[1.0], [2.0]], [0.0], [-1.0],
            [np.nan], [np.inf], [-np.inf], [1.0, np.nan], [1j],
        )
        for lam in (0.0, 1.0):
            for weights in bad_weights:
                with self.subTest(lam=lam, weights=weights):
                    with self.assertRaises(ValueError):
                        WeightedLassoPenalty(lam, weights)

    def test_rejects_invalid_beta_in_every_method(self):
        bad_betas = (
            1.0, [], [1.0], [1.0, 2.0, 3.0], [[1.0, 2.0]], [[1.0], [2.0]],
            [np.nan, 0.0], [np.inf, 0.0], [0.0, -np.inf], [1j, 0.0],
        )
        for lam in (0.0, 1.0):
            penalty = WeightedLassoPenalty(lam, [1.0, 2.0])
            for beta in bad_betas:
                for method in (penalty.value, penalty.grad, penalty.prox):
                    with self.subTest(lam=lam, beta=beta, method=method.__name__):
                        with self.assertRaises(ValueError):
                            if method.__name__ == "prox":
                                method(beta, 0.0)
                            else:
                                method(beta)

    def test_rejects_invalid_step_even_at_zero_lambda(self):
        for lam in (0.0, 1.0):
            penalty = WeightedLassoPenalty(lam, [1.0])
            for step in (-1.0, np.nan, np.inf, -np.inf, [1.0], [[1.0]], None, 1j):
                with self.subTest(lam=lam, step=step), self.assertRaises(ValueError):
                    penalty.prox([2.0], step)

    def test_weights_are_copied_immutable_floats(self):
        for source in ([1.0, 2.0], np.array([1.0, 2.0])):
            with self.subTest(source_type=type(source)):
                penalty = WeightedLassoPenalty(1.0, source)
                source[0] = 99.0
                self.assertEqual(penalty.weights, (1.0, 2.0))
                self.assertIsInstance(penalty.weights, tuple)
                self.assertTrue(all(type(w) is float for w in penalty.weights))
                with self.assertRaises(TypeError):
                    penalty.weights[0] = 4.0
                with self.assertRaises(FrozenInstanceError):
                    penalty.weights = (3.0, 4.0)
                with self.assertRaises(FrozenInstanceError):
                    penalty.lam = 2.0

    def test_methods_do_not_mutate_inputs_or_weights(self):
        beta = np.array([-2.0, 3.0])
        original = beta.copy()
        beta.flags.writeable = False
        penalty = WeightedLassoPenalty(1.0, [0.5, 2.0])
        penalty.value(beta)
        for result in (penalty.grad(beta), penalty.prox(beta, 0.5)):
            self.assertFalse(np.shares_memory(beta, result))
            result[:] = 99.0
        np.testing.assert_array_equal(beta, original)
        self.assertEqual(penalty.weights, (0.5, 2.0))

    def test_lambda_path_reuses_fixed_weights(self):
        weights = fixed_pilot_score_weights([[1.0, 2.0], [3.0, 4.0]], [0.2, 0.8])
        pilot_penalty = WeightedLassoPenalty(1.0, weights)
        expected = pilot_penalty.weights
        weights[:] = 99.0
        for lam in (0.0, 0.1, 1.0, 10.0):
            penalty = replace(pilot_penalty, lam=lam)
            penalty.value([2.0, -1.0])
            penalty.grad([2.0, -1.0])
            penalty.prox([2.0, -1.0], 0.2)
            self.assertEqual(penalty.weights, expected)


class FixedPilotScoreWeightTests(unittest.TestCase):
    def test_complete_data_second_moment_formula(self):
        scores = np.array([[2.0, -3.0], [4.0, 1.0], [-6.0, 5.0]])
        tau = np.array([0.25, 0.5, 0.0])
        result = fixed_pilot_score_weights(scores, tau)
        expected = np.sqrt(np.mean(tau[:, None] * scores**2, axis=0))
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, (2,))
        np.testing.assert_allclose(result, expected)
        np.testing.assert_allclose(result, np.sqrt([3.0, 2.75 / 3.0]))
        self.assertFalse(np.allclose(result, np.sqrt(np.mean((tau[:, None] * scores)**2, axis=0))))
        self.assertFalse(np.allclose(result, np.sqrt(np.sum(tau[:, None] * scores**2, axis=0) / tau.sum())))

    def test_coordinate_scaling_and_sign(self):
        scores = np.array([[1.0, -2.0], [3.0, 4.0]])
        tau = np.array([0.2, 0.8])
        factors = np.array([-3.0, 0.5])
        expected = fixed_pilot_score_weights(scores, tau) * np.abs(factors)
        np.testing.assert_allclose(fixed_pilot_score_weights(scores * factors, tau), expected)

    def test_responsibility_scaling_uses_square_root(self):
        scores = np.array([[1.0, 2.0], [3.0, 4.0]])
        tau = np.array([0.2, 0.8])
        expected = 0.5 * fixed_pilot_score_weights(scores, tau)
        np.testing.assert_allclose(fixed_pilot_score_weights(scores, 0.25 * tau), expected)

    def test_duplicating_rows_does_not_change_weights(self):
        scores = np.array([[1.0, -2.0], [3.0, 4.0]])
        tau = np.array([0.2, 0.8])
        np.testing.assert_allclose(
            fixed_pilot_score_weights(np.tile(scores, (3, 1)), np.tile(tau, 3)),
            fixed_pilot_score_weights(scores, tau),
        )

    def test_floor_is_applied_to_weights_not_second_moments(self):
        scores = np.array([[0.0, 0.1, 2.0], [0.0, -0.1, -2.0]])
        np.testing.assert_allclose(
            fixed_pilot_score_weights(scores, [1.0, 1.0], floor=0.25),
            [0.25, 0.25, 2.0],
        )
        np.testing.assert_array_equal(
            fixed_pilot_score_weights(scores, [0.0, 0.0], floor=0.25),
            [0.25, 0.25, 0.25],
        )
        self.assertGreater(fixed_pilot_score_weights([[0.0]], [0.0])[0], 0.0)

    def test_empty_slope_columns(self):
        self.assertEqual(fixed_pilot_score_weights(np.empty((2, 0)), [0.5, 0.5]).shape, (0,))

    def test_rejects_invalid_floor(self):
        for floor in (0.0, -1.0, np.nan, np.inf, -np.inf, [1.0], None, 1j):
            with self.subTest(floor=floor), self.assertRaises(ValueError):
                fixed_pilot_score_weights([[1.0]], [0.5], floor=floor)

    def test_rejects_invalid_score_dimensions(self):
        for scores in (1.0, [], [1.0, 2.0], np.ones((2, 1, 1)), np.empty((0, 2))):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                fixed_pilot_score_weights(scores, [0.5, 0.5])

    def test_rejects_invalid_responsibility_dimensions(self):
        for tau in (0.5, [], [0.5], [0.5, 0.5, 0.5], [[0.5, 0.5]], [[0.5], [0.5]]):
            with self.subTest(tau=tau), self.assertRaises(ValueError):
                fixed_pilot_score_weights(np.ones((2, 1)), tau)

    def test_rejects_invalid_scores_even_at_zero_responsibility(self):
        for score in (np.nan, np.inf, -np.inf, 1j):
            with self.subTest(score=score), self.assertRaises(ValueError):
                fixed_pilot_score_weights([[score]], [0.0])

    def test_rejects_invalid_responsibilities(self):
        for tau in (-0.01, 1.01, np.nan, np.inf, -np.inf, 1j):
            with self.subTest(tau=tau), self.assertRaises(ValueError):
                fixed_pilot_score_weights([[1.0]], [tau])

    def test_inputs_are_not_mutated_or_retained(self):
        scores = np.array([[1.0, -2.0], [3.0, 4.0]])
        tau = np.array([0.25, 0.75])
        scores_before, tau_before = scores.copy(), tau.copy()
        scores.flags.writeable = tau.flags.writeable = False
        result = fixed_pilot_score_weights(scores, tau)
        result[:] = 99.0
        np.testing.assert_array_equal(scores, scores_before)
        np.testing.assert_array_equal(tau, tau_before)

    def test_finite_extreme_scores_do_not_overflow_or_underflow(self):
        scores = np.array([[1e300, 1e-300, 1e300], [-1e300, -1e-300, 1e300]])
        with np.errstate(over="raise", invalid="raise"):
            result = fixed_pilot_score_weights(scores, [1.0, 0.0], floor=1e-310)
        np.testing.assert_allclose(
            result, np.array([1e300, 1e-300, 1e300]) / np.sqrt(2.0), atol=0.0
        )
        self.assertTrue(np.all(np.isfinite(result)))


class WeightedLassoIntegrationTests(unittest.TestCase):
    def test_gaussian_mstep_matches_closed_form_and_leaves_intercept_free(self):
        slopes = np.tile([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], (8, 1))
        X = np.column_stack([np.ones(len(slopes)), slopes])
        beta_true = np.array([3.0, 2.0, 0.25])
        y = X @ beta_true
        tau = np.full(len(y), 0.5)
        penalty = WeightedLassoPenalty(4.0, [0.5, 4.0])
        component = ComponentSpec(GaussianFamily(), IdentityLink(), penalty)
        fitted = optimize_beta(
            X=X, y=y, tau_k=tau, comp=component, beta0=np.zeros(3),
            extra_k={"log_sigma2": 0.0}, max_iter=100, tol=1e-12,
            step0=1.0 / tau.sum(),
        )
        np.testing.assert_allclose(fitted, [3.0, 1.875, 0.0], atol=1e-7)
        self.assertEqual(penalty.weights, (0.5, 4.0))

    def test_small_em_fit_matches_lasso_with_all_one_weights(self):
        rng = np.random.default_rng(123)
        X = np.column_stack([np.ones(32), rng.normal(size=(32, 2))])
        y = X @ np.array([2.0, 1.2, -0.7]) + rng.normal(scale=0.4, size=32)
        results = []
        for penalty in (LassoPenalty(0.5), WeightedLassoPenalty(0.5, [1.0, 1.0])):
            model = MixtureGLM([ComponentSpec(GaussianFamily(), IdentityLink(), penalty)])
            model.fit(
                y, X, n_starts=1, max_iter=8, inner_mstep_iter=1,
                standardize=False, seed=42,
            )
            result = model.result_
            self.assertIsNotNone(result)
            self.assertTrue(np.isfinite(result.loglik))
            np.testing.assert_allclose(result.responsibilities.sum(axis=1), 1.0)
            self.assertAlmostEqual(
                result.history["obj"][-1], result.loglik - penalty.value(result.betas[0][1:])
            )
            results.append(result)
        np.testing.assert_allclose(results[0].betas, results[1].betas)
        np.testing.assert_allclose(results[0].history["obj"], results[1].history["obj"])
        self.assertEqual(penalty.weights, (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
